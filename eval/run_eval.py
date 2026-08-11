"""
Evaluation harness — the core deliverable.

Usage:
    python eval/run_eval.py --k 5 --mock          # offline, no API calls
    python eval/run_eval.py --k 5                 # real LLM answers + judge (needs ANTHROPIC_API_KEY)

Computes, over the fixed question set in eval/questions.json:
  Retrieval:  Recall@k/Hit Rate, MRR, nDCG@k, context precision
  Answer:     faithfulness, answer relevance (LLM-judge), EM, F1 (where gold exists)
  Latency:    p50/p95 retrieval latency

Writes eval/results.json (full detail) and prints a summary table.
"""
import argparse
import json
import re
import string
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.store import VectorStore
from app.generation import generate_answer
from app.config import settings

try:
    from anthropic import Anthropic
except ImportError:
    Anthropic = None


# ---------- retrieval metrics ----------

def recall_at_k(retrieved_sources, relevant_sources):
    if not relevant_sources:
        return None  # not applicable for no-context questions
    return 1.0 if set(retrieved_sources) & set(relevant_sources) else 0.0


def reciprocal_rank(retrieved_sources, relevant_sources):
    if not relevant_sources:
        return None
    for i, s in enumerate(retrieved_sources):
        if s in relevant_sources:
            return 1.0 / (i + 1)
    return 0.0


def ndcg_at_k(retrieved_sources, relevant_sources, k):
    if not relevant_sources:
        return None
    import math
    dcg = 0.0
    for i, s in enumerate(retrieved_sources[:k]):
        rel = 1.0 if s in relevant_sources else 0.0
        dcg += rel / math.log2(i + 2)
    ideal_hits = min(len(relevant_sources), k)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_hits))
    return dcg / idcg if idcg > 0 else 0.0


def context_precision(retrieved_sources, relevant_sources):
    if not relevant_sources:
        return None
    if not retrieved_sources:
        return 0.0
    hits = sum(1 for s in retrieved_sources if s in relevant_sources)
    return hits / len(retrieved_sources)


# ---------- answer metrics ----------

def normalize(text):
    text = text.lower()
    text = "".join(ch for ch in text if ch not in string.punctuation)
    return " ".join(text.split())


def exact_match(pred, gold):
    if gold is None:
        return None
    return 1.0 if normalize(pred) == normalize(gold) else 0.0


def f1_score(pred, gold):
    if gold is None:
        return None
    pred_tokens = normalize(pred).split()
    gold_tokens = normalize(gold).split()
    if not pred_tokens or not gold_tokens:
        return 0.0
    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


JUDGE_PROMPT = """You are evaluating a RAG system's answer for FAITHFULNESS and RELEVANCE.

Question: {question}
Retrieved context:
{context}

Generated answer: {answer}

Score each 1-5 (5=best). Respond ONLY with JSON: {{"faithfulness": <int>, "relevance": <int>, "rationale": "<one sentence>"}}
- faithfulness: is every claim in the answer supported by the context? (5 = fully grounded, 1 = fabricated)
- relevance: does the answer address the question asked? (5 = fully addresses it, 1 = off-topic)"""


def llm_judge_score(question, context, answer, mock=True):
    if mock or not settings.ANTHROPIC_API_KEY or Anthropic is None:
        # Deterministic offline heuristic stand-in: reward answers that
        # actually quote/overlap with the context (crude but non-random,
        # good enough to sanity-check the harness runs end to end).
        overlap = len(set(normalize(answer).split()) & set(normalize(context).split()))
        faithfulness = 5 if overlap > 8 else (3 if overlap > 3 else 1)
        relevance = 4  # neutral default in mock mode
        return {"faithfulness": faithfulness, "relevance": relevance, "rationale": "mock-mode heuristic score, not a real judge call"}

    client = Anthropic(api_key=settings.ANTHROPIC_API_KEY)
    resp = client.messages.create(
        model=settings.JUDGE_MODEL,
        max_tokens=200,
        messages=[{"role": "user", "content": JUDGE_PROMPT.format(question=question, context=context, answer=answer)}],
    )
    text = "".join(b.text for b in resp.content if hasattr(b, "text"))
    try:
        m = re.search(r"\{.*\}", text, re.DOTALL)
        return json.loads(m.group(0)) if m else {"faithfulness": None, "relevance": None, "rationale": "parse_failed", "raw": text}
    except Exception as e:
        return {"faithfulness": None, "relevance": None, "rationale": f"parse_error: {e}", "raw": text}


def percentile(values, p):
    if not values:
        return None
    s = sorted(values)
    idx = int(round((p / 100) * (len(s) - 1)))
    return s[idx]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--mock", action="store_true", help="skip real LLM calls (generation + judge)")
    parser.add_argument("--questions", default=str(Path(__file__).parent / "questions.json"))
    parser.add_argument("--out", default=str(Path(__file__).parent / "results.json"))
    args = parser.parse_args()

    questions = json.loads(Path(args.questions).read_text())
    store = VectorStore(
        persist_dir=settings.CHROMA_PERSIST_DIR,
        collection_name=settings.COLLECTION_NAME,
        embed_dim=settings.EMBEDDING_DIM,
    )

    per_question = []
    retrieval_latencies = []

    for q in questions:
        t0 = time.time()
        hits = store.query(q["question"], top_k=args.k)
        retrieval_latencies.append((time.time() - t0) * 1000)

        retrieved_sources = [h["metadata"]["source"] for h in hits]
        no_context = (not hits) or (hits[0]["similarity"] < settings.NO_CONTEXT_SIM_THRESHOLD)
        effective_hits = [] if no_context else hits

        gen = generate_answer(q["question"], effective_hits, mock=args.mock)
        context_text = "\n".join(h["text"] for h in effective_hits)
        judge = llm_judge_score(q["question"], context_text, gen.answer, mock=args.mock)

        rel = q["relevant_sources"]
        result = {
            "id": q["id"],
            "question": q["question"],
            "relevant_sources": rel,
            "retrieved_sources": retrieved_sources,
            "no_context_triggered": no_context,
            "correctly_abstained": no_context and not rel,
            "recall_at_k": recall_at_k(retrieved_sources, rel),
            "reciprocal_rank": reciprocal_rank(retrieved_sources, rel),
            "ndcg_at_k": ndcg_at_k(retrieved_sources, rel, args.k),
            "context_precision": context_precision(retrieved_sources, rel),
            "answer": gen.answer,
            "faithfulness": judge.get("faithfulness"),
            "relevance": judge.get("relevance"),
            "em": exact_match(gen.answer, q.get("gold_answer")),
            "f1": f1_score(gen.answer, q.get("gold_answer")),
            "retrieval_latency_ms": retrieval_latencies[-1],
            "generation_latency_ms": gen.latency_ms,
        }
        per_question.append(result)

    def avg(key):
        vals = [r[key] for r in per_question if r[key] is not None]
        return sum(vals) / len(vals) if vals else None

    no_context_questions = [r for r in per_question if not r["relevant_sources"]]
    abstain_accuracy = (
        sum(1 for r in no_context_questions if r["correctly_abstained"]) / len(no_context_questions)
        if no_context_questions else None
    )

    summary = {
        "k": args.k,
        "mock_mode": args.mock,
        "n_questions": len(questions),
        "n_answerable": len(questions) - len(no_context_questions),
        "n_no_context": len(no_context_questions),
        "retrieval": {
            "recall_at_k": avg("recall_at_k"),
            "mrr": avg("reciprocal_rank"),
            "ndcg_at_k": avg("ndcg_at_k"),
            "context_precision": avg("context_precision"),
        },
        "answer_quality": {
            "faithfulness_mean_1to5": avg("faithfulness"),
            "relevance_mean_1to5": avg("relevance"),
            "em": avg("em"),
            "f1": avg("f1"),
        },
        "no_context_handling": {
            "correct_abstain_rate": abstain_accuracy,
        },
        "latency_ms": {
            "retrieval_p50": percentile(retrieval_latencies, 50),
            "retrieval_p95": percentile(retrieval_latencies, 95),
        },
    }

    Path(args.out).write_text(json.dumps({"summary": summary, "per_question": per_question}, indent=2))

    print(json.dumps(summary, indent=2))
    print(f"\nFull results written to {args.out}")


if __name__ == "__main__":
    main()
