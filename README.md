# Cost-Efficient RAG Application

A QA service over a document corpus, backed by an embedded (no-server) vector
store, with a real evaluation harness for retrieval quality, answer quality,
latency, and cost.

## Vector store chosen: ChromaDB (persistent/embedded mode)

Runs in-process and persists to a local directory — no server, no pods, no
uptime billing. That's the whole cost argument in `eval/cost_model.py`: this
stack pays for a VM's disk+CPU, a managed service pays for always-on pod
capacity regardless of query volume. LanceDB was the other strong candidate
(even cheaper at very large scale due to columnar on-disk storage) and is a
natural next benchmark — see "Trade-offs" below.

## Embedding model: TF-IDF + TruncatedSVD (256-dim), local, offline

This build environment has no access to a model hub (e.g. Hugging Face) or a
paid embedding API, so the embedding model is a local scikit-learn
TF-IDF→SVD pipeline, fit once on the ingested corpus and persisted alongside
the vector store. It costs nothing per call and requires no network access
at ingest or query time.

**This is a stated trade-off, not a hidden one.** In a real deployment, swap
`app/embeddings.py`'s `EmbeddingModel` for `sentence-transformers/all-MiniLM-L6-v2`
(384-dim, still free/local, better semantic generalization) or a hosted API
like `text-embedding-3-small` (1536-dim, costs $/token, best quality on
out-of-domain text) — see the docstring in that file for exactly what to
change. Chunking, storage, retrieval, and the eval harness are all
embedding-model-agnostic, so nothing else needs to change.

## Architecture

```
PDF/HTML/MD files
      │
      ▼
  loaders.py  ──►  chunking.py (size=500 words, overlap=50, configurable)
                          │
                          ▼
                  embeddings.py (TF-IDF+SVD, 256-dim, fit once per corpus)
                          │
                          ▼
                store.py — ChromaDB upsert, id = sha256(source+idx+text)
                (re-ingest same corpus → same ids → upsert overwrites,
                 no duplicates. This is the idempotency guarantee.)

Query:
  GET /query?q=...&k=5&source=<filter>
      │
      ▼
  store.query() → top-k chunks + similarity scores
      │
      ▼
  if best similarity < NO_CONTEXT_SIM_THRESHOLD (0.65, empirically tuned):
      return fixed "no relevant context" message — LLM is never called
  else:
      generation.py builds a context block + calls the LLM with a system
      prompt requiring per-claim [chunk_i] citations and forbidding
      outside-knowledge answers
      │
      ▼
  cited, grounded answer + latency/token/chunk-count logged
```

## Setup & run

**Prerequisites:** Python 3.11+, no external services required.

```bash
cd problem1_rag
pip install -r requirements.txt
cp .env.example .env    # fill in ANTHROPIC_API_KEY for real (non-mock) generation
```

**Ingest a corpus** (defaults: chunk_size=500 words, overlap=50):

```bash
uvicorn app.main:app --port 8000 &
curl -X POST localhost:8000/ingest -H "Content-Type: application/json" \
  -d '{"corpus_dir": "corpus"}'
```

**Query:**

```bash
curl "localhost:8000/query?q=why+do+managed+vector+databases+cost+so+much&k=5"
# add &mock=true to run without an API key (offline demo mode)
```

## Evaluation

```bash
python eval/run_eval.py --k 5 --mock       # offline: retrieval metrics real, generation/judge mocked
python eval/run_eval.py --k 5              # full: real LLM answers + real LLM-judge (needs ANTHROPIC_API_KEY)
python eval/cost_model.py                  # writes eval/cost_comparison.json
```

Fixed question set: `eval/questions.json` (20 questions — 19 answerable
against the demo corpus, 1 deliberately off-topic to test the no-hallucination
branch). Full results: `eval/results.json`.

### Results (k=5, `--mock` mode — see note below)

| Metric | Value |
|---|---|
| Recall@k / Hit Rate | 1.00 |
| MRR | 0.85 |
| nDCG@k | 0.89 |
| Context precision | 0.20 (k=5) / 0.32 (k=3) |
| Faithfulness (1–5, mock heuristic) | 4.4 |
| Answer relevance (1–5, mock heuristic) | 4.0 |
| EM | 0.0 |
| F1 | 0.10 |
| Correct-abstain rate (no-context question) | 1.00 |
| Retrieval p50 / p95 | ~2.1ms / ~3.2ms |

**Why context precision looks low and EM/F1 look low — read before citing these numbers:**
The demo corpus is intentionally tiny (6 documents) so the whole pipeline is
runnable end-to-end without external downloads. At k=5 against a 6-chunk
corpus, retrieval is close to exhaustive, which mechanically caps context
precision — this is a corpus-size artifact, not a retrieval-quality
signal, and would look very different on a real corpus of hundreds of
documents. EM/F1 are low because gold answers are short reference phrases
and the LLM (or mock stand-in) produces full sentences — F1 in particular
should be read as a sanity metric, not the primary answer-quality signal;
faithfulness/relevance (LLM-judge) are more informative here per the
assignment brief.

**`--mock` mode note:** No LLM API key is available in the environment this
was built in, so the numbers above use the deterministic mock generator and
a heuristic faithfulness/relevance scorer (word-overlap based — see
`eval/run_eval.py:llm_judge_score`), *not* a real model call. Retrieval
metrics (Recall@k, MRR, nDCG, context precision) are real and unaffected by
mock mode — only generation and judging are stubbed. Set `ANTHROPIC_API_KEY`
and drop `--mock` to get real graded numbers; the harness code path is
identical either way.

### Cost comparison across scale

| Vectors | Self-hosted ($/mo) | Managed ($/mo) | Savings |
|---|---|---|---|
| 100K | $12 | $140 | 91% |
| 1M | $40 | $140 | 71% |
| 10M | $160 | $1,400 | 89% |

Assumptions stated in full in `eval/cost_model.py` docstring: managed
pricing modeled as pod-hours (~$70/mo per 1M-vector pod, 2x for a
replica), self-hosted modeled as a single VM sized to the vector count.
Engineer time for self-hosted ops (backups, scaling, on-call) is **not**
priced in dollars — that's the trade-off, discussed below.

## Design decisions & trade-offs

- **Idempotent re-ingest:** vector ID = `sha256(source_path + chunk_index +
  chunk_text)`. Same corpus → same IDs → `upsert` overwrites in place.
  Verified directly: `eval/evidence/idempotent_reingest.txt` shows vector
  count unchanged (6 → 6) across two consecutive ingest runs.
- **No-context handling:** two layers — a similarity-score gate before the
  LLM is even called (cheap, deterministic), plus a system-prompt
  instruction as a second line of defense for topically-close-but-wrong
  retrievals. Threshold (0.65) was empirically tuned against this
  corpus/embedder — off-topic queries cluster at ~0.50 similarity,
  on-topic at 0.85–0.99; **this threshold is embedder-specific and must be
  re-tuned if the embedding model changes.**
- **When to switch back to a managed DB:** once query volume needs
  multi-region low-latency replication, the corpus grows past what one VM's
  disk/RAM can comfortably serve, or there's no in-house capacity to own
  backups/scaling/on-call — the $/mo savings stop being worth the
  operational risk.
- **Weak link:** on this demo corpus, retrieval is essentially solved (small,
  well-separated corpus). The honest weak link would be answer faithfulness
  at scale with real generation — the mock/heuristic judge here is a
  stand-in, not a substitute for running the real LLM-judge path with an
  API key before trusting these numbers in production.

## Logging

Every query logs latency, retrieved chunk count, and (when using a real LLM)
input/output token usage — see `app/main.py`'s logger calls and
`eval/evidence/sample_query_log.txt` for a captured example, including one
query that correctly triggers the no-context branch.
