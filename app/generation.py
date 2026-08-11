"""
Turns retrieved chunks into a grounded, cited answer — or refuses cleanly
when nothing relevant was retrieved.

NO-HALLUCINATION HANDLING (two layers):
1. Retrieval gate: if the best hit's similarity is below
   NO_CONTEXT_SIM_THRESHOLD, we never call the LLM at all — we return a
   fixed "no relevant context" response. Cheaper and deterministic.
2. Prompt-level gate: even when chunks are retrieved, the system prompt
   instructs the model to say it doesn't know rather than fill gaps, and to
   cite a chunk id for every factual claim. This catches the case where
   retrieved chunks are topically close but don't actually answer the
   question.
"""
import os
import time
from dataclasses import dataclass, field
from typing import List, Optional

from anthropic import Anthropic

from app.config import settings

NO_CONTEXT_MESSAGE = (
    "I don't have relevant context in the corpus to answer this question. "
    "Try rephrasing, or this may be outside the ingested documents."
)

SYSTEM_PROMPT = """You are a QA assistant that answers ONLY using the numbered \
context chunks provided. Rules:
1. Every factual sentence must end with a citation like [chunk_2] referencing \
the chunk id that supports it.
2. If the context does not contain enough information to answer, say exactly: \
"I don't have enough information in the provided context to answer this." \
Do not guess or use outside knowledge.
3. Be concise."""


@dataclass
class GenerationResult:
    answer: str
    cited_chunks: List[str]
    latency_ms: float
    input_tokens: int = 0
    output_tokens: int = 0
    used_llm: bool = True


def _build_context_block(hits: List[dict]) -> str:
    parts = []
    for i, h in enumerate(hits):
        parts.append(f"[chunk_{i}] (source: {h['metadata']['source']})\n{h['text']}")
    return "\n\n".join(parts)


def generate_answer(
    question: str, hits: List[dict], mock: bool = False
) -> GenerationResult:
    if not hits:
        return GenerationResult(NO_CONTEXT_MESSAGE, [], 0.0, used_llm=False)

    context_block = _build_context_block(hits)
    user_msg = f"Context:\n{context_block}\n\nQuestion: {question}"

    start = time.time()

    if mock or not settings.ANTHROPIC_API_KEY:
        # Deterministic offline stand-in so the pipeline is fully runnable
        # without a paid API call. Swap `mock=False` + set ANTHROPIC_API_KEY
        # for real graded numbers.
        top = hits[0]
        answer = (
            f"Based on the retrieved context, here is a summary relevant to "
            f"'{question}': {top['text'][:220]}... [chunk_0]"
        )
        latency = (time.time() - start) * 1000
        return GenerationResult(answer, ["chunk_0"], latency, used_llm=False)

    client = Anthropic(api_key=settings.ANTHROPIC_API_KEY)
    resp = client.messages.create(
        model=settings.GENERATION_MODEL,
        max_tokens=500,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_msg}],
    )
    latency = (time.time() - start) * 1000
    text = "".join(b.text for b in resp.content if hasattr(b, "text"))
    cited = sorted(set(f"chunk_{i}" for i in range(len(hits)) if f"chunk_{i}" in text))
    return GenerationResult(
        text,
        cited,
        latency,
        input_tokens=resp.usage.input_tokens,
        output_tokens=resp.usage.output_tokens,
        used_llm=True,
    )
