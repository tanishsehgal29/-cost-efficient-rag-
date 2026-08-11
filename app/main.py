import logging
import time
from typing import Optional

from fastapi import FastAPI, Query
from pydantic import BaseModel

from app.config import settings
from app.store import VectorStore
from app.ingest import ingest_corpus
from app.generation import generate_answer

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("rag")

app = FastAPI(title="Cost-Efficient RAG Service")

store = VectorStore(
    persist_dir=settings.CHROMA_PERSIST_DIR,
    collection_name=settings.COLLECTION_NAME,
    embed_dim=settings.EMBEDDING_DIM,
)


class IngestRequest(BaseModel):
    corpus_dir: str
    chunk_size: Optional[int] = None
    chunk_overlap: Optional[int] = None


class QueryResponse(BaseModel):
    answer: str
    cited_chunks: list
    retrieved_chunks: list
    chunk_count: int
    latency_ms: float
    input_tokens: int
    output_tokens: int
    no_context: bool


@app.get("/health")
def health():
    return {
        "status": "ok",
        "embedding_model": "tfidf-svd-local-v1",
        "embedding_dim": settings.EMBEDDING_DIM,
        "vector_count": store.count(),
        "generation_model": settings.GENERATION_MODEL,
    }


@app.post("/ingest")
def ingest(req: IngestRequest):
    result = ingest_corpus(
        corpus_dir=req.corpus_dir,
        store=store,
        chunk_size=req.chunk_size,
        overlap=req.chunk_overlap,
    )
    logger.info(f"INGEST {result}")
    return result


@app.get("/query", response_model=QueryResponse)
def query(
    q: str = Query(..., description="question"),
    k: int = Query(settings.DEFAULT_TOP_K, description="top-k chunks to retrieve"),
    source: Optional[str] = Query(None, description="metadata filter: exact source filename"),
    mock: bool = Query(False, description="use offline mock generation (no API call)"),
):
    t0 = time.time()
    hits = store.query(q, top_k=k, source_filter=source)

    no_context = (not hits) or (hits[0]["similarity"] < settings.NO_CONTEXT_SIM_THRESHOLD)
    effective_hits = [] if no_context else hits

    gen = generate_answer(q, effective_hits, mock=mock)
    total_latency = (time.time() - t0) * 1000

    log_line = (
        f"QUERY q={q!r} k={k} chunks_retrieved={len(hits)} "
        f"no_context={no_context} latency_ms={total_latency:.1f} "
        f"in_tok={gen.input_tokens} out_tok={gen.output_tokens}"
    )
    logger.info(log_line)

    return QueryResponse(
        answer=gen.answer,
        cited_chunks=gen.cited_chunks,
        retrieved_chunks=[
            {"id": h["id"], "source": h["metadata"]["source"], "similarity": h["similarity"]}
            for h in hits
        ],
        chunk_count=len(hits),
        latency_ms=total_latency,
        input_tokens=gen.input_tokens,
        output_tokens=gen.output_tokens,
        no_context=no_context,
    )
