"""
Orchestrates: load corpus folder -> chunk -> (fit embedder if first run) ->
upsert into the vector store. Idempotent by construction (see store.py).
"""
from pathlib import Path
from typing import List

from app.loaders import load_document, LOADERS
from app.chunking import chunk_text, Chunk
from app.store import VectorStore
from app.config import settings


def discover_files(corpus_dir: str) -> List[Path]:
    root = Path(corpus_dir)
    return [p for p in root.rglob("*") if p.suffix.lower() in LOADERS]


def ingest_corpus(
    corpus_dir: str,
    store: VectorStore,
    chunk_size: int = None,
    overlap: int = None,
    prune_deleted: bool = True,
) -> dict:
    chunk_size = chunk_size or settings.DEFAULT_CHUNK_SIZE
    overlap = overlap or settings.DEFAULT_CHUNK_OVERLAP

    files = discover_files(corpus_dir)
    all_chunks: List[Chunk] = []
    for f in files:
        text = load_document(f)
        chunks = chunk_text(text, source=str(f.relative_to(corpus_dir)), chunk_size=chunk_size, overlap=overlap)
        all_chunks.extend(chunks)

    if not all_chunks:
        return {"files": 0, "chunks_upserted": 0, "total_vectors": store.count()}

    # Embedder must be fit before first upsert; safe no-op on subsequent runs.
    store.fit_embedder_if_needed([c.text for c in all_chunks])

    upserted = store.upsert_chunks(all_chunks)

    pruned = 0
    if prune_deleted:
        keep_sources = [str(f.relative_to(corpus_dir)) for f in files]
        pruned = store.delete_sources_not_in(keep_sources)

    return {
        "files": len(files),
        "chunks_upserted": upserted,
        "chunks_pruned": pruned,
        "total_vectors": store.count(),
        "chunk_size": chunk_size,
        "chunk_overlap": overlap,
    }
