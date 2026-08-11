"""
ChromaDB wrapper (persistent, embedded — no server process to run or pay for).

IDEMPOTENCY: each chunk's vector ID is a sha256 hash of (source path + chunk
index + chunk text). Re-running ingestion on an unchanged corpus produces
the exact same IDs, and we `upsert` (not `add`) — so vectors are overwritten
in place instead of duplicated. If a source file's content changes, its
chunk hashes change too, so upsert naturally replaces stale chunks; a
`prune_missing_sources()` helper removes chunks for files that were deleted
from the corpus folder.
"""
import hashlib
from typing import List, Optional
import chromadb
from chromadb.config import Settings as ChromaSettings

from app.embeddings import EmbeddingModel, ChromaEmbeddingFunction
from app.chunking import Chunk


def chunk_id(chunk: Chunk) -> str:
    h = hashlib.sha256(f"{chunk.source}::{chunk.chunk_index}::{chunk.text}".encode())
    return h.hexdigest()


class VectorStore:
    def __init__(self, persist_dir: str, collection_name: str, embed_dim: int):
        self.client = chromadb.PersistentClient(
            path=persist_dir, settings=ChromaSettings(anonymized_telemetry=False)
        )
        self.embedder = EmbeddingModel(persist_dir, dim=embed_dim)
        self.embed_fn = ChromaEmbeddingFunction(self.embedder)
        self.collection_name = collection_name
        self.persist_dir = persist_dir

    def _get_collection(self):
        return self.client.get_or_create_collection(
            name=self.collection_name, embedding_function=self.embed_fn
        )

    def fit_embedder_if_needed(self, all_chunk_texts: List[str]):
        if not self.embedder.is_fitted():
            self.embedder.fit(all_chunk_texts)

    def upsert_chunks(self, chunks: List[Chunk]) -> int:
        if not chunks:
            return 0
        col = self._get_collection()
        ids = [chunk_id(c) for c in chunks]
        docs = [c.text for c in chunks]
        metas = [{"source": c.source, "chunk_index": c.chunk_index} for c in chunks]
        col.upsert(ids=ids, documents=docs, metadatas=metas)
        return len(ids)

    def count(self) -> int:
        return self._get_collection().count()

    def query(
        self, query_text: str, top_k: int, source_filter: Optional[str] = None
    ):
        col = self._get_collection()
        where = {"source": source_filter} if source_filter else None
        results = col.query(
            query_texts=[query_text],
            n_results=top_k,
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        hits = []
        if results["ids"] and results["ids"][0]:
            for i in range(len(results["ids"][0])):
                distance = results["distances"][0][i]
                # Chroma default space is squared-L2 on normalized vectors;
                # convert to a 0..1-ish similarity for thresholding/reporting.
                similarity = 1.0 / (1.0 + distance)
                hits.append(
                    {
                        "id": results["ids"][0][i],
                        "text": results["documents"][0][i],
                        "metadata": results["metadatas"][0][i],
                        "similarity": similarity,
                    }
                )
        return hits

    def delete_sources_not_in(self, keep_sources: List[str]):
        col = self._get_collection()
        existing = col.get(include=["metadatas"])
        to_delete = [
            id_
            for id_, meta in zip(existing["ids"], existing["metadatas"])
            if meta.get("source") not in keep_sources
        ]
        if to_delete:
            col.delete(ids=to_delete)
        return len(to_delete)
