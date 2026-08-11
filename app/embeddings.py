"""
Embedding model: TF-IDF (scikit-learn) -> TruncatedSVD to a fixed dense
dimensionality (default 256). This is the embedding model + dimensionality
that gets recorded in metadata and reported in the README/submission doc.

WHY THIS AND NOT A HOSTED/HF EMBEDDING MODEL:
This service is designed to run fully offline / air-gapped once installed —
no calls out to a model hub or embedding API just to index a corpus. That's
a deliberate cost + operational-simplicity trade-off (see README "Design
Decisions"). Swapping to `sentence-transformers/all-MiniLM-L6-v2` (384-dim)
or a hosted API (e.g. text-embedding-3-small, 1536-dim) is a one-file change
— replace EmbeddingModel below and update EMBEDDING_DIM in .env. Everything
else (chunking, storage, retrieval, eval) is embedding-model-agnostic.

The vectorizer + SVD are fit once on the ingested corpus and persisted next
to the vector store so query-time embedding stays consistent across
restarts and across incremental ingests.
"""
import pickle
from pathlib import Path
from typing import List

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
import numpy as np
from chromadb.api.types import EmbeddingFunction

MODEL_NAME = "tfidf-svd-local-v1"


class EmbeddingModel:
    def __init__(self, persist_dir: str, dim: int = 256):
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.persist_dir / "embedder_state.pkl"
        self.dim = dim
        self.vectorizer: TfidfVectorizer | None = None
        self.svd: TruncatedSVD | None = None
        self._load()

    def _load(self):
        if self.state_path.exists():
            with open(self.state_path, "rb") as f:
                state = pickle.load(f)
            self.vectorizer = state["vectorizer"]
            self.svd = state["svd"]
            self.dim = state["dim"]

    def _save(self):
        with open(self.state_path, "wb") as f:
            pickle.dump(
                {"vectorizer": self.vectorizer, "svd": self.svd, "dim": self.dim}, f
            )

    def is_fitted(self) -> bool:
        return self.vectorizer is not None and self.svd is not None

    def fit(self, corpus_texts: List[str]):
        """Fit on a batch of chunk texts. Call once per fresh corpus, or
        re-fit + re-embed everything if the corpus changes substantially —
        see README for the incremental-vocabulary caveat this implies."""
        n_features = max(50, min(20000, len(corpus_texts) * 50))
        self.vectorizer = TfidfVectorizer(max_features=n_features, stop_words="english")
        tfidf = self.vectorizer.fit_transform(corpus_texts)
        effective_dim = min(self.dim, tfidf.shape[1] - 1, tfidf.shape[0] - 1)
        effective_dim = max(effective_dim, 2)
        self.svd = TruncatedSVD(n_components=effective_dim, random_state=42)
        self.svd.fit(tfidf)
        self.dim = effective_dim
        self._save()

    def embed(self, texts: List[str]) -> List[List[float]]:
        if not self.is_fitted():
            raise RuntimeError("Embedder not fitted yet — ingest a corpus first.")
        tfidf = self.vectorizer.transform(texts)
        dense = self.svd.transform(tfidf)
        norms = np.linalg.norm(dense, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return (dense / norms).tolist()


class ChromaEmbeddingFunction(EmbeddingFunction):
    """Adapter so EmbeddingModel can be handed straight to a Chroma collection."""

    def __init__(self, model: EmbeddingModel):
        self.model = model

    def __call__(self, input: List[str]) -> List[List[float]]:
        return self.model.embed(input)

    def name(self) -> str:
        return MODEL_NAME
