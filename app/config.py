"""
Central config. Everything tunable comes from environment variables —
no secrets or magic numbers hardcoded elsewhere in the app.
"""
import os
from dotenv import load_dotenv

load_dotenv()


class Settings:
    # LLM
    ANTHROPIC_API_KEY: str = os.getenv("ANTHROPIC_API_KEY", "")
    GENERATION_MODEL: str = os.getenv("GENERATION_MODEL", "claude-sonnet-4-6")
    JUDGE_MODEL: str = os.getenv("JUDGE_MODEL", "claude-sonnet-4-6")

    # Storage
    CHROMA_PERSIST_DIR: str = os.getenv("CHROMA_PERSIST_DIR", "./chroma_data")
    COLLECTION_NAME: str = os.getenv("COLLECTION_NAME", "rag_corpus")

    # Chunking defaults (requirement: "configurable chunk size + overlap, state defaults")
    DEFAULT_CHUNK_SIZE: int = int(os.getenv("DEFAULT_CHUNK_SIZE", 500))
    DEFAULT_CHUNK_OVERLAP: int = int(os.getenv("DEFAULT_CHUNK_OVERLAP", 50))

    # Retrieval
    DEFAULT_TOP_K: int = int(os.getenv("DEFAULT_TOP_K", 5))
    # Below this max-similarity, we refuse to answer rather than hallucinate.
    # Empirically tuned on this corpus/embedder: off-topic queries cluster
    # at ~0.50 similarity (near-zero TF-IDF overlap), on-topic at 0.85-0.99.
    # Re-tune this whenever the embedder or corpus changes materially.
    NO_CONTEXT_SIM_THRESHOLD: float = float(os.getenv("NO_CONTEXT_SIM_THRESHOLD", 0.65))

    # Embeddings — see app/embeddings.py for why TF-IDF+SVD is the default here
    EMBEDDING_DIM: int = int(os.getenv("EMBEDDING_DIM", 256))


settings = Settings()
