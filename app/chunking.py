"""
Simple, dependency-free word-based chunker.

Chunk size / overlap are measured in *words* (not tokens) to avoid a
tokenizer dependency at ingest time — good enough for a corpus of
PDF/HTML/MD docs, and the numbers are documented so the trade-off is explicit.
Default: 500 words / 50-word overlap (see app/config.py).
"""
from dataclasses import dataclass
from typing import List


@dataclass
class Chunk:
    text: str
    chunk_index: int
    source: str


def chunk_text(text: str, source: str, chunk_size: int, overlap: int) -> List[Chunk]:
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    words = text.split()
    if not words:
        return []

    chunks: List[Chunk] = []
    start = 0
    idx = 0
    step = chunk_size - overlap

    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk_words = words[start:end]
        chunks.append(
            Chunk(text=" ".join(chunk_words), chunk_index=idx, source=source)
        )
        idx += 1
        if end == len(words):
            break
        start += step

    return chunks
