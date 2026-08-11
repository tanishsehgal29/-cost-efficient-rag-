# RAG Architecture

Retrieval-Augmented Generation (RAG) combines a retrieval step over a
document corpus with a generative language model. The typical pipeline is:
ingest documents, split them into chunks, embed each chunk, store the
vectors with metadata, and at query time retrieve the top-k most similar
chunks to ground the LLM's answer.

Chunk size is a key trade-off. Small chunks (e.g. 100-200 words) improve
retrieval precision because each chunk is topically narrow, but they can
lose surrounding context the LLM would need to answer correctly. Large
chunks (e.g. 1000+ words) preserve context but dilute the embedding with
irrelevant content, hurting recall. An overlap between consecutive chunks
(commonly 10-20% of chunk size) helps avoid losing information that falls
exactly on a chunk boundary.

A well-designed RAG system should refuse to answer, rather than hallucinate,
when no retrieved chunk is actually relevant to the question — usually
implemented with a similarity-score threshold before the LLM is even
called.
