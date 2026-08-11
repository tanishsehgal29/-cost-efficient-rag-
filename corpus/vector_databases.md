# Vector Databases

A vector database stores high-dimensional embeddings and supports approximate
nearest neighbor (ANN) search. Popular indexing algorithms include HNSW
(Hierarchical Navigable Small World graphs), IVF (Inverted File Index), and
product quantization for compression.

Managed vector databases such as Pinecone bill primarily on "pod-hours" —
you reserve compute capacity that stays on whether or not you are actively
querying it. This means a large, lightly-queried index can dominate infra
spend even if query volume is low, because the cost is driven by storage
capacity and uptime, not by request count.

Self-hosted alternatives like pgvector, Qdrant, ChromaDB, LanceDB, and
sqlite-vec run on commodity compute or embed directly into your application
process, so you only pay for the disk and CPU you actually provision.
