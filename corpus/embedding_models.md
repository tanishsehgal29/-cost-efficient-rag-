# Embedding Models

Text embedding models map text into a fixed-size dense vector such that
semantically similar text ends up close together in vector space, typically
measured with cosine similarity or dot product.

Open-source options like sentence-transformers/all-MiniLM-L6-v2 produce
384-dimensional vectors and run locally on CPU, at zero marginal cost per
call. Hosted options like OpenAI's text-embedding-3-small produce
1536-dimensional vectors and charge per token, but often yield higher
retrieval quality on out-of-domain text because they are trained on much
larger and more diverse corpora.

Dimensionality directly affects storage cost: a 1536-dim float32 vector
takes roughly 4x the disk space of a 384-dim vector, which matters a lot
when comparing storage-billed managed services at scale.
