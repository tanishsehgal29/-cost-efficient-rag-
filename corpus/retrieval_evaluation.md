# Evaluating Retrieval Quality

Recall@k measures whether at least one relevant document appears in the
top-k retrieved results, averaged across a query set — also called Hit
Rate when there is exactly one relevant document per query.

Mean Reciprocal Rank (MRR) rewards ranking the first relevant result
higher: for each query it is 1 divided by the rank position of the first
relevant hit, averaged across all queries. A relevant hit at rank 1 scores
1.0; at rank 4 it scores 0.25.

Normalized Discounted Cumulative Gain (nDCG@k) generalizes this to graded
relevance and rewards relevant documents appearing earlier, normalized
against the ideal ranking so the score is comparable across queries.

Context precision measures what fraction of the retrieved chunks are
actually relevant to the query, which requires a labeled notion of
relevance defined ahead of time — typically a human-annotated mapping from
each evaluation question to the chunk(s) that should be retrieved.
