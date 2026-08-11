# LLM-as-Judge for Answer Quality

Faithfulness (or groundedness) measures whether every claim in a generated
answer is actually supported by the retrieved context, independent of
whether the answer matches some external ground truth. It is typically
scored by prompting a strong LLM to compare the answer against the
provided context and flag unsupported claims.

Answer relevance measures whether the answer actually addresses the
question asked, separate from whether it is factually grounded — an answer
can be perfectly faithful to the context while still failing to address
what was asked.

Exact Match (EM) and F1 are stricter, reference-based metrics: EM checks
whether the generated answer exactly matches a gold answer string after
normalization, while F1 measures token-level overlap between the generated
and gold answers, giving partial credit for close-but-not-identical
phrasing.
