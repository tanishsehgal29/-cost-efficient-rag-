# Cost Modeling for Vector Search Infrastructure

Managed vector database pricing is typically dominated by pod/replica
uptime rather than query volume. For example, a starter production pod
sized for roughly 1 million 768-dimensional vectors with one replica for
availability commonly costs on the order of $70-100 per month regardless
of how many queries are actually run against it, and costs scale roughly
linearly with the number of pods needed to hold the index in memory.

Self-hosted embedded stores such as ChromaDB or LanceDB running on a small
VM instead bill for raw compute and disk: a small VM capable of holding
millions of vectors on disk with an in-memory index cache can cost a
fraction of the equivalent managed pods, at the cost of the team taking on
operational responsibility for backups, scaling, and uptime themselves.

The crossover point where a managed service becomes worth its premium is
usually when query-per-second requirements, multi-region replication needs,
or lack of in-house ops capacity outweigh the raw dollar savings of
self-hosting.
