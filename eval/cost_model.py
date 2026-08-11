"""
Cost comparison: this stack (embedded Chroma on a small VM) vs a managed
vector DB, at 100K / 1M / 10M vectors. All numbers are *assumptions*,
stated explicitly — this is a spreadsheet exercise, not a live pricing
API call (managed vendors change list prices often; treat as illustrative).

MANAGED DB ASSUMPTIONS (modeled loosely on Pinecone-style pod pricing,
Aug 2026 list-price ballpark):
  - Billing is pod-hours, not query volume (see corpus/vector_databases.md).
  - A pod holds ~1M vectors at 768 dimensions comfortably in memory.
  - 1 replica for availability (2x the base pod cost) is assumed at every
    scale, since a single-replica prod service is not a realistic default.
  - Base pod: $70/mo (s1 tier equivalent, per published starter pricing).

SELF-HOSTED (this stack) ASSUMPTIONS:
  - Runs on a single cloud VM sized to hold the index on disk with an
    in-memory cache; no managed-service markup.
  - VM pricing tier scales with vectors needed to stay resident/cached.
  - Does NOT include engineer time for ops (backups, scaling, on-call) —
    that is the trade-off being accepted, discussed qualitatively in the
    README, not priced in dollars here.
"""
import json
from pathlib import Path

EMBED_DIM = 768  # normalize both sides to the same dim for a fair $/GB comparison
BYTES_PER_FLOAT = 4  # float32

MANAGED_POD_BASE_USD = 70          # $/mo per pod, 1M-vector capacity class
MANAGED_REPLICAS = 2               # 1 primary + 1 replica for availability

SELF_HOST_VM_TIERS = [
    # (max_vectors_supported, $/mo)
    (200_000, 12),     # small VM, e.g. 2 vCPU / 4GB
    (2_000_000, 40),   # medium VM, e.g. 4 vCPU / 16GB, vectors mostly on disk
    (12_000_000, 160), # larger VM, more RAM for HNSW graph / disk cache
]


def self_host_cost(n_vectors: int) -> float:
    for max_vec, price in SELF_HOST_VM_TIERS:
        if n_vectors <= max_vec:
            return price
    return SELF_HOST_VM_TIERS[-1][1] * (n_vectors / SELF_HOST_VM_TIERS[-1][0])


def managed_cost(n_vectors: int) -> float:
    pods_needed = max(1, -(-n_vectors // 1_000_000))  # ceil div, 1 pod per 1M vectors
    return pods_needed * MANAGED_POD_BASE_USD * MANAGED_REPLICAS


def main():
    scales = [100_000, 1_000_000, 10_000_000]
    rows = []
    for n in scales:
        sh = self_host_cost(n)
        mg = managed_cost(n)
        rows.append({
            "vectors": n,
            "self_hosted_usd_per_month": round(sh, 2),
            "managed_usd_per_month": round(mg, 2),
            "savings_usd_per_month": round(mg - sh, 2),
            "savings_pct": round(100 * (mg - sh) / mg, 1) if mg else None,
        })

    out = {"assumptions": __doc__, "embedding_dim_normalized_to": EMBED_DIM, "rows": rows}
    Path(__file__).parent.joinpath("cost_comparison.json").write_text(json.dumps(out, indent=2))
    for r in rows:
        print(f"{r['vectors']:>10,} vectors | self-hosted ${r['self_hosted_usd_per_month']:>7.2f}/mo "
              f"| managed ${r['managed_usd_per_month']:>7.2f}/mo | savings {r['savings_pct']}%")


if __name__ == "__main__":
    main()
