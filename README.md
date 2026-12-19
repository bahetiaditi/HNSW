# Filter-Aware HNSW

From-scratch HNSW implementation in Python/Numba with three metadata filtering strategies, benchmarked on SIFT1M (1M vectors, 128-dim).

## Headline Results

| Selectivity | Pre-filter | Post-filter (best) | In-search filter (best) | Winner |
|-------------|-----------|--------------------|-----------------------|--------|
| 0.1% | **1.0 @ 0.58ms** | 0.05 @ 0.80ms | 0.9999 @ 164ms | Pre-filter |
| 1% | **1.0 @ 2.70ms** | 0.33 @ 0.78ms | 0.9999 @ 25ms | Pre-filter |
| 5% | 1.0 @ 11.23ms | 0.87 @ 1.31ms | **0.983 @ 5.5ms** | In-search |
| 10% | 1.0 @ 21.92ms | 0.95 @ 2.26ms | **0.998 @ 4.4ms** | In-search |
| 25% | 1.0 @ 46.13ms | **0.99 @ 4.33ms** | 0.999 @ 3.4ms | Post-filter |
| 50% | 1.0 @ 77.66ms | **1.00 @ 5.37ms** | 1.000 @ 2.7ms | Post-filter |

Unfiltered recall matches FAISS within 0.0030 (max delta) across all ef values.

**Strategy guide:** brute-force pre-filter below ~5% selectivity, in-search filtering from ~5%–20%, post-filter above ~20%.

![Regime Characterization](results/regime_characterization.png)

## What's Inside

- **`src/`** — HNSW core (`hnsw.py`), three filtering strategies (`filtering.py`), Numba distance kernels (`distances.py`), utilities (`utils.py`)
- **`benchmarks/`** — Filtered and unfiltered benchmark scripts, ground-truth computation, plot generation
- **`tests/`** — 29 unit tests (distance kernels, HNSW core, filtering strategies)
- **`writeup/`** — [Full technical writeup](writeup/writeup.md) (~900 lines): theory, implementation details, all benchmark tables, regime analysis

## Quick Start

```bash
# Clone and install
git clone git@github.com:bahetiaditi/HNSW.git
cd HNSW
pip install numpy numba faiss-cpu matplotlib

# Download SIFT1M
mkdir -p data
# Place sift_base.fvecs, sift_query.fvecs, sift_groundtruth.ivecs in data/

# Run tests
python -m pytest tests/ -v

# Build index + run benchmarks
python benchmarks/bench_filtered.py      # filtered (3 strategies x 9 selectivities)
python benchmarks/bench_unfiltered.py    # unfiltered (ours vs FAISS)
python benchmarks/plot_results.py        # generate plots
```

## Key Parameters

| Parameter | Value | Purpose |
|-----------|-------|---------|
| M | 16 | Max connections per node per layer |
| ef_construction | 200 | Build-time beam width |
| ef_search | 16–256 | Query-time recall–latency knob |
| Dataset | SIFT1M | 1M vectors, 128-dim, float32 |
| Selectivities | 0.1%–50% | 9 levels across 3 strategies |

## References

1. Malkov & Yashunin (2018). *Efficient and Robust Approximate Nearest Neighbor using Hierarchical Navigable Small World Graphs.* IEEE TPAMI.
2. Patel et al. (2024). *ACORN: Performant and Predicate-Agnostic Search Over Vector Embeddings and Structured Data.* SIGMOD.