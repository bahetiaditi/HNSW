# Filter-Aware HNSW

From-scratch HNSW implementation in Python/Numba with three metadata filtering strategies, benchmarked on SIFT1M (1M vectors, 128-dim).

## Headline Results

Each cell shows the cheapest parameter setting that reaches recall@10 ≥ 0.95. "(max)" = strategy never reaches 0.95; shows its best recall.

| Selectivity | Pre-filter | Post-filter | In-search | Fastest ≥ 0.95 |
|-------------|-----------|-------------|-----------|----------------|
| 0.1% | **1.000 @ 0.58 ms** | 0.051 @ 9.01 ms (max) | 1.000 @ 164 ms | Pre-filter |
| 1% | **1.000 @ 2.70 ms** | 0.489 @ 6.95 ms (max) | 0.996 @ 16.5 ms | Pre-filter |
| 2% | **1.000 @ 5.28 ms** | 0.868 @ 7.20 ms (max) | 0.995 @ 9.84 ms | Pre-filter |
| 3% | **1.000 @ 7.34 ms** | 0.978 @ 8.53 ms | 0.991 @ 8.82 ms | Pre-filter |
| 5% | 1.000 @ 11.2 ms | 0.994 @ 7.56 ms | **0.983 @ 5.53 ms** | In-search |
| 10% | 1.000 @ 21.9 ms | 0.978 @ 3.82 ms | **0.970 @ 2.77 ms** | In-search |
| 20% | 1.000 @ 40.0 ms | **0.957 @ 2.33 ms** | 0.982 @ 3.54 ms | Post-filter\* |
| 25% | 1.000 @ 46.1 ms | **0.960 @ 2.19 ms** | 0.975 @ 2.47 ms | Post-filter |
| 50% | 1.000 @ 77.7 ms | **0.975 @ 1.97 ms** | 0.985 @ 2.15 ms | Post-filter |

\*At a ≥ 0.99 target, in-search wins at 20% (4.98 vs 8.3 ms).

Unfiltered recall matches FAISS within 0.0030 (max delta) across all ef values.

**Strategy guide:** brute-force pre-filter below ~5% selectivity, in-search filtering from ~5%–20%, post-filter above ~20%.

![Regime Characterization](results/regime_characterization.png)

## What's Inside

- **`src/`** — HNSW core (`hnsw.py`), three filtering strategies (`filtering.py`), Numba distance kernels (`distance.py`), utilities (`utils.py`)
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