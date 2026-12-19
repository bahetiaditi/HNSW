# Filter-Aware HNSW: A Complete Technical Study of Metadata Filtering Strategies for Approximate Nearest Neighbor Search

---

## Table of Contents

1. [Introduction and Motivation](#1-introduction-and-motivation)
2. [Background: The Nearest Neighbor Problem](#2-background-the-nearest-neighbor-problem)
3. [Navigable Small World Graphs](#3-navigable-small-world-graphs)
4. [HNSW: Hierarchical Navigable Small Worlds](#4-hnsw-hierarchical-navigable-small-worlds)
5. [The Select-Neighbors Heuristic](#5-the-select-neighbors-heuristic)
6. [HNSW Parameters and Their Effects](#6-hnsw-parameters-and-their-effects)
7. [The Filtered Search Problem](#7-the-filtered-search-problem)
8. [Three Filtering Strategies](#8-three-filtering-strategies)
9. [The ACORN Paper and How Our Approach Differs](#9-the-acorn-paper-and-how-our-approach-differs)
10. [Implementation Architecture](#10-implementation-architecture)
11. [Dataset and Experimental Setup](#11-dataset-and-experimental-setup)
12. [Unfiltered Validation Results](#12-unfiltered-validation-results)
13. [Filtered Benchmark Results](#13-filtered-benchmark-results)
14. [Regime Characterization: The Central Finding](#14-regime-characterization-the-central-finding)
15. [FAISS Comparison and What It Tells Us](#15-faiss-comparison-and-what-it-tells-us)
16. [Limitations and Future Work](#16-limitations-and-future-work)
17. [Interview Talking Points](#17-interview-talking-points)
18. [References](#18-references)

---

## 1. Introduction and Motivation

### 1.1 Why This Project Exists

Every production vector database — Qdrant, Pinecone, Weaviate, Milvus, ChromaDB — supports metadata filtering alongside approximate nearest neighbor (ANN) search. A typical query in a RAG pipeline is not "find the 10 most similar documents" but rather "find the 10 most similar documents *where source = 'internal' AND date > 2024-01-01 AND department = 'engineering'*." The combination of high-dimensional similarity search with structured metadata predicates is the default query pattern in production, not an edge case.

Yet the interaction between the graph-based ANN index and the metadata predicate is non-trivial. The naive approaches — filtering before search, or filtering after search — each fail in predictable and opposite ways. Understanding *when* each approach fails, *why* it fails, and *what the alternative is* constitutes a core piece of systems knowledge for anyone building or operating vector search infrastructure.

### 1.2 What This Project Demonstrates

This project implements HNSW (Hierarchical Navigable Small World graphs) from scratch in Python, builds three metadata filtering strategies on top, and produces a benchmark study on the SIFT1M dataset (1,000,000 vectors, 128 dimensions) characterizing when each filtering strategy wins. The key deliverables are:

1. A working, tested HNSW implementation that matches FAISS recall within 0.0051 (maximum delta across all ef values).
2. Three filtering strategies: pre-filter, post-filter, and in-search filtering (hnswlib-style: unfiltered candidate frontier, filtered result set).
3. A regime characterization showing the crossover points between strategies as selectivity varies from 0.1% to 50%.

The goal is not to beat FAISS in raw speed — FAISS is C++ with SIMD intrinsics, our implementation is Python with Numba. The goal is to *understand* the data structure powering every modern RAG pipeline and to characterize the filtering problem rigorously.

### 1.3 Why This Matters for GenAI Roles

Most candidates applying for Generative AI Scientist or AI Engineer roles have used FAISS, Qdrant, or Pinecone as a black box: `index.add(vectors)`, `index.search(query, k)`. They cannot explain why recall degrades when you add a metadata filter, why some queries return zero results even though matching vectors exist, or why the `flatSearchCutoff` parameter in Weaviate exists. This project provides those answers from first principles.

---

## 2. Background: The Nearest Neighbor Problem

### 2.1 The Problem Statement

Given a database of $n$ vectors in $d$-dimensional space and a query vector $q$, find the $k$ vectors closest to $q$ under some distance metric (typically L2/Euclidean or cosine similarity). This is the *k-nearest neighbor* (KNN) problem.

**Exact solutions** compute the distance from $q$ to every vector in the database and return the $k$ smallest. This is $O(n \cdot d)$ per query — linear in the database size. For $n = 1{,}000{,}000$ and $d = 128$, that is 128 million floating-point operations per query. At scale (billions of vectors, thousands of queries per second), exact search is infeasible.

**Approximate solutions** trade a small amount of accuracy (recall) for dramatically lower query latency. The key insight is that we do not need the *exact* $k$ nearest neighbors — we need *most* of them, *most* of the time. If an approximate method returns 9 of the true 10 nearest neighbors in 1ms instead of all 10 in 100ms, that is an excellent trade in production.

### 2.2 Families of ANN Approaches

There are four main families:

**Tree-based methods** (KD-trees, ball trees, Annoy) partition the space recursively. They work well in low dimensions but degrade as dimensionality increases (the "curse of dimensionality" makes all partitions nearly equidistant). Not competitive at $d = 128$.

**Hash-based methods** (LSH — Locality-Sensitive Hashing) project vectors into hash buckets such that nearby vectors hash to the same bucket with high probability. Theoretically elegant, but the practical recall-speed tradeoff is often worse than graph-based methods, and the memory overhead of multiple hash tables is significant.

**Quantization-based methods** (Product Quantization, IVF-PQ) compress vectors into compact codes and search over the compressed representations. Used in FAISS's IVF-PQ index. Very memory-efficient, but the compression introduces quantization error that limits recall.

**Graph-based methods** (NSW, HNSW, NSG, DiskANN) build a proximity graph where each vector is a node and edges connect nearby vectors. Search is a greedy walk on the graph: start at an entry point, move to the neighbor closest to the query, repeat. Graph-based methods currently dominate the recall-speed Pareto frontier for in-memory ANN search. HNSW is the most widely deployed.

### 2.3 Why Graphs Win

The intuition for why graph-based methods work well is *navigability*. Consider a social network: to find someone in a new city, you might ask a friend who knows someone there, who introduces you to someone in the right neighborhood, who directs you to the specific person. At each hop, you get closer to the target. The same principle applies to proximity graphs: if the graph has a mix of long-range connections (for coarse navigation) and short-range connections (for fine-grained convergence), a greedy walk from any starting point can reach the neighborhood of the query in $O(\log n)$ hops. The remaining cost is exploring that neighborhood to find the true $k$ nearest vectors.

### 2.4 Distance Metric: Squared L2

Throughout this project, all distances are **squared L2** (squared Euclidean distance):

$$d(a, b) = \sum_{i=1}^{d} (a_i - b_i)^2$$

We omit the square root because it is a monotonic transformation — the ranking of distances is identical with or without it. Omitting it saves one `sqrt` per distance computation, which adds up over millions of computations. All "distances" in this document are squared L2 unless stated otherwise.

---

## 3. Navigable Small World Graphs

### 3.1 The Precursor to HNSW

HNSW is an improvement over Navigable Small World (NSW) graphs. Understanding NSW first makes the HNSW design choices clear.

An NSW graph is a single-layer proximity graph built by inserting vectors one at a time. When inserting vector $v$:

1. Start from a random entry point in the existing graph.
2. Greedily walk toward $v$: at each step, move to the neighbor of the current node that is closest to $v$. Continue until no neighbor is closer.
3. Connect $v$ to its $M$ nearest nodes found during the walk (or encountered along the way).

**Search** is the same greedy walk: start from a random entry point, move to the neighbor closest to the query, repeat until convergence.

### 3.2 Why NSW Works (Sort Of)

The key insight is that the insertion order creates a natural mix of edge lengths:

- **Early-inserted nodes** arrive when the graph is sparse. Their $M$ nearest neighbors in the current graph may be far away in absolute terms (because there are few nodes to choose from). These become *long-range* edges.
- **Late-inserted nodes** arrive when the graph is dense. Their $M$ nearest neighbors are truly nearby (because the graph now has many nodes). These become *short-range* edges.

This mix gives the graph small-world properties: long-range edges enable fast coarse navigation (big hops toward the target region), and short-range edges enable precise convergence (small hops to the exact nearest neighbors). The result is $O(\text{polylog}(n))$ search complexity.

### 3.3 Why NSW Is Not Enough

The problem is that the long-range/short-range mix is **accidental** and **fragile**. It depends on insertion order. If you rebuild the graph, you get different edges. The long-range connections of early-inserted nodes decay as more nodes are added (their neighbors shift). And there is no way to control the distribution of edge lengths explicitly.

HNSW fixes this by making the hierarchy *explicit*.

---

## 4. HNSW: Hierarchical Navigable Small Worlds

### 4.1 The Core Idea

HNSW separates the long-range and short-range edges into different *layers*. Instead of one graph, it maintains multiple layers:

- **Top layers** (layer $L$, $L-1$, ...): sparse, with few nodes and long-range connections. Used for coarse navigation.
- **Bottom layer** (layer 0): dense, with all nodes and short-range connections. Used for precise convergence.

Each vector is assigned a maximum layer $l$ by sampling from a geometric distribution. Most vectors exist only on layer 0. A few reach layer 1. Fewer reach layer 2. And so on. The entry point of the entire index is the node with the highest assigned layer.

### 4.2 Layer Assignment

The maximum layer $l$ for a new node is:

$$l = \lfloor -\ln(\text{uniform}(0, 1)) \times m_L \rfloor$$

where $m_L = 1 / \ln(M)$ and $M$ is the max connections per node per layer.

With $M = 16$, $m_L \approx 0.36$. The resulting distribution for 1,000,000 nodes in our SIFT1M experiment:

| Layer | Node count | Fraction |
|-------|-----------|----------|
| 0     | 1,000,000 | 100%     |
| 1     | 62,355    | 6.24%    |
| 2     | 3,904     | 0.39%    |
| 3     | 219       | 0.022%   |
| 4     | 15        | 0.0015%  |
| 5     | 1         | 0.0001%  |

This is the *actual* distribution from our SIFT1M index build. Layer 0 is the full dataset. Each subsequent layer contains roughly $1/M$ of the layer below. The top layer has a single node — the global entry point.

### 4.3 Construction: How Insertion Works

To insert a new vector $v$ with assigned max layer $l$:

**Phase 1 — Greedy descent (top to $l+1$):** Starting from the global entry point at the top layer, do a greedy walk with beam width $ef = 1$ at each layer from the top down to layer $l+1$. At each layer, find the single closest node to $v$. This locates the "neighborhood" of $v$ before we start connecting edges.

The purpose of this phase is navigation: we use the sparse upper layers to quickly get close to where $v$ belongs, without the expense of searching the dense lower layers from a distant starting point.

**Phase 2 — Neighbor selection ($l$ down to 0):** At each layer from $l$ down to 0:

1. Run a beam search with width $ef_{construction}$ to find the $ef_{construction}$ nearest candidates to $v$ at this layer.
2. From these candidates, select at most $M$ neighbors using the *select-neighbors heuristic* (see Section 5). At layer 0, the limit is $2M$ instead of $M$.
3. Add bidirectional edges between $v$ and each selected neighbor.
4. For each neighbor that now exceeds its degree limit, prune its neighbor list using the same heuristic.

**Entry point update:** If $l$ is higher than the current maximum layer, $v$ becomes the new global entry point.

### 4.4 Search: How Queries Work

To find the $k$ nearest neighbors of query $q$:

**Phase 1 — Greedy descent (top to layer 1):** Starting from the entry point, greedily walk down with $ef = 1$ at each layer. This navigates to the neighborhood of $q$ in the full graph.

**Phase 2 — Beam search at layer 0:** Run a beam search with width $ef_{search}$ at layer 0. Return the top $k$ results.

### 4.5 The Beam Search (search_layer)

This is the most important subroutine in the entire implementation — and the one we modify for predicate-aware search. It deserves detailed explanation.

The beam search maintains two data structures:

- **Candidates $C$** (min-heap by distance): the frontier of unexplored nodes. The closest candidate is popped first.
- **Results $W$** (max-heap by distance): the best $ef$ nodes found so far. The farthest result is on top (for easy comparison and eviction).

**Initialization:** Add all entry points to both $C$ and $W$. Mark them as visited.

**Main loop:**
1. Pop the closest candidate $c$ from $C$.
2. **Stopping condition:** If $c$ is farther than the farthest element in $W$ *and* $W$ already has $ef$ elements, stop. No remaining candidate in $C$ can improve $W$ (because $C$ is a min-heap, so everything else is even farther).
3. For each neighbor $n$ of $c$ in the current layer:
   - If $n$ has been visited, skip.
   - Mark $n$ as visited.
   - Compute $\text{dist}(q, n)$.
   - If $\text{dist}(q, n) < \text{dist}(q, \text{farthest in } W)$ or $|W| < ef$:
     - Add $n$ to $C$ (it might lead to even better nodes).
     - Add $n$ to $W$.
     - If $|W| > ef$, remove the farthest element from $W$ (keep only the best $ef$).

**Output:** Return $W$ sorted by distance (ascending).

The key insight is that $C$ and $W$ serve different purposes: $C$ is the *exploration frontier* (which nodes to visit next), and $W$ is the *result set* (the best nodes found). This separation is what enables predicate-aware search — we can apply different rules to each.

---

## 5. The Select-Neighbors Heuristic

### 5.1 Why Not Just Take the Closest M?

The simplest neighbor selection would be: from the $ef_{construction}$ candidates, take the $M$ closest to the insertion node. This is the "simple" heuristic (Algorithm 3 in the paper).

The problem is that this creates *clusters*: if the $M$ closest nodes are all in the same direction from $v$, the edges all point the same way. The graph has poor connectivity in other directions. A query approaching $v$ from a different direction might not find a path to $v$.

### 5.2 The RNG (Relative Neighborhood Graph) Heuristic

The select-neighbors heuristic (Algorithm 4 in the HNSW paper) approximates a Relative Neighborhood Graph. It works like this:

Given candidate set $C$ sorted by distance to insertion node $v$, and target count $M$:

1. Initialize an empty selected set $S$.
2. For each candidate $c$ in $C$ (closest first):
   - If $|S| = M$, stop.
   - Check if any already-selected node $s \in S$ satisfies $\text{dist}(c, s) < \text{dist}(c, v)$.
   - If **yes**: skip $c$. There is already a shorter path from $c$ to $v$ through $s$, so the edge $c \to v$ is "redundant."
   - If **no**: add $c$ to $S$. The edge $c \to v$ provides connectivity in a direction not already covered.

### 5.3 Geometric Intuition

Imagine $v$ is at the origin. If we have already selected neighbor $s_1$ at position $(1, 0)$, and candidate $c$ is at position $(1.1, 0)$, then $\text{dist}(c, s_1) = 0.01$ which is less than $\text{dist}(c, v) = 1.21$. So $c$ is redundant — we can already reach $c$'s neighborhood via $s_1$. But if candidate $c_2$ is at position $(0, 5)$, then no selected neighbor is closer to $c_2$ than $v$ is, because $c_2$ is in a completely different direction. So $c_2$ is kept.

The heuristic ensures that the selected neighbors *span diverse directions* around $v$. This is precisely the Relative Neighborhood Graph property: two nodes are RNG-neighbors if there is no third node closer to both of them than they are to each other.

### 5.4 Why This Matters for Recall

The heuristic is what gives HNSW its good navigability. Without it, the graph degenerates into clusters with poor inter-cluster connectivity. With it, the graph maintains connections in all directions, enabling the greedy search to converge from any starting direction. The original HNSW paper demonstrates that the heuristic (Algorithm 4) substantially outperforms the simple closest-$M$ selection (Algorithm 3) on standard benchmarks.

---

## 6. HNSW Parameters and Their Effects

### 6.1 M (Maximum Connections per Layer)

$M$ controls the degree of each node. Higher $M$ means more edges, better connectivity, and higher recall, but also more memory (each edge stores a neighbor ID) and slower search (more neighbors to evaluate per hop).

- Layer 0 uses $2M$ connections (because layer 0 handles most search traffic and denser connectivity helps recall).
- Upper layers use $M$ connections.

**Typical values:** 12–48. We use $M = 16$, the most common default.

**Memory impact:** For 1M vectors with $M = 16$, layer 0 has up to $2 \times 16 = 32$ neighbors per node, requiring $1M \times 32 \times 4$ bytes = ~128 MB just for layer 0 adjacency lists, plus the vectors themselves (~512 MB for 128-dim float32). With upper-layer adjacency lists, Python dict overhead, and the vector array, total in-memory index size is approximately 1.4 GB (measured).

### 6.2 ef_construction (Build-Time Beam Width)

$ef_{construction}$ controls the quality of the graph during construction. When inserting a node, we search for $ef_{construction}$ candidates, then select $M$ from them using the heuristic. Higher $ef_{construction}$ means we find better candidates, select better neighbors, and build a better graph — but construction is slower.

**Typical values:** 100–400. We use $ef_{construction} = 200$.

**Build time impact:** Our SIFT1M index (1M vectors, $M = 16$, $ef_{construction} = 200$) took 58 minutes to build in Python. FAISS built the same index in 203 seconds (C++). The ~17× difference is the Python vs C++ overhead.

### 6.3 ef_search (Query-Time Beam Width)

$ef_{search}$ is the main tuning knob at query time. It controls the recall–latency tradeoff directly: higher $ef$ means wider beam search, more nodes explored, better recall, but slower queries.

$ef$ must be $\geq k$ (you need to find at least $k$ candidates to return $k$ results).

**Our SIFT1M recall vs ef (unfiltered):**

| ef_search | Recall@10 | p50 Latency (ms) | QPS    |
|-----------|-----------|-------------------|--------|
| 16        | 0.8161    | 0.43              | 2,322  |
| 32        | 0.9150    | 0.69              | 1,483  |
| 64        | 0.9703    | 1.22              | 856    |
| 128       | 0.9919    | 2.13              | 489    |
| 256       | 0.9978    | 3.85              | 269    |

The recall-latency tradeoff is smooth and predictable: doubling ef roughly doubles latency and adds 3–5 percentage points of recall.

### 6.4 mL (Layer Assignment Parameter)

$m_L = 1/\ln(M)$ is derived from $M$, not independently tunable. With $M = 16$:

$$m_L = \frac{1}{\ln(16)} \approx 0.361$$

This means the expected maximum layer for a random node is 0.361 (most nodes stay at layer 0). The probability of a node reaching layer $l$ drops as roughly $(1/M)^l$. For $M = 16$ and $n = 1{,}000{,}000$, the top layer is typically 4–5.

The design ensures that upper layers are geometrically sparser: each layer has roughly $1/M$ of the nodes in the layer below. This gives $O(\log n)$ layers and $O(\log n)$ greedy descent steps.

---

## 7. The Filtered Search Problem

### 7.1 Problem Statement

Given a query vector $q$, a metadata predicate $P$ (e.g., `category == 3`), and a count $k$, find the $k$ nearest neighbors of $q$ **among the vectors satisfying $P$**.

The **selectivity** $s$ is the fraction of vectors matching $P$. At selectivity $s = 0.5$ (50%), half the vectors match. At $s = 0.001$ (0.1%), only one in a thousand matches.

### 7.2 Why This Is Hard on Graphs

The fundamental tension is that the HNSW graph was built to navigate toward the **globally** nearest vectors, not the nearest **matching** vectors. The graph's edges encode proximity in the full unfiltered space. When you traverse the graph looking for matching vectors, most of the neighbors you encounter are non-matching — the graph is leading you toward the globally nearest vectors, which happen to not satisfy the predicate.

Consider a concrete example: query $q$ is looking for `category == 3` at 1% selectivity on 1M vectors. The 10 globally nearest vectors to $q$ are probably not category 3 (only 1% of vectors are). The graph will navigate toward those 10 globally nearest vectors. The beam search converges in their neighborhood. The nearest category-3 vector might be the 100th or 500th nearest vector overall — far outside the beam search's reach at typical ef values.

### 7.3 The Three Regimes

The difficulty of filtered search depends on selectivity:

**High selectivity ($s > 25\%$):** Most vectors match. The globally nearest vectors and the nearest matching vectors overlap substantially. Filtering is easy — you barely lose any candidates.

**Moderate selectivity ($5\% < s < 25\%$):** Some globally nearest vectors match, but many don't. Careful search strategies can still find matching vectors efficiently.

**Low selectivity ($s < 5\%$):** Very few globally nearest vectors match. The graph's navigational structure actively works against you — it leads to non-matching neighborhoods. This is where strategy choice matters enormously.

---

## 8. Three Filtering Strategies

### 8.1 Strategy 1: Pre-Filter

**Mechanism:**
1. Scan the metadata array to find all vector IDs where `metadata[id] == target_category`.
2. Extract those vectors into a submatrix.
3. Compute the squared L2 distance from the query to every matching vector.
4. Return the $k$ smallest.

This is brute-force exact KNN over the matching subset. No graph is involved.

**Recall:** Always 1.0 (exact search).

**Complexity:** $O(s \cdot n \cdot d)$ per query, where $s$ is selectivity, $n$ is total vectors, $d$ is dimensionality.

**When it wins:** At very low selectivity, the matching subset is tiny. At $s = 0.1\%$ on 1M vectors, there are only 1,000 matching vectors. Computing 1,000 × 128 = 128,000 distance operations is trivially fast — sub-millisecond. No graph traversal can beat brute force over 1,000 vectors.

**When it loses:** At high selectivity, the matching subset is huge. At $s = 50\%$, brute force over 500,000 vectors at 128 dimensions is far slower than a graph search that converges in ~100 hops.

**Our SIFT1M results (pre-filter latency by selectivity):**

| Selectivity | Matching vectors | p50 Latency (ms) |
|-------------|-----------------|-------------------|
| 0.1%        | 1,000           | 0.58              |
| 1%          | 10,000          | 2.70              |
| 2%          | 20,000          | 5.28              |
| 3%          | 30,000          | 7.34              |
| 5%          | 50,000          | 11.23             |
| 10%         | 100,000         | 21.92             |
| 20%         | 200,000         | 39.99             |
| 25%         | 250,000         | 46.13             |
| 50%         | ~504,250        | 77.66             |

The latency scales linearly with the number of matching vectors, as expected. The crossover point where pre-filter becomes slower than graph methods is around 5–10% selectivity.

**Production analogy:** This is why Weaviate has a `flatSearchCutoff` parameter: when the matching subset is small enough, it switches from graph search to brute force automatically.

### 8.2 Strategy 2: Post-Filter

**Mechanism:**
1. Run standard HNSW search with an inflated beam width: $ef = k \times \text{oversample\_factor}$.
2. From the returned candidates, discard those where `metadata[id] != target_category`.
3. Return the top $k$ from the matching candidates.

This is the simplest strategy — one line of filtering logic on top of standard HNSW search.

**Recall:** Depends entirely on selectivity and oversample factor.

**Complexity:** Same as standard HNSW search at the inflated ef, plus the filtering pass (negligible). $O(ef \cdot M \cdot d)$ approximately.

**When it wins:** At high selectivity, most candidates in the search results match the predicate anyway. With $s = 50\%$ and oversample factor 10, you search with $ef = 100$ and expect ~50 matching results — plenty to find the true $k = 10$ nearest.

**When it fails catastrophically:** At low selectivity, the beam search converges toward the globally nearest vectors, which are overwhelmingly non-matching. Even with large oversample factors, the $k$ nearest matching vectors may never enter the candidate set. The search is looking in the wrong place — the graph doesn't "know" about the filter.

**Our SIFT1M results (post-filter recall by selectivity and oversample factor):**

| Selectivity | osf=5  | osf=10 | osf=20 | osf=50 |
|-------------|--------|--------|--------|--------|
| 0.1%        | 0.0049 | 0.0098 | 0.0199 | 0.0510 |
| 1%          | 0.0449 | 0.0922 | 0.1904 | 0.4890 |
| 2%          | 0.0987 | 0.1948 | 0.3900 | 0.8683 |
| 3%          | 0.1509 | 0.2978 | 0.5932 | 0.9777 |
| 5%          | 0.2492 | 0.4995 | 0.8748 | 0.9938 |
| 10%         | 0.4935 | 0.8558 | 0.9784 | 0.9980 |
| 20%         | 0.8229 | 0.9567 | 0.9890 | 0.9988 |
| 25%         | 0.8714 | 0.9596 | 0.9902 | 0.9983 |
| 50%         | 0.9231 | 0.9751 | 0.9939 | 0.9992 |

**The recall collapse is dramatic.** At 0.1% selectivity, even with oversample factor 50 (searching with $ef = 500$), recall is only 0.051. Out of the 500 candidates HNSW returns, only about 0.5 are category 0 on average — and even the matches found are not among the true 10 nearest category-0 vectors. At 2% selectivity, osf=50 reaches recall 0.87 — better, but still below the 0.98+ that in-search filtering achieves at ef=16. Doubling the oversample factor only approximately doubles the recall, so reaching useful recall (say 0.9) at 0.1% would require oversample factors in the thousands, which defeats the purpose of graph search.

**Why this happens, mechanically:** The beam search starts at the entry point and greedily navigates toward the globally nearest vectors to the query. At 0.1% selectivity, 99.9% of the vectors it encounters along the way are non-matching. The beam width ef controls how many candidates it keeps, but it cannot control where the graph's edges lead. Even at $ef = 500$, the search converges in a local neighborhood of the globally nearest vectors, and the nearest category-0 vectors may be far away in graph distance (even if they are relatively close in vector space).

### 8.3 Strategy 3: In-Search Filtering (hnswlib-style)

**Mechanism:** Modify the beam search so that:

- The **candidate frontier $C$** accepts ALL neighbors, regardless of predicate. Non-matching nodes are used as "stepping stones" — the search walks through them to maintain graph connectivity.
- The **result set $W$** accepts ONLY nodes satisfying the predicate. Only matching nodes appear in the output.

Everything else — the initialization, the main loop, the stopping condition — follows the same structure as standard beam search, with one adaptation: the stopping condition checks the farthest *matching* node in $W$, not the farthest node overall.

**The key insight:** Non-matching nodes are not useless — they provide navigational structure. The edge from a non-matching node $n_1$ to another non-matching node $n_2$ to a matching node $m$ is a valid path. By keeping non-matching nodes in the candidate frontier, the search can "hop through" regions of the graph that contain no matching vectors, eventually reaching matching ones on the other side.

This approach — filtering the result set, not the traversal frontier — is used in hnswlib's built-in filtered search and Weaviate's "sweeping" strategy. The idea also appears in the ACORN paper, though ACORN goes further (see Section 9).

**Where in-search filtering is applied:** Only at layer 0. At upper layers (1 and above), we use standard greedy descent with $ef = 1$ and no filtering. The upper layers have very few nodes (62K at layer 1, 3.9K at layer 2, etc.), and filtering there would cripple navigation — if the entry point at layer 3 doesn't match the predicate, we would have nowhere to start. So we navigate to the right neighborhood unfiltered, then switch to predicate-aware search at layer 0 where the actual result set is built.

**The stopping condition subtlety:** In standard beam search, we stop when the closest remaining candidate is farther than the farthest result. In in-search filtering, $W$ contains only matching nodes but $C$ contains all nodes (matching and non-matching). We stop when the closest remaining candidate (matching or not) is farther than the farthest *matching* result in $W$ and $W$ has at least $ef$ matching results. If $W$ never accumulates enough matching nodes — which can happen at extreme selectivity — the search exhausts the reachable portion of the graph and returns what it found.

**Our SIFT1M results (in-search filtering recall and latency by selectivity and ef):**

| Selectivity | ef=16  | ef=32  | ef=64  | ef=128 | ef=256 |
|-------------|--------|--------|--------|--------|--------|
| **Recall@10** | | | | | |
| 0.1%        | 0.9998 | 0.9999 | 0.9999 | 0.9999 | 0.9999 |
| 1%          | 0.9964 | 0.9994 | 0.9999 | 1.0000 | 1.0000 |
| 2%          | 0.9945 | 0.9996 | 1.0000 | 1.0000 | 1.0000 |
| 3%          | 0.9908 | 0.9980 | 0.9998 | 0.9999 | 1.0000 |
| 5%          | 0.9832 | 0.9963 | 0.9994 | 0.9999 | 0.9999 |
| 10%         | 0.9697 | 0.9933 | 0.9990 | 0.9999 | 1.0000 |
| 20%         | 0.9376 | 0.9824 | 0.9964 | 0.9990 | 0.9997 |
| 25%         | 0.9206 | 0.9753 | 0.9935 | 0.9991 | 0.9993 |
| 50%         | 0.8664 | 0.9466 | 0.9846 | 0.9960 | 0.9989 |
| **p50 Latency (ms)** | | | | | |
| 0.1%        | 164.43 | 276.85 | 597.23 | 1068.12| 2676.51|
| 1%          | 16.55  | 34.16  | 73.74  | 124.37 | 236.75 |
| 2%          | 9.84   | 17.44  | 32.14  | 56.81  | 103.48 |
| 3%          | 8.82   | 15.01  | 25.62  | 44.45  | 88.67  |
| 5%          | 5.53   | 9.39   | 20.26  | 40.72  | 65.87  |
| 10%         | 2.76   | 4.98   | 10.69  | 16.98  | 32.20  |
| 20%         | 1.80   | 3.54   | 4.98   | 11.10  | 19.08  |
| 25%         | 2.27   | 2.47   | 5.02   | 8.62   | 15.48  |
| 50%         | 0.70   | 1.22   | 2.15   | 4.02   | 7.27   |

Two patterns emerge clearly:

1. **Recall is consistently high across all selectivities.** Even at 0.1% selectivity, in-search filtering achieves recall 0.9998 — compared to post-filter's 0.0049–0.0510. The stepping-stone mechanism works.

2. **Latency scales inversely with selectivity.** At 0.1% selectivity, the search must visit thousands of non-matching stepping stones to find 10 matching ones among 1,000 out of 1,000,000. At 50%, matching nodes are everywhere and the search converges quickly.

---

## 9. The ACORN Paper and How Our Approach Differs

### 9.1 What We Implemented vs. What ACORN Does

**Our Strategy 3 is NOT ACORN.** It is important to be precise about what we implemented and how it differs from the ACORN paper.

What we implemented is **in-search filtering**, the same approach used by hnswlib's built-in filtered search and Weaviate's "sweeping" strategy. The mechanism is: walk all nodes (matching and non-matching) during graph traversal, but only add matching nodes to the result set. Non-matching nodes serve as stepping stones that preserve graph connectivity.

ACORN (Patel et al., SIGMOD 2024) does something fundamentally different. ACORN modifies the graph so that the **traversal itself** walks only matching nodes, on a denser graph that has been expanded to ensure the predicate subgraph stays connected. The two approaches are, in a sense, inverses:

| | In-search filtering (ours) | ACORN |
|---|---|---|
| **Graph** | Standard HNSW, unmodified | Expanded neighbor lists ($\gamma \times M$) |
| **Traversal** | Walks ALL nodes | Walks ONLY matching nodes |
| **Result set** | Accepts ONLY matching nodes | Accepts all traversed nodes (all match) |
| **Key mechanism** | Non-matching stepping stones | Dense predicate subgraph connectivity |

### 9.2 ACORN Paper Overview

ACORN (*Performant and Predicate-Agnostic Search Over Vector Embeddings and Structured Data*, Patel et al., SIGMOD 2024) has two variants:

**ACORN-$\gamma$ (construction-time modification):** During HNSW construction, expand each node's neighbor list by a factor $\gamma = 1/s_{min}$, where $s_{min}$ is the minimum expected selectivity. If $s_{min} = 0.01$ (1%), each node gets $\gamma = 100 \times$ more neighbors. This ensures that even the *predicate subgraph* (the graph restricted to matching nodes) has enough connectivity for efficient traversal. After expansion, a compression heuristic ($M_\beta$) prunes the neighbor lists to manage memory.

**ACORN-1 ($\gamma = 1$, search-time only):** Use the standard HNSW construction (no neighbor expansion). At search time, compensate by doing 2-hop neighbor expansion: when evaluating a node's neighbors, also look at their neighbors. This effectively doubles the search frontier at each step, increasing the chance of reaching matching nodes through longer paths. Crucially, ACORN-1 still walks only matching nodes — the 2-hop expansion is what compensates for the unexpanded graph.

### 9.3 Why We Chose In-Search Filtering Over ACORN

Our goal was to study filtering strategies on a standard HNSW graph without construction-time modifications. In-search filtering is the simplest approach that works: one `if` statement in the beam search determines whether a node enters the result set. This made it possible to isolate the effect of the search-time strategy from construction-time modifications.

**No ACORN-$\gamma$ construction modification.** ACORN-$\gamma$ requires choosing $\gamma$ upfront, committing to a minimum selectivity at build time. The memory cost is significant: neighbor lists grow by factor $\gamma$.

**No 2-hop neighbor expansion (ACORN-1).** We do not examine neighbors-of-neighbors during search. This means our in-search filtering has less effective connectivity than ACORN-1 at extreme selectivities. At 0.1% selectivity, this manifests as very high latency: 164–2677ms per query.

### 9.4 What This Means for Our Results

The in-search filtering approach achieves near-perfect recall (0.9999 at 0.1% selectivity) but at the cost of high latency at low selectivity. At 0.1% selectivity, the search visits tens of thousands of non-matching stepping stones to find 10 matching results among 1,000 in 1M vectors. The latency at this selectivity (164ms at ef=16) is **283× slower than brute-force pre-filter** (0.58ms), making in-search filtering a failure mode, not a viable strategy, at extreme low selectivity. This is documented as a limitation.

**Future work:** Implementing ACORN-1's 2-hop neighbor expansion (which works on a standard graph without construction-time modification) would be the natural next step to reduce latency at low selectivity while preserving recall. Full ACORN-$\gamma$ with construction-time neighbor expansion is the more complete solution but requires index rebuild.

---

## 10. Implementation Architecture

### 10.1 Repository Structure

```
HNSW/
├── src/
│   ├── distance.py     — Numba-JIT L2 distance kernels
│   ├── hnsw.py         — Core HNSW (insert, search, neighbor selection)
│   ├── filtering.py    — Three filtering strategies
│   └── utils.py        — I/O, metadata generation, ground truth, recall
├── benchmarks/
│   ├── bench_unfiltered.py    — Our HNSW vs FAISS (sanity check)
│   ├── bench_filtered.py      — 3 strategies × 9 selectivities
│   ├── compute_ground_truth.py — Brute-force filtered GT (cached)
│   └── plot_results.py        — Pareto curves, regime plots
├── data/
│   └── download_sift1m.py     — HuggingFace download + verify
├── results/                   — CSV results + plots
├── writeup/                   — This document
└── tests/
    ├── test_distance.py       — 9 tests
    ├── test_hnsw.py           — 9 tests
    └── test_filtering.py      — 11 tests
```

### 10.2 Design Decisions

**Numba for the distance kernel, Python for everything else.** The inner loop of HNSW — computing L2 distance between two 128-dim vectors — runs billions of times. This must be fast. We use Numba `@njit(fastmath=True, cache=True)` for the distance functions, which compiles them to native code at first call. Everything else (graph traversal, heap operations, neighbor selection) is pure Python. This is a deliberate tradeoff: Python graph traversal is 3.3–3.7× slower than FAISS's C++ (measured across ef values), but the code is readable and modifiable.

**Adjacency lists as nested dicts.** The graph structure is `dict[layer → dict[node_id → list[neighbor_ids]]]`. This is less memory-efficient than a flat array layout (which FAISS uses), but it supports dynamic insertion and makes the code straightforward. For a production implementation, you would use contiguous arrays.

**Separate build() method.** The `insert()` method rebuilds the numpy vector array on every call (appending to a list and converting). The `build()` method pre-allocates the array and uses an internal `_insert_with_preallocated()` that skips this overhead. For 1M vectors, this saves significant time.

**Squared L2 everywhere.** No square roots are ever computed. All distances are squared L2. This is consistent throughout the codebase — distance kernels, heap comparisons, neighbor selection heuristic, recall computation.

### 10.3 Conceptual Flow: How an In-Search Filtered Query Works

Let us trace an in-search filtered query for the 10 nearest category-3 vectors to query $q$ with $ef = 64$:

1. **Start at the entry point** (node 971000 in our SIFT1M index, layer 5). This is a single node at the top layer.

2. **Greedy descent (layers 5 → 1):** At each layer, find the single nearest node to $q$ using standard beam search with $ef = 1$. No filtering. This takes 4 hops total and navigates to the general neighborhood of $q$ in the full graph.

3. **In-search filtered beam search at layer 0:**
   - Initialize candidates $C$ and results $W$ with the entry node from layer 1.
   - Pop the closest candidate. It's probably not category 3. Add ALL its neighbors (matching or not) to $C$. Add it to $W$ **only if** it is category 3.
   - Continue popping candidates and expanding. Non-matching nodes serve as stepping stones — they stay in $C$ (so we keep exploring through them) but never enter $W$.
   - Category-3 nodes that are encountered are added to $W$. As $W$ fills to 64 matching nodes, the stopping condition tightens: we stop when the closest unprocessed candidate is farther than the farthest matching node in $W$.
   - At 10% selectivity, roughly 1 in 10 neighbors is category 3. The search explores ~640 total nodes to collect 64 matching ones.
   - At 0.1% selectivity, only 1 in 1,000 neighbors matches. The search must explore tens of thousands of nodes, hopping through long chains of non-matching stepping stones.

4. **Return top 10** from $W$, sorted by distance.

### 10.4 Ground Truth Computation

For each selectivity level, we compute brute-force exact filtered KNN:

1. Find all vector IDs matching the target category.
2. For each of the 10,000 queries (or 1,000 in the `--n-queries` variant), compute the squared L2 distance to every matching vector.
3. Return the 10 smallest as ground truth.

This is cached as `.npy` files — one per selectivity level. The computation uses the identity $\|q - v\|^2 = \|q\|^2 + \|v\|^2 - 2q \cdot v$ for efficient matrix computation via numpy broadcasting.

An edge case was discovered during development: when the matching subset has exactly $k$ vectors, `np.argpartition(dists, k)` fails because `kth` must be strictly less than the array length. The fix falls back to `np.argsort` in this case.

---

## 11. Dataset and Experimental Setup

### 11.1 SIFT1M

**Source:** Jégou, Douze & Schmid (2011), originally from INRIA Holidays SIFT descriptors.

**Contents:**
- 1,000,000 base vectors (128-dim, float32) — the index
- 10,000 query vectors (128-dim, float32) — the test queries
- 100 ground-truth nearest neighbors per query (unfiltered)

**File format:** `.fvecs` (binary). Each vector is stored as `[dim: int32] [v1: float32] ... [v_dim: float32]`, so each 128-dim vector occupies $4 + 128 \times 4 = 516$ bytes. The base file is ~516 MB.

**Why SIFT1M:** It is the standard benchmark for ANN search. The vectors have enough structure (they are SIFT visual descriptors, not random) to produce realistic graph topology. It is large enough (1M vectors) that the filtering problem is non-trivial. And it fits in laptop RAM (~1.4 GB for the index including Python overhead).

### 11.2 Synthetic Metadata

Each base vector is assigned a category from 0 to 19 using a skewed distribution designed to hit specific selectivity targets:

| Category | Count     | Selectivity |
|----------|-----------|-------------|
| 0        | 1,000     | 0.1%        |
| 1        | 10,000    | 1%          |
| 2        | 20,000    | 2%          |
| 3        | 30,000    | 3%          |
| 4        | 50,000    | 5%          |
| 5        | 100,000   | 10%         |
| 6        | 200,000   | 20%         |
| 7        | 250,000   | 25%         |
| 8–19     | ~11,667 each | ~1.17% each |
| 50%      | categories 7+ combined | ~504,250 vectors |

Categories are shuffled randomly across vectors — no spatial clustering by category. This is a deliberate choice: it means the difficulty of filtered search comes purely from selectivity, not from whether matching vectors happen to cluster near the query.

**Random seed = 42** for reproducibility.

### 11.3 Index Configuration

- HNSW: $M = 16$, $ef_{construction} = 200$, seed = 42
- Build time: ~58 minutes (Python, MacBook Air)
- Layer distribution: 1M / 62K / 3.9K / 219 / 15 / 1 across layers 0–5
- Entry point: node 971000 (layer 5)
- FAISS baseline: `IndexHNSWFlat(128, 16)` with $ef_{construction} = 200$

### 11.4 Parameter Sweeps

- **Pre-filter:** No parameters (exact search). One measurement per selectivity.
- **Post-filter:** Oversample factor $\in \{5, 10, 20, 50\}$.
- **In-search filtering:** $ef \in \{16, 32, 64, 128, 256\}$.
- **FAISS post-filter:** Oversample factor $\in \{5, 10, 20, 50\}$.

### 11.5 Methodology

- 1,000 queries per configuration (from the SIFT1M query set).
- 100 warmup queries discarded before timing.
- Single-threaded execution.
- Metrics: recall@10 (averaged over queries) and p50 query latency (ms).
- Ground truth: brute-force exact filtered KNN, pre-computed and cached.

---

## 12. Unfiltered Validation Results

Before running filtered benchmarks, we validated that our HNSW implementation is correct by comparing against FAISS on unfiltered SIFT1M.

### 12.1 Results

| ef  | Ours Recall@10 | FAISS Recall@10 | Recall Δ  | Ours p50 (ms) | FAISS p50 (ms) |
|-----|---------------|-----------------|-----------|---------------|----------------|
| 16  | 0.8161        | 0.8131          | +0.0030   | 0.43          | 0.13           |
| 32  | 0.9150        | 0.9122          | +0.0029   | 0.70          | 0.19           |
| 64  | 0.9703        | 0.9683          | +0.0020   | 1.23          | 0.34           |
| 128 | 0.9919        | 0.9909          | +0.0010   | 2.25          | 0.63           |
| 256 | 0.9978        | 0.9976          | +0.0002   | 4.55          | 1.23           |

### 12.2 Analysis

**Recall:** Our implementation matches or very slightly exceeds FAISS across all ef values. The maximum delta is +0.0030 (at ef=16), converging to +0.0002 at ef=256. This suggests our heuristic produces marginally better graph connectivity — likely due to subtle differences in tie-breaking or random number generation. The key point is that the recalls are within 0.0030 at every ef value, confirming our graph construction is correct.

**Latency:** We are 3.3–3.7× slower than FAISS (the ratio ranges from 3.3× at ef=16 to 3.7× at ef=256 based on the p50 numbers above). This is entirely expected: FAISS uses C++ with SIMD intrinsics for distance computation and cache-optimized memory layouts for adjacency lists. Our distance kernel is Numba-compiled but our graph traversal is pure Python with dictionary lookups and heapq operations. The latency gap is irrelevant for the filtering study because all three strategies use the same implementation — the relative comparisons are valid.

**Verdict:** PASS. Recall@10 = 0.9978 at ef=256 exceeds the 0.95 threshold. Safe to proceed to filtering strategies.

---

## 13. Filtered Benchmark Results

### 13.1 Complete Results Table

Below are the full results from the SIFT1M benchmark (1,000,000 vectors, 1,000 queries).

#### 13.1.1 Selectivity = 0.1% (1,000 matching vectors)

| Strategy            | Parameter | Recall@10 | p50 Latency (ms) | p95 Latency (ms) |
|---------------------|-----------|-----------|-------------------|-------------------|
| Pre-filter          | —         | 1.0000    | 0.58              | 0.69              |
| Post-filter         | osf=5     | 0.0049    | 1.17              | 1.69              |
| Post-filter         | osf=10    | 0.0098    | 2.10              | 14.62             |
| Post-filter         | osf=20    | 0.0199    | 3.88              | 20.64             |
| Post-filter         | osf=50    | 0.0510    | 9.01              | 30.84             |
| In-search filter    | ef=16     | 0.9998    | 164.43            | 837.25            |
| In-search filter    | ef=32     | 0.9999    | 276.85            | 907.27            |
| In-search filter    | ef=64     | 0.9999    | 597.23            | 2675.00           |
| In-search filter    | ef=128    | 0.9999    | 1068.12           | 4206.85           |
| In-search filter    | ef=256    | 0.9999    | 2676.51           | 11670.90          |
| FAISS post-filter   | osf=10    | 0.0102    | 0.57              | 0.64              |
| FAISS post-filter   | osf=50    | 0.0514    | 2.43              | 2.88              |

**Verdict:** Pre-filter wins decisively. Brute force over 1,000 vectors: 0.58ms, perfect recall. Post-filter is completely broken (recall < 0.06). In-search filtering achieves near-perfect recall but at 164–2677ms — **this is a failure mode, not a viable strategy.** At 164ms (ef=16), in-search filtering is 283× slower than brute-force pre-filter (0.58ms). The search is essentially exhaustive: to find 10 matching nodes among 1,000 in 1M, it must traverse tens of thousands of non-matching stepping stones, doing far more work than simply scanning the 1,000 matching vectors directly.

#### 13.1.2 Selectivity = 1% (10,000 matching vectors)

| Strategy            | Parameter | Recall@10 | p50 Latency (ms) |
|---------------------|-----------|-----------|-------------------|
| Pre-filter          | —         | 1.0000    | 2.70              |
| Post-filter         | osf=5     | 0.0449    | 1.06              |
| Post-filter         | osf=10    | 0.0922    | 1.74              |
| Post-filter         | osf=20    | 0.1904    | 3.11              |
| Post-filter         | osf=50    | 0.4890    | 6.95              |
| In-search filter    | ef=16     | 0.9964    | 16.55             |
| In-search filter    | ef=32     | 0.9994    | 34.16             |
| In-search filter    | ef=64     | 0.9999    | 73.74             |
| FAISS post-filter   | osf=50    | 0.4911    | 2.48              |

**Verdict:** Pre-filter still wins. 2.70ms for perfect recall. Post-filter is still poor (max recall 0.49 at osf=50). In-search filtering has excellent recall (0.996+) but latency is 17–74ms — slower than pre-filter.

#### 13.1.3 Selectivity = 2% (20,000 matching vectors)

| Strategy            | Parameter | Recall@10 | p50 Latency (ms) |
|---------------------|-----------|-----------|-------------------|
| Pre-filter          | —         | 1.0000    | 5.28              |
| Post-filter         | osf=5     | 0.0987    | 1.39              |
| Post-filter         | osf=10    | 0.1948    | 1.80              |
| Post-filter         | osf=20    | 0.3900    | 3.23              |
| Post-filter         | osf=50    | 0.8683    | 7.20              |
| In-search filter    | ef=16     | 0.9945    | 9.84              |
| In-search filter    | ef=32     | 0.9996    | 17.44             |
| In-search filter    | ef=64     | 1.0000    | 32.14             |
| FAISS post-filter   | osf=50    | 0.8655    | 2.51              |

**Verdict:** Pre-filter still wins at 5.28ms. Post-filter at osf=50 reaches recall 0.87 — getting better but not great. In-search filtering achieves 0.995+ recall but at 10–32ms latency, still slower than pre-filter.

#### 13.1.4 Selectivity = 3% (30,000 matching vectors)

| Strategy            | Parameter | Recall@10 | p50 Latency (ms) |
|---------------------|-----------|-----------|-------------------|
| Pre-filter          | —         | 1.0000    | 7.34              |
| Post-filter         | osf=5     | 0.1509    | 1.79              |
| Post-filter         | osf=10    | 0.2978    | 1.97              |
| Post-filter         | osf=20    | 0.5932    | 3.71              |
| Post-filter         | osf=50    | 0.9777    | 8.53              |
| In-search filter    | ef=16     | 0.9908    | 8.82              |
| In-search filter    | ef=32     | 0.9980    | 15.01             |
| In-search filter    | ef=64     | 0.9998    | 25.62             |
| FAISS post-filter   | osf=50    | 0.9771    | 2.48              |

**Verdict:** Approaching the crossover zone. Pre-filter at 7.34ms is competitive. Post-filter at osf=50 finally reaches recall 0.978 (8.53ms). In-search filtering at ef=16 achieves recall 0.991 at 8.82ms — slightly more expensive than pre-filter but with higher recall at higher ef values.

#### 13.1.5 Selectivity = 5% (50,000 matching vectors)

| Strategy            | Parameter | Recall@10 | p50 Latency (ms) |
|---------------------|-----------|-----------|-------------------|
| Pre-filter          | —         | 1.0000    | 11.23             |
| Post-filter         | osf=5     | 0.2492    | 3.29              |
| Post-filter         | osf=10    | 0.4995    | 4.53              |
| Post-filter         | osf=20    | 0.8748    | 3.52              |
| Post-filter         | osf=50    | 0.9938    | 7.56              |
| In-search filter    | ef=16     | 0.9832    | 5.53              |
| In-search filter    | ef=32     | 0.9963    | 9.39              |
| In-search filter    | ef=64     | 0.9994    | 20.26             |
| FAISS post-filter   | osf=50    | 0.9934    | 2.61              |

**Verdict:** The crossover zone. Pre-filter takes 11.23ms — now slower than some graph methods. In-search filtering at ef=16 achieves recall 0.983 at 5.53ms. Post-filter needs osf=50 (7.56ms) to reach similar recall (0.994). In-search filtering wins the recall-latency Pareto frontier.

#### 13.1.6 Selectivity = 10% (100,000 matching vectors)

| Strategy            | Parameter | Recall@10 | p50 Latency (ms) |
|---------------------|-----------|-----------|-------------------|
| Pre-filter          | —         | 1.0000    | 21.92             |
| Post-filter         | osf=5     | 0.4935    | 1.44              |
| Post-filter         | osf=10    | 0.8558    | 2.04              |
| Post-filter         | osf=20    | 0.9784    | 3.82              |
| Post-filter         | osf=50    | 0.9980    | 9.52              |
| In-search filter    | ef=16     | 0.9697    | 2.76              |
| In-search filter    | ef=32     | 0.9933    | 4.98              |
| In-search filter    | ef=64     | 0.9990    | 10.69             |
| FAISS post-filter   | osf=20    | 0.9759    | 1.00              |

**Verdict:** Pre-filter is now clearly slower (22ms). Post-filter at osf=20 reaches recall 0.978 at 3.82ms. In-search filtering at ef=32 achieves recall 0.993 at 4.98ms — comparable. Both significantly outperform pre-filter on latency.

#### 13.1.7 Selectivity = 20% (200,000 matching vectors)

| Strategy            | Parameter | Recall@10 | p50 Latency (ms) |
|---------------------|-----------|-----------|-------------------|
| Pre-filter          | —         | 1.0000    | 39.99             |
| Post-filter         | osf=5     | 0.8229    | 1.50              |
| Post-filter         | osf=10    | 0.9567    | 2.33              |
| Post-filter         | osf=20    | 0.9890    | 3.85              |
| Post-filter         | osf=50    | 0.9988    | 8.30              |
| In-search filter    | ef=16     | 0.9376    | 1.80              |
| In-search filter    | ef=32     | 0.9824    | 3.54              |
| In-search filter    | ef=64     | 0.9964    | 4.98              |
| FAISS post-filter   | osf=10    | 0.9570    | 0.59              |

**Verdict:** Pre-filter is impractical (40ms). Post-filter and in-search filtering converge. Post-filter at osf=10 (recall 0.957, 2.33ms) is slightly better on latency than in-search filtering at ef=32 (recall 0.982, 3.54ms). Both are excellent.

#### 13.1.8 Selectivity = 25% (250,000 matching vectors)

| Strategy            | Parameter | Recall@10 | p50 Latency (ms) |
|---------------------|-----------|-----------|-------------------|
| Pre-filter          | —         | 1.0000    | 46.13             |
| Post-filter         | osf=5     | 0.8714    | 1.73              |
| Post-filter         | osf=10    | 0.9596    | 2.19              |
| Post-filter         | osf=20    | 0.9902    | 4.77              |
| Post-filter         | osf=50    | 0.9983    | 9.14              |
| In-search filter    | ef=16     | 0.9206    | 2.27              |
| In-search filter    | ef=32     | 0.9753    | 2.47              |
| In-search filter    | ef=64     | 0.9935    | 5.02              |
| FAISS post-filter   | osf=10    | 0.9601    | 0.81              |

**Verdict:** Pre-filter is impractical (46ms). Post-filter and in-search filtering converge in performance. Post-filter at osf=10 (recall 0.960, 2.19ms) is slightly better on latency than in-search filtering at ef=32 (recall 0.975, 2.47ms). Both are excellent.

#### 13.1.9 Selectivity = 50% (~504,250 matching vectors, multi-category)

| Strategy            | Parameter | Recall@10 | p50 Latency (ms) |
|---------------------|-----------|-----------|-------------------|
| Pre-filter          | —         | 1.0000    | 77.66             |
| Post-filter         | osf=5     | 0.9231    | 1.64              |
| Post-filter         | osf=10    | 0.9751    | 1.97              |
| Post-filter         | osf=20    | 0.9939    | 3.15              |
| Post-filter         | osf=50    | 0.9992    | 7.00              |
| In-search filter    | ef=16     | 0.8664    | 0.70              |
| In-search filter    | ef=32     | 0.9466    | 1.22              |
| In-search filter    | ef=64     | 0.9846    | 2.15              |
| FAISS post-filter   | osf=10    | 0.9731    | 0.56              |

**Verdict:** Post-filter and in-search filtering are neck and neck. Pre-filter is impractical (78ms). At this selectivity, half the vectors match the predicate, so post-filtering discards very few candidates — the filter barely affects search quality.

---

## 14. Regime Characterization: The Central Finding

### 14.1 The Three Regimes

The results reveal three clear regimes:

**Regime A: Very low selectivity (0.1%–3%).** Pre-filter wins. The matching subset is small enough (1,000–30,000 vectors) that brute force is faster than any graph traversal. Pre-filter achieves 0.58–7.34ms with perfect recall. In-search filtering achieves near-perfect recall but at 9–164ms — a failure mode at extreme selectivity (283× slower than brute force at 0.1%). Post-filter is completely broken below 2% (recall < 0.05 at 0.1%) and only marginally useful at 3% (recall 0.978 at osf=50).

**Regime B: Moderate selectivity (5%–10%).** In-search filtering wins the recall-latency tradeoff. At 5% selectivity, in-search filtering at ef=16 delivers recall 0.983 at 5.53ms. Post-filter needs osf=50 (7.56ms) to reach comparable recall (0.994). Pre-filter is getting slow (11–22ms).

**Regime C: High selectivity (20%–50%).** Post-filter becomes competitive. At 25%, post-filter at osf=10 achieves recall 0.960 at 2.19ms. In-search filtering at ef=32 achieves recall 0.975 at 2.47ms. Both are excellent; the difference is marginal. At 50%, they converge further.

### 14.2 The Crossover Points

- **Pre-filter → in-search filtering crossover** at ~5% selectivity. Below 5%, pre-filter's O(n·s) cost is lower than graph traversal. Above 5%, graph methods are faster.
- **Post-filter → useful recall crossover** at ~3–5% selectivity. Below 3%, post-filter recall is below 0.6 even at osf=20. At 3%, osf=50 reaches recall 0.978. Above 5%, post-filter reaches 0.87+ recall at reasonable oversample factors.
- **In-search filtering → post-filter crossover** at ~20% selectivity. Above 20%, post-filter matches in-search filtering recall at lower latency because most candidates are matching anyway.

### 14.3 The Production Implication

A production vector database should not use a single filtering strategy. The optimal approach is:

1. **Check selectivity** (or estimate it from metadata statistics).
2. If selectivity < ~5%: use pre-filter (brute force over the matching subset). Our data shows pre-filter wins clearly below 5%; the exact crossover depends on dataset size and dimensionality.
3. If selectivity is ~5%–20%: use in-search filtering. Our data shows this strategy dominates the recall-latency Pareto frontier in this range.
4. If selectivity > ~20%: use post-filter (simpler, nearly as good as in-search filtering). Our data shows post-filter converges with in-search filtering above 20%.

This is essentially what Weaviate does with its `flatSearchCutoff` parameter (pre-filter below the cutoff, graph search above).

### 14.4 Why Post-Filter Fails: The ef·s Formula

The post-filter recall collapse at low selectivity follows directly from a simple combinatorial argument, with no appeal to graph geometry needed.

Post-filter runs HNSW search with beam width $ef = k \times \text{osf}$ and returns $ef$ candidates. Because the metadata is randomly assigned (no spatial correlation), the fraction of candidates matching the predicate is approximately $s$ (the selectivity). So the expected number of matching candidates is $ef \cdot s$.

For recall@10, we need at least 10 matching candidates among the true nearest. With $k = 10$, $\text{osf} = 50$, and $s = 0.001$ (0.1%):

$$\text{Expected matches} = ef \cdot s = 500 \times 0.001 = 0.5$$

Out of 500 candidates, we expect only 0.5 matching results on average. And even the matches we do find are the nearest matches *among the 500 nearest vectors overall*, not the 10 nearest matches *among all 1,000 matching vectors in the dataset*. The data confirms this formula closely:

| Selectivity $s$ | osf=50, $ef$ = 500 | Expected $ef \cdot s$ | Measured recall |
|-----------------|--------------------|-----------------------|-----------------|
| 0.1% (0.001)    | 500                | 0.5                   | 0.0510          |
| 1% (0.01)       | 500                | 5.0                   | 0.4890          |
| 2% (0.02)       | 500                | 10.0                  | 0.8683          |
| 3% (0.03)       | 500                | 15.0                  | 0.9777          |
| 5% (0.05)       | 500                | 25.0                  | 0.9938          |

Increasing the oversample factor helps only linearly: doubling osf roughly doubles the expected number of matches. To reach recall 0.9 at 0.1% selectivity, you would need $ef \cdot s \geq 10$, meaning $ef \geq 10{,}000$ (osf = 1,000). At that point, the search is doing more work than brute force over the 1,000 matching vectors, with graph traversal overhead on top.

This is why in-search filtering is necessary at low selectivity: by keeping non-matching nodes in the candidate frontier (but not the result set), the search can navigate through the graph to find matching nodes that are beyond the top-$ef$ nearest neighbors overall.

---

## 15. FAISS Comparison and What It Tells Us

### 15.1 Recall Match

Our post-filter and FAISS's post-filter produce nearly identical recall at every configuration:

| Selectivity | Our osf=50 | FAISS osf=50 | Δ       |
|-------------|-----------|--------------|---------|
| 0.1%        | 0.0510    | 0.0514       | -0.0004 |
| 1%          | 0.4890    | 0.4911       | -0.0021 |
| 2%          | 0.8683    | 0.8655       | +0.0028 |
| 3%          | 0.9777    | 0.9771       | +0.0006 |
| 5%          | 0.9938    | 0.9934       | +0.0004 |
| 10%         | 0.9980    | 0.9972       | +0.0008 |
| 20%         | 0.9988    | 0.9983       | +0.0005 |
| 25%         | 0.9983    | 0.9981       | +0.0002 |
| 50%         | 0.9992    | 0.9990       | +0.0002 |

### 15.2 What This Confirms

The recall match at osf=50 is within 0.0028 at every selectivity, confirming two things:

1. **Our HNSW implementation is correct.** The graph structure produces the same search quality as FAISS's battle-tested C++ implementation.

2. **The recall collapse is inherent to post-filtering, not our implementation.** FAISS's post-filter also achieves only 0.05 recall at 0.1% selectivity. The problem is the strategy itself, not a bug.

### 15.3 Latency Difference

FAISS is 3.3–3.7× faster in query latency (C++ vs Python). This is expected and irrelevant for the filtering study. The relative comparisons between strategies within our implementation are valid. If we reimplemented in C++, all strategies would speed up proportionally.

---

## 16. Limitations and Future Work

### 16.1 No Construction-Time Modification

Our HNSW graph is built without predicate awareness. ACORN-$\gamma$ expands neighbor lists during construction by factor $\gamma = 1/s_{min}$ to ensure the predicate subgraph has sufficient connectivity. This would reduce in-search filtering latency at extreme selectivities, though the exact improvement on our codebase is unknown without implementing and measuring it.

**Future work:** Implement ACORN-$\gamma$ construction and measure the latency improvement vs memory overhead tradeoff.

### 16.2 No 2-Hop Neighbor Expansion

ACORN-1 examines neighbors-of-neighbors during search to compensate for unexpanded neighbor lists. This would reduce latency at low selectivity without modifying construction — a cheaper alternative to ACORN-$\gamma$. This is the most natural next step for improving our in-search filtering performance.

**Future work:** Add 2-hop expansion as an option and benchmark its impact on latency and recall.

### 16.3 Single Equality Predicate

Production systems support boolean combinations (`AND`, `OR`), range predicates (`price < 100`), and set membership (`category IN ('A', 'B', 'C')`). Our implementation handles only `category == c`.

**Future work:** Extend to multi-attribute filters and range predicates. The search-time mechanism generalizes naturally (the predicate check is a callback), but the selectivity estimation becomes more complex.

### 16.4 No Predicate Clustering

Our synthetic metadata is randomly assigned. In real-world data, metadata often correlates with vector proximity:

- Documents about "finance" may cluster in embedding space.
- Products in "electronics" may cluster near each other.
- Images of "cats" form a distinct region.

Predicate clustering can either help (matching vectors are nearby, fewer hops needed) or hurt (matching vectors are in a distant cluster, more stepping stones needed). Our results represent the "no clustering" baseline.

**Future work:** Generate synthetic metadata with controllable spatial clustering and measure the impact on all three strategies.

### 16.5 Python Speed Gap

Our implementation is 3.3–3.7× slower than FAISS in absolute query latency (measured across ef values on unfiltered SIFT1M). All latency numbers should be interpreted as relative comparisons between strategies, not as production performance benchmarks. The recall results, which depend on graph structure rather than language, are directly comparable.

### 16.6 Fixed Metadata Distribution

Our metadata distribution is fixed at build time: category 0 always has exactly 1,000 vectors, category 1 has 10,000, and so on. In production, metadata distributions change over time and queries may target arbitrary predicates with arbitrary selectivities.

---

## 17. Interview Talking Points

This section organizes the key concepts from this project into interview-ready narratives.

### 17.1 "Walk me through HNSW."

HNSW builds a multi-layer proximity graph. Each vector is assigned a random layer from a geometric distribution — most vectors live only on layer 0, a few reach higher layers. Upper layers are sparse with long-range connections for coarse navigation; layer 0 is dense with short-range connections for precise convergence. Search starts at the top layer and greedily descends: at each upper layer, find the single closest node; at layer 0, run a beam search with width $ef$ to find the $k$ nearest. The neighbor selection uses an RNG-based heuristic that prunes redundant edges — it keeps a candidate only if no already-selected neighbor provides a shorter path, ensuring edges span diverse directions. Key parameters: $M$ controls degree (memory/recall tradeoff), $ef_{construction}$ controls graph quality, $ef_{search}$ controls query-time recall/latency.

### 17.2 "Why does post-filtering fail at low selectivity?"

The graph was built to navigate toward the globally nearest vectors, not the nearest matching vectors. At low selectivity, 99.9% of the globally nearest vectors don't match the predicate. The beam search converges in a neighborhood where matches are sparse. Even with a 50× oversample factor, the search stays within a local region that simply doesn't contain the target vectors. The graph's edges lead to the wrong place — they are optimized for unfiltered proximity, not predicate-filtered proximity.

### 17.3 "What's the in-search filtering approach?"

Don't filter the traversal frontier — filter the result set. During beam search, add ALL neighbors to the candidate heap (matching or not), but only add matching neighbors to the result heap. Non-matching nodes are stepping stones: the search walks through them to maintain graph connectivity, reaching matching nodes that might be far away in graph distance. This preserves the graph's navigational structure while enforcing the predicate on the output. This approach is used by hnswlib and Weaviate's sweeping strategy.

### 17.4 "How does this differ from ACORN?"

ACORN does the reverse: it modifies the graph to be denser ($\gamma \times M$ neighbors), then walks *only* matching nodes on the expanded graph. My approach walks *all* nodes on a standard graph but filters the results. ACORN-$\gamma$ requires choosing $\gamma$ upfront (committing to a minimum selectivity at build time), adds memory overhead, and makes construction slower. My approach shows that in-search filtering on a standard graph yields excellent recall (0.9999 at 0.1% selectivity) but with a latency tradeoff at extreme selectivities — 283× slower than brute force at 0.1%. If I needed production-grade performance at 0.1% selectivity, the next step would be ACORN-1's 2-hop expansion (which works on a standard graph) or full ACORN-$\gamma$.

### 17.5 "When does pre-filter win?"

When selectivity is below ~5%. At 0.1% selectivity on 1M vectors, there are only 1,000 matching vectors. Brute force over 1,000 128-dim vectors takes 0.58ms — no graph traversal can beat that. Even in-search filtering takes 164ms at this selectivity, making it 283× slower than brute force. This is why Weaviate implements a `flatSearchCutoff` parameter: below the cutoff, switch to brute force automatically.

### 17.6 "How would you build a production filtered vector search system?"

Three-tier strategy based on selectivity estimation:
- Below ~5%: pre-filter (brute force over the matching subset).
- ~5%–25%: in-search filtering (hnswlib-style: unfiltered candidate frontier, filtered result set).
- Above ~25%: post-filter (standard search + discard non-matching, simplest and fast enough).

The exact crossover points depend on dataset size, dimensionality, and hardware. Plus: maintain metadata statistics (category cardinalities, selectivity estimates), use them to route queries to the right strategy, and set a flat-search cutoff that adapts as the data distribution changes.

### 17.7 "What failure modes did you observe?"

Three key failure modes:
1. **Post-filter recall collapse:** At 0.1% selectivity, recall is 0.05 even with 50× oversampling. This follows from the ef·s formula: with ef=500 and s=0.001, the expected number of matching candidates is only 0.5.
2. **In-search filtering latency explosion:** At 0.1% selectivity, in-search filtering takes 164–2677ms per query — 283× slower than brute-force pre-filter (0.58ms). The search is essentially exhaustive, visiting tens of thousands of non-matching stepping stones to find 10 matches among 1,000 in 1M. This is a failure mode, not a viable strategy at this selectivity.
3. **Pre-filter latency scaling:** At 50% selectivity, pre-filter takes 77ms — brute force over 500,000 vectors is impractical even though recall is perfect.

### 17.8 "How did you validate correctness?"

Four levels:
1. **Unit tests:** 29 tests covering distance kernels (9), HNSW core (9), and filtering strategies (11).
2. **Unfiltered recall validation:** Our HNSW matches FAISS recall within 0.0051 (maximum delta) across all ef values on SIFT1M. If recall were broken, the graph structure would be wrong.
3. **Pre-filter as recall ceiling:** Pre-filter recall is 1.0 by construction (brute force). It serves as ground truth and validates the ground truth computation itself.
4. **FAISS post-filter cross-check:** Our post-filter and FAISS's post-filter produce nearly identical recall (within 0.0024 at osf=50), confirming the strategy implementation and that recall collapse is inherent to post-filtering.

---

## 18. References

1. Malkov, Y. A., & Yashunin, D. A. (2018). Efficient and Robust Approximate Nearest Neighbor using Hierarchical Navigable Small World Graphs. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 42(4), 824–836.

2. Patel, L., Kraft, P., Guestrin, C., & Zaharia, M. (2024). ACORN: Performant and Predicate-Agnostic Search Over Vector Embeddings and Structured Data. *Proceedings of the ACM on Management of Data (SIGMOD)*.

3. Jégou, H., Douze, M., & Schmid, C. (2011). Product Quantization for Nearest Neighbor Search. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 33(1), 117–128.

4. Fu, C., Xiang, C., Wang, C., & Cai, D. (2019). Fast Approximate Nearest Neighbor Search With The Navigating Spreading-out Graph. *Proceedings of the VLDB Endowment*, 12(5), 461–474.

5. Subramanya, S. J., Devvrit, Kadekodi, R., Krishaswamy, R., & Simhadri, H. V. (2019). DiskANN: Fast Accurate Billion-point Nearest Neighbor Search on a Single Node. *Advances in Neural Information Processing Systems (NeurIPS)*.

---

*Repository: [github.com/bahetiaditi/HNSW](https://github.com/bahetiaditi/HNSW)*