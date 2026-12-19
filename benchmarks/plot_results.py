"""
Generate benchmark plots from filtered benchmark CSV results.

Produces three plots:
  1. Recall@10 vs p50 latency — one subplot per selectivity (2×3 grid)
     Shows the Pareto frontier for each strategy.

  2. Recall@10 vs selectivity at fixed parameters — the "regime
     characterization" plot showing where each strategy dominates.

  3. Summary bar chart — best recall per strategy per selectivity.

Usage:
    python benchmarks/plot_results.py
    python benchmarks/plot_results.py --csv results/filtered_n1000000.csv
"""

import argparse
import csv
import os
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import numpy as np


# --------------------------------------------------------------------------
# Data loading
# --------------------------------------------------------------------------

def load_results(csv_path):
    """Load benchmark results from CSV.

    Returns:
        List of dicts with keys: selectivity, strategy, parameter,
        param_value, recall, latency_p50_ms, latency_p95_ms, mean_latency_ms
    """
    rows = []
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            row["recall"] = float(row["recall"])
            row["latency_p50_ms"] = float(row["latency_p50_ms"])
            row["latency_p95_ms"] = float(row["latency_p95_ms"])
            row["mean_latency_ms"] = float(row["mean_latency_ms"])
            rows.append(row)
    return rows


def selectivity_sort_key(label):
    """Convert selectivity label to float for sorting."""
    return float(label.replace("%", "").replace("p", "."))


# --------------------------------------------------------------------------
# Plot 1: Recall vs Latency (Pareto curves)
# --------------------------------------------------------------------------

def plot_recall_vs_latency(rows, output_path):
    """Plot recall@10 vs p50 latency, one subplot per selectivity."""
    # Group by selectivity
    selectivities = sorted(
        set(r["selectivity"] for r in rows),
        key=selectivity_sort_key,
    )

    n_plots = len(selectivities)
    ncols = min(3, n_plots)
    nrows = (n_plots + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 5 * nrows),
                              squeeze=False)
    fig.suptitle("Recall@10 vs Query Latency by Selectivity",
                 fontsize=16, fontweight="bold", y=1.02)

    strategy_styles = {
        "pre_filter": {"color": "#2ecc71", "marker": "s", "label": "Pre-filter"},
        "post_filter": {"color": "#e74c3c", "marker": "^", "label": "Post-filter"},
        "predicate_aware": {"color": "#3498db", "marker": "o",
                            "label": "In-search filter"},
        "faiss_post_filter": {"color": "#e67e22", "marker": "D",
                              "label": "FAISS post-filter"},
    }

    for idx, sel in enumerate(selectivities):
        ax = axes[idx // ncols][idx % ncols]
        sel_rows = [r for r in rows if r["selectivity"] == sel]

        for strategy, style in strategy_styles.items():
            strat_rows = [r for r in sel_rows if r["strategy"] == strategy]
            if not strat_rows:
                continue

            latencies = [r["latency_p50_ms"] for r in strat_rows]
            recalls = [r["recall"] for r in strat_rows]

            # Sort by latency for clean line
            pairs = sorted(zip(latencies, recalls))
            latencies, recalls = zip(*pairs)

            ax.plot(latencies, recalls, marker=style["marker"],
                    color=style["color"], label=style["label"],
                    linewidth=2, markersize=7, alpha=0.85)

        ax.set_title(f"Selectivity = {sel}", fontsize=13, fontweight="bold")
        ax.set_xlabel("p50 Latency (ms)", fontsize=11)
        ax.set_ylabel("Recall@10", fontsize=11)
        ax.set_ylim(-0.05, 1.05)
        # Use log scale when latency range spans > 100x (low selectivities)
        lat_all = [r["latency_p50_ms"] for r in sel_rows]
        if lat_all and max(lat_all) / max(min(lat_all), 0.01) > 100:
            ax.set_xscale("log")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=9, loc="lower right")

    # Hide unused subplots
    for idx in range(n_plots, nrows * ncols):
        axes[idx // ncols][idx % ncols].set_visible(False)

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Plot 1 saved: {output_path}")


# --------------------------------------------------------------------------
# Plot 2: Regime characterization
# --------------------------------------------------------------------------

def plot_regime_characterization(rows, output_path):
    """Plot recall@10 vs selectivity at fixed parameters.

    For each strategy, picks one representative parameter setting:
      - Pre-filter: only one setting (exact)
      - Post-filter: oversample_factor=20
      - In-search filter: ef=64
      - FAISS post-filter: oversample_factor=20
    """
    selectivities = sorted(
        set(r["selectivity"] for r in rows),
        key=selectivity_sort_key,
    )
    sel_floats = [selectivity_sort_key(s) for s in selectivities]

    strategy_configs = {
        "pre_filter": {"param_value": "none", "color": "#2ecc71",
                       "marker": "s", "label": "Pre-filter (exact)"},
        "post_filter": {"param_value": "20", "color": "#e74c3c",
                        "marker": "^", "label": "Post-filter (osf=20)"},
        "predicate_aware": {"param_value": "64", "color": "#3498db",
                            "marker": "o", "label": "In-search filter (ef=64)"},
        "faiss_post_filter": {"param_value": "20", "color": "#e67e22",
                              "marker": "D",
                              "label": "FAISS post-filter (osf=20)"},
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))
    fig.suptitle("Regime Characterization: Where Each Strategy Wins",
                 fontsize=15, fontweight="bold")

    # Left plot: Recall vs selectivity
    for strategy, cfg in strategy_configs.items():
        recalls = []
        valid_sels = []
        for sel in selectivities:
            matching = [
                r for r in rows
                if r["selectivity"] == sel
                and r["strategy"] == strategy
                and r["param_value"] == cfg["param_value"]
            ]
            if matching:
                recalls.append(matching[0]["recall"])
                valid_sels.append(selectivity_sort_key(sel))

        if valid_sels:
            ax1.plot(valid_sels, recalls, marker=cfg["marker"],
                     color=cfg["color"], label=cfg["label"],
                     linewidth=2.5, markersize=9, alpha=0.85)

    ax1.set_xlabel("Selectivity (%)", fontsize=12)
    ax1.set_ylabel("Recall@10", fontsize=12)
    ax1.set_title("Recall vs Selectivity", fontsize=13)
    ax1.set_xscale("log")
    ax1.set_ylim(-0.05, 1.05)
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=10, loc="lower right")

    # Right plot: Latency vs selectivity
    for strategy, cfg in strategy_configs.items():
        latencies = []
        valid_sels = []
        for sel in selectivities:
            matching = [
                r for r in rows
                if r["selectivity"] == sel
                and r["strategy"] == strategy
                and r["param_value"] == cfg["param_value"]
            ]
            if matching:
                latencies.append(matching[0]["latency_p50_ms"])
                valid_sels.append(selectivity_sort_key(sel))

        if valid_sels:
            ax2.plot(valid_sels, latencies, marker=cfg["marker"],
                     color=cfg["color"], label=cfg["label"],
                     linewidth=2.5, markersize=9, alpha=0.85)

    ax2.set_xlabel("Selectivity (%)", fontsize=12)
    ax2.set_ylabel("p50 Latency (ms)", fontsize=12)
    ax2.set_title("Latency vs Selectivity", fontsize=13)
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.grid(True, alpha=0.3, which="both")
    ax2.legend(fontsize=10)

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Plot 2 saved: {output_path}")


# --------------------------------------------------------------------------
# Plot 3: Summary bar chart
# --------------------------------------------------------------------------

def plot_summary_bars(rows, output_path):
    """Bar chart: best recall per strategy at each selectivity."""
    selectivities = sorted(
        set(r["selectivity"] for r in rows),
        key=selectivity_sort_key,
    )

    strategies = ["pre_filter", "post_filter", "predicate_aware"]
    strategy_labels = {
        "pre_filter": "Pre-filter",
        "post_filter": "Post-filter (best)",
        "predicate_aware": "In-search (best)",
    }
    colors = {
        "pre_filter": "#2ecc71",
        "post_filter": "#e74c3c",
        "predicate_aware": "#3498db",
    }

    # For post-filter and in-search, take the best recall across params
    best_recalls = {s: [] for s in strategies}

    for sel in selectivities:
        for strat in strategies:
            strat_rows = [
                r for r in rows
                if r["selectivity"] == sel and r["strategy"] == strat
            ]
            if strat_rows:
                best = max(r["recall"] for r in strat_rows)
                best_recalls[strat].append(best)
            else:
                best_recalls[strat].append(0.0)

    x = np.arange(len(selectivities))
    width = 0.25

    fig, ax = plt.subplots(figsize=(12, 5.5))

    for i, strat in enumerate(strategies):
        bars = ax.bar(x + i * width, best_recalls[strat], width,
                      label=strategy_labels[strat], color=colors[strat],
                      alpha=0.85, edgecolor="white", linewidth=0.5)
        # Add value labels on bars
        for bar, val in zip(bars, best_recalls[strat]):
            if val > 0:
                # Use enough precision so near-1.0 values are distinguishable
                label = f"{val:.4f}" if val >= 0.995 else f"{val:.2f}"
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                        label, ha="center", va="bottom", fontsize=7,
                        fontweight="bold")

    ax.set_xlabel("Selectivity", fontsize=12)
    ax.set_ylabel("Best Recall@10", fontsize=12)
    ax.set_title("Best Recall@10 by Strategy and Selectivity",
                 fontsize=14, fontweight="bold")
    ax.set_xticks(x + width)
    ax.set_xticklabels(selectivities)
    ax.set_ylim(0, 1.15)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.2, axis="y")

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Plot 3 saved: {output_path}")


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def find_csv(results_dir):
    """Find the most recent filtered benchmark CSV."""
    candidates = [
        f for f in os.listdir(results_dir)
        if f.startswith("filtered_n") and f.endswith(".csv")
    ]
    if not candidates:
        return None
    # Prefer largest n (full dataset)
    candidates.sort(key=lambda f: int(f.split("_n")[1].split(".")[0]),
                    reverse=True)
    return os.path.join(results_dir, candidates[0])


def main():
    parser = argparse.ArgumentParser(description="Generate benchmark plots")
    parser.add_argument("--csv", type=str, default=None,
                        help="Path to filtered benchmark CSV")
    parser.add_argument("--results-dir", type=str, default="results",
                        help="Directory containing CSV and for saving plots")
    args = parser.parse_args()

    csv_path = args.csv
    if csv_path is None:
        csv_path = find_csv(args.results_dir)
        if csv_path is None:
            print("No benchmark CSV found in results/. "
                  "Run bench_filtered.py first.")
            sys.exit(1)

    print(f"Loading results from {csv_path}")
    rows = load_results(csv_path)
    print(f"  {len(rows)} data points loaded")

    selectivities = sorted(
        set(r["selectivity"] for r in rows),
        key=selectivity_sort_key,
    )
    strategies = set(r["strategy"] for r in rows)
    print(f"  Selectivities: {selectivities}")
    print(f"  Strategies: {strategies}")

    print("\nGenerating plots...")

    plot_recall_vs_latency(
        rows,
        os.path.join(args.results_dir, "recall_vs_latency.png"),
    )

    plot_regime_characterization(
        rows,
        os.path.join(args.results_dir, "regime_characterization.png"),
    )

    # Summary bar chart dropped: at high recall most bars read ~1.0,
    # making the chart uninformative.

    print("\nAll plots generated successfully!")


if __name__ == "__main__":
    main()