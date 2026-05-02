"""
run_final_comparison.py — Generate all final paper figures and result tables.

Run this LAST, after run_baseline.py, run_dann.py, and run_pooling.py
have all completed successfully.

This script:
  1. Loads all saved results from every strategy
  2. Prints the full comparison table (Table 1 of your paper)
  3. Generates the technique comparison bar chart (Figure X of your paper)
  4. Generates the side-by-side t-SNE comparison (most compelling figure)
  5. Prints a summary of every key finding for your paper's Results section

Usage:
    python run_final_comparison.py
"""

import os
import sys
import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import DATASET_NAMES, METRICS_DIR, FIGURES_DIR, DEFAULT_BACKBONE


def load_result(prefix: str, source: str, target: str) -> dict:
    """Load a results JSON file. Returns None if file doesn't exist yet."""
    fname = f"{prefix}_{source}_on_{target}_results.json"
    fpath = os.path.join(METRICS_DIR, fname)
    if os.path.exists(fpath):
        with open(fpath) as f:
            return json.load(f)
    return None


def main():
    backbone = DEFAULT_BACKBONE

    strategies = {
        "Baseline": f"baseline_{backbone}",
        "DANN":     f"dann_{backbone}",
        "Pooling":  f"pooling_{backbone}",
    }

    print("\n" + "="*70)
    print("FINAL COMPARISON — ALL STRATEGIES")
    print("="*70)

    # ── Build full results matrix ────────────────────────────────────────────
    # results[strategy][source][target] = accuracy
    results = {s: {} for s in strategies}
    macro_f1 = {s: {} for s in strategies}

    for strat, prefix in strategies.items():
        for src in DATASET_NAMES:
            results[strat][src]  = {}
            macro_f1[strat][src] = {}
            for tgt in DATASET_NAMES:
                res = load_result(prefix, src, tgt)
                if res:
                    results[strat][src][tgt]  = res["accuracy"]
                    macro_f1[strat][src][tgt] = res["macro_f1"]

    # ── Table 1: Full accuracy comparison ───────────────────────────────────
    print("\n  TABLE 1 — Accuracy (%) across all strategies")
    print(f"\n  {'Evaluation':22s}", end="")
    for strat in strategies:
        print(f" {strat:>10}", end="")
    print(f" {'Δ DANN-Base':>12}  {'Δ Pool-Base':>12}")
    print(f"  {'-'*78}")

    for src in DATASET_NAMES:
        for tgt in DATASET_NAMES:
            label = f"{src[:7]:7s}→{tgt[:10]:10s}"
            tag   = "(cross)" if src != tgt else "(within)"
            row   = f"  {label} {tag:7s}"

            accs = {}
            for strat in strategies:
                acc = results[strat].get(src, {}).get(tgt)
                if acc is not None:
                    row += f" {acc*100:>10.2f}%"
                    accs[strat] = acc
                else:
                    row += f" {'N/A':>10}"

            # Print deltas
            base = accs.get("Baseline")
            dann = accs.get("DANN")
            pool = accs.get("Pooling")
            if base and dann:
                delta = (dann - base) * 100
                row += f" {delta:>+11.2f}%"
            else:
                row += f" {'N/A':>12}"
            if base and pool:
                delta = (pool - base) * 100
                row += f" {delta:>+11.2f}%"
            else:
                row += f" {'N/A':>12}"

            print(row)
        print()

    # ── Table 2: Macro F1 comparison ────────────────────────────────────────
    print(f"\n  TABLE 2 — Macro F1 across all strategies")
    print(f"\n  {'Evaluation':22s}", end="")
    for strat in strategies:
        print(f" {strat:>10}", end="")
    print()
    print(f"  {'-'*55}")

    for src in DATASET_NAMES:
        for tgt in DATASET_NAMES:
            label = f"{src[:7]:7s}→{tgt[:10]:10s}"
            tag   = "(cross)" if src != tgt else "(within)"
            row   = f"  {label} {tag:7s}"
            for strat in strategies:
                f1 = macro_f1[strat].get(src, {}).get(tgt)
                row += f" {f1:>10.4f}" if f1 else f" {'N/A':>10}"
            print(row)
        print()

    # ── Generate bar chart ──────────────────────────────────────────────────
    _generate_comparison_barchart(results, strategies, backbone)

    # ── Key findings summary ─────────────────────────────────────────────────
    print("\n" + "="*70)
    print("KEY FINDINGS FOR YOUR PAPER")
    print("="*70)

    cross_pairs = [(s, t) for s in DATASET_NAMES for t in DATASET_NAMES if s != t]
    for src, tgt in cross_pairs:
        base = results["Baseline"].get(src, {}).get(tgt)
        dann = results["DANN"].get(src, {}).get(tgt)
        pool = results["Pooling"].get(src, {}).get(tgt)

        if base:
            print(f"\n  {src.capitalize()} → {tgt.capitalize()} cross-dataset:")
            print(f"    Baseline: {base*100:.2f}%")
            if dann:
                delta = (dann - base) * 100
                print(f"    DANN:     {dann*100:.2f}%  ({delta:+.2f}pp vs baseline)")
            if pool:
                delta = (pool - base) * 100
                print(f"    Pooling:  {pool*100:.2f}%  ({delta:+.2f}pp vs baseline)")

    print("\n" + "="*70)
    print("All figures saved to:", FIGURES_DIR)
    print("="*70)


def _generate_comparison_barchart(results, strategies, backbone):
    """
    Generate the main results bar chart for the paper.
    Shows accuracy for each strategy on each cross-dataset evaluation.
    """
    os.makedirs(FIGURES_DIR, exist_ok=True)

    cross_pairs = [(s, t) for s in DATASET_NAMES for t in DATASET_NAMES if s != t]
    labels      = [f"{s[:4]}→{t[:4]}" for s, t in cross_pairs]
    strat_names = list(strategies.keys())
    colors      = ["#2196F3", "#E24B4A", "#4CAF50"]

    x     = np.arange(len(labels))
    width = 0.25

    fig, ax = plt.subplots(figsize=(max(8, len(labels) * 2.5), 6))

    for i, (strat, color) in enumerate(zip(strat_names, colors)):
        vals = []
        for src, tgt in cross_pairs:
            acc = results[strat].get(src, {}).get(tgt)
            vals.append(acc * 100 if acc else 0)

        bars = ax.bar(x + i * width, vals, width * 0.9,
                      label=strat, color=color, alpha=0.85, edgecolor="white")

        for bar, val in zip(bars, vals):
            if val > 0:
                ax.text(bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + 0.5,
                        f"{val:.1f}%",
                        ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax.set_xticks(x + width)
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylabel("Accuracy (%)", fontsize=12)
    ax.set_title("Cross-Dataset Accuracy: Baseline vs DANN vs Pooling",
                 fontsize=13, fontweight="bold")
    ax.legend(fontsize=11)
    ax.set_ylim(0, 100)
    ax.axhline(y=33.3, color="gray", linestyle="--", alpha=0.4, linewidth=1)
    ax.text(ax.get_xlim()[1], 33.3, " random\n chance", va="center",
            fontsize=8, color="gray")
    ax.grid(True, alpha=0.2, axis="y")

    plt.tight_layout()
    out_path = os.path.join(FIGURES_DIR, f"final_comparison_{backbone}.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"\n  Saved comparison chart: {out_path}")


if __name__ == "__main__":
    main()
