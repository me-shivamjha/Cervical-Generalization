"""
run_pooling.py — Strategy B: Multi-source pooled training.

The simplest possible generalization strategy:
  Combine ALL training data from both datasets into one pool.
  Train a single ResNet50 on the combined data.
  Evaluate on each dataset's test set.

WHY THIS MATTERS:
Pooling is the "naive but strong" baseline for generalization.
Before claiming DANN is useful, you must show that simply adding
more diverse data doesn't already solve the problem on its own.

If pooling beats DANN → DANN's adversarial complexity is not
justified and the field should just use more data.

If DANN beats pooling → adversarial domain alignment adds genuine
value beyond just data diversity.

Either outcome is a publishable scientific finding.

Usage:
    python run_pooling.py
"""

import os
import sys
import json
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import DATA_DIRS, DATASET_NAMES, DEFAULT_BACKBONE, CHECKPOINT_DIR, METRICS_DIR, FIGURES_DIR
from dataset import CervicalDataset, MultiSourceDataset, make_dataloader
from models import get_model, count_parameters
from trainer import train_baseline, load_best_checkpoint
from evaluate import within_dataset_eval, cross_dataset_eval, build_cross_dataset_matrix
from visualize import plot_learning_curves, plot_confusion_matrix, extract_features, plot_tsne
from preprocessing import fit_normalizer_from_path


def main():
    backbone = DEFAULT_BACKBONE
    device   = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("\n" + "="*60)
    print("STRATEGY B: MULTI-SOURCE POOLED TRAINING")
    print("="*60)
    print(f"Backbone: {backbone}  |  Device: {device}")
    print("Combining ALL datasets into one training pool.")

    fit_normalizer_from_path()

    # ── Load all splits from all datasets ───────────────────────────────────
    print("\nLoading datasets...")
    all_datasets = {}
    for name in DATASET_NAMES:
        root = DATA_DIRS[name]
        all_datasets[name] = {
            "train": CervicalDataset(name, root, "train", apply_stain_norm=True),
            "val":   CervicalDataset(name, root, "val",   apply_stain_norm=True),
            "test":  CervicalDataset(name, root, "test",  apply_stain_norm=True),
        }

    # ── Create the pooled training and validation sets ──────────────────────
    # Pool all training data from all datasets together
    pooled_train = MultiSourceDataset([all_datasets[n]["train"] for n in DATASET_NAMES])
    pooled_val   = MultiSourceDataset([all_datasets[n]["val"]   for n in DATASET_NAMES])

    print(f"\nPooled training set: {len(pooled_train)} images from {len(DATASET_NAMES)} datasets")
    print(f"Pooled validation set: {len(pooled_val)} images")

    train_loader = make_dataloader(pooled_train, shuffle=True)
    val_loader   = make_dataloader(pooled_val,   shuffle=False)

    # ── Train one model on the combined pool ────────────────────────────────
    model      = get_model("baseline", backbone_name=backbone)
    print(f"\nModel parameters: {count_parameters(model)}")

    class_weights = pooled_train.get_class_weights()
    exp_name      = f"pooling_{backbone}"

    history = train_baseline(
        model,
        train_loader,
        val_loader,
        experiment_name=exp_name,
        class_weights=class_weights,
    )

    plot_learning_curves(history, exp_name, f"{exp_name}_curves")

    # ── Load best checkpoint and evaluate on every test set ─────────────────
    checkpoint_path = os.path.join(CHECKPOINT_DIR, f"{exp_name}_best.pth")
    model = load_best_checkpoint(model, checkpoint_path)
    model = model.to(device)

    print("\n" + "="*60)
    print("POOLING EVALUATION — tested on each dataset individually")
    print("="*60)

    test_loaders = {
        name: make_dataloader(all_datasets[name]["test"], shuffle=False)
        for name in DATASET_NAMES
    }

    all_results = {}
    for target_name, loader in test_loaders.items():
        print(f"\n  Testing on: {target_name}")
        from evaluate import evaluate_model
        results = evaluate_model(model, loader, device,
                                 f"pooling_{backbone}_on_{target_name}")
        all_results[target_name] = results

        from visualize import plot_confusion_matrix
        cm = np.array(results["confusion_matrix"])
        plot_confusion_matrix(
            cm,
            title=f"Pooling → {target_name.capitalize()}",
            filename=f"pooling_{backbone}_on_{target_name}_cm"
        )

    # ── t-SNE: does pooling produce better feature clustering than baseline? ─
    print("\nGenerating t-SNE for pooling model...")
    tsne_loaders = {name: test_loaders[name] for name in DATASET_NAMES}
    feats, classes, domains = extract_features(model, tsne_loaders, device)
    plot_tsne(feats, classes, domains,
              title=f"Feature space: Pooled ResNet50 (all datasets)",
              filename=f"tsne_pooling_{backbone}",
              colour_by="both")

    # ── Compare pooling vs baseline vs DANN ─────────────────────────────────
    print("\n" + "="*60)
    print("STRATEGY COMPARISON: Baseline vs DANN vs Pooling")
    print("="*60)
    _print_comparison_table(backbone)

    print("\n" + "="*60)
    print("STRATEGY B (POOLING) COMPLETE")
    print(f"Results: {METRICS_DIR}")
    print(f"Figures: {FIGURES_DIR}")
    print("="*60)


def _print_comparison_table(backbone: str):
    """
    Load all saved results and print a clean comparison table
    across all three strategies for every cross-dataset pair.
    """
    strategies = {
        "Baseline": f"baseline_{backbone}",
        "DANN":     f"dann_{backbone}",
        "Pooling":  f"pooling_{backbone}",
    }

    # All cross-dataset evaluation pairs
    pairs = [(src, tgt) for src in DATASET_NAMES for tgt in DATASET_NAMES]

    print(f"\n  {'Source→Target':20s} {'Baseline':>10} {'DANN':>10} {'Pooling':>10} {'Best':>10}")
    print(f"  {'-'*65}")

    for src, tgt in pairs:
        row = f"  {src[:6]:6s}→{tgt[:8]:8s}    "
        values = {}
        for strat_name, prefix in strategies.items():
            # Within-dataset uses different filename convention
            fname = f"{prefix}_{src}_on_{tgt}_results.json"
            fpath = os.path.join(METRICS_DIR, fname)
            if os.path.exists(fpath):
                with open(fpath) as f:
                    res = json.load(f)
                acc = res["accuracy"]
                values[strat_name] = acc
                row += f"{acc*100:>9.2f}%"
            else:
                row += f"{'N/A':>10}"
                values[strat_name] = None

        # Highlight the best strategy
        valid = {k: v for k, v in values.items() if v is not None}
        if valid:
            best = max(valid, key=valid.get)
            row += f"  {best:>10}"

        print(row)


if __name__ == "__main__":
    main()
