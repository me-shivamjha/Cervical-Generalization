"""
run_evaluation_only.py — Run evaluation using existing saved checkpoints.

Use this when training is already done and you just want to re-run the
evaluation (e.g. after fixing a bug in evaluate.py) without retraining.

It loads the saved checkpoints for each dataset and runs all evaluation
protocols directly — no training loop, no waiting.

Usage:
    python run_evaluation_only.py
"""

import os
import sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import DATA_DIRS, DATASET_NAMES, CHECKPOINT_DIR, FIGURES_DIR, METRICS_DIR
from dataset import CervicalDataset, make_dataloader, print_dataset_summary
from models import get_model
from trainer import load_best_checkpoint
from evaluate import (
    within_dataset_eval, cross_dataset_eval,
    build_cross_dataset_matrix
)
from visualize import plot_confusion_matrix, plot_cross_dataset_heatmap
from preprocessing import fit_normalizer_from_path


def main():
    backbone = "resnet50"
    device   = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("\n" + "="*60)
    print("EVALUATION ONLY — using existing checkpoints")
    print("="*60)
    print(f"Device: {device}")

    # Fit stain normalizer (needed for preprocessing during eval)
    fit_normalizer_from_path()

    # Load test datasets only — no train/val needed
    print("\nLoading test datasets...")
    test_loaders = {}
    for name in DATASET_NAMES:
        root = DATA_DIRS[name]
        test_ds = CervicalDataset(name, root, "test", apply_stain_norm=True)
        test_loaders[name] = make_dataloader(test_ds, shuffle=False,
                                             use_weighted_sampler=False)

    exp_prefix = f"baseline_{backbone}"

    # For each dataset, load its checkpoint and evaluate
    for source in DATASET_NAMES:
        checkpoint_path = os.path.join(
            CHECKPOINT_DIR, f"baseline_{backbone}_{source}_best.pth"
        )

        if not os.path.exists(checkpoint_path):
            print(f"\n⚠  No checkpoint found for {source} at {checkpoint_path}")
            print(f"   Run run_baseline.py first to train this model.")
            continue

        print(f"\n{'='*60}")
        print(f"Evaluating model trained on: {source}")
        print(f"{'='*60}")

        # Load model from checkpoint — no training
        model = get_model("baseline", backbone_name=backbone)
        model = load_best_checkpoint(model, checkpoint_path)
        model = model.to(device)

        # Protocol 1: within-dataset
        within_dataset_eval(
            model, test_loaders[source], source, exp_prefix
        )

        # Protocol 2: cross-dataset
        target_loaders = {
            name: test_loaders[name]
            for name in DATASET_NAMES if name != source
        }
        cross_results = cross_dataset_eval(
            model, target_loaders, source, exp_prefix
        )

        # Confusion matrices
        for target_name, res in cross_results.items():
            cm = np.array(res["confusion_matrix"])
            plot_confusion_matrix(
                cm,
                title=f"{source.capitalize()} → {target_name.capitalize()}",
                filename=f"{exp_prefix}_{source}_on_{target_name}_cm"
            )

    # Build the full cross-dataset accuracy heatmap
    print("\nBuilding cross-dataset accuracy matrix...")
    matrix = build_cross_dataset_matrix()
    plot_cross_dataset_heatmap(
        matrix,
        title=f"Cross-Dataset Accuracy Matrix — {backbone.upper()} (Baseline)",
        filename=f"cross_dataset_matrix_{backbone}"
    )

    print("\n" + "="*60)
    print("EVALUATION COMPLETE")
    print(f"Metrics saved to: {METRICS_DIR}")
    print(f"Figures saved to: {FIGURES_DIR}")
    print("="*60)


if __name__ == "__main__":
    main()
