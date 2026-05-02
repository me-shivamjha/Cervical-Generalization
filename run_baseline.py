"""
run_baseline.py — Phase 5: Establish the baseline cross-dataset matrix.

THIS IS THE FIRST SCRIPT YOU RUN after downloading all four datasets.

What this script does, step by step:
  1. Loads all four datasets with label harmonization and stain normalization.
  2. Trains a ResNet50 on EACH dataset separately (four training runs).
  3. Evaluates each trained model on ALL four dataset test sets.
  4. Builds and saves the 4×4 cross-dataset accuracy matrix.
  5. Generates all plots: learning curves, confusion matrices, and the heatmap.

Why this comes first:
  Before proposing any solution, you need to PROVE the problem exists in
  your specific experimental setup. Reviewers will ask: "Did you observe
  the same 22% drop reported in prior work?" This script generates that proof
  in your own experiments, using your own preprocessing pipeline. It also
  validates that your data loading and training code work correctly — if
  Herlev within-dataset accuracy matches published results (~95%), you know
  your pipeline is set up right.

Expected runtime: approximately 2-4 hours total on a GPU, or 8-12 hours on CPU.
Run on a GPU if at all possible. Google Colab (free tier) works fine for this.

Usage:
    python run_baseline.py
    python run_baseline.py --backbone swin_t     # use Swin Transformer instead
    python run_baseline.py --no_stain_norm       # ablation: no stain normalization
    python run_baseline.py --dataset herlev      # run only one dataset
"""

import argparse
import os
import sys

import torch

# Add project root to path so imports work regardless of where you run from
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import DATA_DIRS, DATASET_NAMES, DEFAULT_BACKBONE, FIGURES_DIR, METRICS_DIR
from dataset import CervicalDataset, make_dataloader, print_dataset_summary
from models import get_model, count_parameters
from trainer import train_baseline, load_best_checkpoint
from evaluate import within_dataset_eval, cross_dataset_eval, build_cross_dataset_matrix
from visualize import (
    plot_learning_curves, plot_confusion_matrix,
    plot_cross_dataset_heatmap, extract_features, plot_tsne
)
from preprocessing import fit_normalizer_from_path
import numpy as np


def parse_args():
    p = argparse.ArgumentParser(description="Run baseline cross-dataset experiments")
    p.add_argument("--backbone",      default=DEFAULT_BACKBONE,
                   choices=["resnet50", "efficientnet_b0", "swin_t", "swin_s"],
                   help="Which backbone architecture to use")
    p.add_argument("--no_stain_norm", action="store_true",
                   help="Disable stain normalization (for ablation study)")
    p.add_argument("--dataset",       default=None,
                   choices=DATASET_NAMES + [None],
                   help="Run only one dataset instead of all four")
    p.add_argument("--epochs",        type=int, default=None,
                   help="Override number of training epochs")
    return p.parse_args()


def main():
    args        = parse_args()
    backbone    = args.backbone
    stain_norm  = not args.no_stain_norm
    device      = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("\n" + "="*65)
    print("PHASE 5: BASELINE CROSS-DATASET EVALUATION")
    print("="*65)
    print(f"Backbone:         {backbone}")
    print(f"Stain normalization: {'ON' if stain_norm else 'OFF (ablation)'}")
    print(f"Device:           {device}")
    if not torch.cuda.is_available():
        print("  ⚠  No GPU detected. Training will be slow.")
        print("     Consider using Google Colab (free GPU) or Kaggle Notebooks.")

    # ── Step 1: Fit stain normalizer ────────────────────────────────────────
    if stain_norm:
        print("\nStep 1: Fitting stain normalizer...")
        fit_normalizer_from_path()
    else:
        print("\nStep 1: Skipping stain normalization (ablation mode)")

    # ── Step 2: Load all datasets ───────────────────────────────────────────
    print("\nStep 2: Loading datasets...")
    datasets_to_run = [args.dataset] if args.dataset else DATASET_NAMES

    all_datasets = {}
    for name in DATASET_NAMES:
        root = DATA_DIRS[name]
        all_datasets[name] = {
            "train": CervicalDataset(name, root, "train", apply_stain_norm=stain_norm),
            "val":   CervicalDataset(name, root, "val",   apply_stain_norm=stain_norm),
            "test":  CervicalDataset(name, root, "test",  apply_stain_norm=stain_norm),
        }

    # Print a summary table so you can immediately see class distributions
    train_datasets_for_summary = {n: all_datasets[n]["train"] for n in DATASET_NAMES}
    print_dataset_summary(train_datasets_for_summary)

    # ── Step 3: Create DataLoaders ──────────────────────────────────────────
    print("Step 3: Creating DataLoaders...")
    loaders = {}
    for name in DATASET_NAMES:
        loaders[name] = {
            "train": make_dataloader(all_datasets[name]["train"], shuffle=True),
            "val":   make_dataloader(all_datasets[name]["val"],   shuffle=False),
            "test":  make_dataloader(all_datasets[name]["test"],  shuffle=False),
        }

    # ── Step 4: Train one model per source dataset ──────────────────────────
    print("\nStep 4: Training baseline models...")
    trained_models = {}

    for source in datasets_to_run:
        print(f"\n{'─'*60}")
        print(f"  Training on: {source}")
        print(f"{'─'*60}")

        model = get_model("baseline", backbone_name=backbone)
        print(f"  Parameters: {count_parameters(model)}")

        # Get class weights from training data to handle imbalance
        class_weights = all_datasets[source]["train"].get_class_weights()

        exp_name = f"baseline_{backbone}_{source}"
        if not stain_norm:
            exp_name += "_no_stain"

        kwargs = {"num_epochs": args.epochs} if args.epochs else {}

        history = train_baseline(
            model,
            loaders[source]["train"],
            loaders[source]["val"],
            experiment_name=exp_name,
            class_weights=class_weights,
            **kwargs
        )

        # Plot learning curves immediately after training while history is fresh
        plot_learning_curves(history, exp_name, f"{exp_name}_curves")

        # Load best checkpoint for evaluation
        from config import CHECKPOINT_DIR
        checkpoint_path = os.path.join(CHECKPOINT_DIR, f"{exp_name}_best.pth")
        model = load_best_checkpoint(model, checkpoint_path)
        trained_models[source] = model

    # ── Step 5: Cross-dataset evaluation ────────────────────────────────────
    print("\nStep 5: Cross-dataset evaluation...")

    for source in datasets_to_run:
        model = trained_models[source].to(device)

        # Protocol 1: within-dataset
        exp_prefix = f"baseline_{backbone}"
        if not stain_norm:
            exp_prefix += "_no_stain"

        within_results = within_dataset_eval(
            model, loaders[source]["test"], source, exp_prefix
        )

        # Protocol 2: cross-dataset (test on all other datasets)
        target_loaders = {
            name: loaders[name]["test"]
            for name in DATASET_NAMES
            if name != source
        }
        cross_results = cross_dataset_eval(
            model, target_loaders, source, exp_prefix
        )

        # Plot confusion matrices for cross-dataset failures
        for target_name, res in cross_results.items():
            cm = np.array(res["confusion_matrix"])
            plot_confusion_matrix(
                cm,
                title=f"{source.capitalize()} → {target_name.capitalize()} ({backbone})",
                filename=f"{exp_prefix}_{source}_on_{target_name}_cm"
            )

    # ── Step 6: Build and plot the 4×4 matrix ───────────────────────────────
    if not args.dataset:   # only build full matrix if we ran all datasets
        print("\nStep 6: Building cross-dataset accuracy matrix...")
        matrix = build_cross_dataset_matrix()

        title = f"Cross-Dataset Accuracy Matrix — {backbone.upper()}"
        if not stain_norm:
            title += " (no stain norm)"

        plot_cross_dataset_heatmap(
            matrix,
            title=title,
            filename=f"cross_dataset_matrix_{backbone}{'_no_stain' if not stain_norm else ''}"
        )

    # ── Step 7: t-SNE feature space visualisation ───────────────────────────
    # Do this for Herlev→SIPaKMeD (the main domain shift pair)
    if "herlev" in trained_models and "sipakmed" in all_datasets:
        print("\nStep 7: t-SNE feature space visualisation (Herlev + SIPaKMeD)...")
        model = trained_models["herlev"].to(device)

        tsne_loaders = {
            "herlev":   loaders["herlev"]["test"],
            "sipakmed": loaders["sipakmed"]["test"],
        }
        features, class_ids, domain_ids = extract_features(model, tsne_loaders, device)

        plot_tsne(
            features, class_ids, domain_ids,
            title=f"Feature space: Baseline ResNet50 trained on Herlev",
            filename=f"tsne_baseline_{backbone}_herlev_sipakmed",
            colour_by="both"
        )

    print("\n" + "="*65)
    print("PHASE 5 COMPLETE")
    print(f"Results saved to: {METRICS_DIR}")
    print(f"Figures saved to: {FIGURES_DIR}")
    print("="*65)
    print("\nNext step: run run_dann.py for Phase 6 (DANN training)")


if __name__ == "__main__":
    main()
