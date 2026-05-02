"""
run_dann.py — Phase 6, Strategy C: Domain-Adversarial Neural Network training.

Run this AFTER run_baseline.py has completed. You need the baseline results
to exist so you can compare DANN's improvement against them.

What this script does:
  1. Loads all four datasets (same as baseline, with stain normalization).
  2. For each source dataset, trains a DANNClassifier using all other
     datasets as "target" domains (providing domain labels but no cell labels).
  3. Evaluates on all cross-dataset combinations.
  4. Compares results against the baseline to quantify improvement.
  5. Runs t-SNE BEFORE and AFTER DANN to visually show the domain shift
     being resolved — this is the most compelling figure in the paper.

The key hypothesis DANN tests:
  "If we explicitly train the backbone to learn features that are
   indistinguishable across datasets, will it generalise better?"

Expected answer based on the literature: Yes, by 5-15% on cross-dataset accuracy.
Your paper's contribution is measuring THIS EXACT NUMBER on cervical cytology
datasets for the first time.

Usage:
    python run_dann.py
    python run_dann.py --backbone swin_t
    python run_dann.py --source herlev --target sipakmed
"""

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import DATA_DIRS, DATASET_NAMES, DEFAULT_BACKBONE, CHECKPOINT_DIR, METRICS_DIR, FIGURES_DIR
from dataset import CervicalDataset, MultiSourceDataset, make_dataloader
from models import get_model, count_parameters
from trainer import train_dann, load_best_checkpoint
from evaluate import within_dataset_eval, cross_dataset_eval
from visualize import (
    plot_learning_curves, plot_confusion_matrix,
    extract_features, plot_tsne, plot_technique_comparison
)
from preprocessing import fit_normalizer_from_path
import json
import numpy as np


def parse_args():
    p = argparse.ArgumentParser(description="Run DANN cross-dataset generalization experiments")
    p.add_argument("--backbone", default=DEFAULT_BACKBONE,
                   choices=["resnet50", "efficientnet_b0", "swin_t", "swin_s"])
    p.add_argument("--source",   default=None, choices=DATASET_NAMES,
                   help="Run DANN only for this source dataset")
    p.add_argument("--target",   default=None, choices=DATASET_NAMES,
                   help="Use only this dataset as the target domain")
    p.add_argument("--epochs",   type=int, default=None)
    return p.parse_args()


def main():
    args     = parse_args()
    backbone = args.backbone
    device   = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("\n" + "="*65)
    print("PHASE 6 — STRATEGY C: DANN TRAINING")
    print("="*65)
    print(f"Backbone: {backbone}  |  Device: {device}")

    # ── Step 1: Fit stain normalizer ─────────────────────────────────────────
    fit_normalizer_from_path()

    # ── Step 2: Load all datasets WITH domain labels ─────────────────────────
    # For DANN, we need return_domain_label=True so each sample returns
    # (image, cell_label, domain_label). The domain label tells the domain
    # classifier which dataset each image came from.
    print("\nLoading datasets with domain labels...")
    all_datasets = {}
    for name in DATASET_NAMES:
        root = DATA_DIRS[name]
        all_datasets[name] = {
            "train": CervicalDataset(name, root, "train", return_domain_label=True),
            "val":   CervicalDataset(name, root, "val",   return_domain_label=True),
            "test":  CervicalDataset(name, root, "test",  return_domain_label=False),  # test without domain label
        }

    sources_to_run = [args.source] if args.source else DATASET_NAMES
    dann_results   = {}

    for source in sources_to_run:
        print(f"\n{'='*65}")
        print(f"DANN — Source domain: {source}")
        print(f"{'='*65}")

        # ── Build source and target loaders ──────────────────────────────────
        # Source loader: the dataset we want to classify. Has BOTH cell labels
        # and domain labels.
        source_loader = make_dataloader(all_datasets[source]["train"], shuffle=True)

        # Target loaders: the other datasets. We combine them into one loader
        # because DANN works best when it sees all target domains simultaneously.
        # The domain classifier needs to distinguish between all 4 datasets.
        target_datasets = [
            all_datasets[name]["train"]
            for name in DATASET_NAMES
            if name != source and (args.target is None or name == args.target)
        ]
        combined_targets = MultiSourceDataset(target_datasets)
        target_loader    = make_dataloader(combined_targets, shuffle=True)

        # Validation loader uses source val split (we evaluate cell classification
        # performance during training, not domain accuracy)
        val_loader = make_dataloader(all_datasets[source]["val"], shuffle=False)

        # ── Instantiate DANN model ────────────────────────────────────────────
        model = get_model("dann", backbone_name=backbone)
        print(f"Parameters: {count_parameters(model)}")

        # ── BEFORE training: capture t-SNE of baseline features ──────────────
        # We want to show the feature space BEFORE DANN to contrast with AFTER.
        # Load the pretrained baseline checkpoint for the same backbone if it exists.
        baseline_ckpt = os.path.join(CHECKPOINT_DIR, f"baseline_{backbone}_{source}_best.pth")
        if os.path.exists(baseline_ckpt) and source == "herlev":
            print(f"\nCapturing pre-DANN t-SNE from baseline checkpoint...")
            baseline_model = get_model("baseline", backbone_name=backbone).to(device)
            baseline_model = load_best_checkpoint(baseline_model, baseline_ckpt)

            tsne_loaders_before = {
                source: make_dataloader(all_datasets[source]["test"], shuffle=False),
                "sipakmed": make_dataloader(all_datasets["sipakmed"]["test"], shuffle=False),
            }
            feats, classes, domains = extract_features(baseline_model, tsne_loaders_before, device)
            plot_tsne(feats, classes, domains,
                      title=f"BEFORE DANN — {backbone} trained on {source}",
                      filename=f"tsne_BEFORE_dann_{backbone}_{source}",
                      colour_by="both")
            del baseline_model

        # ── Train DANN ────────────────────────────────────────────────────────
        class_weights = all_datasets[source]["train"].get_class_weights()
        exp_name      = f"dann_{backbone}_{source}"
        kwargs        = {"num_epochs": args.epochs} if args.epochs else {}

        history = train_dann(
            model,
            source_loader,
            target_loader,
            val_loader,
            experiment_name=exp_name,
            class_weights=class_weights,
            **kwargs
        )

        plot_learning_curves(history, exp_name, f"{exp_name}_curves")

        # ── Load best checkpoint and evaluate ────────────────────────────────
        checkpoint_path = os.path.join(CHECKPOINT_DIR, f"{exp_name}_best.pth")
        model = load_best_checkpoint(model, checkpoint_path).to(device)

        # Within-dataset eval (should be close to baseline)
        within_results = within_dataset_eval(model, 
            make_dataloader(all_datasets[source]["test"], shuffle=False),
            source, f"dann_{backbone}")

        # Cross-dataset eval (this is where we expect improvement)
        target_test_loaders = {
            name: make_dataloader(all_datasets[name]["test"], shuffle=False)
            for name in DATASET_NAMES if name != source
        }
        cross_results = cross_dataset_eval(model, target_test_loaders, source, f"dann_{backbone}")

        dann_results[source] = {
            "within": within_results,
            "cross":  cross_results,
        }

        # Plot confusion matrices for the key failure cases
        for target_name, res in cross_results.items():
            cm = np.array(res["confusion_matrix"])
            plot_confusion_matrix(
                cm,
                title=f"DANN: {source.capitalize()} → {target_name.capitalize()}",
                filename=f"dann_{backbone}_{source}_on_{target_name}_cm"
            )

        # ── AFTER training: capture t-SNE of DANN features ───────────────────
        if source == "herlev":
            print(f"\nCapturing post-DANN t-SNE...")
            tsne_loaders_after = {
                source: make_dataloader(all_datasets[source]["test"], shuffle=False),
                "sipakmed": make_dataloader(all_datasets["sipakmed"]["test"], shuffle=False),
            }
            feats, classes, domains = extract_features(model, tsne_loaders_after, device)
            plot_tsne(feats, classes, domains,
                      title=f"AFTER DANN — {backbone} trained on {source}",
                      filename=f"tsne_AFTER_dann_{backbone}_{source}",
                      colour_by="both")

    # ── Final comparison: DANN vs Baseline ───────────────────────────────────
    print("\nGenerating DANN vs Baseline comparison...")
    _compare_dann_vs_baseline(dann_results, backbone)

    print("\n" + "="*65)
    print("PHASE 6 DANN COMPLETE")
    print(f"Results in: {METRICS_DIR}")
    print(f"Figures in: {FIGURES_DIR}")
    print("="*65)
    print("\nNext: run run_pooling.py (Strategy B) then run_supcon.py (Strategy D)")


def _compare_dann_vs_baseline(dann_results: dict, backbone: str):
    """
    Load baseline results from disk and compare against DANN results.
    Print the accuracy improvement for each cross-dataset combination.
    """
    print("\n  Improvement over baseline (DANN − Baseline accuracy):")
    print(f"  {'Source→Target':25s} {'Baseline':>10} {'DANN':>10} {'Δ':>8}")
    print(f"  {'-'*55}")

    for source, res in dann_results.items():
        for target, dann_r in res["cross"].items():
            base_path = os.path.join(
                METRICS_DIR, f"baseline_{backbone}_{source}_on_{target}_results.json"
            )
            if os.path.exists(base_path):
                with open(base_path) as f:
                    base_r = json.load(f)
                delta = dann_r["accuracy"] - base_r["accuracy"]
                marker = "✓" if delta > 0 else "✗"
                print(f"  {source:10s}→{target:12s} "
                      f"{base_r['accuracy']:>10.4f} "
                      f"{dann_r['accuracy']:>10.4f} "
                      f"{delta:>+8.4f} {marker}")


if __name__ == "__main__":
    main()
