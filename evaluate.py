"""
evaluate.py — Cross-dataset evaluation engine.

This is the scientific heart of the project. Everything else in the codebase
exists to support what happens in this file: rigorously measuring how well
a model trained on one dataset performs on others.

THREE EVALUATION PROTOCOLS are implemented here:

  1. within_dataset_eval()
     Train on Herlev, test on Herlev. This is what every prior paper reports.
     You include it to confirm your baseline matches published results (~95%),
     which establishes that your experimental setup is correct.

  2. cross_dataset_eval()
     Train on Dataset A, test on Dataset B (no fine-tuning on B whatsoever).
     This is the core measurement — it directly quantifies the domain shift.
     Run this for all 4×4 combinations to produce your cross-dataset matrix.

  3. leave_one_out_eval()
     Train on three datasets, test on the fourth. Do this for all four
     "left-out" combinations. This is the fairest measure of generalization
     because the model has seen diverse data, just not from the test domain.

WHY THESE THREE TOGETHER?
Each protocol tells a different story:
  - Protocol 1 tells you: "How good is your model in an ideal controlled setting?"
  - Protocol 2 tells you: "How bad is the domain shift problem specifically?"
  - Protocol 3 tells you: "Does your solution actually work in practice?"

A paper that only reports Protocol 1 (most papers) is telling a fraction of
the truth. Reporting all three is what makes this work novel and credible.
"""

import os
import json
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score, f1_score, classification_report,
    confusion_matrix, roc_auc_score
)
from sklearn.preprocessing import label_binarize

from config import (
    BETHESDA_CLASSES, NUM_CLASSES, METRICS_DIR, FIGURES_DIR,
    CHECKPOINT_DIR, DATA_DIRS
)
from models import BaselineClassifier, DANNClassifier
from trainer import load_best_checkpoint, to_device


# ─────────────────────────────────────────────────────────────────────────────
#  CORE EVALUATOR
#  A single function that evaluates any model on any DataLoader and returns
#  a rich dictionary of metrics. Called by all three protocols below.
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    experiment_name: str = "eval",
    save_results: bool = True,
) -> Dict:
    """
    Evaluate a model on a DataLoader and compute a comprehensive set of metrics.

    What gets computed and why:
      - Accuracy:         The standard metric everyone reports. Easy to read,
                          but hides per-class failures.
      - Macro F1:         Treats each class equally regardless of size.
                          Critical here because Carcinoma has very few samples
                          but is clinically the most important class to detect.
      - Weighted F1:      Weighs each class by its support (number of samples).
                          A more optimistic view that accounts for class frequency.
      - Per-class F1:     Individual F1 for each Bethesda class. The most
                          informative metric for understanding WHERE the model fails.
      - AUROC:            Area under the ROC curve, computed macro-averaged.
                          Measures how well the model discriminates between classes
                          at any threshold — useful because it's threshold-independent.
      - Confusion matrix: The full N×N prediction table. Tells you not just HOW
                          OFTEN the model fails but WHAT it misclassifies as.

    Returns a dictionary with all metrics, ready to be saved to JSON.
    """
    model.eval()
    all_preds, all_targets, all_probs = [], [], []

    with torch.no_grad():
        for batch in loader:
            images, labels = to_device(batch[:2], device)

            # Handle both model types — DANN's predict() returns only cell logits
            if isinstance(model, DANNClassifier):
                logits = model.predict(images)
            else:
                logits = model(images)

            probs  = torch.softmax(logits, dim=1)
            preds  = logits.argmax(dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    all_preds   = np.array(all_preds)
    all_targets = np.array(all_targets)
    all_probs   = np.array(all_probs)

    # ── Accuracy ────────────────────────────────────────────────────────────
    accuracy = accuracy_score(all_targets, all_preds)

    # ── F1 scores ───────────────────────────────────────────────────────────
    # Must pass labels= so f1_score always returns exactly NUM_CLASSES values.
    # Without this, SIPaKMeD (3 classes, no Carcinoma) returns only 3 values
    # and per_class_f1[3] raises IndexError.
    all_label_indices = list(range(NUM_CLASSES))
    macro_f1    = f1_score(all_targets, all_preds, average="macro",
                           labels=all_label_indices, zero_division=0)
    weighted_f1 = f1_score(all_targets, all_preds, average="weighted",
                           labels=all_label_indices, zero_division=0)
    per_class_f1 = f1_score(all_targets, all_preds, average=None,
                            labels=all_label_indices, zero_division=0).tolist()
    # Safety pad — ensure exactly NUM_CLASSES values
    while len(per_class_f1) < NUM_CLASSES:
        per_class_f1.append(0.0)

    # ── AUROC ────────────────────────────────────────────────────────────────
    # For multi-class AUROC we binarize targets (one-vs-rest) then average.
    # If a class is absent from the test set, AUROC for that class is undefined
    # and we handle it gracefully.
    try:
        targets_bin = label_binarize(all_targets, classes=list(range(NUM_CLASSES)))
        auroc = roc_auc_score(targets_bin, all_probs, average="macro", multi_class="ovr")
    except ValueError:
        auroc = None   # Can happen if a class is entirely absent from test set

    # ── Confusion matrix ────────────────────────────────────────────────────
    cm = confusion_matrix(all_targets, all_preds, labels=list(range(NUM_CLASSES)))

    # Classification report — must pass labels= explicitly because some datasets
    # (e.g. SIPaKMeD) have no Carcinoma images, meaning only 3 classes appear
    # in all_targets. Without labels=, scikit-learn sees 3 classes in data but
    # 4 names in target_names and raises ValueError. Passing all 4 class indices
    # forces it to always report all classes, showing 0 for absent ones.
    report = classification_report(
        all_targets, all_preds,
        labels=list(range(NUM_CLASSES)),
        target_names=BETHESDA_CLASSES,
        zero_division=0
    )

    results = {
        "experiment":   experiment_name,
        "n_samples":    len(all_targets),
        "accuracy":     round(float(accuracy),     4),
        "macro_f1":     round(float(macro_f1),     4),
        "weighted_f1":  round(float(weighted_f1),  4),
        "per_class_f1": {
            cls: round(float(per_class_f1[i]), 4)
            for i, cls in enumerate(BETHESDA_CLASSES)
        },
        "auroc":             round(float(auroc), 4) if auroc is not None else None,
        "confusion_matrix":  cm.tolist(),
        "classification_report": report,
        "class_distribution": {
            cls: int(np.sum(all_targets == i))
            for i, cls in enumerate(BETHESDA_CLASSES)
        },
    }

    # Print a clean summary to console
    print(f"\n  Results for: {experiment_name}")
    print(f"  {'Accuracy':15s}: {accuracy:.4f}  ({accuracy*100:.2f}%)")
    print(f"  {'Macro F1':15s}: {macro_f1:.4f}")
    print(f"  {'AUROC':15s}: {auroc:.4f}" if auroc else "  AUROC: N/A")
    print(f"  Per-class F1:")
    for cls, f1 in results["per_class_f1"].items():
        bar = "█" * int(f1 * 20)
        print(f"    {cls:12s} {f1:.4f}  {bar}")
    print(f"\n{report}")

    # Save to disk
    if save_results:
        os.makedirs(METRICS_DIR, exist_ok=True)
        out_path = os.path.join(METRICS_DIR, f"{experiment_name}_results.json")
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"  Saved to: {out_path}")

    return results


# ─────────────────────────────────────────────────────────────────────────────
#  PROTOCOL 1: Within-Dataset Evaluation
# ─────────────────────────────────────────────────────────────────────────────

def within_dataset_eval(
    model: nn.Module,
    test_loader: DataLoader,
    dataset_name: str,
    experiment_prefix: str = "baseline",
) -> Dict:
    """
    Evaluate a model on the test set from the SAME dataset it was trained on.
    This is your "upper bound" — the best performance you can expect.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model  = model.to(device)

    exp_name = f"{experiment_prefix}_{dataset_name}_on_{dataset_name}"
    print(f"\n{'─'*60}")
    print(f"PROTOCOL 1 (Within-dataset): {exp_name}")
    print(f"{'─'*60}")
    return evaluate_model(model, test_loader, device, exp_name)


# ─────────────────────────────────────────────────────────────────────────────
#  PROTOCOL 2: Cross-Dataset Evaluation (the core measurement)
# ─────────────────────────────────────────────────────────────────────────────

def cross_dataset_eval(
    model: nn.Module,
    target_test_loaders: Dict[str, DataLoader],
    source_dataset_name: str,
    experiment_prefix: str = "baseline",
) -> Dict[str, Dict]:
    """
    Evaluate a model trained on source_dataset_name on every other dataset's
    test loader. This is what reveals the domain shift problem.

    Args:
        model:                 Trained model (with best checkpoint already loaded)
        target_test_loaders:   Dict mapping dataset_name → test DataLoader
                               for every dataset EXCEPT the training source
        source_dataset_name:   Name of the dataset the model was trained on
        experiment_prefix:     "baseline", "stain_norm", "dann", "pooling", etc.

    Returns:
        Dict mapping target_dataset_name → results dictionary.
        All results are also saved to disk.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model  = model.to(device)

    all_results = {}
    print(f"\n{'='*60}")
    print(f"PROTOCOL 2 (Cross-dataset): trained on {source_dataset_name}")
    print(f"{'='*60}")

    for target_name, loader in target_test_loaders.items():
        if target_name == source_dataset_name:
            continue   # skip self — that's Protocol 1

        exp_name = f"{experiment_prefix}_{source_dataset_name}_on_{target_name}"
        print(f"\n  → Testing on: {target_name}")
        results = evaluate_model(model, loader, device, exp_name)
        all_results[target_name] = results

    # Print a compact summary table
    print(f"\n  Cross-dataset summary (trained on {source_dataset_name}):")
    print(f"  {'Target':15s} {'Accuracy':>10} {'Macro F1':>10} {'AUROC':>10}")
    print(f"  {'-'*50}")
    for target, res in all_results.items():
        auroc_str = f"{res['auroc']:.4f}" if res['auroc'] else "  N/A  "
        print(f"  {target:15s} {res['accuracy']:>10.4f} {res['macro_f1']:>10.4f} {auroc_str:>10}")

    return all_results


# ─────────────────────────────────────────────────────────────────────────────
#  PROTOCOL 3: Leave-One-Dataset-Out Evaluation
# ─────────────────────────────────────────────────────────────────────────────

def leave_one_out_eval(
    model_builder,              # callable: () → nn.Module (fresh model)
    train_fn,                   # callable: (model, train_loader, val_loader, name) → history
    all_datasets: Dict,         # dict of dataset_name → CervicalDataset instances
    make_loader_fn,             # callable: (dataset) → DataLoader
    experiment_prefix: str = "lodo",
) -> Dict[str, Dict]:
    """
    Leave-One-Dataset-Out (LODO) evaluation.

    For each dataset D in {Herlev, SIPaKMeD, CRIC, Mendeley}:
        1. Train on the other three datasets (combined)
        2. Evaluate on D's test split
        3. Record results

    This is the gold-standard generalization test because:
      - The model has seen diverse data (three different labs, staining methods, etc.)
      - But has NEVER seen anything from the test domain
      - So any performance above chance is genuine generalization ability

    The results tell you: "If a new hospital deploys this model without
    any local fine-tuning, how well will it perform?"

    Args:
        model_builder:    Function that returns a fresh, untrained model instance.
                          Called fresh for each fold so there's no weight leakage.
        train_fn:         The training function to use (train_baseline or train_dann).
        all_datasets:     Dict of {dataset_name: {"train": CervicalDataset,
                                                   "val":   CervicalDataset,
                                                   "test":  CervicalDataset}}
        make_loader_fn:   Function to create DataLoader from a dataset.
        experiment_prefix: String prefix for saved files.
    """
    from dataset import MultiSourceDataset  # avoid circular import at module level

    lodo_results = {}
    dataset_names = list(all_datasets.keys())

    print(f"\n{'='*60}")
    print(f"PROTOCOL 3: Leave-One-Dataset-Out Evaluation")
    print(f"{'='*60}")

    for left_out in dataset_names:
        print(f"\n  ── Fold: leaving out {left_out} ──")

        # Combine all training splits EXCEPT the left-out dataset
        source_train_datasets = [
            all_datasets[name]["train"]
            for name in dataset_names
            if name != left_out
        ]
        source_val_datasets = [
            all_datasets[name]["val"]
            for name in dataset_names
            if name != left_out
        ]

        combined_train = MultiSourceDataset(source_train_datasets)
        combined_val   = MultiSourceDataset(source_val_datasets)

        train_loader = make_loader_fn(combined_train)
        val_loader   = make_loader_fn(combined_val)

        # Train a fresh model on the combined source data
        model        = model_builder()
        exp_name     = f"{experiment_prefix}_leave_out_{left_out}"
        train_fn(model, train_loader, val_loader, exp_name)

        # Load best checkpoint and evaluate on the left-out test set
        checkpoint = os.path.join(CHECKPOINT_DIR, f"{exp_name}_best.pth")
        model       = load_best_checkpoint(model, checkpoint)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        test_loader = make_loader_fn(all_datasets[left_out]["test"])
        results = evaluate_model(model, test_loader, device, exp_name)
        lodo_results[left_out] = results

    # Final summary table
    print(f"\n  LODO Summary ({experiment_prefix}):")
    print(f"  {'Left-out':15s} {'Accuracy':>10} {'Macro F1':>10} {'AUROC':>10}")
    print(f"  {'-'*50}")
    for name, res in lodo_results.items():
        auroc_str = f"{res['auroc']:.4f}" if res['auroc'] else "  N/A  "
        print(f"  {name:15s} {res['accuracy']:>10.4f} {res['macro_f1']:>10.4f} {auroc_str:>10}")

    avg_acc = np.mean([r["accuracy"] for r in lodo_results.values()])
    avg_f1  = np.mean([r["macro_f1"] for r in lodo_results.values()])
    print(f"  {'AVERAGE':15s} {avg_acc:>10.4f} {avg_f1:>10.4f}")

    # Save combined LODO results
    os.makedirs(METRICS_DIR, exist_ok=True)
    with open(os.path.join(METRICS_DIR, f"{experiment_prefix}_lodo_results.json"), "w") as f:
        json.dump(lodo_results, f, indent=2)

    return lodo_results


# ─────────────────────────────────────────────────────────────────────────────
#  CROSS-DATASET MATRIX BUILDER
#  Builds the full 4×4 accuracy matrix for all train→test combinations.
#  This is Figure 1 of your paper — the one that visually proves the problem.
# ─────────────────────────────────────────────────────────────────────────────

def build_cross_dataset_matrix(results_dir: str = METRICS_DIR) -> np.ndarray:
    """
    Scan the results directory and assemble the 4×4 cross-dataset accuracy matrix.
    Rows = trained on, Columns = tested on. Diagonal = within-dataset.

    Call this AFTER running cross_dataset_eval for all four source datasets.
    The resulting matrix is the primary evidence for your paper's motivation section.
    """
    from config import DATASET_NAMES
    n = len(DATASET_NAMES)
    matrix = np.full((n, n), np.nan)

    for i, source in enumerate(DATASET_NAMES):
        for j, target in enumerate(DATASET_NAMES):
            fname = f"baseline_resnet50_{source}_on_{target}_results.json"
            fpath = os.path.join(results_dir, fname)
            if os.path.exists(fpath):
                with open(fpath) as f:
                    res = json.load(f)
                matrix[i, j] = res["accuracy"]

    print("\nCross-Dataset Accuracy Matrix (rows=trained on, cols=tested on):")
    print(f"{'':15s}" + "".join(f"{d:>12}" for d in DATASET_NAMES))
    for i, source in enumerate(DATASET_NAMES):
        row_str = f"{source:15s}"
        for j in range(n):
            val = matrix[i, j]
            row_str += f"{val*100:>11.2f}%" if not np.isnan(val) else f"{'N/A':>12}"
        print(row_str)

    return matrix
