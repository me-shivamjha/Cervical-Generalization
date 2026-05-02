"""
visualize.py — All plots and visualisations for the paper.

This module handles three categories of visualisation:

  1. FEATURE SPACE (t-SNE / UMAP)
     These plots are the most powerful figures in your paper.
     They project the 2048-dimensional feature vectors learned by the
     backbone into 2D so we can SEE what the model has learned.

     Before DANN: you'll see points clustered by DATASET (Herlev all in one
     corner, SIPaKMeD in another) — visually proving domain shift.
     After DANN:  points cluster by CELL TYPE (all LSIL cells together
     regardless of which dataset they came from) — visually proving that
     DANN worked. This single figure tells the whole story of your paper.

  2. CONFUSION MATRICES
     Shows not just HOW OFTEN the model fails but WHAT it misclassifies as.
     The most interesting failures are clinically meaningful ones:
     e.g., HSIL misclassified as LSIL (under-diagnosis) is far more dangerous
     than NILM misclassified as LSIL (over-diagnosis triggers a retest, not harm).

  3. LEARNING CURVES
     Train/val loss and accuracy over epochs. Tells you whether the model
     is overfitting (train improves but val plateaus) and whether early
     stopping fired at the right time.

  4. CROSS-DATASET HEATMAP
     The 4×4 accuracy matrix as a coloured heatmap. This becomes
     Figure 1 of your paper — the dramatic visual that shows the
     22% accuracy collapse and motivates everything that follows.
"""

import os
import json
from typing import Dict, List, Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import torch
from torch.utils.data import DataLoader
from sklearn.manifold import TSNE

from config import (
    BETHESDA_CLASSES, DATASET_NAMES, FIGURES_DIR,
    TSNE_PERPLEXITY, TSNE_N_ITER, TSNE_SAMPLE_SIZE
)

# Use a clean, publication-ready style
plt.rcParams.update({
    "font.family":    "DejaVu Sans",
    "font.size":      11,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "figure.dpi":     150,
    "savefig.dpi":    300,   # high-res for journal submission
    "savefig.bbox":   "tight",
})

# Colour palettes — consistent across all plots
CLASS_COLORS   = {"NILM": "#2196F3", "LSIL": "#4CAF50", "HSIL": "#FF9800", "Carcinoma": "#F44336"}
DATASET_COLORS = {"herlev": "#9C27B0", "sipakmed": "#00BCD4", "cric": "#FF5722", "mendeley": "#607D8B"}


os.makedirs(FIGURES_DIR, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
#  1. FEATURE SPACE VISUALISATION (t-SNE)
# ─────────────────────────────────────────────────────────────────────────────

def extract_features(
    model: torch.nn.Module,
    loaders: Dict[str, DataLoader],
    device: torch.device,
    max_per_dataset: int = TSNE_SAMPLE_SIZE,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Extract backbone feature vectors from multiple dataset loaders.

    Returns three parallel arrays:
      - features:  (N, feature_dim) — the raw feature vectors
      - class_ids: (N,)             — Bethesda class index for each image
      - domain_ids:(N,)             — Dataset index for each image

    Having both class_ids and domain_ids lets us colour the t-SNE by
    either axis — revealing whether clustering is driven by biology (good)
    or by dataset artefacts (bad).
    """
    model.eval()
    all_features, all_classes, all_domains = [], [], []

    with torch.no_grad():
        for domain_idx, (dset_name, loader) in enumerate(loaders.items()):
            collected = 0
            for batch in loader:
                if collected >= max_per_dataset:
                    break

                images, labels = batch[0].to(device), batch[1]

                # get_features() calls only the backbone, not the classifier head
                if hasattr(model, "get_features"):
                    feats = model.get_features(images)
                else:
                    # Fallback: run full forward then strip classifier output
                    feats = model(images)

                feats = feats.cpu().numpy()
                all_features.append(feats)
                all_classes.extend(labels.numpy())
                all_domains.extend([domain_idx] * len(labels))

                collected += len(labels)

    features   = np.vstack(all_features)
    class_ids  = np.array(all_classes)
    domain_ids = np.array(all_domains)

    print(f"  Extracted {len(features)} feature vectors, dim={features.shape[1]}")
    return features, class_ids, domain_ids


def plot_tsne(
    features: np.ndarray,
    class_ids: np.ndarray,
    domain_ids: np.ndarray,
    title: str,
    filename: str,
    colour_by: str = "both",  # "class", "domain", or "both" (side-by-side)
):
    """
    Run t-SNE dimensionality reduction and plot the result.

    t-SNE works by:
      1. Computing pairwise similarities between all feature vectors in
         high-dimensional space (using Gaussian distributions).
      2. Computing pairwise similarities in 2D space (using t-distributions —
         hence the name).
      3. Minimising the KL-divergence between these two similarity distributions
         via gradient descent until the 2D positions reflect the high-D structure.

    The key parameter is perplexity — roughly, how many neighbours each point
    "pays attention to". 30 is the standard default for datasets of this size.

    Args:
        colour_by: "class" colours by cell type, "domain" colours by dataset,
                   "both" produces a side-by-side two-panel figure.
                   The "both" option is what goes in your paper — it lets the
                   reader see the same embedding from two perspectives at once.
    """
    print(f"  Running t-SNE (perplexity={TSNE_PERPLEXITY}, n_iter={TSNE_N_ITER})...")
    tsne = TSNE(
        n_components=2,
        perplexity=TSNE_PERPLEXITY,
        max_iter=TSNE_N_ITER,
        random_state=42,
        init="pca",           # PCA init is more stable than random init
        learning_rate="auto",
    )
    embedding = tsne.fit_transform(features)
    print(f"  t-SNE complete. Embedding shape: {embedding.shape}")

    if colour_by == "both":
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        _tsne_subplot(axes[0], embedding, class_ids,  CLASS_COLORS,   BETHESDA_CLASSES, "By cell type")
        _tsne_subplot(axes[1], embedding, domain_ids, DATASET_COLORS, DATASET_NAMES,    "By dataset")
        fig.suptitle(title, fontsize=14, fontweight="bold", y=1.01)
    else:
        fig, ax = plt.subplots(1, 1, figsize=(8, 7))
        colors = CLASS_COLORS if colour_by == "class" else DATASET_COLORS
        names  = BETHESDA_CLASSES if colour_by == "class" else DATASET_NAMES
        _tsne_subplot(ax, embedding, class_ids if colour_by == "class" else domain_ids,
                      colors, names, title)

    out_path = os.path.join(FIGURES_DIR, f"{filename}.png")
    plt.savefig(out_path)
    plt.close()
    print(f"  Saved t-SNE to: {out_path}")
    return out_path


def _tsne_subplot(ax, embedding, ids, color_map, label_names, title):
    """Helper to draw a single t-SNE subplot."""
    color_list = list(color_map.values()) if isinstance(color_map, dict) else color_map

    for idx, name in enumerate(label_names):
        mask = ids == idx
        if mask.sum() == 0:
            continue
        color = list(color_map.values())[idx] if isinstance(color_map, dict) else color_list[idx]
        ax.scatter(
            embedding[mask, 0], embedding[mask, 1],
            c=color, label=name, alpha=0.6, s=15, linewidths=0
        )

    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("t-SNE dim 1")
    ax.set_ylabel("t-SNE dim 2")
    ax.legend(markerscale=2, fontsize=9, loc="best")
    ax.set_xticks([])
    ax.set_yticks([])


# ─────────────────────────────────────────────────────────────────────────────
#  2. CONFUSION MATRIX
# ─────────────────────────────────────────────────────────────────────────────

def plot_confusion_matrix(
    cm: np.ndarray,
    title: str,
    filename: str,
    normalize: bool = True,
):
    """
    Plot a confusion matrix as a heatmap.

    We normalise by row (true label) so each cell shows the PROPORTION of
    images with that true label that were predicted as each class.
    This makes the diagonal represent per-class recall, which is more
    interpretable than raw counts when class sizes differ.

    The most important cells to look at:
      - HSIL row, LSIL column: Did we under-diagnose serious abnormalities?
      - Carcinoma row, any non-Carcinoma column: Did we miss cancers?
    These are the clinically dangerous failure modes.
    """
    cm_display = cm.astype(float)
    if normalize:
        row_sums = cm_display.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1   # avoid division by zero for absent classes
        cm_display = cm_display / row_sums

    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(
        cm_display,
        annot=True,
        fmt=".2f" if normalize else "d",
        cmap="Blues",
        xticklabels=BETHESDA_CLASSES,
        yticklabels=BETHESDA_CLASSES,
        vmin=0, vmax=1,
        linewidths=0.5,
        ax=ax
    )
    ax.set_xlabel("Predicted", fontweight="bold")
    ax.set_ylabel("True",      fontweight="bold")
    ax.set_title(title,        fontweight="bold")
    plt.xticks(rotation=30, ha="right")
    plt.yticks(rotation=0)

    out_path = os.path.join(FIGURES_DIR, f"{filename}.png")
    plt.savefig(out_path)
    plt.close()
    print(f"  Saved confusion matrix to: {out_path}")
    return out_path


# ─────────────────────────────────────────────────────────────────────────────
#  3. LEARNING CURVES
# ─────────────────────────────────────────────────────────────────────────────

def plot_learning_curves(history: Dict, experiment_name: str, filename: str):
    """
    Plot training and validation loss/accuracy over epochs.

    What to look for:
      - Large gap between train and val curves → overfitting (common on Herlev).
        Fix: add more dropout, increase weight decay, or use more augmentation.
      - Both curves still improving when training stops → underfitting.
        Fix: increase epochs or reduce regularisation.
      - Val loss increasing while train loss decreases → classic overfitting.
        The early stopping checkpoint should be at the val loss minimum.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    epochs = range(1, len(history["train_loss"]) + 1)

    # Loss plot
    ax1.plot(epochs, history["train_loss"], "b-o", markersize=3, label="Train loss")
    ax1.plot(epochs, history["val_loss"],   "r-o", markersize=3, label="Val loss")
    if "cell_loss" in history:   # DANN has component losses too
        ax1.plot(epochs, history["cell_loss"],   "g--", linewidth=1, label="Cell loss")
        ax1.plot(epochs, history["domain_loss"], "m--", linewidth=1, label="Domain loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title(f"{experiment_name} — Loss", fontweight="bold")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Accuracy plot
    if "train_acc" in history and "val_acc" in history:
        ax2.plot(epochs, history["train_acc"], "b-o", markersize=3, label="Train acc")
        ax2.plot(epochs, history["val_acc"],   "r-o", markersize=3, label="Val acc")
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("Accuracy")
        ax2.set_title(f"{experiment_name} — Accuracy", fontweight="bold")
        ax2.set_ylim(0, 1)
        ax2.legend()
        ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    out_path = os.path.join(FIGURES_DIR, f"{filename}.png")
    plt.savefig(out_path)
    plt.close()
    print(f"  Saved learning curves to: {out_path}")
    return out_path


# ─────────────────────────────────────────────────────────────────────────────
#  4. CROSS-DATASET ACCURACY HEATMAP
#  This is Figure 1 of your paper — the most important single figure.
# ─────────────────────────────────────────────────────────────────────────────

def plot_cross_dataset_heatmap(matrix: np.ndarray, title: str, filename: str):
    """
    Plot the 4×4 cross-dataset accuracy matrix as a heatmap.

    The diagonal (same dataset train/test) will be high (~90%+).
    The off-diagonal will be lower — sometimes dramatically so.
    The most important cell is [Herlev→SIPaKMeD] which should show ~72%
    in your baseline — the 22% drop that motivates the entire project.

    After applying your generalization techniques, this same cell should
    rise significantly, which is the central quantitative result of the paper.
    """
    # Mask NaN cells (experiments not yet run) so they appear grey
    mask = np.isnan(matrix)

    fig, ax = plt.subplots(figsize=(8, 7))
    sns.heatmap(
        matrix * 100,   # display as percentages
        annot=True,
        fmt=".1f",
        cmap="RdYlGn",   # Red (low) → Yellow → Green (high) — intuitive for accuracy
        vmin=50, vmax=100,
        xticklabels=[d.capitalize() for d in DATASET_NAMES],
        yticklabels=[d.capitalize() for d in DATASET_NAMES],
        linewidths=1,
        linecolor="white",
        mask=mask,
        ax=ax,
        cbar_kws={"label": "Accuracy (%)"},
    )
    ax.set_xlabel("Tested on",  fontweight="bold", labelpad=10)
    ax.set_ylabel("Trained on", fontweight="bold", labelpad=10)
    ax.set_title(title, fontweight="bold", pad=15)

    # Highlight the diagonal (within-dataset) with a different annotation colour
    for i in range(len(DATASET_NAMES)):
        if not np.isnan(matrix[i, i]):
            ax.add_patch(plt.Rectangle((i, i), 1, 1, fill=False,
                                       edgecolor="black", lw=2.5))

    plt.xticks(rotation=30, ha="right")
    plt.yticks(rotation=0)

    out_path = os.path.join(FIGURES_DIR, f"{filename}.png")
    plt.savefig(out_path)
    plt.close()
    print(f"  Saved cross-dataset heatmap to: {out_path}")
    return out_path


# ─────────────────────────────────────────────────────────────────────────────
#  5. TECHNIQUE COMPARISON BAR CHART
#  Shows all four techniques side-by-side on the key Herlev→SIPaKMeD metric.
#  This becomes your main results figure.
# ─────────────────────────────────────────────────────────────────────────────

def plot_technique_comparison(results: Dict[str, Dict], metric: str = "accuracy", filename: str = "technique_comparison"):
    """
    Bar chart comparing all generalization techniques on each evaluation protocol.

    Args:
        results: Dict of {technique_name: {dataset_name: results_dict}}
                 e.g. {"baseline": {"herlev_on_sipakmed": {...}, ...},
                        "dann":     {"herlev_on_sipakmed": {...}, ...}}
        metric:  Which metric to plot — "accuracy", "macro_f1", or "auroc"
    """
    techniques = list(results.keys())
    scenarios  = list(next(iter(results.values())).keys())

    x      = np.arange(len(scenarios))
    width  = 0.8 / len(techniques)
    colors = ["#2196F3", "#4CAF50", "#FF9800", "#9C27B0"]

    fig, ax = plt.subplots(figsize=(max(10, len(scenarios) * 2), 6))

    for i, tech in enumerate(techniques):
        vals = [results[tech].get(s, {}).get(metric, 0) for s in scenarios]
        offset = (i - len(techniques) / 2 + 0.5) * width
        bars = ax.bar(x + offset, vals, width * 0.9, label=tech.replace("_", " ").title(),
                      color=colors[i % len(colors)], alpha=0.85, edgecolor="white")

        # Add value labels on top of each bar
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.005,
                    f"{val*100:.1f}%" if metric != "auroc" else f"{val:.3f}",
                    ha="center", va="bottom", fontsize=8, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([s.replace("_", "→").replace("on", "") for s in scenarios],
                        rotation=30, ha="right")
    ax.set_ylabel(metric.replace("_", " ").title())
    ax.set_title(f"Technique Comparison — {metric.replace('_', ' ').title()}", fontweight="bold")
    ax.legend(loc="lower right")
    ax.set_ylim(0, 1.1)
    ax.axhline(y=0.7, color="red", linestyle="--", alpha=0.4, label="70% threshold")
    ax.grid(True, alpha=0.2, axis="y")

    plt.tight_layout()
    out_path = os.path.join(FIGURES_DIR, f"{filename}_{metric}.png")
    plt.savefig(out_path)
    plt.close()
    print(f"  Saved comparison chart to: {out_path}")
    return out_path
