"""
config.py — Central configuration for the Cross-Dataset Generalization project.

Every hyperparameter, path, and constant lives here. Never hardcode values
in other files — always import from config. This makes experiments reproducible
and easy to change without hunting through 10 files.
"""

import os

# ─────────────────────────────────────────────
#  PATHS
# ─────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_DIRS = {
    # Folder names match EXACTLY what is on your disk (case-sensitive on Mac/Linux).
    # On Windows the case doesn't matter, but we match it anyway for clarity.
    "herlev":   os.path.join(BASE_DIR, "data", "Herlev"),
    "sipakmed": os.path.join(BASE_DIR, "data", "Sipmaked"),
    # Mendeley skipped — that version contains whole-slide images (2048x1536),
    # not individual cell crops. Will be added later if a cropped version is found.
    # CRIC skipped — download access issues. Can be added later.
}

RESULTS_DIR      = os.path.join(BASE_DIR, "results")
CHECKPOINT_DIR   = os.path.join(RESULTS_DIR, "checkpoints")
METRICS_DIR      = os.path.join(RESULTS_DIR, "metrics")
FIGURES_DIR      = os.path.join(RESULTS_DIR, "figures")
LAB_NOTES        = os.path.join(BASE_DIR, "lab_notes.md")

# ─────────────────────────────────────────────
#  BETHESDA LABEL SPACE
#  This is the universal label set all 4 datasets
#  are mapped into. See label_mapping.py for the
#  per-dataset mappings.
# ─────────────────────────────────────────────
BETHESDA_CLASSES = ["NILM", "LSIL", "HSIL", "Carcinoma"]
NUM_CLASSES      = len(BETHESDA_CLASSES)  # 4
CLASS_TO_IDX     = {c: i for i, c in enumerate(BETHESDA_CLASSES)}
IDX_TO_CLASS     = {i: c for c, i in CLASS_TO_IDX.items()}

# Dataset registry — currently 2 active datasets.
# Add "mendeley" or "cric" back here once those datasets are resolved.
DATASET_NAMES    = ["herlev", "sipakmed"]
DATASET_TO_IDX   = {d: i for i, d in enumerate(DATASET_NAMES)}
NUM_DOMAINS      = len(DATASET_NAMES)  # 2 — used by DANN domain classifier

# ─────────────────────────────────────────────
#  IMAGE PREPROCESSING
# ─────────────────────────────────────────────
IMAGE_SIZE     = 224   # Standard ImageNet input size; all images resized to this
STAIN_REFERENCE_PATH = os.path.join(DATA_DIRS["herlev"], "reference_cell.BMP")

# ImageNet normalization — required because we use ImageNet-pretrained backbones.
# The model expects inputs in the same distribution it was pretrained on.
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

# ─────────────────────────────────────────────
#  TRAINING HYPERPARAMETERS
# ─────────────────────────────────────────────
BATCH_SIZE     = 32
NUM_EPOCHS     = 100  # more epochs — cosine scheduler handles this gracefully
LEARNING_RATE  = 1e-4
WEIGHT_DECAY   = 1e-4   # L2 regularisation — helps with small datasets like Herlev
NUM_WORKERS    = 2      # DataLoader parallel workers (Reduced to 2 to prevent freezing)

# Early stopping — stop training if val loss doesn't improve for this many epochs.
# Critical for Herlev since the dataset is tiny and overfitting happens fast.
EARLY_STOPPING_PATIENCE = 30   # DANN needs more patience — val_acc is noisier than val_loss

# Learning rate scheduler — reduce LR when val loss plateaus
LR_SCHEDULER_PATIENCE = 5
LR_SCHEDULER_FACTOR   = 0.5

# ─────────────────────────────────────────────
#  CLASS IMBALANCE WEIGHTS
#  After label harmonization, Carcinoma will have
#  very few samples. These weights upweight rare
#  classes in the loss function so the model
#  doesn't just learn to always predict NILM.
#  Will be computed dynamically in dataset.py,
#  but defaults provided here.
# ─────────────────────────────────────────────
USE_CLASS_WEIGHTS = True

# ─────────────────────────────────────────────
#  DATA SPLITS
# ─────────────────────────────────────────────
TEST_SPLIT  = 0.20   # 20% of each dataset held out as fixed test set
VAL_SPLIT   = 0.20   # 20% for validation — matches published papers (60/20/20 split)
              # Larger val set = more stable loss = better early stopping
RANDOM_SEED = 42     # Fixed seed — reproducibility is non-negotiable in research

# ─────────────────────────────────────────────
#  BACKBONE OPTIONS
#  Both CNN and ViT backbones so we can run
#  the CNN vs. Swin Transformer comparison.
# ─────────────────────────────────────────────
BACKBONE_OPTIONS = {
    "resnet50":       {"pretrained": True, "feature_dim": 2048},
    "efficientnet_b0":{"pretrained": True, "feature_dim": 1280},
    "swin_t":         {"pretrained": True, "feature_dim": 768},   # Swin-Tiny Transformer
    "swin_s":         {"pretrained": True, "feature_dim": 768},   # Swin-Small Transformer
}
DEFAULT_BACKBONE = "resnet50"

# ─────────────────────────────────────────────
#  DANN-SPECIFIC HYPERPARAMETERS
# ─────────────────────────────────────────────
# Lambda controls the trade-off between cell classification loss and
# domain confusion loss. Start at 0 and anneal to LAMBDA_MAX over training.
# This is the standard Ganin et al. (2016) schedule.
DANN_LAMBDA_MAX   = 1.0
DANN_LAMBDA_GAMMA = 10.0   # Controls how quickly lambda ramps up

# ─────────────────────────────────────────────
#  EVALUATION
# ─────────────────────────────────────────────
# Metrics to compute in every evaluation run
EVAL_METRICS = ["accuracy", "macro_f1", "weighted_f1", "per_class_f1", "auroc"]

# Whether to save confusion matrix plots
SAVE_CONFUSION_MATRIX = True

# t-SNE visualisation — run after training to inspect feature space
TSNE_PERPLEXITY  = 30
TSNE_N_ITER      = 1000
TSNE_SAMPLE_SIZE = 500   # Max images to plot (full 16k takes too long)