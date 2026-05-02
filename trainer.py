"""
trainer.py — Training engine for both Baseline and DANN models.

This is the engine room of the project. It handles the full training loop,
validation, early stopping, checkpointing, and logging.

Two training modes are supported:
  1. train_baseline() — Standard supervised training for the BaselineClassifier.
                        Used in Phase 5 (Baseline) and Phase 6 Strategy B (Pooling).
  2. train_dann()     — Domain-adversarial training for the DANNClassifier.
                        Used in Phase 6 Strategy C (DANN).

WHY SEPARATE FUNCTIONS?
The DANN loop is meaningfully different from baseline training:
  - It receives TWO dataloaders (source and target domains)
  - It computes TWO losses (cell + domain) and combines them
  - It updates the GRL alpha every iteration, not just every epoch
Merging these two loops into one would create an unreadable if-else mess.
Clean separation makes both easier to understand and debug.
"""

import os
import time
import json
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score, classification_report

from config import (
    NUM_EPOCHS, LEARNING_RATE, WEIGHT_DECAY, EARLY_STOPPING_PATIENCE,
    LR_SCHEDULER_PATIENCE, LR_SCHEDULER_FACTOR, CHECKPOINT_DIR,
    METRICS_DIR, BETHESDA_CLASSES, USE_CLASS_WEIGHTS
)
from models import BaselineClassifier, DANNClassifier, compute_dann_alpha


# ─────────────────────────────────────────────────────────────────────────────
#  HELPER: move batch to device cleanly
# ─────────────────────────────────────────────────────────────────────────────

def to_device(batch, device):
    """Move a batch (tuple of tensors) to the target device."""
    if isinstance(batch, (list, tuple)):
        return [b.to(device) if isinstance(b, torch.Tensor) else b for b in batch]
    return batch.to(device)


# ─────────────────────────────────────────────────────────────────────────────
#  BASELINE TRAINER
# ─────────────────────────────────────────────────────────────────────────────

def train_baseline(
    model: BaselineClassifier,
    train_loader: DataLoader,
    val_loader: DataLoader,
    experiment_name: str,
    class_weights: Optional[torch.Tensor] = None,
    num_epochs: int = NUM_EPOCHS,
    learning_rate: float = LEARNING_RATE,
) -> Dict:
    """
    Standard supervised training loop.

    Args:
        model:            BaselineClassifier instance
        train_loader:     DataLoader for training split
        val_loader:       DataLoader for validation split
        experiment_name:  Used for checkpoint and log filenames (e.g. "herlev_resnet50")
        class_weights:    Optional tensor of per-class weights for cross-entropy loss.
                          Pass dataset.get_class_weights() to handle class imbalance.
        num_epochs:       How many epochs to train for (with early stopping)
        learning_rate:    Initial learning rate

    Returns:
        Dictionary with training history (losses, accuracies per epoch)
        and the path to the best checkpoint.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*60}")
    print(f"Training: {experiment_name}")
    print(f"Device: {device}  |  Epochs: {num_epochs}  |  LR: {learning_rate}")
    print(f"{'='*60}")

    model = model.to(device)

    # ── LAYER FREEZING (two-stage fine-tuning) ───────────────────────────────
    # Published papers achieving 90%+ on Herlev use gradual unfreezing.
    # Stage 1 (epochs 1-10): freeze backbone, only train the classifier head.
    #   This lets the randomly initialised head stabilise before the backbone
    #   weights start moving — prevents the head from destroying pretrained features.
    # Stage 2 (epoch 11+): unfreeze last 2 residual blocks + head.
    #   Fine-tunes the high-level features while keeping low-level edge/texture
    #   detectors frozen (they transfer well from ImageNet to any image domain).
    # This strategy consistently adds 5-8% accuracy on small datasets.
    def freeze_backbone(model, unfreeze_last_n_layers=0):
        """Freeze all backbone layers except the last n."""
        backbone_params = list(model.backbone.parameters())
        total = len(backbone_params)
        for i, param in enumerate(backbone_params):
            param.requires_grad = (i >= total - unfreeze_last_n_layers)
        # Classifier head always trainable
        for param in model.classifier.parameters():
            param.requires_grad = True

    # Stage 1: freeze entire backbone, train head only
    freeze_backbone(model, unfreeze_last_n_layers=0)
    frozen_params  = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Stage 1 — Backbone frozen. Trainable: {trainable_params:,} / Frozen: {frozen_params:,}")

    UNFREEZE_EPOCH = 10  # switch to Stage 2 after this epoch

    # Loss function
    if class_weights is not None and USE_CLASS_WEIGHTS:
        criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
        print(f"Using class weights: {class_weights.numpy().round(3)}")
    else:
        criterion = nn.CrossEntropyLoss()

    # Optimizer — only pass parameters that require grad (the head initially)
    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=learning_rate * 10,  # higher LR for head-only stage
        weight_decay=WEIGHT_DECAY
    )

    # Cosine Annealing scheduler — smoothly decays LR from initial value to
    # near-zero over num_epochs. Works much better than ReduceLROnPlateau on
    # small datasets because it doesn't depend on noisy validation loss signals.
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=num_epochs,
        eta_min=1e-6
    )

    # Tracking
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_loss = 0.0   # now tracks best val_acc (higher = better)
    best_epoch    = 0
    patience_counter = 0

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    checkpoint_path = os.path.join(CHECKPOINT_DIR, f"{experiment_name}_best.pth")

    for epoch in range(1, num_epochs + 1):
        epoch_start = time.time()

        # ── STAGE 2: UNFREEZE last 2 residual blocks at epoch 11 ────────────
        if epoch == UNFREEZE_EPOCH + 1:
            freeze_backbone(model, unfreeze_last_n_layers=60)  # ~last 2 blocks
            # Rebuild optimizer with lower LR now that backbone is unfreezing
            optimizer = optim.Adam(
                filter(lambda p: p.requires_grad, model.parameters()),
                lr=learning_rate,   # back to standard LR for fine-tuning
                weight_decay=WEIGHT_DECAY
            )
            scheduler = optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=num_epochs - UNFREEZE_EPOCH, eta_min=1e-7
            )
            trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(f"  Stage 2 — Backbone partially unfrozen. Trainable params: {trainable:,}")

        # ── TRAINING PHASE ─────────────────────────────────────────────────
        model.train()
        train_loss, train_preds, train_targets = 0.0, [], []

        for batch in train_loader:
            images, labels = to_device(batch[:2], device)

            optimizer.zero_grad()
            logits = model(images)
            loss   = criterion(logits, labels)
            loss.backward()

            # Gradient clipping — prevents exploding gradients, especially
            # useful early in training when the classifier head is random.
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()

            train_loss += loss.item() * images.size(0)
            preds = logits.argmax(dim=1).cpu().numpy()
            train_preds.extend(preds)
            train_targets.extend(labels.cpu().numpy())

        # ── VALIDATION PHASE ───────────────────────────────────────────────
        val_loss, val_acc = evaluate_loss_and_acc(model, val_loader, criterion, device)

        # Compute metrics
        n_train  = len(train_targets)
        avg_train_loss = train_loss / n_train
        train_acc      = accuracy_score(train_targets, train_preds)

        history["train_loss"].append(avg_train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        scheduler.step(val_loss)

        elapsed = time.time() - epoch_start
        print(f"  Epoch {epoch:>3}/{num_epochs}  |  "
              f"Train loss: {avg_train_loss:.4f}  acc: {train_acc:.4f}  |  "
              f"Val loss: {val_loss:.4f}  acc: {val_acc:.4f}  |  "
              f"{elapsed:.1f}s")

        # ── EARLY STOPPING + CHECKPOINTING ─────────────────────────────────
        # Monitor val ACCURACY (not loss) for early stopping and checkpointing.
        # On tiny validation sets like Herlev's 184 images, loss is noisy because
        # a single batch of outliers can spike it. Accuracy is more stable and
        # better reflects whether the model is actually improving its predictions.
        if val_acc > best_val_loss:   # reusing variable name; now tracks best accuracy
            best_val_loss  = val_acc
            best_epoch     = epoch
            patience_counter = 0
            torch.save({
                "epoch":       epoch,
                "model_state": model.state_dict(),
                "optimizer":   optimizer.state_dict(),
                "val_loss":    val_loss,
                "val_acc":     val_acc,
                "history":     history,
            }, checkpoint_path)
            print(f"    ✓ Saved best checkpoint (val_acc={val_acc:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= EARLY_STOPPING_PATIENCE:
                print(f"\n  Early stopping at epoch {epoch}. "
                      f"Best was epoch {best_epoch} (val_acc={best_val_loss:.4f})")
                break

    # Save training history to JSON for later plotting
    os.makedirs(METRICS_DIR, exist_ok=True)
    history_path = os.path.join(METRICS_DIR, f"{experiment_name}_history.json")
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)

    history["checkpoint_path"]  = checkpoint_path
    history["best_epoch"]        = best_epoch
    history["best_val_loss"]     = best_val_loss
    return history


# ─────────────────────────────────────────────────────────────────────────────
#  DANN TRAINER
# ─────────────────────────────────────────────────────────────────────────────

def train_dann(
    model: DANNClassifier,
    source_loader: DataLoader,       # training data WITH domain labels
    target_loader: DataLoader,       # target domain (unlabeled — only domain label used)
    val_loader: DataLoader,          # validation on source domain
    experiment_name: str,
    class_weights: Optional[torch.Tensor] = None,
    num_epochs: int = NUM_EPOCHS,
    learning_rate: float = LEARNING_RATE,
) -> Dict:
    """
    DANN training loop.

    The key difference from baseline training:
    - We process source (labeled) and target (unlabeled) batches SIMULTANEOUSLY.
    - Total loss = cell_loss (source only) + lambda * domain_loss (source + target)
    - Lambda (the GRL alpha) is annealed from 0 → 1 using the Ganin schedule.

    Source loader must return (images, cell_labels, domain_labels).
    Target loader must return (images, *, domain_labels) — cell labels are ignored
    for the target domain since we don't have them (that's the whole point).
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*60}")
    print(f"DANN Training: {experiment_name}")
    print(f"Device: {device}  |  Epochs: {num_epochs}  |  LR: {learning_rate}")
    print(f"{'='*60}")

    model = model.to(device)

    cell_criterion   = nn.CrossEntropyLoss(
        weight=class_weights.to(device) if (class_weights is not None and USE_CLASS_WEIGHTS) else None
    )
    domain_criterion = nn.CrossEntropyLoss()  # no class weights for domain classification
    optimizer  = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=WEIGHT_DECAY)
    # CosineAnnealingLR is better than ReduceLROnPlateau for DANN because:
    # - DANN val loss is noisy (backbone pulled in two directions simultaneously)
    # - ReduceLROnPlateau reacts to that noise by reducing LR prematurely
    # - CosineAnnealingLR decays smoothly regardless of val loss behaviour
    scheduler  = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=num_epochs, eta_min=1e-7
    )

    # Calculate total iterations for alpha annealing schedule
    total_iterations = num_epochs * max(len(source_loader), len(target_loader))
    current_iter     = 0

    history = {"train_loss": [], "cell_loss": [], "domain_loss": [], "val_loss": [], "val_acc": []}
    best_val_acc     = 0.0    # track accuracy (higher=better), not loss
    best_epoch       = 0
    patience_counter = 0

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    checkpoint_path = os.path.join(CHECKPOINT_DIR, f"{experiment_name}_best.pth")

    for epoch in range(1, num_epochs + 1):
        model.train()
        epoch_cell_loss, epoch_domain_loss = 0.0, 0.0

        # Use zip to pair source and target batches.
        # cycle() ensures we don't stop early if one loader is shorter.
        from itertools import cycle
        target_iter = cycle(target_loader)

        for src_batch in source_loader:
            tgt_batch = next(target_iter)

            # Unpack — source has (image, cell_label, domain_label)
            src_images, src_cell_labels, src_domain_labels = to_device(src_batch, device)
            tgt_images, _, tgt_domain_labels = to_device(tgt_batch, device)

            # Compute current GRL alpha using the annealing schedule
            alpha = compute_dann_alpha(current_iter, total_iterations)
            current_iter += 1

            optimizer.zero_grad()

            # ── SOURCE DOMAIN: compute both cell and domain loss ──────────
            src_cell_logits, src_domain_logits = model(src_images, alpha=alpha)
            cell_loss   = cell_criterion(src_cell_logits, src_cell_labels)
            domain_loss = domain_criterion(src_domain_logits, src_domain_labels)

            # ── TARGET DOMAIN: only domain loss (no cell labels available) ─
            _, tgt_domain_logits = model(tgt_images, alpha=alpha)
            domain_loss += domain_criterion(tgt_domain_logits, tgt_domain_labels)
            domain_loss /= 2   # average over source + target

            # Total loss — lambda already encoded in GRL alpha
            total_loss = cell_loss + domain_loss

            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            epoch_cell_loss   += cell_loss.item()
            epoch_domain_loss += domain_loss.item()

        # Validation — only on cell classification (domain head not used at test time)
        criterion_for_val = nn.CrossEntropyLoss()
        val_loss, val_acc = evaluate_dann_val(model, val_loader, criterion_for_val, device)
        scheduler.step()   # CosineAnnealingLR steps every epoch, no val_loss needed

        n_batches = len(source_loader)
        avg_cell   = epoch_cell_loss   / n_batches
        avg_domain = epoch_domain_loss / n_batches
        avg_total  = avg_cell + avg_domain

        history["train_loss"].append(avg_total)
        history["cell_loss"].append(avg_cell)
        history["domain_loss"].append(avg_domain)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        print(f"  Epoch {epoch:>3}/{num_epochs}  |  "
              f"Cell: {avg_cell:.4f}  Domain: {avg_domain:.4f}  |  "
              f"Val loss: {val_loss:.4f}  acc: {val_acc:.4f}  |  "
              f"GRL α: {compute_dann_alpha(current_iter, total_iterations):.3f}")

        # Monitor val ACCURACY not val loss for DANN checkpointing.
        # DANN val loss is noisy because the model optimises two competing objectives.
        # Accuracy is more stable and reflects what actually matters — cell classification.
        if val_acc > best_val_acc:
            best_val_acc     = val_acc
            best_epoch       = epoch
            patience_counter = 0
            torch.save({"epoch": epoch, "model_state": model.state_dict(),
                        "val_loss": val_loss, "val_acc": val_acc}, checkpoint_path)
            print(f"    ✓ Saved best checkpoint (val_acc={val_acc:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= EARLY_STOPPING_PATIENCE:
                print(f"\n  Early stopping at epoch {epoch}. Best: epoch {best_epoch} (val_acc={best_val_acc:.4f})")
                break

    os.makedirs(METRICS_DIR, exist_ok=True)
    with open(os.path.join(METRICS_DIR, f"{experiment_name}_history.json"), "w") as f:
        json.dump(history, f, indent=2)

    history["checkpoint_path"] = checkpoint_path
    history["best_epoch"]       = best_epoch
    return history


# ─────────────────────────────────────────────────────────────────────────────
#  SHARED EVALUATION HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_loss_and_acc(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device
) -> Tuple[float, float]:
    """Compute average loss and accuracy on a DataLoader. Used during training validation."""
    model.eval()
    total_loss, preds, targets = 0.0, [], []

    with torch.no_grad():
        for batch in loader:
            images, labels = to_device(batch[:2], device)
            logits = model(images) if isinstance(model, BaselineClassifier) else model.predict(images)
            loss   = criterion(logits, labels)
            total_loss += loss.item() * images.size(0)
            preds.extend(logits.argmax(1).cpu().numpy())
            targets.extend(labels.cpu().numpy())

    return total_loss / len(targets), accuracy_score(targets, preds)


def evaluate_dann_val(model, loader, criterion, device):
    """Same as evaluate_loss_and_acc but uses model.predict() for DANN."""
    model.eval()
    total_loss, preds, targets = 0.0, [], []
    with torch.no_grad():
        for batch in loader:
            images, labels = to_device(batch[:2], device)
            logits   = model.predict(images)
            loss     = criterion(logits, labels)
            total_loss += loss.item() * images.size(0)
            preds.extend(logits.argmax(1).cpu().numpy())
            targets.extend(labels.cpu().numpy())
    return total_loss / max(len(targets), 1), accuracy_score(targets, preds)


def load_best_checkpoint(model: nn.Module, checkpoint_path: str) -> nn.Module:
    """Load the best saved weights into a model. Always call this before evaluation."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(checkpoint["model_state"])
    print(f"  Loaded checkpoint from: {checkpoint_path} "
          f"(epoch {checkpoint.get('epoch', '?')}, "
          f"val_loss={checkpoint.get('val_loss', '?'):.4f})")
    return model
