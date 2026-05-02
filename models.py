"""
models.py — CNN and Vision Transformer backbone architectures.

This file defines three model classes:
  1. BaselineClassifier   — A standard pretrained CNN/ViT fine-tuned for 4-class
                            Bethesda classification. This is your baseline model.
  2. GradientReversalLayer — The magic component of DANN. It passes tensors
                             forward unchanged, but REVERSES gradient signs
                             during backpropagation.
  3. DANNClassifier       — The Domain-Adversarial Neural Network.
                            Has a shared backbone + two heads:
                            one classifies cell type, one classifies which
                            dataset the image came from (domain classifier).
                            The GRL between backbone and domain head forces the
                            backbone to learn dataset-agnostic features.

UNDERSTANDING THE GRADIENT REVERSAL LAYER:
Imagine you're training two athletes simultaneously. One athlete (cell classifier)
is trying to get better at identifying cell types. The other athlete (domain
classifier) is trying to figure out which hospital a cell image came from.
The backbone is their shared coach.

In normal training, the coach would try to help both. But with gradient reversal,
whenever the domain athlete improves, the coach actually learns to do the
OPPOSITE of what helped the domain athlete — effectively teaching the backbone
to extract features that make it impossible to identify the source dataset.

Mathematically: during forward pass, GRL(x) = x (identity).
During backward pass: gradient flowing back through GRL gets multiplied by -λ.
This negated gradient makes the backbone WORSE at domain discrimination,
which means it becomes BETTER at learning domain-invariant (generalizable) features.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function
from typing import Tuple
import torchvision.models as tvm

from config import NUM_CLASSES, NUM_DOMAINS, BACKBONE_OPTIONS, DANN_LAMBDA_MAX, DANN_LAMBDA_GAMMA


# ─────────────────────────────────────────────────────────────────────────────
#  GRADIENT REVERSAL LAYER
#  PyTorch requires custom backward behaviour to be defined via autograd.Function.
#  This is the most elegant way to implement GRL — no monkey-patching needed.
# ─────────────────────────────────────────────────────────────────────────────

class _GradientReversalFunction(Function):
    """
    Custom autograd Function implementing gradient reversal.
    The lambda (α) parameter controls the strength of domain confusion.
    It is annealed from 0 → lambda_max over training using the Ganin schedule.
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor, alpha: float) -> torch.Tensor:
        # Save alpha for the backward pass and return x unchanged (identity)
        ctx.save_for_backward(torch.tensor(alpha))
        return x.clone()

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        alpha = ctx.saved_tensors[0].item()
        # Reverse the gradient and scale by alpha
        # The None return corresponds to the gradient w.r.t. alpha (not a tensor)
        return -alpha * grad_output, None


class GradientReversalLayer(nn.Module):
    """
    Wraps _GradientReversalFunction as a standard nn.Module so it can be
    inserted into a model's sequential or forward() like any other layer.
    """

    def __init__(self, alpha: float = 1.0):
        super().__init__()
        self.alpha = alpha

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _GradientReversalFunction.apply(x, self.alpha)

    def set_alpha(self, alpha: float):
        """Update the reversal strength (called each training iteration)."""
        self.alpha = alpha


def compute_dann_alpha(current_iter: int, max_iter: int) -> float:
    """
    Ganin et al. (2016) annealing schedule for the GRL lambda.
    Starts near 0 (let classifier train freely at first) and ramps up to
    DANN_LAMBDA_MAX (full domain confusion pressure) over max_iter steps.

    Formula: λ = λ_max * (2 / (1 + exp(-γ * p)) - 1)  where p = iter / max_iter
    This gives an S-shaped ramp that increases gradually then levels off.
    """
    p     = current_iter / max(max_iter, 1)
    alpha = DANN_LAMBDA_MAX * (2.0 / (1.0 + torch.exp(torch.tensor(-DANN_LAMBDA_GAMMA * p)).item()) - 1.0)
    return float(alpha)


# ─────────────────────────────────────────────────────────────────────────────
#  BACKBONE FACTORY
#  Handles creating both CNN and ViT backbones from torchvision.
#  Returns (backbone_module, feature_dim) so callers don't need to know
#  the internals of each architecture.
# ─────────────────────────────────────────────────────────────────────────────

def build_backbone(backbone_name: str = "resnet50") -> Tuple:
    """
    Build a pretrained backbone with the classification head REMOVED.
    Returns (backbone, feature_dim).

    We remove the head because we replace it with our own classification heads
    (cell classifier + domain classifier for DANN).

    Args:
        backbone_name: Key from BACKBONE_OPTIONS in config.py

    Returns:
        Tuple of (backbone nn.Module, int feature_dim)
    """
    cfg = BACKBONE_OPTIONS.get(backbone_name)
    if cfg is None:
        raise ValueError(f"Unknown backbone: {backbone_name}. "
                         f"Options: {list(BACKBONE_OPTIONS.keys())}")

    pretrained = cfg["pretrained"]
    feature_dim = cfg["feature_dim"]
    weights_arg = "IMAGENET1K_V1" if pretrained else None

    if backbone_name == "resnet50":
        model = tvm.resnet50(weights=weights_arg)
        # Remove the final fully-connected layer (model.fc) so the
        # backbone outputs raw feature vectors instead of class scores.
        backbone = nn.Sequential(*list(model.children())[:-1], nn.Flatten())

    elif backbone_name == "efficientnet_b0":
        model = tvm.efficientnet_b0(weights=weights_arg)
        # EfficientNet's classifier is model.classifier; remove it.
        backbone = model.features
        backbone = nn.Sequential(backbone, model.avgpool, nn.Flatten())

    elif backbone_name in ("swin_t", "swin_s"):
        # Swin Transformer — uses shifted-window attention.
        # Better than plain ViT for medical images because it handles
        # local structure well (similar to CNNs) while still having
        # global attention at higher scales.
        if backbone_name == "swin_t":
            model = tvm.swin_t(weights=weights_arg)
        else:
            model = tvm.swin_s(weights=weights_arg)
        # Remove classification head
        model.head = nn.Identity()
        backbone = model

    else:
        raise ValueError(f"Backbone '{backbone_name}' is known in config but not handled in build_backbone.")

    print(f"  Built backbone: {backbone_name}  |  feature_dim: {feature_dim}  |  pretrained: {pretrained}")
    return backbone, feature_dim



# ─────────────────────────────────────────────────────────────────────────────
#  BASELINE CLASSIFIER
#  A straightforward pretrained backbone + single linear classification head.
#  This is what every prior Herlev paper uses, and it forms your baseline.
# ─────────────────────────────────────────────────────────────────────────────

class BaselineClassifier(nn.Module):
    """
    Standard pretrained backbone fine-tuned for Bethesda cell classification.

    Architecture:
        Input (3×224×224)
            ↓
        Backbone (ResNet50 / EfficientNetB0 / Swin-T)
            ↓
        Feature vector (2048 / 1280 / 768)
            ↓
        Dropout(0.5)
            ↓
        Linear(feature_dim → 4)   [4 Bethesda classes]
            ↓
        Output logits
    """

    def __init__(self, backbone_name: str = "resnet50", dropout: float = 0.5):
        super().__init__()
        self.backbone, self.feature_dim = build_backbone(backbone_name)
        self.dropout    = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.feature_dim, NUM_CLASSES)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)        # (B, feature_dim)
        features = self.dropout(features)
        logits   = self.classifier(features)  # (B, 4)
        return logits

    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Return feature vectors without applying the classifier head.
        Used for t-SNE visualisation — we want to visualise the learned
        representation, not the class predictions.
        """
        with torch.no_grad():
            return self.backbone(x)


# ─────────────────────────────────────────────────────────────────────────────
#  DANN CLASSIFIER
#  The full Domain-Adversarial architecture.
# ─────────────────────────────────────────────────────────────────────────────

class DANNClassifier(nn.Module):
    """
    Domain-Adversarial Neural Network (Ganin et al., 2016).

    Architecture:
        Input (3×224×224)
            ↓
        Shared Backbone
            ↓
        Feature vector (feature_dim)
           /                    \\
    Dropout + Linear(→4)   GRL(α) + Dropout + Linear(→4_domains)
          ↓                         ↓
    Cell class logits         Domain logits
    (used for main task)      (used to confuse backbone)

    Loss = L_cell + λ * L_domain
    But because GRL negates gradients, minimising the total loss SIMULTANEOUSLY:
      - minimises cell classification error (good predictions)
      - minimises domain classification error FROM THE DOMAIN HEAD's perspective,
        which MAXIMISES domain confusion at the backbone level.
    """

    def __init__(self, backbone_name: str = "resnet50", dropout: float = 0.5):
        super().__init__()
        self.backbone, self.feature_dim = build_backbone(backbone_name)
        self.dropout = nn.Dropout(dropout)

        # Cell classification head — the head we actually care about
        self.cell_classifier = nn.Sequential(
            nn.Linear(self.feature_dim, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, NUM_CLASSES)
        )

        # Gradient reversal layer — alpha will be updated each iteration
        self.grl = GradientReversalLayer(alpha=0.0)  # starts at 0 — no confusion pressure yet

        # Domain classification head — tries to predict which of the 4 datasets
        # an image came from. The GRL will make the backbone learn to defeat this.
        self.domain_classifier = nn.Sequential(
            nn.Linear(self.feature_dim, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, NUM_DOMAINS)
        )

    def forward(self, x: torch.Tensor, alpha: float = None):
        """
        Forward pass returning both cell logits and domain logits.

        Args:
            x:     Input image batch (B, 3, 224, 224)
            alpha: GRL reversal strength. If provided, updates self.grl.alpha.
                   Pass the result of compute_dann_alpha() each iteration.

        Returns:
            cell_logits:   (B, 4)  — for Bethesda class prediction
            domain_logits: (B, 4)  — for domain (dataset) prediction
        """
        if alpha is not None:
            self.grl.set_alpha(alpha)

        # Shared feature extraction
        features = self.backbone(x)          # (B, feature_dim)
        features = self.dropout(features)

        # Cell classification branch (standard forward)
        cell_logits = self.cell_classifier(features)

        # Domain classification branch (through gradient reversal)
        reversed_features = self.grl(features)
        domain_logits     = self.domain_classifier(reversed_features)

        return cell_logits, domain_logits

    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """Return backbone features for t-SNE visualisation."""
        with torch.no_grad():
            return self.backbone(x)

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """
        At inference time, we only care about cell predictions.
        Domain head is discarded — it was only needed during training.
        """
        cell_logits, _ = self.forward(x, alpha=0.0)  # alpha=0 = GRL is off
        return cell_logits


# ─────────────────────────────────────────────────────────────────────────────
#  MODEL FACTORY
#  Clean interface for the training scripts — just call get_model().
# ─────────────────────────────────────────────────────────────────────────────

def get_model(model_type: str, backbone_name: str = "resnet50") -> nn.Module:
    """
    Factory function to get the right model by name.

    Args:
        model_type:    "baseline" or "dann"
        backbone_name: "resnet50", "efficientnet_b0", "swin_t", "swin_s"

    Returns:
        Instantiated nn.Module ready for training.
    """
    if model_type == "baseline":
        return BaselineClassifier(backbone_name=backbone_name)
    elif model_type == "dann":
        return DANNClassifier(backbone_name=backbone_name)
    else:
        raise ValueError(f"Unknown model_type: '{model_type}'. Use 'baseline' or 'dann'.")


def count_parameters(model: nn.Module) -> str:
    """Return a human-readable parameter count for the model."""
    total  = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return f"Total: {total:,}  |  Trainable: {trainable:,}"


if __name__ == "__main__":
    # Smoke test — instantiate models and run a dummy forward pass.
    print("Testing model instantiation...\n")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dummy_input = torch.randn(4, 3, 224, 224).to(device)  # batch of 4 images

    for backbone in ["resnet50", "swin_t"]:
        for mtype in ["baseline", "dann"]:
            model = get_model(mtype, backbone).to(device)
            print(f"  {mtype} / {backbone} | {count_parameters(model)}")

            if mtype == "baseline":
                out = model(dummy_input)
                print(f"    Output shape: {out.shape}")   # should be (4, 4)
            else:
                alpha = compute_dann_alpha(500, 1000)
                cell_out, domain_out = model(dummy_input, alpha=alpha)
                print(f"    Cell output: {cell_out.shape}  Domain output: {domain_out.shape}")
                print(f"    GRL alpha at iter 500/1000: {alpha:.4f}")

    print("\nAll model tests passed.")
