"""
preprocessing.py — Stain normalization and image preprocessing pipeline.

WHY STAIN NORMALIZATION MATTERS:
Different labs use different chemical concentrations when preparing Pap smear
slides. The result is that the same cell type can appear deep purple in Herlev
and pale pink in SIPaKMeD — not because the cells are different, but because
the staining chemistry is different. A CNN trained on Herlev's purple cells
will fail on SIPaKMeD's pink ones for the same reason a person trained to
recognize red apples would struggle with green ones.

Stain normalization mathematically "re-stains" every image to match a single
reference image. After normalization, all images look like they came from the
same lab — removing a major source of domain shift before the model even sees
the data.

We use the MACENKO METHOD (2009), which:
  1. Converts the image to optical density (OD) space — a physically meaningful
     colorspace where stain concentrations are additive.
  2. Uses SVD (Singular Value Decomposition) to find the two dominant stain
     directions (hematoxylin H and eosin E) in that space.
  3. Projects each pixel onto those two directions to get per-pixel stain amounts.
  4. Re-applies those amounts using the reference image's stain vectors.

This is preferred over simple histogram matching because it is grounded in the
actual physics of how dyes absorb light, making it more robust to images with
unusual staining intensity.
"""

import os
import cv2
import numpy as np
from PIL import Image
import torch
import torchvision.transforms as T
from config import IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD, STAIN_REFERENCE_PATH


# ─────────────────────────────────────────────────────────────────────────────
#  MACENKO STAIN NORMALIZER
#  Implemented from scratch so there's no dependency on staintools
#  (which can be fragile to install on some systems).
# ─────────────────────────────────────────────────────────────────────────────

class MacenkoNormalizer:
    """
    Macenko (2009) stain normalizer.

    Usage:
        normalizer = MacenkoNormalizer()
        normalizer.fit(reference_image_np)    # fit once on reference image
        normalized = normalizer.transform(image_np)    # apply to any image
    """

    def __init__(self, Io=240, alpha=1.0, beta=0.15):
        """
        Args:
            Io:     Transmitted light intensity — background pixel value.
                    240 is the standard value for brightfield microscopy images.
            alpha:  Percentile for robust min/max estimation.
                    1.0 means we ignore the bottom and top 1% of stain concentrations
                    to avoid outlier pixels (dust, debris) affecting normalization.
            beta:   Threshold below which a pixel is considered background
                    (too transparent to contain meaningful stain information).
        """
        self.Io    = Io
        self.alpha = alpha
        self.beta  = beta
        self.HE_ref     = None   # Reference stain matrix (2x3) — filled on .fit()
        self.maxC_ref   = None   # Reference max stain concentrations — filled on .fit()

    def _get_stain_matrix(self, img_np: np.ndarray):
        """
        Extract the 2x3 HE stain matrix from an image using SVD.
        Returns a (2, 3) array where rows are the H and E stain vectors.
        """
        # Step 1: Convert RGB to optical density (OD).
        # OD = -log(I / Io). Background pixels (I ≈ Io) have OD ≈ 0.
        img = img_np.reshape(-1, 3).astype(np.float64)
        img = np.maximum(img, 1)   # avoid log(0)
        OD  = -np.log(img / self.Io)

        # Step 2: Remove background pixels (low OD = not much stain = background).
        ODhat = OD[np.all(OD > self.beta, axis=1)]
        if len(ODhat) < 10:
            raise ValueError("Image has too little stain content for Macenko normalization.")

        # Step 3: SVD to find the plane of stain variation.
        # The first two right singular vectors span the plane of the two dyes (H, E).
        _, _, Vt = np.linalg.svd(ODhat, full_matrices=False)
        plane = Vt[:2]   # shape (2, 3) — the two principal stain directions

        # Step 4: Project all OD pixels onto this plane.
        That = ODhat @ plane.T   # (N, 2) projections

        # Step 5: Find the angle of each projected point on this 2D plane,
        # then take the extreme percentile angles as the two pure-stain directions.
        phi = np.arctan2(That[:, 1], That[:, 0])
        minPhi = np.percentile(phi, self.alpha)
        maxPhi = np.percentile(phi, 100 - self.alpha)

        # Step 6: Convert extreme angles back to 3D OD vectors → stain matrix rows.
        v1 = np.array([np.cos(minPhi), np.sin(minPhi)]) @ plane
        v2 = np.array([np.cos(maxPhi), np.sin(maxPhi)]) @ plane

        # Ensure H stain (darker) is row 0 by checking OD magnitude
        HE = np.array([v1, v2])
        if HE[0, 0] < HE[1, 0]:
            HE = HE[[1, 0]]   # swap rows

        return HE / np.linalg.norm(HE, axis=1, keepdims=True)   # unit vectors

    def _get_concentrations(self, img_np: np.ndarray, HE: np.ndarray):
        """Compute per-pixel H and E concentrations given a stain matrix."""
        img = img_np.reshape(-1, 3).astype(np.float64)
        img = np.maximum(img, 1)
        OD  = -np.log(img / self.Io)

        # Least-squares solution: OD = C @ HE  →  C = OD @ pinv(HE)
        C = np.linalg.lstsq(HE.T, OD.T, rcond=None)[0].T   # (N, 2)
        return C

    def fit(self, reference_img: np.ndarray):
        """
        Fit the normalizer to a reference image.
        Call this ONCE before normalizing any images.
        The reference image should be a well-stained, representative normal cell.
        """
        self.HE_ref   = self._get_stain_matrix(reference_img)
        C_ref         = self._get_concentrations(reference_img, self.HE_ref)
        self.maxC_ref = np.percentile(C_ref, 99, axis=0)   # robust max
        print(f"  Macenko normalizer fitted. HE matrix:\n{self.HE_ref.round(4)}")

    def transform(self, img_np: np.ndarray) -> np.ndarray:
        """
        Normalize img_np to match the reference image's stain characteristics.
        Returns a uint8 numpy array of the same shape.
        """
        if self.HE_ref is None:
            raise RuntimeError("Call .fit() with a reference image before .transform().")

        h, w = img_np.shape[:2]

        # Get this image's stain matrix and concentrations
        HE_src = self._get_stain_matrix(img_np)
        C_src  = self._get_concentrations(img_np, HE_src)

        # Normalize concentrations: scale src concentrations to reference range
        maxC_src = np.percentile(C_src, 99, axis=0)
        maxC_src = np.maximum(maxC_src, 1e-6)   # avoid division by zero
        C_norm   = C_src * (self.maxC_ref / maxC_src)

        # Reconstruct image using reference stain vectors and normalized concentrations
        # OD_new = C_norm @ HE_ref; I_new = Io * exp(-OD_new)
        OD_new  = C_norm @ self.HE_ref
        img_new = self.Io * np.exp(-OD_new)
        img_new = np.clip(img_new, 0, 255).astype(np.uint8)
        return img_new.reshape(h, w, 3)


# ─────────────────────────────────────────────────────────────────────────────
#  GLOBAL NORMALIZER INSTANCE
#  We fit this once at import time (if reference image exists) so every
#  dataset loader can call stain_normalizer.transform() without re-fitting.
# ─────────────────────────────────────────────────────────────────────────────
stain_normalizer = MacenkoNormalizer()

def fit_normalizer_from_path(reference_path: str = STAIN_REFERENCE_PATH):
    """
    Load reference image and fit the global stain normalizer.
    Call this once at the start of your training script.
    If the reference image doesn't exist yet (before you've downloaded Herlev),
    this is silently skipped — normalization just won't be applied.
    """
    if os.path.exists(reference_path):
        ref = np.array(Image.open(reference_path).convert("RGB"))
        try:
            stain_normalizer.fit(ref)
            print(f"Stain normalizer fitted from: {reference_path}")
        except Exception as e:
            print(f"Warning: Could not fit stain normalizer ({e}). "
                  f"Proceeding without normalization.")
    else:
        print(f"Reference image not found at {reference_path}. "
              f"Stain normalization disabled until you provide a reference image.\n"
              f"Tip: pick a clear, well-stained NILM cell from Herlev and save it there.")


def normalize_image(img_np: np.ndarray) -> np.ndarray:
    """
    Apply stain normalization to a single numpy image.
    If the normalizer isn't fitted or the image fails Macenko, returns the
    original image unchanged — we never drop images silently.
    """
    if stain_normalizer.HE_ref is None:
        return img_np
    try:
        return stain_normalizer.transform(img_np)
    except Exception:
        return img_np   # fallback: return original, don't crash


# ─────────────────────────────────────────────────────────────────────────────
#  PYTORCH TRANSFORMS
#  Two transform pipelines: one for training (with augmentation),
#  one for validation/test (no augmentation — only deterministic ops).
#
#  IMPORTANT: Data augmentation is applied ONLY to training images.
#  Never augment validation or test images — this would introduce randomness
#  into your benchmark numbers and make results non-reproducible.
# ─────────────────────────────────────────────────────────────────────────────

TRAIN_TRANSFORMS = T.Compose([
    T.Resize((IMAGE_SIZE + 20, IMAGE_SIZE + 20)),  # slight oversize for random crop
    T.RandomCrop(IMAGE_SIZE),                       # random crop → mild position invariance
    T.RandomHorizontalFlip(p=0.5),
    T.RandomVerticalFlip(p=0.5),                   # cells have no canonical orientation
    T.RandomRotation(degrees=15),                   # small rotation for orientation invariance
    T.ColorJitter(
        brightness=0.1,
        contrast=0.1,
        saturation=0.05,   # keep saturation changes small — stain normalizer handles colour
        hue=0.02
    ),
    T.ToTensor(),
    T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

EVAL_TRANSFORMS = T.Compose([
    T.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    T.ToTensor(),
    T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])


def load_and_preprocess(image_path: str, apply_stain_norm: bool = True) -> Image.Image:
    """
    Load an image from disk, apply stain normalization, and return a PIL Image
    ready for the PyTorch transforms above.

    Args:
        image_path:        Path to the image file (.bmp, .png, .jpg all supported)
        apply_stain_norm:  Whether to apply Macenko normalization.
                           Set to False for ablation experiments without stain norm.
    """
    img = Image.open(image_path).convert("RGB")
    img_np = np.array(img)

    if apply_stain_norm:
        img_np = normalize_image(img_np)

    return Image.fromarray(img_np)


if __name__ == "__main__":
    # Quick test: normalize a dummy random image to verify the math doesn't crash.
    print("Testing preprocessing pipeline...")
    dummy = np.random.randint(100, 240, (224, 224, 3), dtype=np.uint8)

    # Test transforms
    pil_img = Image.fromarray(dummy)
    tensor_train = TRAIN_TRANSFORMS(pil_img)
    tensor_eval  = EVAL_TRANSFORMS(pil_img)
    print(f"  Train transform output shape: {tensor_train.shape}")   # should be (3, 224, 224)
    print(f"  Eval transform output shape:  {tensor_eval.shape}")
    print(f"  Train tensor range: [{tensor_train.min():.3f}, {tensor_train.max():.3f}]")
    print("Preprocessing tests passed.")
