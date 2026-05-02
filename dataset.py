"""
dataset.py — PyTorch Dataset classes for all four cervical cytology datasets.

This file is the bridge between raw image files on disk and the tensors
your model will actually train on. Think of it as a smart data courier —
it knows where to find each image, what label to assign it, and how to
preprocess it before handing it to the model.

DESIGN PHILOSOPHY:
We use a single unified CervicalDataset class that works for all four datasets.
The dataset name and label mapping are passed as arguments, so there's no
duplicated code. One class, four datasets.
"""

import os
import glob
import random
from typing import List, Tuple, Optional, Dict

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from PIL import Image
from sklearn.model_selection import train_test_split

from config import (
    RANDOM_SEED, TEST_SPLIT, VAL_SPLIT, BATCH_SIZE, NUM_WORKERS,
    DATASET_TO_IDX, CLASS_TO_IDX, BETHESDA_CLASSES
)
from label_mapping import ALL_MAPPINGS, map_label, audit_mapping
from preprocessing import load_and_preprocess, TRAIN_TRANSFORMS, EVAL_TRANSFORMS


# ─────────────────────────────────────────────────────────────────────────────
#  CORE DATASET CLASS
# ─────────────────────────────────────────────────────────────────────────────

class CervicalDataset(Dataset):
    """
    Universal PyTorch Dataset for cervical cell image classification.

    Supports all four datasets (Herlev, SIPaKMeD, CRIC, Mendeley) through
    a shared interface. Each dataset is expected to follow the standard
    ImageFolder layout:

        data/herlev/
            mild_dysplasia/
                image_001.bmp
                image_002.bmp
                ...
            severe_dysplasia/
                image_001.bmp
                ...

    The class name = the folder name. Labels are mapped to Bethesda classes
    automatically using label_mapping.py.
    """

    SUPPORTED_EXTENSIONS = {".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}

    def __init__(
        self,
        dataset_name: str,
        root_dir: str,
        split: str = "train",          # "train", "val", or "test"
        apply_stain_norm: bool = True,
        return_domain_label: bool = False,  # True for DANN training
        transform=None,                # override default transforms if needed
    ):
        """
        Args:
            dataset_name:        One of "herlev", "sipakmed", "cric", "mendeley"
            root_dir:            Path to the dataset's root folder (with class subfolders)
            split:               Which split to load ("train", "val", "test")
            apply_stain_norm:    Whether to apply Macenko stain normalization
            return_domain_label: If True, __getitem__ also returns domain index.
                                 Used in DANN training so the domain classifier
                                 knows which dataset each image came from.
            transform:           Optional custom transform. If None, uses the
                                 standard TRAIN_TRANSFORMS or EVAL_TRANSFORMS
                                 depending on split.
        """
        self.dataset_name      = dataset_name
        self.root_dir          = root_dir
        self.split             = split
        self.apply_stain_norm  = apply_stain_norm
        self.return_domain_label = return_domain_label
        self.domain_idx        = DATASET_TO_IDX[dataset_name]

        # Set transforms
        if transform is not None:
            self.transform = transform
        elif split == "train":
            self.transform = TRAIN_TRANSFORMS
        else:
            self.transform = EVAL_TRANSFORMS   # val and test use the same eval transforms

        # Discover all images and build (filepath, class_label) pairs
        self.samples = self._discover_images()

        # Split into train/val/test. Use a fixed random seed so every run
        # produces the same split — essential for reproducible results.
        self.samples = self._get_split(self.samples)

        print(f"  [{dataset_name} / {split}] {len(self.samples)} images loaded  "
              f"| Class distribution: {self._class_distribution()}")

    def _discover_images(self) -> List[Tuple[str, int]]:
        """
        Scan root_dir for class subfolders and collect (image_path, label) pairs.
        Returns a list of (filepath, bethesda_int_label) tuples.
        """
        samples = []
        mapping = ALL_MAPPINGS[self.dataset_name]

        if not os.path.exists(self.root_dir):
            print(f"  ⚠ Dataset directory not found: {self.root_dir}")
            print(f"    Please download {self.dataset_name} and place it there.")
            return []

        # Each subdirectory = one class
        found_labels = []
        for class_dir in sorted(os.listdir(self.root_dir)):
            class_path = os.path.join(self.root_dir, class_dir)
            if not os.path.isdir(class_path):
                continue

            found_labels.append(class_dir)

            # Try to map this folder name to a Bethesda label
            if class_dir not in mapping:
                print(f"  ⚠ Skipping unknown label '{class_dir}' in {self.dataset_name}. "
                      f"Add it to label_mapping.py.")
                continue

            label_idx = map_label(self.dataset_name, class_dir)

            # Collect all image files in this class folder.
            # IMPORTANT — Herlev-specific filter:
            # Herlev contains two versions of every cell:
            #   e.g. 149143370-001.bmp     ← real microscope image  (KEEP)
            #        149143370-001-d.bmp   ← painted segmentation overlay (SKIP)
            # The "-d" images have a red background with a blue nucleus drawn on
            # top. They are annotation aids, not real cell photographs. Training on
            # them would teach the model to recognise red paint, not cell biology.
            for fname in os.listdir(class_path):
                stem, ext = os.path.splitext(fname)
                if ext.lower() not in self.SUPPORTED_EXTENSIONS:
                    continue
                if stem.endswith("-d") or stem.endswith("_d"):
                    continue   # skip Herlev segmentation overlay images
                samples.append((os.path.join(class_path, fname), label_idx))

        # Audit — print which labels were found and whether any are unmapped
        audit_mapping(self.dataset_name, found_labels)
        return samples

    def _get_split(self, samples: List[Tuple]) -> List[Tuple]:
        """
        Perform stratified train/val/test split.
        Stratified means each split has proportional class representation —
        critical for small datasets like Herlev where some classes have very
        few images.
        """
        if not samples:
            return []

        paths  = [s[0] for s in samples]
        labels = [s[1] for s in samples]

        # First carve out the test set
        train_val_paths, test_paths, train_val_labels, test_labels = train_test_split(
            paths, labels,
            test_size=TEST_SPLIT,
            stratify=labels,
            random_state=RANDOM_SEED
        )

        # Then split the remainder into train and val
        relative_val = VAL_SPLIT / (1 - TEST_SPLIT)
        train_paths, val_paths, train_labels, val_labels = train_test_split(
            train_val_paths, train_val_labels,
            test_size=relative_val,
            stratify=train_val_labels,
            random_state=RANDOM_SEED
        )

        split_map = {
            "train": list(zip(train_paths, train_labels)),
            "val":   list(zip(val_paths,   val_labels)),
            "test":  list(zip(test_paths,  test_labels)),
        }
        return split_map[self.split]

    def _class_distribution(self) -> Dict[str, int]:
        """Return a dict showing how many images per Bethesda class."""
        counts = {c: 0 for c in BETHESDA_CLASSES}
        for _, label_idx in self.samples:
            class_name = BETHESDA_CLASSES[label_idx]
            counts[class_name] += 1
        return {k: v for k, v in counts.items() if v > 0}

    def get_class_weights(self) -> torch.Tensor:
        """
        Compute inverse-frequency class weights for weighted cross-entropy loss.
        Rare classes (like Carcinoma) get higher weights so the model is
        penalised more heavily for missing them.

        This is essential because after harmonization, Carcinoma will have
        very few samples and the model will otherwise learn to ignore it.
        """
        labels = [s[1] for s in self.samples]
        counts = np.bincount(labels, minlength=len(BETHESDA_CLASSES)).astype(float)
        counts = np.maximum(counts, 1)   # avoid division by zero for absent classes
        weights = 1.0 / counts
        weights = weights / weights.sum() * len(BETHESDA_CLASSES)   # normalize
        return torch.FloatTensor(weights)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        """
        Load and return a single sample.

        Returns:
            If return_domain_label=False:  (image_tensor, class_label)
            If return_domain_label=True:   (image_tensor, class_label, domain_label)
            The domain label is the index of the dataset (0=herlev, 1=sipakmed, etc.)
            and is used by the DANN domain classifier.
        """
        img_path, class_label = self.samples[idx]

        # Load image with optional stain normalization
        img = load_and_preprocess(img_path, apply_stain_norm=self.apply_stain_norm)

        # Apply augmentation / normalization transforms
        img_tensor = self.transform(img)

        if self.return_domain_label:
            return img_tensor, class_label, self.domain_idx
        return img_tensor, class_label


# ─────────────────────────────────────────────────────────────────────────────
#  MULTI-SOURCE DATASET
#  Combines multiple datasets into one for the pooled training strategy
#  (Strategy B in our methodology). Simply wraps multiple CervicalDatasets.
# ─────────────────────────────────────────────────────────────────────────────

class MultiSourceDataset(Dataset):
    """
    Combines two or more CervicalDataset instances into a single dataset.
    Used for the pooled multi-source training strategy and for DANN training
    where we want to sample from all domains simultaneously.
    """

    def __init__(self, datasets: List[CervicalDataset]):
        self.datasets = datasets
        # Build a flat index → (dataset_idx, sample_idx) lookup
        self.index_map = []
        for d_idx, ds in enumerate(datasets):
            for s_idx in range(len(ds)):
                self.index_map.append((d_idx, s_idx))

        total = len(self.index_map)
        print(f"\n[MultiSourceDataset] {len(datasets)} datasets combined → {total} total samples")

    def __len__(self) -> int:
        return len(self.index_map)

    def __getitem__(self, idx: int):
        d_idx, s_idx = self.index_map[idx]
        return self.datasets[d_idx][s_idx]

    def get_class_weights(self) -> torch.Tensor:
        """Compute class weights across all combined datasets."""
        all_labels = []
        for ds in self.datasets:
            all_labels.extend([s[1] for s in ds.samples])
        counts = np.bincount(all_labels, minlength=len(BETHESDA_CLASSES)).astype(float)
        counts = np.maximum(counts, 1)
        weights = 1.0 / counts
        weights = weights / weights.sum() * len(BETHESDA_CLASSES)
        return torch.FloatTensor(weights)


# ─────────────────────────────────────────────────────────────────────────────
#  DATALOADER FACTORY
#  Convenience function that creates a DataLoader with the right settings.
#  Using WeightedRandomSampler for training so rare classes appear more often.
# ─────────────────────────────────────────────────────────────────────────────

def make_dataloader(
    dataset: Dataset,
    shuffle: bool = True,
    use_weighted_sampler: bool = True,
    batch_size: int = BATCH_SIZE,
) -> DataLoader:
    """
    Create a DataLoader from a CervicalDataset or MultiSourceDataset.

    The weighted sampler oversamples rare classes during training so every
    batch has a balanced class distribution even when the dataset is skewed.
    This is different from class weights in the loss — both can be used together
    for maximum handling of imbalance.
    """
    sampler = None
    if shuffle and use_weighted_sampler and hasattr(dataset, "get_class_weights"):
        class_weights = dataset.get_class_weights()

        # Build per-sample weights from per-class weights
        if hasattr(dataset, "samples"):
            sample_labels = [s[1] for s in dataset.samples]
        elif hasattr(dataset, "index_map"):
            sample_labels = []
            for d_idx, s_idx in dataset.index_map:
                sample_labels.append(dataset.datasets[d_idx].samples[s_idx][1])
        else:
            sample_labels = []

        if sample_labels:
            sample_weights = [class_weights[l].item() for l in sample_labels]
            sampler = WeightedRandomSampler(
                weights=sample_weights,
                num_samples=len(sample_weights),
                replacement=True
            )
            shuffle = False   # Can't use shuffle AND sampler simultaneously

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),   # speeds up GPU transfer
        drop_last=(shuffle or sampler is not None),   # drop last incomplete batch during training
    )


# ─────────────────────────────────────────────────────────────────────────────
#  DATASET SUMMARY UTILITY
#  Call this after loading all datasets to get a clear overview of
#  what you're working with before you start training.
# ─────────────────────────────────────────────────────────────────────────────

def print_dataset_summary(datasets: Dict[str, CervicalDataset]):
    """Print a formatted table showing class distribution across all datasets."""
    print("\n" + "="*70)
    print("DATASET SUMMARY")
    print("="*70)
    header = f"{'Dataset':<12}" + "".join(f"{c:>12}" for c in BETHESDA_CLASSES) + f"{'TOTAL':>10}"
    print(header)
    print("-"*70)

    for name, ds in datasets.items():
        dist = ds._class_distribution()
        row  = f"{name:<12}"
        total = 0
        for c in BETHESDA_CLASSES:
            n     = dist.get(c, 0)
            total += n
            row  += f"{n:>12}"
        row += f"{total:>10}"
        print(row)

    print("="*70 + "\n")
