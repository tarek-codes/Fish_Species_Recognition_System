"""PyTorch Dataset and deterministic / training transforms for FishLens."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_transforms(image_size: int = 224, is_train: bool = False) -> transforms.Compose:
    """Return train (augmented) or val/test (deterministic) torchvision transforms."""
    if is_train:
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(image_size, scale=(0.75, 1.0)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=15),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15, hue=0.05),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )
    resize_size = round(image_size * 256 / 224)
    return transforms.Compose(
        [
            transforms.Resize(resize_size),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


class FishSplitDataset(Dataset):
    """Dataset reading exclusively from a single split CSV (train, val, or test)."""

    def __init__(
        self,
        split_csv: Path,
        image_root: Path,
        transform: Callable | None = None,
    ) -> None:
        self.df = pd.read_csv(split_csv)
        self.image_root = Path(image_root)
        self.transform = transform
        self.paths = [self.image_root / p for p in self.df["rel_path"]]
        self.labels = self.df["class_idx"].to_numpy(dtype=np.int64)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        with Image.open(self.paths[idx]) as im:
            rgb = im.convert("RGB")
            img_t = self.transform(rgb) if self.transform is not None else transforms.ToTensor()(rgb)
        return img_t, int(self.labels[idx])


def compute_class_weights(train_csv: Path, num_classes: int = 28) -> torch.Tensor:
    """Compute inverse-square-root balanced class weights from training split counts only."""
    df = pd.read_csv(train_csv)
    counts = np.bincount(df["class_idx"].to_numpy(), minlength=num_classes).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    # Sqrt-smoothed inverse frequency prevents extreme gradients on 30-sample classes
    weights = 1.0 / np.sqrt(counts)
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


def make_dataloader(
    split_csv: Path,
    image_root: Path,
    image_size: int = 224,
    batch_size: int = 48,
    is_train: bool = False,
    num_workers: int = 6,
) -> DataLoader:
    """Create a Windows-safe DataLoader for a single split."""
    ds = FishSplitDataset(
        split_csv=split_csv,
        image_root=image_root,
        transform=build_transforms(image_size=image_size, is_train=is_train),
    )
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=is_train,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
        drop_last=False,
    )
