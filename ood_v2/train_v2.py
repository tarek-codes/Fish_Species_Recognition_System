"""OOD-robust training pipeline (ood_v2) using ONLY FreshWaterFishBD-28 train.csv + val.csv (NO new dataset)."""

from __future__ import annotations

import argparse
import copy
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import timm
from timm.data import Mixup
from timm.loss import SoftTargetCrossEntropy
from timm.utils import ModelEmaV2
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

from src.models import FishLensHead, configure_backbone_grad
from src.train_probe import evaluate_predictions
from src.utils import PROJECT_ROOT, configure_local_caches, load_config, set_seed

OOD_V2_DIR = PROJECT_ROOT / "ood_v2"
V2_MODELS_DIR = OOD_V2_DIR / "models"
V2_RESULTS_DIR = OOD_V2_DIR / "results"

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class RandomCanvasScale:
    """With probability p, shrink image onto a solid/neutral canvas to teach scale & background invariance."""

    def __init__(self, p: float = 0.30, scale_range: tuple[float, float] = (0.60, 0.90)) -> None:
        self.p = p
        self.scale_range = scale_range

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return img
        w, h = img.size
        s = random.uniform(*self.scale_range)
        nw, nh = max(16, int(w * s)), max(16, int(h * s))
        resized = img.resize((nw, nh), Image.Resampling.BICUBIC)
        # Sample solid canvas from black, white, mid-gray, or mild random tint
        choice = random.random()
        if choice < 0.35:
            bg = (245, 245, 245)
        elif choice < 0.65:
            bg = (10, 10, 10)
        elif choice < 0.85:
            g = random.randint(90, 190)
            bg = (g, g, g)
        else:
            bg = (random.randint(180, 250), random.randint(180, 250), random.randint(180, 250))
        canvas = Image.new("RGB", (w, h), bg)
        ox = random.randint(0, max(0, w - nw))
        oy = random.randint(0, max(0, h - nh))
        canvas.paste(resized, (ox, oy))
        return canvas


def build_ood_robust_transforms(image_size: int = 224, is_train: bool = False) -> transforms.Compose:
    """Strong domain-generalization augmentations for training; deterministic preprocessing for val/test."""
    if is_train:
        return transforms.Compose(
            [
                RandomCanvasScale(p=0.30, scale_range=(0.60, 0.90)),
                transforms.RandomResizedCrop(image_size, scale=(0.55, 1.0), ratio=(0.8, 1.25)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.15),
                transforms.RandomRotation(degrees=45),
                transforms.RandomPerspective(distortion_scale=0.18, p=0.25),
                transforms.TrivialAugmentWide(num_magnitude_bins=15),
                transforms.RandomGrayscale(p=0.12),
                transforms.RandomApply([transforms.GaussianBlur(kernel_size=5, sigma=(0.1, 1.5))], p=0.25),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
                transforms.RandomErasing(p=0.20, scale=(0.02, 0.12)),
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


class FishSplitDatasetV2(Dataset):
    def __init__(self, split_csv: Path, image_root: Path, transform: Any) -> None:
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
            return self.transform(rgb), int(self.labels[idx])


class RobustFishNet(nn.Module):
    """Backbone with stochastic depth + FishLensHead."""

    def __init__(
        self,
        backbone_name: str,
        num_classes: int = 28,
        drop_path_rate: float = 0.2,
        dropout: float = 0.3,
        image_size: int = 224,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        kwargs: dict[str, Any] = {"pretrained": True, "num_classes": 0, "drop_path_rate": drop_path_rate}
        if "vit_" in backbone_name or "swin_" in backbone_name:
            kwargs["img_size"] = image_size
        self.backbone = timm.create_model(backbone_name, **kwargs)
        with torch.no_grad():
            dim = int(self.backbone(torch.zeros(1, 3, image_size, image_size)).shape[-1])
        self.head = FishLensHead(dim, num_classes=num_classes, hidden_dim=512, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x))


def compute_gentle_weights(train_csv: Path, num_classes: int = 28, power: float = 0.15) -> torch.Tensor:
    """Very gentle inverse-frequency weighting (counts^-0.15) to avoid OOD minority-class bias."""
    df = pd.read_csv(train_csv)
    counts = np.bincount(df["class_idx"].to_numpy(), minlength=num_classes).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    w = 1.0 / np.power(counts, power)
    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32)


@torch.inference_mode()
def evaluate_val(model: nn.Module, loader: DataLoader, device: torch.device, class_names: list[str]) -> tuple[dict[str, float], np.ndarray]:
    model.eval()
    probs_list, targets_list = [], []
    for imgs, targets in loader:
        imgs = imgs.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=(device.type == "cuda")):
            logits = model(imgs)
        probs_list.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
        targets_list.append(targets.numpy())
    probs = np.concatenate(probs_list, axis=0)
    y_true = np.concatenate(targets_list, axis=0)
    metrics, _, _ = evaluate_predictions(y_true, probs, class_names)
    return metrics, probs


def train_v2_model(
    backbone_name: str,
    image_size: int = 224,
    epochs: int = 10,
    batch_size: int = 48,
    lr: float = 1.5e-4,
    weight_power: float = 0.15,
    seed: int = 42,
) -> dict[str, Any]:
    configure_local_caches()
    set_seed(seed)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    cfg = load_config("configs/config.yaml")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processed_dir = PROJECT_ROOT / cfg["paths"]["processed_dir"]
    splits_dir = PROJECT_ROOT / cfg["paths"]["splits_dir"]
    V2_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    V2_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    class_to_idx = json.loads((splits_dir / "class_mapping.json").read_text(encoding="utf-8"))
    class_names = [k for k, _ in sorted(class_to_idx.items(), key=lambda kv: kv[1])]
    num_classes = len(class_names)

    train_ds = FishSplitDatasetV2(splits_dir / "train.csv", processed_dir, build_ood_robust_transforms(image_size, is_train=True))
    val_ds = FishSplitDatasetV2(splits_dir / "val.csv", processed_dir, build_ood_robust_transforms(image_size, is_train=False))

    # drop_last=True when using Mixup/CutMix so batch size is even
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=6, pin_memory=True, persistent_workers=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=6, pin_memory=True, persistent_workers=True)

    model = RobustFishNet(backbone_name, num_classes=num_classes, drop_path_rate=0.2, dropout=0.3, image_size=image_size).to(device)
    # Epoch 1 head warmup
    configure_backbone_grad(model.backbone, "frozen")
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr * 3.0, weight_decay=2e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    mixup_fn = Mixup(
        mixup_alpha=0.2,
        cutmix_alpha=0.8,
        prob=0.5,
        switch_prob=0.5,
        mode="batch",
        label_smoothing=0.1,
        num_classes=num_classes,
    )
    soft_ce = SoftTargetCrossEntropy()
    class_weights = compute_gentle_weights(splits_dir / "train.csv", num_classes=num_classes, power=weight_power).to(device)
    val_ema: ModelEmaV2 | None = None

    ckpt_path = V2_MODELS_DIR / f"v2_{backbone_name}_img{image_size}_best.pt"
    best_f1 = -1.0
    best_metrics: dict[str, float] = {}

    for epoch in range(1, epochs + 1):
        if epoch == 2:
            configure_backbone_grad(model.backbone, "full")
            backbone_params = [p for n, p in model.named_parameters() if n.startswith("backbone.") and p.requires_grad]
            head_params = [p for n, p in model.named_parameters() if not n.startswith("backbone.") and p.requires_grad]
            optimizer = torch.optim.AdamW(
                [{"params": backbone_params, "lr": lr * 0.25}, {"params": head_params, "lr": lr}],
                weight_decay=2e-2,
            )
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs - 1))
            val_ema = ModelEmaV2(model, decay=0.998, device=device)

        model.train()
        loss_sum = 0.0
        n_seen = 0
        for imgs, targets in tqdm(train_loader, desc=f"v2_{backbone_name} Ep {epoch}/{epochs}", leave=False):
            imgs = imgs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            if len(imgs) % 2 != 0:
                imgs, targets = imgs[:-1], targets[:-1]
            imgs_m, targets_m = mixup_fn(imgs, targets)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                logits = model(imgs_m)
                if weight_power > 0:
                    per_sample = -(targets_m * torch.log_softmax(logits, dim=-1)).sum(dim=-1)
                    sample_w = (targets_m * class_weights.unsqueeze(0)).sum(dim=1)
                    loss = (per_sample * sample_w).mean()
                else:
                    loss = soft_ce(logits, targets_m)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            scaler.step(optimizer)
            scaler.update()
            if val_ema is not None:
                val_ema.update(model)

            loss_sum += float(loss.item()) * imgs.size(0)
            n_seen += imgs.size(0)

        scheduler.step()
        eval_target = val_ema.module if val_ema is not None else model
        metrics, _ = evaluate_val(eval_target, val_loader, device, class_names)
        print(
            f"[v2_{backbone_name}] Ep {epoch:02d}/{epochs} | train_loss={loss_sum/max(1,n_seen):.4f} | "
            f"val_macro_f1={metrics['val_macro_f1']:.4f} | val_acc={metrics['val_accuracy']:.4f} | "
            f"worst_cls={metrics['val_lowest_class_f1']:.4f}"
        )

        if metrics["val_macro_f1"] > best_f1:
            best_f1 = metrics["val_macro_f1"]
            best_metrics = metrics
            torch.save(
                {
                    "model_state_dict": eval_target.state_dict(),
                    "backbone_name": backbone_name,
                    "image_size": image_size,
                    "class_names": class_names,
                    "best_epoch": epoch,
                    "val_metrics": metrics,
                },
                ckpt_path,
            )

    del train_loader, val_loader, model, optimizer, scaler, val_ema
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "model": f"v2_{backbone_name}_img{image_size}",
        "backbone": backbone_name,
        "image_size": image_size,
        "checkpoint": str(ckpt_path),
        **best_metrics,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train OOD-robust v2 models using FreshWaterFishBD-28 ONLY.")
    parser.add_argument("--epochs", type=int, default=10)
    args = parser.parse_args()

    results = []
    # 1. ConvNeXt-Tiny @ 288px (ImageNet-12k CNN, strong local texture + higher res)
    results.append(train_v2_model("convnext_tiny", image_size=288, epochs=args.epochs, batch_size=40, lr=2.0e-4, weight_power=0.15))
    # 2. ViT-B/16 @ 224px (ImageNet-21k global shape transformer, domain-robust recipe)
    results.append(train_v2_model("vit_base_patch16_224", image_size=224, epochs=args.epochs, batch_size=40, lr=1.5e-4, weight_power=0.15))

    df = pd.DataFrame(results)
    df.to_csv(V2_RESULTS_DIR / "v2_val_summary.csv", index=False)
    print("\nSaved v2 validation summary:")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
