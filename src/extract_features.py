"""Stage A: Extract frozen backbone embeddings for train and validation splits ONLY."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import timm
import torch
from tqdm import tqdm

from src.dataset import make_dataloader
from src.utils import PROJECT_ROOT, configure_local_caches, load_config, set_seed


def extract_split_features(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Run frozen backbone forward pass and return (fp16 embeddings, int64 labels)."""
    feats_list: list[np.ndarray] = []
    labels_list: list[np.ndarray] = []
    model.eval()
    with torch.inference_mode(), torch.autocast(device_type=device.type, enabled=(device.type == "cuda")):
        for imgs, targets in tqdm(loader, leave=False, desc="Extracting"):
            imgs = imgs.to(device, non_blocking=True)
            emb = model(imgs)
            feats_list.append(emb.detach().cpu().to(torch.float16).numpy())
            labels_list.append(targets.numpy().astype(np.int64))
    return np.concatenate(feats_list, axis=0), np.concatenate(labels_list, axis=0)


def extract_backbone(backbone_name: str, cfg: dict, batch_size: int = 128) -> Path:
    """Extract and cache train + val embeddings for one backbone (never touches test)."""
    configure_local_caches()
    set_seed(int(cfg["project"]["seed"]))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processed_dir = PROJECT_ROOT / cfg["paths"]["processed_dir"]
    splits_dir = PROJECT_ROOT / cfg["paths"]["splits_dir"]
    features_dir = PROJECT_ROOT / cfg["paths"]["features_dir"]
    features_dir.mkdir(parents=True, exist_ok=True)
    out_path = features_dir / f"{backbone_name}.npz"

    if out_path.exists():
        print(f"[skip] Cached features already exist at {out_path}")
        return out_path

    image_size = int(cfg["data"]["image_size"])
    num_workers = int(cfg["data"]["num_workers"])

    # Strictly train and val only — test features are NEVER extracted during development
    train_loader = make_dataloader(
        splits_dir / "train.csv",
        processed_dir,
        image_size=image_size,
        batch_size=batch_size,
        is_train=False,
        num_workers=num_workers,
    )
    val_loader = make_dataloader(
        splits_dir / "val.csv",
        processed_dir,
        image_size=image_size,
        batch_size=batch_size,
        is_train=False,
        num_workers=num_workers,
    )

    print(f"Loading frozen backbone: {backbone_name}")
    model = timm.create_model(backbone_name, pretrained=True, num_classes=0).to(device).eval()

    x_train, y_train = extract_split_features(model, train_loader, device)
    x_val, y_val = extract_split_features(model, val_loader, device)

    np.savez_compressed(
        out_path,
        X_train=x_train,
        y_train=y_train,
        X_val=x_val,
        y_val=y_val,
    )
    print(f"Saved {out_path} | train={x_train.shape}, val={x_val.shape}")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract frozen train/val features for Stage A.")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--backbone", default="all", help="Backbone name or 'all'")
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()

    cfg = load_config(args.config)
    backbones = cfg["backbones"] if args.backbone == "all" else [args.backbone]
    for b in backbones:
        extract_backbone(b, cfg, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
