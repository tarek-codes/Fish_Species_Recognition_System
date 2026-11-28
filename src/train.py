"""Stage B, C, and HPO training script for FishLens (strictly train + val only, NO test access)."""

from __future__ import annotations

import argparse
import copy
import json
import tempfile
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from tqdm import tqdm

from src.dataset import compute_class_weights, make_dataloader
from src.models import FishLensFusion, build_model_from_config, configure_backbone_grad
from src.train_probe import evaluate_predictions, save_confusion_matrix_plot
from src.utils import PROJECT_ROOT, configure_local_caches, get_git_commit, get_splits_hash, load_config, set_seed


def build_optimizer(model: nn.Module, lr: float, backbone_lr_mult: float, weight_decay: float) -> torch.optim.AdamW:
    """Create AdamW with smaller LR for backbone parameters and full LR for head/fusion."""
    backbone_params = []
    head_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith(("backbone.", "cnn.", "vit.")):
            backbone_params.append(param)
        else:
            head_params.append(param)

    groups = []
    if backbone_params:
        groups.append({"params": backbone_params, "lr": lr * backbone_lr_mult})
    if head_params:
        groups.append({"params": head_params, "lr": lr})
    return torch.optim.AdamW(groups, weight_decay=weight_decay)


@torch.inference_mode()
def evaluate_loader(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
    amp: bool = True,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Evaluate model on a validation DataLoader and return (avg_loss, probs, y_true)."""
    model.eval()
    total_loss = 0.0
    total_n = 0
    probs_list: list[np.ndarray] = []
    targets_list: list[np.ndarray] = []

    for imgs, targets in loader:
        imgs = imgs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=(amp and device.type == "cuda")):
            logits = model(imgs)
            loss = criterion(logits, targets)
        bs = targets.size(0)
        total_loss += float(loss.item()) * bs
        total_n += bs
        probs_list.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
        targets_list.append(targets.cpu().numpy())

    return total_loss / max(1, total_n), np.concatenate(probs_list, axis=0), np.concatenate(targets_list, axis=0)


@torch.inference_mode()
def measure_gpu_latency_ms(model: nn.Module, image_size: int, device: torch.device, runs: int = 30) -> float:
    """Measure single-image inference latency in milliseconds."""
    model.eval()
    x = torch.randn(1, 3, image_size, image_size, device=device)
    for _ in range(5):
        _ = model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(runs):
        _ = model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return float(((time.perf_counter() - t0) / runs) * 1000.0)


def save_training_curves(history: list[dict[str, float]], out_path: Path, title: str) -> None:
    df = pd.DataFrame(history)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(df["epoch"], df["train_loss"], label="Train Loss")
    axes[0].plot(df["epoch"], df["val_loss"], label="Val Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Loss")
    axes[0].legend()

    axes[1].plot(df["epoch"], df["val_macro_f1"], label="Val Macro-F1", color="tab:green")
    axes[1].plot(df["epoch"], df["val_accuracy"], label="Val Accuracy", color="tab:blue", linestyle="--")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].set_title("Validation Metrics")
    axes[1].legend()

    fig.suptitle(title)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def train_run(cfg: dict[str, Any], run_name: str | None = None) -> dict[str, Any]:
    """Run one complete training + validation experiment (never loads test data)."""
    configure_local_caches()
    seed = int(cfg["project"]["seed"])
    set_seed(seed)

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processed_dir = PROJECT_ROOT / cfg["paths"]["processed_dir"]
    splits_dir = PROJECT_ROOT / cfg["paths"]["splits_dir"]
    models_dir = PROJECT_ROOT / cfg["paths"]["models_dir"]
    models_dir.mkdir(parents=True, exist_ok=True)

    with (splits_dir / "class_mapping.json").open("r", encoding="utf-8") as f:
        class_to_idx = json.load(f)
    class_names = [k for k, _ in sorted(class_to_idx.items(), key=lambda kv: kv[1])]

    tcfg = cfg["training"]
    image_size = int(cfg["data"]["image_size"])
    num_workers = int(cfg["data"]["num_workers"])
    batch_size = int(tcfg["batch_size"])
    epochs = int(tcfg["epochs"])
    amp = bool(tcfg.get("amp", True))

    # Strictly train.csv and val.csv only
    train_loader = make_dataloader(
        splits_dir / "train.csv",
        processed_dir,
        image_size=image_size,
        batch_size=batch_size,
        is_train=True,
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

    model = build_model_from_config(cfg, pretrained=True).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    class_weights = None
    if bool(tcfg.get("use_class_weights", True)):
        class_weights = compute_class_weights(splits_dir / "train.csv", num_classes=len(class_names)).to(device)

    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=float(tcfg.get("label_smoothing", 0.1)))

    # If full fine-tuning with warmup, keep backbone frozen for epoch 1 (head warm-up)
    warmup_epochs = int(tcfg.get("warmup_epochs", 1))
    is_full = tcfg["unfreeze_mode"] == "full"
    if is_full and warmup_epochs > 0:
        if isinstance(model, FishLensFusion):
            configure_backbone_grad(model.cnn, "frozen")
            configure_backbone_grad(model.vit, "frozen")
        else:
            configure_backbone_grad(model.backbone, "frozen")

    optimizer = build_optimizer(
        model,
        lr=float(tcfg["lr"]),
        backbone_lr_mult=float(tcfg.get("backbone_lr_mult", 0.1)),
        weight_decay=float(tcfg.get("weight_decay", 1e-2)),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    scaler = torch.amp.GradScaler("cuda", enabled=(amp and device.type == "cuda"))

    fusion_type = tcfg.get("fusion_type", "none")
    arch_label = (
        f"fusion_{fusion_type}_{tcfg['cnn_backbone']}+{tcfg['vit_backbone']}"
        if fusion_type != "none"
        else f"{tcfg['backbone']}_{tcfg['pooling_type']}_{tcfg['head_type']}"
    )
    if run_name is None:
        run_name = f"stage{tcfg['stage']}_{arch_label}_{tcfg['unfreeze_mode']}"

    ckpt_path = models_dir / f"{run_name}_best.pt"
    best_f1 = -1.0
    best_epoch = 0
    best_probs: np.ndarray | None = None
    best_targets: np.ndarray | None = None
    patience_ctr = 0
    patience = int(tcfg.get("early_stopping_patience", 5))
    history: list[dict[str, float]] = []

    mlflow.set_tracking_uri("file:./mlruns")
    mlflow.set_experiment(cfg["project"]["experiment_name"])

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tag("stage", str(tcfg["stage"]))
        mlflow.set_tag("git_commit", get_git_commit())
        mlflow.log_params(
            {
                "stage": tcfg["stage"],
                "architecture": arch_label,
                "backbone": tcfg["backbone"] if fusion_type == "none" else f"{tcfg['cnn_backbone']}+{tcfg['vit_backbone']}",
                "fusion_type": fusion_type,
                "pooling_type": tcfg.get("pooling_type", "avg"),
                "head_type": tcfg.get("head_type", "custom"),
                "unfrozen_layers": f"{tcfg['unfreeze_mode']}:{tcfg.get('unfrozen_blocks', 0)}",
                "image_size": image_size,
                "batch_size": batch_size,
                "lr": float(tcfg["lr"]),
                "backbone_lr_mult": float(tcfg.get("backbone_lr_mult", 0.1)),
                "epochs": epochs,
                "dropout": float(tcfg.get("dropout", 0.3)),
                "label_smoothing": float(tcfg.get("label_smoothing", 0.1)),
                "seed": seed,
                "splits_hash": get_splits_hash(splits_dir),
                "total_params": total_params,
                "trainable_params": trainable_params,
            }
        )

        for epoch in range(1, epochs + 1):
            # Unfreeze full backbone after head warm-up epochs
            if is_full and warmup_epochs > 0 and epoch == warmup_epochs + 1:
                if isinstance(model, FishLensFusion):
                    configure_backbone_grad(model.cnn, "full")
                    configure_backbone_grad(model.vit, "full")
                else:
                    configure_backbone_grad(model.backbone, "full")
                optimizer = build_optimizer(
                    model,
                    lr=float(tcfg["lr"]),
                    backbone_lr_mult=float(tcfg.get("backbone_lr_mult", 0.1)),
                    weight_decay=float(tcfg.get("weight_decay", 1e-2)),
                )
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs - epoch + 1))

            model.train()
            train_loss_sum = 0.0
            train_n = 0
            for imgs, targets in tqdm(train_loader, desc=f"{run_name} Ep {epoch}/{epochs}", leave=False):
                imgs = imgs.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, enabled=(amp and device.type == "cuda")):
                    logits = model(imgs)
                    loss = criterion(logits, targets)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                scaler.step(optimizer)
                scaler.update()

                bs = targets.size(0)
                train_loss_sum += float(loss.item()) * bs
                train_n += bs

            scheduler.step()
            train_loss = train_loss_sum / max(1, train_n)

            val_loss, val_probs, val_targets = evaluate_loader(model, val_loader, criterion, device, amp=amp)
            val_metrics, _, _ = evaluate_predictions(val_targets, val_probs, class_names)

            ep_metrics = {
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_accuracy": val_metrics["val_accuracy"],
                "val_macro_f1": val_metrics["val_macro_f1"],
            }
            mlflow.log_metrics(ep_metrics, step=epoch)
            history.append({"epoch": epoch, **ep_metrics})

            print(
                f"[{run_name}] Ep {epoch:02d}/{epochs} | "
                f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
                f"val_macro_f1={val_metrics['val_macro_f1']:.4f} | val_acc={val_metrics['val_accuracy']:.4f}"
            )

            if val_metrics["val_macro_f1"] > best_f1:
                best_f1 = val_metrics["val_macro_f1"]
                best_epoch = epoch
                best_probs = val_probs
                best_targets = val_targets
                patience_ctr = 0
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "config": cfg,
                        "class_names": class_names,
                        "best_epoch": best_epoch,
                        "best_val_macro_f1": best_f1,
                        "mlflow_run_id": run.info.run_id,
                    },
                    ckpt_path,
                )
            else:
                patience_ctr += 1
                if patience_ctr >= patience:
                    print(f"Early stopping triggered at epoch {epoch} (best epoch={best_epoch}).")
                    break

        assert best_probs is not None and best_targets is not None
        final_val_metrics, report_df, cm = evaluate_predictions(best_targets, best_probs, class_names)
        gpu_lat_ms = measure_gpu_latency_ms(model, image_size=image_size, device=device)

        summary_metrics = {
            **final_val_metrics,
            "best_val_macro_f1": best_f1,
            "best_epoch": float(best_epoch),
            "gpu_latency_ms": gpu_lat_ms,
            "total_params": float(total_params),
            "trainable_params": float(trainable_params),
        }
        mlflow.log_metrics(summary_metrics)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            cfg_path = tmp / "run_config.yaml"
            with cfg_path.open("w", encoding="utf-8") as f:
                yaml.safe_dump(cfg, f, sort_keys=False)

            curve_path = tmp / "training_curves.png"
            save_training_curves(history, curve_path, f"{run_name} (best val Macro-F1={best_f1:.4f})")

            cm_path = tmp / "val_confusion_matrix.png"
            save_confusion_matrix_plot(cm, class_names, f"{run_name} Val Confusion Matrix", cm_path)

            csv_path = tmp / "val_per_class_report.csv"
            report_df.to_csv(csv_path, index=False)

            mlflow.log_artifact(str(cfg_path))
            mlflow.log_artifact(str(curve_path))
            mlflow.log_artifact(str(cm_path))
            mlflow.log_artifact(str(csv_path))

        res = {
            "run_id": run.info.run_id,
            "run_name": run_name,
            "stage": str(tcfg["stage"]),
            "architecture": arch_label,
            "unfreeze_mode": tcfg["unfreeze_mode"],
            "checkpoint": str(ckpt_path.relative_to(PROJECT_ROOT)),
            **summary_metrics,
        }

    del train_loader, val_loader, model, optimizer, scaler
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Train FishLens model (Stages B, C, HPO).")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--stage", default=None)
    parser.add_argument("--backbone", default=None)
    parser.add_argument("--unfreeze-mode", default=None)
    parser.add_argument("--unfrozen-blocks", type=int, default=None)
    parser.add_argument("--pooling-type", default=None)
    parser.add_argument("--head-type", default=None)
    parser.add_argument("--fusion-type", default=None)
    parser.add_argument("--cnn-backbone", default=None)
    parser.add_argument("--vit-backbone", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--label-smoothing", type=float, default=None)
    args = parser.parse_args()

    cfg = copy.deepcopy(load_config(args.config))
    tcfg = cfg["training"]
    overrides = {
        "stage": args.stage,
        "backbone": args.backbone,
        "unfreeze_mode": args.unfreeze_mode,
        "unfrozen_blocks": args.unfrozen_blocks,
        "pooling_type": args.pooling_type,
        "head_type": args.head_type,
        "fusion_type": args.fusion_type,
        "cnn_backbone": args.cnn_backbone,
        "vit_backbone": args.vit_backbone,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "dropout": args.dropout,
        "label_smoothing": args.label_smoothing,
    }
    for k, v in overrides.items():
        if v is not None:
            tcfg[k] = v

    res = train_run(cfg, run_name=args.run_name)
    print(f"Finished run {res['run_name']} | val_macro_f1={res['best_val_macro_f1']:.4f} | ckpt={res['checkpoint']}")


if __name__ == "__main__":
    main()
