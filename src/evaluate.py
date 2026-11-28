"""Evaluation script: validation by default; --final evaluates test split ONCE after final_selection.yaml."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml

from src.dataset import make_dataloader
from src.models import build_model_from_config
from src.train_probe import evaluate_predictions, save_confusion_matrix_plot
from src.utils import PROJECT_ROOT, configure_local_caches, get_git_commit, get_splits_hash, load_config


@torch.inference_mode()
def predict_split(
    model: nn.Module,
    split_csv: Path,
    image_root: Path,
    image_size: int,
    batch_size: int,
    num_workers: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Run deterministic inference over a split CSV and return (probs, y_true)."""
    loader = make_dataloader(
        split_csv=split_csv,
        image_root=image_root,
        image_size=image_size,
        batch_size=batch_size,
        is_train=False,
        num_workers=num_workers,
    )
    model.eval()
    probs_list: list[np.ndarray] = []
    targets_list: list[np.ndarray] = []
    for imgs, targets in loader:
        imgs = imgs.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=(device.type == "cuda")):
            logits = model(imgs)
        probs_list.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
        targets_list.append(targets.numpy())
    return np.concatenate(probs_list, axis=0), np.concatenate(targets_list, axis=0)


@torch.inference_mode()
def benchmark_cpu_latency_ms(model: nn.Module, image_size: int = 224, runs: int = 20) -> float:
    """Measure PyTorch CPU latency (ms/image)."""
    cpu_model = model.to("cpu").eval()
    x = torch.randn(1, 3, image_size, image_size)
    for _ in range(3):
        _ = cpu_model(x)
    t0 = time.perf_counter()
    for _ in range(runs):
        _ = cpu_model(x)
    return float(((time.perf_counter() - t0) / runs) * 1000.0)


def load_checkpoint_model(ckpt_path: Path, device: torch.device) -> tuple[nn.Module, dict[str, Any], list[str]]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    model = build_model_from_config(cfg, pretrained=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    return model, cfg, ckpt["class_names"]


def run_validation_eval(ckpt_path: Path) -> None:
    configure_local_caches()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg, class_names = load_checkpoint_model(ckpt_path, device)
    processed_dir = PROJECT_ROOT / cfg["paths"]["processed_dir"]
    splits_dir = PROJECT_ROOT / cfg["paths"]["splits_dir"]

    probs, y_true = predict_split(
        model,
        splits_dir / "val.csv",
        processed_dir,
        image_size=int(cfg["data"]["image_size"]),
        batch_size=int(cfg["training"]["batch_size"]),
        num_workers=int(cfg["data"]["num_workers"]),
        device=device,
    )
    metrics, report_df, _ = evaluate_predictions(y_true, probs, class_names)
    print(f"Validation evaluation for {ckpt_path.name}:")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")
    worst = report_df.sort_values("f1").head(5)
    print("\nLowest 5 classes on validation:")
    print(worst[["class_name", "support", "f1"]].to_string(index=False))


def run_final_test_eval(selection_file: Path) -> None:
    """Evaluate the frozen selected model ONCE on the held-out test set."""
    if not selection_file.exists():
        print(
            f"ERROR: {selection_file} does not exist.\n"
            "Per section 2.4 of plan_2.md, you must freeze and commit artifacts/final_selection.yaml "
            "before running `python -m src.evaluate --final`.",
            file=sys.stderr,
        )
        sys.exit(1)

    configure_local_caches()
    with selection_file.open("r", encoding="utf-8") as f:
        selection = yaml.safe_load(f)

    ckpt_path = Path(selection["checkpoint_path"])
    if not ckpt_path.is_absolute():
        ckpt_path = PROJECT_ROOT / ckpt_path
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint listed in final_selection.yaml not found: {ckpt_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg, class_names = load_checkpoint_model(ckpt_path, device)
    processed_dir = PROJECT_ROOT / cfg["paths"]["processed_dir"]
    splits_dir = PROJECT_ROOT / cfg["paths"]["splits_dir"]
    screenshots_dir = PROJECT_ROOT / cfg["paths"]["screenshots_dir"]
    screenshots_dir.mkdir(parents=True, exist_ok=True)
    image_size = int(cfg["data"]["image_size"])
    batch_size = int(cfg["training"]["batch_size"])
    num_workers = int(cfg["data"]["num_workers"])

    val_probs, val_true = predict_split(model, splits_dir / "val.csv", processed_dir, image_size, batch_size, num_workers, device)
    val_metrics, _, _ = evaluate_predictions(val_true, val_probs, class_names)

    test_probs, test_true = predict_split(model, splits_dir / "test.csv", processed_dir, image_size, batch_size, num_workers, device)
    raw_test_metrics, test_report_df, test_cm = evaluate_predictions(test_true, test_probs, class_names)
    test_metrics = {k.replace("val_", "test_"): v for k, v in raw_test_metrics.items()}

    report_out = PROJECT_ROOT / "artifacts" / "final_test_report.csv"
    test_report_df.to_csv(report_out, index=False)

    cm_out = screenshots_dir / "test_confusion_matrix.png"
    save_confusion_matrix_plot(
        test_cm,
        class_names,
        f"Final Test Confusion Matrix (Macro-F1={test_metrics['test_macro_f1']:.4f})",
        cm_out,
    )

    mlflow.set_tracking_uri("file:./mlruns")
    mlflow.set_experiment(cfg["project"]["experiment_name"])

    with mlflow.start_run(run_name=f"final_test_{selection.get('architecture', 'selected')}"):
        mlflow.set_tag("stage", "final_test")
        mlflow.set_tag("git_commit", get_git_commit())
        mlflow.log_params(
            {
                "stage": "final_test",
                "architecture": selection.get("architecture"),
                "backbone": selection.get("backbone"),
                "fusion_type": selection.get("fusion_type", "none"),
                "source_mlflow_run_id": selection.get("mlflow_run_id"),
                "checkpoint_path": str(selection["checkpoint_path"]),
                "splits_hash": get_splits_hash(splits_dir),
            }
        )
        mlflow.log_metrics({**test_metrics, **val_metrics})
        mlflow.log_artifact(str(report_out))
        mlflow.log_artifact(str(cm_out))
        mlflow.log_artifact(str(selection_file))

        # Log ONNX artifact if already exported
        onnx_path = PROJECT_ROOT / "models" / "fishlens_model.onnx"
        if onnx_path.exists() and onnx_path.stat().st_size < 95 * 1024 * 1024:
            mlflow.log_artifact(str(onnx_path), artifact_path="deployed_model")

    print("\n=== FINAL HELD-OUT TEST RESULTS ===")
    print(f"Validation Macro-F1 : {val_metrics['val_macro_f1']:.4f}")
    print(f"Test Macro-F1       : {test_metrics['test_macro_f1']:.4f}")
    print(f"Test Top-1 Accuracy : {test_metrics['test_accuracy']:.4f}")
    print(f"Test Top-3 Accuracy : {test_metrics['test_top3_accuracy']:.4f}")
    print(f"Test Macro Precision: {test_metrics['test_macro_precision']:.4f}")
    print(f"Test Macro Recall   : {test_metrics['test_macro_recall']:.4f}")
    print(f"Lowest Class Test F1: {test_metrics['test_lowest_class_f1']:.4f}")
    print(
        f"Aspirational targets: Macro-F1>=0.95 ({'MET' if test_metrics['test_macro_f1'] >= 0.95 else 'NOT MET'}), "
        f"Every class F1>=0.85 ({'MET' if test_metrics['test_lowest_class_f1'] >= 0.85 else 'NOT MET'})"
    )
    print(f"Saved per-class report to {report_out} and confusion matrix to {cm_out}.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate FishLens on validation (default) or held-out test (--final).")
    parser.add_argument("--checkpoint", default=None, help="Path to checkpoint for validation evaluation")
    parser.add_argument("--final", action="store_true", help="Run single final test evaluation using artifacts/final_selection.yaml")
    parser.add_argument("--selection-file", default="artifacts/final_selection.yaml")
    args = parser.parse_args()

    if args.final:
        run_final_test_eval(PROJECT_ROOT / args.selection_file)
    elif args.checkpoint:
        ckpt = Path(args.checkpoint)
        if not ckpt.is_absolute():
            ckpt = PROJECT_ROOT / ckpt
        run_validation_eval(ckpt)
    else:
        parser.error("Provide --checkpoint for validation evaluation or --final for held-out test evaluation.")


if __name__ == "__main__":
    main()
