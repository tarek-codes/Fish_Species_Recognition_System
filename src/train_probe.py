"""Stage A: Fit linear probe, k-NN, and small MLP on frozen train features, evaluate on val ONLY."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    silhouette_score,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler, normalize
from torch.utils.data import DataLoader, TensorDataset

from src.utils import PROJECT_ROOT, configure_local_caches, get_git_commit, get_splits_hash, load_config, set_seed


def compute_top3_accuracy(probs: np.ndarray, y_true: np.ndarray) -> float:
    """Compute top-3 classification accuracy from class probability matrix."""
    top3 = np.argsort(probs, axis=1)[:, -3:]
    hits = [y in row for y, row in zip(y_true, top3)]
    return float(np.mean(hits))


def evaluate_predictions(
    y_true: np.ndarray,
    probs: np.ndarray,
    class_names: list[str],
) -> tuple[dict[str, float], pd.DataFrame, np.ndarray]:
    """Compute Stage A validation metrics, per-class table, and confusion matrix."""
    y_pred = probs.argmax(axis=1)
    per_class_f1 = f1_score(y_true, y_pred, average=None, labels=list(range(len(class_names))), zero_division=0)
    per_class_prec = precision_score(y_true, y_pred, average=None, labels=list(range(len(class_names))), zero_division=0)
    per_class_rec = recall_score(y_true, y_pred, average=None, labels=list(range(len(class_names))), zero_division=0)

    metrics = {
        "val_macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "val_accuracy": float(accuracy_score(y_true, y_pred)),
        "val_top3_accuracy": compute_top3_accuracy(probs, y_true),
        "val_macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "val_macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "val_lowest_class_f1": float(np.min(per_class_f1)),
    }

    report_df = pd.DataFrame(
        {
            "class_idx": list(range(len(class_names))),
            "class_name": class_names,
            "support": [int((y_true == i).sum()) for i in range(len(class_names))],
            "f1": per_class_f1,
            "precision": per_class_prec,
            "recall": per_class_rec,
        }
    )
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    return metrics, report_df, cm


def fit_linear_probe(x_tr: np.ndarray, y_tr: np.ndarray, x_va: np.ndarray, seed: int) -> np.ndarray:
    """Fit L2-regularized LogisticRegression on standardized train features."""
    scaler = StandardScaler()
    x_tr_s = scaler.fit_transform(x_tr)
    x_va_s = scaler.transform(x_va)
    clf = LogisticRegression(max_iter=1000, C=1.0, random_state=seed)
    clf.fit(x_tr_s, y_tr)
    return clf.predict_proba(x_va_s)


def fit_knn_probe(x_tr: np.ndarray, y_tr: np.ndarray, x_va: np.ndarray, k: int = 5) -> np.ndarray:
    """Fit k-NN (k=5) on L2-normalized features using training set as reference."""
    x_tr_n = normalize(x_tr, norm="l2")
    x_va_n = normalize(x_va, norm="l2")
    knn = KNeighborsClassifier(n_neighbors=k, metric="cosine", weights="distance", n_jobs=-1)
    knn.fit(x_tr_n, y_tr)
    return knn.predict_proba(x_va_n)


def fit_mlp_probe(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    num_classes: int,
    seed: int,
    epochs: int = 30,
) -> np.ndarray:
    """Train a small 1-hidden-layer MLP head on frozen features using GPU if available."""
    set_seed(seed)
    scaler = StandardScaler()
    x_tr_s = scaler.fit_transform(x_tr).astype(np.float32)
    x_va_s = scaler.transform(x_va).astype(np.float32)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    in_dim = x_tr_s.shape[1]
    mlp = nn.Sequential(
        nn.Linear(in_dim, 512, bias=False),
        nn.BatchNorm1d(512),
        nn.GELU(),
        nn.Dropout(0.3),
        nn.Linear(512, num_classes),
    ).to(device)

    counts = np.bincount(y_tr, minlength=num_classes).astype(np.float64)
    weights = 1.0 / np.sqrt(np.maximum(counts, 1.0))
    weights = torch.tensor(weights / weights.mean(), dtype=torch.float32, device=device)

    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.05)
    optimizer = torch.optim.AdamW(mlp.parameters(), lr=1e-3, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    ds = TensorDataset(torch.from_numpy(x_tr_s), torch.from_numpy(y_tr.astype(np.int64)))
    loader = DataLoader(ds, batch_size=256, shuffle=True)

    for _ in range(epochs):
        mlp.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(mlp(xb), yb)
            loss.backward()
            optimizer.step()
        scheduler.step()

    mlp.eval()
    with torch.no_grad():
        logits = mlp(torch.from_numpy(x_va_s).to(device))
        probs = torch.softmax(logits, dim=-1).cpu().numpy()
    return probs


def save_confusion_matrix_plot(cm: np.ndarray, class_names: list[str], title: str, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(13, 11))
    cm_norm = cm.astype(np.float64) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    sns.heatmap(cm_norm, xticklabels=class_names, yticklabels=class_names, cmap="Blues", ax=ax)
    ax.set_title(title)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_tsne_plot(
    x_val: np.ndarray,
    y_val: np.ndarray,
    class_names: list[str],
    backbone_name: str,
    out_path: Path,
    seed: int = 42,
) -> float:
    """Compute validation silhouette score and save t-SNE plot."""
    x_norm = normalize(x_val.astype(np.float32), norm="l2")
    sil = float(silhouette_score(x_norm, y_val, metric="cosine", sample_size=min(3000, len(y_val)), random_state=seed))

    # Subsample up to 3500 points stratified for crisp, fast t-SNE visualization
    rng = np.random.default_rng(seed)
    idx = np.arange(len(y_val))
    if len(idx) > 3500:
        chosen = []
        for c in range(len(class_names)):
            c_idx = idx[y_val == c]
            take = max(1, round(3500 * len(c_idx) / len(y_val)))
            chosen.append(rng.choice(c_idx, size=min(take, len(c_idx)), replace=False))
        idx = np.concatenate(chosen)

    emb2d = TSNE(n_components=2, perplexity=30, init="pca", learning_rate="auto", random_state=seed).fit_transform(x_norm[idx])
    fig, ax = plt.subplots(figsize=(12, 9))
    palette = sns.color_palette("husl", len(class_names))
    for c_idx, cname in enumerate(class_names):
        mask = y_val[idx] == c_idx
        if mask.any():
            ax.scatter(emb2d[mask, 0], emb2d[mask, 1], s=10, alpha=0.7, color=palette[c_idx], label=cname)
    ax.set_title(f"Stage A Validation t-SNE: {backbone_name} (cosine silhouette={sil:.3f})")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=7, ncol=1, markerscale=1.8)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return sil


def run_stage_a(cfg: dict[str, Any], backbones: list[str], classifiers: list[str]) -> pd.DataFrame:
    configure_local_caches()
    seed = int(cfg["project"]["seed"])
    set_seed(seed)
    splits_dir = PROJECT_ROOT / cfg["paths"]["splits_dir"]
    features_dir = PROJECT_ROOT / cfg["paths"]["features_dir"]
    screenshots_dir = PROJECT_ROOT / cfg["paths"]["screenshots_dir"]
    screenshots_dir.mkdir(parents=True, exist_ok=True)

    with (splits_dir / "class_mapping.json").open("r", encoding="utf-8") as f:
        class_to_idx = json.load(f)
    class_names = [k for k, _ in sorted(class_to_idx.items(), key=lambda kv: kv[1])]
    num_classes = len(class_names)
    splits_hash = get_splits_hash(splits_dir)
    git_commit = get_git_commit()

    mlflow.set_tracking_uri("file:./mlruns")
    mlflow.set_experiment(cfg["project"]["experiment_name"])

    rows: list[dict[str, Any]] = []

    for backbone_name in backbones:
        npz_path = features_dir / f"{backbone_name}.npz"
        if not npz_path.exists():
            raise FileNotFoundError(f"Missing cached features {npz_path}. Run src/extract_features.py first.")
        data = np.load(npz_path)
        x_tr = data["X_train"].astype(np.float32)
        y_tr = data["y_train"].astype(np.int64)
        x_va = data["X_val"].astype(np.float32)
        y_va = data["y_val"].astype(np.int64)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            tsne_path = tmp / f"tsne_{backbone_name}.png"
            sil_score = save_tsne_plot(x_va, y_va, class_names, backbone_name, tsne_path, seed=seed)
            # Save a copy in screenshots for the report/README
            (screenshots_dir / f"tsne_stageA_{backbone_name}.png").write_bytes(tsne_path.read_bytes())

            for clf_name in classifiers:
                if clf_name == "linear":
                    probs = fit_linear_probe(x_tr, y_tr, x_va, seed=seed)
                elif clf_name == "knn":
                    probs = fit_knn_probe(x_tr, y_tr, x_va, k=5)
                elif clf_name == "mlp":
                    probs = fit_mlp_probe(x_tr, y_tr, x_va, num_classes=num_classes, seed=seed)
                else:
                    raise ValueError(f"Unknown classifier: {clf_name}")

                metrics, report_df, cm = evaluate_predictions(y_va, probs, class_names)
                metrics["val_silhouette_cosine"] = sil_score

                with mlflow.start_run(run_name=f"stageA_{backbone_name}_{clf_name}"):
                    mlflow.set_tag("stage", "A")
                    mlflow.set_tag("git_commit", git_commit)
                    mlflow.log_params(
                        {
                            "backbone": backbone_name,
                            "stage": "A",
                            "classifier": clf_name,
                            "feature_dim": int(x_tr.shape[1]),
                            "image_size": int(cfg["data"]["image_size"]),
                            "seed": seed,
                            "splits_hash": splits_hash,
                        }
                    )
                    mlflow.log_metrics(metrics)

                    cm_path = tmp / f"cm_val_{backbone_name}_{clf_name}.png"
                    csv_path = tmp / f"per_class_val_{backbone_name}_{clf_name}.csv"
                    save_confusion_matrix_plot(
                        cm,
                        class_names,
                        f"Stage A Val CM: {backbone_name} + {clf_name} (Macro-F1={metrics['val_macro_f1']:.4f})",
                        cm_path,
                    )
                    report_df.to_csv(csv_path, index=False)
                    mlflow.log_artifact(str(cm_path))
                    mlflow.log_artifact(str(csv_path))
                    mlflow.log_artifact(str(tsne_path))

                row = {
                    "backbone": backbone_name,
                    "classifier": clf_name,
                    "feature_dim": int(x_tr.shape[1]),
                    **metrics,
                }
                rows.append(row)
                print(
                    f"[Stage A] {backbone_name:30s} | {clf_name:6s} | "
                    f"val_macro_f1={metrics['val_macro_f1']:.4f} | "
                    f"val_acc={metrics['val_accuracy']:.4f} | "
                    f"worst_cls_f1={metrics['val_lowest_class_f1']:.4f} | "
                    f"sil={sil_score:.3f}"
                )

    res_df = pd.DataFrame(rows).sort_values("val_macro_f1", ascending=False).reset_index(drop=True)
    out_csv = PROJECT_ROOT / "artifacts" / "stage_a_results.csv"
    res_df.to_csv(out_csv, index=False)
    print(f"\nSaved Stage A leaderboard to {out_csv}")
    return res_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Stage A probes on frozen train/val features.")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--backbone", default="all")
    parser.add_argument("--classifier", default="all", help="linear | knn | mlp | all")
    args = parser.parse_args()

    cfg = load_config(args.config)
    backbones = cfg["backbones"] if args.backbone == "all" else [args.backbone]
    classifiers = ["linear", "knn", "mlp"] if args.classifier == "all" else [args.classifier]
    run_stage_a(cfg, backbones, classifiers)


if __name__ == "__main__":
    main()
