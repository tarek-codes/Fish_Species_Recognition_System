"""Download independent OOD Bangladeshi fish datasets (KU-BD-Fish & BD-Freshwater-Fish) and evaluate FishLens."""

from __future__ import annotations

import json
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import pandas as pd
import requests
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score
from tqdm import tqdm

from src.dataset import build_transforms
from src.evaluate import load_checkpoint_model
from src.predict import preprocess_image, softmax
from src.utils import PROJECT_ROOT, configure_local_caches

OOD_DIR = PROJECT_ROOT / "data" / "ood"
RESULTS_DIR = PROJECT_ROOT / "results"

# Species mapping from KU-BD-Fish (Khulna University) filenames -> FreshWaterFishBD-28 class names
KU_MAP = {
    "Boyal": "Boal",
    "Ilish": "Ilish",
    "Katla": "Katla",
    "Koi": "Koi",
    "Mrigel": "Mrigel",
    "Pabda": "Pabda",
    "Pangas": "Pangas",
    "Rui": "Rui",
    "Shing": "Shing",
    "Silver": "Silver Carp",
    "Sorputi": "Shorputi",
    "Taki": "Taki",
    "Telapia": "Telapiya",
}

# Selected compact species zips from BD-Freshwater-Fish (Sylhet & Jessore)
BD_FW_ZIPS = {
    "Freshwater Shark.zip": "Boal",
    "Long-whiskered Catfish.zip": "Aair",
}


def download_ood_images() -> pd.DataFrame:
    """Download non-segmented OOD images from KU-BD-Fish & BD-Freshwater-Fish."""
    OOD_DIR.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, str]] = []

    # 1. KU-BD-Fish (Mendeley ID n9m5bywxwc)
    ku_dir = OOD_DIR / "ku_bd_fish"
    ku_dir.mkdir(parents=True, exist_ok=True)
    print("Querying KU-BD-Fish (Mendeley: n9m5bywxwc)...")
    ku_meta = requests.get("https://data.mendeley.com/public-api/datasets/n9m5bywxwc", timeout=30).json()
    ku_tasks = []
    for f in ku_meta.get("files", []):
        fname = f["filename"]
        if "background removed" in fname.lower() or not fname.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        prefix = fname.split("_")[0].split(" ")[0]
        if prefix in KU_MAP:
            dst = ku_dir / KU_MAP[prefix] / fname
            ku_tasks.append((f["content_details"]["download_url"], dst, f"KU-BD-Fish:{prefix}", KU_MAP[prefix]))

    def _dl(item: tuple[str, Path, str, str]) -> dict[str, str] | None:
        url, dst, src_lbl, mapped = item
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            try:
                r = requests.get(url, timeout=45)
                r.raise_for_status()
                dst.write_bytes(r.content)
            except Exception:
                return None
        return {
            "source_dataset": "KU-BD-Fish (Khulna)",
            "ood_label": src_lbl.split(":")[1],
            "mapped_label": mapped,
            "path": str(dst),
        }

    with ThreadPoolExecutor(max_workers=8) as ex:
        for res in tqdm(ex.map(_dl, ku_tasks), total=len(ku_tasks), desc="Downloading KU-BD-Fish OOD"):
            if res:
                records.append(res)

    # 2. BD-Freshwater-Fish (Mendeley ID 2gkj4h388d) compact zips
    bd_dir = OOD_DIR / "bd_freshwater"
    bd_dir.mkdir(parents=True, exist_ok=True)
    print("Querying BD-Freshwater-Fish (Mendeley: 2gkj4h388d)...")
    bd_meta = requests.get("https://data.mendeley.com/public-api/datasets/2gkj4h388d", timeout=30).json()
    for f in bd_meta.get("files", []):
        fname = f["filename"]
        if fname not in BD_FW_ZIPS:
            continue
        mapped = BD_FW_ZIPS[fname]
        zip_path = bd_dir / fname
        extract_dir = bd_dir / mapped
        if not extract_dir.exists():
            print(f"Downloading {fname} ({f['size']/1e6:.1f} MB)...")
            r = requests.get(f["content_details"]["download_url"], timeout=120)
            r.raise_for_status()
            zip_path.write_bytes(r.content)
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(extract_dir)
            zip_path.unlink(missing_ok=True)
        imgs = [p for p in extract_dir.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
        # Cap at 50 images per class from BD-Freshwater-Fish so species stay balanced
        for p in sorted(imgs)[:50]:
            records.append(
                {
                    "source_dataset": "BD-Freshwater-Fish (Sylhet/Jessore)",
                    "ood_label": fname.replace(".zip", ""),
                    "mapped_label": mapped,
                    "path": str(p),
                }
            )

    df = pd.DataFrame(records)
    # Filter out any corrupt/unreadable image files before evaluation
    valid_mask = []
    for p in df["path"]:
        try:
            with Image.open(p) as im:
                im.verify()
            valid_mask.append(True)
        except Exception:
            valid_mask.append(False)
    skipped = len(df) - sum(valid_mask)
    df = df[valid_mask].reset_index(drop=True)
    print(f"Prepared {len(df)} genuine readable OOD images (skipped {skipped} corrupt) across {df['mapped_label'].nunique()} overlapping species.")
    return df


@torch.inference_mode()
def eval_pytorch_ood(ckpt_path: Path, df: pd.DataFrame, class_names: list[str]) -> tuple[float, float]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg, _ = load_checkpoint_model(ckpt_path, device)
    tf = build_transforms(image_size=int(cfg["data"]["image_size"]), is_train=False)
    name_to_idx = {c: i for i, c in enumerate(class_names)}

    batch, targets = [], []
    probs_list = []
    for _, row in df.iterrows():
        with Image.open(row["path"]) as im:
            batch.append(tf(im.convert("RGB")))
        targets.append(name_to_idx[row["mapped_label"]])
        if len(batch) == 32:
            x = torch.stack(batch).to(device)
            probs_list.append(torch.softmax(model(x), dim=-1).cpu().numpy())
            batch.clear()
    if batch:
        x = torch.stack(batch).to(device)
        probs_list.append(torch.softmax(model(x), dim=-1).cpu().numpy())

    probs = np.concatenate(probs_list, axis=0)
    y_true = np.array(targets)
    y_pred = probs.argmax(axis=1)
    top1 = float(accuracy_score(y_true, y_pred))
    top3_idx = np.argsort(probs, axis=1)[:, -3:]
    top3 = float(np.mean([yt in r for yt, r in zip(y_true, top3_idx)]))
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return top1, top3


def eval_onnx_ood(onnx_path: Path, df: pd.DataFrame) -> pd.DataFrame:
    meta = json.loads(onnx_path.with_suffix(".json").read_text(encoding="utf-8"))
    class_names: list[str] = meta["class_names"]
    image_size = int(meta.get("image_size", 224))
    so = ort.SessionOptions()
    so.intra_op_num_threads = 6
    sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])

    probs_list = []
    batch = []
    for p in tqdm(df["path"], desc="OOD INT8 ONNX inference"):
        with Image.open(p) as im:
            batch.append(preprocess_image(im, image_size=image_size)[0])
        if len(batch) == 32:
            probs_list.append(softmax(sess.run(["logits"], {"input": np.stack(batch, axis=0)})[0]))
            batch.clear()
    if batch:
        probs_list.append(softmax(sess.run(["logits"], {"input": np.stack(batch, axis=0)})[0]))

    probs = np.concatenate(probs_list, axis=0)
    top3_indices = np.argsort(probs, axis=1)[:, ::-1][:, :3]

    out_rows = []
    for i, row in df.iterrows():
        t1, t2, t3 = int(top3_indices[i, 0]), int(top3_indices[i, 1]), int(top3_indices[i, 2])
        p1, p2, p3 = float(probs[i, t1]), float(probs[i, t2]), float(probs[i, t3])
        mapped = row["mapped_label"]
        out_rows.append(
            {
                **row.to_dict(),
                "pred_top1": class_names[t1],
                "pred_top1_conf": round(p1, 6),
                "pred_top2": class_names[t2],
                "pred_top2_conf": round(p2, 6),
                "pred_top3": class_names[t3],
                "pred_top3_conf": round(p3, 6),
                "top1_correct": bool(class_names[t1] == mapped),
                "top3_hit": bool(mapped in (class_names[t1], class_names[t2], class_names[t3])),
            }
        )
    return pd.DataFrame(out_rows)


def make_ood_charts(pred_df: pd.DataFrame, model_scores: list[dict[str, Any]]) -> None:
    # 17: Model OOD Comparison + Per-Class OOD Accuracy
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    mdf = pd.DataFrame(model_scores)
    x = np.arange(len(mdf))
    w = 0.35
    b1 = axes[0].bar(x - w / 2, mdf["ood_top1"] * 100, width=w, label="OOD Top-1 Acc (%)", color="#E45756")
    b2 = axes[0].bar(x + w / 2, mdf["ood_top3"] * 100, width=w, label="OOD Top-3 Acc (%)", color="#4C78A8")
    for b, v in zip(b1, mdf["ood_top1"] * 100):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 1, f"{v:.1f}%", ha="center", fontsize=8.5, fontweight="bold")
    for b, v in zip(b2, mdf["ood_top3"] * 100):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 1, f"{v:.1f}%", ha="center", fontsize=8.5)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(mdf["model"], rotation=15, ha="right", fontsize=8.5)
    axes[0].set_ylim(0, 110)
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].set_title("Out-of-Distribution (OOD) Generalization Across Models", fontsize=11, fontweight="bold")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.3)

    per_cls = (
        pred_df.groupby("mapped_label", as_index=False)
        .agg(n=("top1_correct", "count"), acc=("top1_correct", "mean"))
        .sort_values("acc", ascending=True)
    )
    y = np.arange(len(per_cls))
    axes[1].barh(y, per_cls["acc"] * 100, color="#54A24B")
    for i, (_, r) in enumerate(per_cls.iterrows()):
        axes[1].text(r["acc"] * 100 + 1, i, f"{r['acc']*100:.1f}% (n={int(r['n'])})", va="center", fontsize=8)
    axes[1].set_yticks(y)
    axes[1].set_yticklabels(per_cls["mapped_label"], fontsize=8.5)
    axes[1].set_xlim(0, 118)
    axes[1].set_xlabel("OOD Top-1 Accuracy (%)")
    axes[1].set_title("Per-Species OOD Accuracy (Deployed INT8 ONNX)", fontsize=11, fontweight="bold")
    axes[1].grid(axis="x", alpha=0.3)

    plt.tight_layout()
    fig.savefig(RESULTS_DIR / "17_ood_benchmark_comparison.png", dpi=170)
    plt.close(fig)

    # 18: Visual Grid of 12 OOD Photos (diverse species, showing hits & misses honestly)
    hits = pred_df[pred_df["top1_correct"]].groupby("mapped_label", as_index=False).first().head(8)
    misses = pred_df[~pred_df["top1_correct"]].head(4)
    grid_df = pd.concat([hits, misses], ignore_index=True).iloc[:12]

    fig, axes = plt.subplots(3, 4, figsize=(15.5, 14.5))
    axes_flat = axes.flatten()
    for i, (_, rec) in enumerate(grid_df.iterrows()):
        ax = axes_flat[i]
        ax.imshow(Image.open(rec["path"]).convert("RGB"))
        ax.axis("off")
        status = "OOD MATCH" if rec["top1_correct"] else "OOD MISS"
        col = "#1B7837" if rec["top1_correct"] else "#B2182B"
        ax.set_title(
            f"[{rec['source_dataset']}]\nTrue: {rec['mapped_label']} ({status})\n"
            f"#1 {rec['pred_top1']} ({rec['pred_top1_conf']*100:.1f}%)\n"
            f"#2 {rec['pred_top2']} ({rec['pred_top2_conf']*100:.1f}%)",
            fontsize=8.0, color=col, pad=6,
        )
    for i in range(len(grid_df), len(axes_flat)):
        axes_flat[i].axis("off")
    fig.suptitle(
        f"Out-of-Distribution (Unseen External Datasets) Photos vs. FishLens INT8 ONNX Predictions",
        fontsize=13, fontweight="bold", y=0.985,
    )
    plt.subplots_adjust(top=0.91, bottom=0.02, left=0.02, right=0.98, hspace=0.45, wspace=0.12)
    fig.savefig(RESULTS_DIR / "18_ood_original_vs_prediction_grid.png", dpi=170)
    plt.close(fig)


def main() -> None:
    configure_local_caches()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df = download_ood_images()

    onnx_path = PROJECT_ROOT / "models" / "fishlens_model.onnx"
    meta = json.loads(onnx_path.with_suffix(".json").read_text(encoding="utf-8"))
    class_names = meta["class_names"]

    pred_df = eval_onnx_ood(onnx_path, df)
    pred_df.to_csv(RESULTS_DIR / "ood_test_predictions.csv", index=False)

    onnx_top1 = float(pred_df["top1_correct"].mean())
    onnx_top3 = float(pred_df["top3_hit"].mean())
    onnx_f1 = float(f1_score(pred_df["mapped_label"], pred_df["pred_top1"], average="macro", zero_division=0))

    model_scores = [{"model": "ViT-B/16 INT8 ONNX (Deployed)", "ood_top1": onnx_top1, "ood_top3": onnx_top3}]
    for label, ckpt_rel in [
        ("ViT-B/16 + FishLensHead (FP32)", "models/stageC_vit_base_patch16_224_avg_customhead_best.pt"),
        ("FishLensFusion Concat", "models/stageC_fusion_concat_best.pt"),
        ("EfficientNet-B0 Partial", "models/stageB_efficientnet_b0_partial_best.pt"),
    ]:
        t1, t3 = eval_pytorch_ood(PROJECT_ROOT / ckpt_rel, df, class_names)
        model_scores.append({"model": label, "ood_top1": t1, "ood_top3": t3})
        print(f"OOD {label:32s} -> Top-1={t1*100:.2f}%, Top-3={t3*100:.2f}%")

    per_class_rows = []
    for (ood_lbl, mapped), sub in pred_df.groupby(["ood_label", "mapped_label"]):
        per_class_rows.append(
            {
                "ood_class": ood_lbl,
                "mapped_class": mapped,
                "n": int(len(sub)),
                "correct": int(sub["top1_correct"].sum()),
                "accuracy": round(float(sub["top1_correct"].mean()), 4),
                "mean_conf_pct": round(float(sub["pred_top1_conf"].mean() * 100), 2),
            }
        )

    summary = {
        "dataset_name": "KU-BD-Fish (Khulna) + BD-Freshwater-Fish (Sylhet/Jessore)",
        "total_images": int(len(pred_df)),
        "num_overlapping_species": int(pred_df["mapped_label"].nunique()),
        "top1_accuracy": round(onnx_top1, 4),
        "top3_accuracy": round(onnx_top3, 4),
        "macro_f1": round(onnx_f1, 4),
        "model_comparison": model_scores,
        "per_class": sorted(per_class_rows, key=lambda r: r["accuracy"], reverse=True),
    }
    (RESULTS_DIR / "ood_test_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    make_ood_charts(pred_df, model_scores)

    print(
        f"\nOOD INT8 ONNX Summary ({len(pred_df)} external images, {pred_df['mapped_label'].nunique()} species): "
        f"Top-1={onnx_top1*100:.2f}%, Top-3={onnx_top3*100:.2f}%, Macro-F1={onnx_f1:.4f}"
    )


if __name__ == "__main__":
    main()
