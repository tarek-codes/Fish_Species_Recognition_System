"""Generate exhaustive prediction proof across all 4,740 test images, all 28 species visuals, error analysis, and updated PDF."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import onnxruntime as ort
import pandas as pd
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from tqdm import tqdm

from src.predict import preprocess_image, softmax
from src.utils import PROJECT_ROOT

RESULTS_DIR = PROJECT_ROOT / "results"
SAMPLES_DIR = RESULTS_DIR / "sample_predictions"


def run_onnx_all_test(
    onnx_path: Path,
    test_csv: Path,
    processed_dir: Path,
    species_info: dict[str, Any],
    threshold: float = 0.70,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Run deployed INT8 ONNX model on ALL 4,740 test images and log top-3 predictions for each."""
    cache_csv = RESULTS_DIR / "all_test_predictions.csv"
    meta = json.loads(onnx_path.with_suffix(".json").read_text(encoding="utf-8"))
    class_names: list[str] = meta["class_names"]
    image_size = int(meta.get("image_size", 224))
    test_df = pd.read_csv(test_csv)

    if cache_csv.exists():
        pred_df = pd.read_csv(cache_csv)
        if len(pred_df) == len(test_df):
            print(f"[cached] Loaded {len(pred_df)} test predictions from {cache_csv}")
            y_true = pred_df["true_idx"].to_numpy()
            y_pred = pred_df["pred_top1_idx"].to_numpy()
            metrics = {
                "onnx_test_macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
                "onnx_test_accuracy": float(accuracy_score(y_true, y_pred)),
                "onnx_test_top3_accuracy": float(pred_df["top3_hit"].mean()),
                "onnx_test_macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
                "onnx_test_macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
            }
            return pred_df, metrics

    so = ort.SessionOptions()
    so.intra_op_num_threads = 6
    sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])

    probs_chunks = []
    batch = []
    for rel_p in tqdm(test_df["rel_path"], desc="ONNX INT8 Test Inference (4740 imgs)"):
        with Image.open(processed_dir / rel_p) as im:
            batch.append(preprocess_image(im, image_size=image_size)[0])
        if len(batch) == 64:
            logits = sess.run(["logits"], {"input": np.stack(batch, axis=0)})[0]
            probs_chunks.append(softmax(logits))
            batch.clear()
    if batch:
        logits = sess.run(["logits"], {"input": np.stack(batch, axis=0)})[0]
        probs_chunks.append(softmax(logits))

    probs = np.concatenate(probs_chunks, axis=0)
    y_true = test_df["class_idx"].to_numpy()
    top3_indices = np.argsort(probs, axis=1)[:, ::-1][:, :3]

    rows = []
    for i, row in test_df.iterrows():
        t1, t2, t3 = int(top3_indices[i, 0]), int(top3_indices[i, 1]), int(top3_indices[i, 2])
        p1, p2, p3 = float(probs[i, t1]), float(probs[i, t2]), float(probs[i, t3])
        true_lbl = row["label"]
        rows.append(
            {
                "rel_path": row["rel_path"],
                "true_idx": int(row["class_idx"]),
                "true_label": true_lbl,
                "true_english": species_info.get(true_lbl, {}).get("english", true_lbl),
                "pred_top1_idx": t1,
                "pred_top1": class_names[t1],
                "pred_top1_conf": round(p1, 6),
                "pred_top2": class_names[t2],
                "pred_top2_conf": round(p2, 6),
                "pred_top3": class_names[t3],
                "pred_top3_conf": round(p3, 6),
                "top1_correct": bool(t1 == int(row["class_idx"])),
                "top3_hit": bool(int(row["class_idx"]) in (t1, t2, t3)),
                "below_threshold_uncertain": bool(p1 < threshold),
            }
        )

    pred_df = pd.DataFrame(rows)
    pred_df.to_csv(cache_csv, index=False)

    y_pred = pred_df["pred_top1_idx"].to_numpy()
    metrics = {
        "onnx_test_macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "onnx_test_accuracy": float(accuracy_score(y_true, y_pred)),
        "onnx_test_top3_accuracy": float(pred_df["top3_hit"].mean()),
        "onnx_test_macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "onnx_test_macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
    }
    return pred_df, metrics


def make_all_28_species_grids(
    pred_df: pd.DataFrame,
    processed_dir: Path,
    species_info: dict[str, Any],
) -> tuple[Path, Path]:
    """Create two 4x4/4x3 visual grids showing 1 held-out test prediction per species across ALL 28 species."""
    species_list = sorted(pred_df["true_label"].unique())
    part1_species = species_list[:16]
    part2_species = species_list[16:]

    def _render_grid(sp_subset: list[str], out_path: Path, title: str) -> None:
        n = len(sp_subset)
        cols = 4
        rows = int(np.ceil(n / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(15.5, 4.9 * rows))
        axes_flat = axes.flatten()

        for idx, sp in enumerate(sp_subset):
            ax = axes_flat[idx]
            rec = pred_df[pred_df["true_label"] == sp].iloc[0]
            img = Image.open(processed_dir / rec["rel_path"]).convert("RGB")
            ax.imshow(img)
            ax.axis("off")
            eng = species_info.get(sp, {}).get("english", sp)
            status = "MATCH" if rec["top1_correct"] else "MISMATCH"
            color = "#1B7837" if rec["top1_correct"] else "#B2182B"
            top_txt = (
                f"#1 {rec['pred_top1']} ({rec['pred_top1_conf']*100:.1f}%)\n"
                f"#2 {rec['pred_top2']} ({rec['pred_top2_conf']*100:.1f}%)\n"
                f"#3 {rec['pred_top3']} ({rec['pred_top3_conf']*100:.1f}%)"
            )
            ax.set_title(f"True: {sp} ({eng})\nPred [{status}]:\n{top_txt}", fontsize=8.2, color=color, pad=6)

        for idx in range(n, len(axes_flat)):
            axes_flat[idx].axis("off")

        fig.suptitle(title, fontsize=13.5, fontweight="bold", y=0.985)
        plt.subplots_adjust(top=0.92, bottom=0.02, left=0.02, right=0.98, hspace=0.45, wspace=0.12)
        fig.savefig(out_path, dpi=170)
        plt.close(fig)

    p1 = RESULTS_DIR / "10_all_28_species_predictions_part1.png"
    p2 = RESULTS_DIR / "11_all_28_species_predictions_part2.png"
    _render_grid(part1_species, p1, "All 28 Species Held-Out Test Predictions (Part 1: Species 1–16)")
    _render_grid(part2_species, p2, "All 28 Species Held-Out Test Predictions (Part 2: Species 17–28)")
    return p1, p2


def make_all_28_individual_cards(
    pred_df: pd.DataFrame,
    processed_dir: Path,
    species_info: dict[str, Any],
) -> None:
    """Save standalone side-by-side input+confidence cards for all 28 species."""
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    for sp in sorted(pred_df["true_label"].unique()):
        rec = pred_df[pred_df["true_label"] == sp].iloc[0]
        fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), gridspec_kw={"width_ratios": [1.0, 1.3]})
        img = Image.open(processed_dir / rec["rel_path"]).convert("RGB")
        axes[0].imshow(img)
        axes[0].axis("off")
        eng = species_info.get(sp, {}).get("english", sp)
        sci = species_info.get(sp, {}).get("scientific", "")
        axes[0].set_title(f"Test Photo: {rec['rel_path']}\nTrue: {sp} ({eng})\n[{sci}]", fontsize=9, fontweight="bold")

        names = [
            f"{rec['pred_top3']}",
            f"{rec['pred_top2']}",
            f"{rec['pred_top1']}",
        ]
        probs = [rec["pred_top3_conf"] * 100, rec["pred_top2_conf"] * 100, rec["pred_top1_conf"] * 100]
        colors = ["#B0B0B0", "#72B7B2", "#2CA02C" if rec["top1_correct"] else "#D62728"]
        bars = axes[1].barh(names, probs, color=colors, height=0.5)
        for bar, pr in zip(bars, probs):
            axes[1].text(pr + 1.2, bar.get_y() + bar.get_height() / 2, f"{pr:.2f}%", va="center", fontsize=9, fontweight="bold")
        axes[1].set_xlim(0, 115)
        axes[1].set_xlabel("Confidence (%)")
        axes[1].set_title(f"INT8 ONNX Top-3 Prediction ({'CORRECT' if rec['top1_correct'] else 'INCORRECT'})", fontsize=10, fontweight="bold")
        axes[1].grid(axis="x", alpha=0.3)

        plt.tight_layout()
        fig.savefig(SAMPLES_DIR / f"predict_{sp.replace(' ', '_')}.png", dpi=150)
        plt.close(fig)


def make_error_and_hard_cases_grid(pred_df: pd.DataFrame, processed_dir: Path, out_path: Path) -> None:
    """Show actual misclassified test images (honest error proof) + lowest-confidence correct samples."""
    errors = pred_df[~pred_df["top1_correct"]].sort_values("pred_top1_conf", ascending=False)
    hard_correct = pred_df[pred_df["top1_correct"]].sort_values("pred_top1_conf", ascending=True)
    combined = pd.concat([errors.head(8), hard_correct.head(max(0, 8 - len(errors)))], ignore_index=True).iloc[:8]

    n = len(combined)
    cols = 4
    rows = max(1, int(np.ceil(n / cols)))
    fig, axes = plt.subplots(rows, cols, figsize=(15.5, 5.2 * rows))
    axes_flat = np.array(axes).flatten()

    for idx, (_, rec) in enumerate(combined.iterrows()):
        ax = axes_flat[idx]
        img = Image.open(processed_dir / rec["rel_path"]).convert("RGB")
        ax.imshow(img)
        ax.axis("off")
        tag = "MISCLASSIFIED" if not rec["top1_correct"] else "LOW-CONF CORRECT"
        color = "#B2182B" if not rec["top1_correct"] else "#D95F02"
        txt = (
            f"[{tag}]\n"
            f"True: {rec['true_label']}\n"
            f"#1 {rec['pred_top1']} ({rec['pred_top1_conf']*100:.1f}%)\n"
            f"#2 {rec['pred_top2']} ({rec['pred_top2_conf']*100:.1f}%)"
        )
        ax.set_title(txt, fontsize=8.3, color=color, pad=6)

    for idx in range(n, len(axes_flat)):
        axes_flat[idx].axis("off")

    err_count = int((~pred_df["top1_correct"]).sum())
    fig.suptitle(
        f"Honest Error & Hard-Case Inspection on 4,740 Held-Out Test Images (Total ONNX Errors = {err_count} / {len(pred_df)})",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    plt.subplots_adjust(top=0.86, bottom=0.03, left=0.02, right=0.98, hspace=0.45, wspace=0.12)
    fig.savefig(out_path, dpi=170)
    plt.close(fig)


def make_confidence_and_support_chart(
    pred_df: pd.DataFrame,
    per_class_full_df: pd.DataFrame,
    threshold: float,
    out_path: Path,
) -> None:
    """Plot prediction confidence histogram and class sample count vs test F1."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))

    corr_conf = pred_df[pred_df["top1_correct"]]["pred_top1_conf"] * 100
    err_conf = pred_df[~pred_df["top1_correct"]]["pred_top1_conf"] * 100

    axes[0].hist(corr_conf, bins=30, color="#2CA02C", alpha=0.75, label=f"Correct (n={len(corr_conf):,})")
    if len(err_conf):
        axes[0].hist(err_conf, bins=15, color="#D62728", alpha=0.9, label=f"Errors (n={len(err_conf)})")
    axes[0].axvline(threshold * 100, color="black", linestyle="--", linewidth=1.3, label=f"Calibrated threshold ({threshold*100:.0f}%)")
    axes[0].set_xlabel("Top-1 Prediction Confidence (%)")
    axes[0].set_ylabel("Number of Held-Out Test Images")
    axes[0].set_title("Confidence Distribution Across All 4,740 Test Images", fontsize=11, fontweight="bold")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].scatter(
        per_class_full_df["total_dataset"],
        per_class_full_df["onnx_test_f1"],
        s=70,
        color="#4C78A8",
        edgecolors="black",
        alpha=0.85,
    )
    for _, r in per_class_full_df.iterrows():
        if r["onnx_test_f1"] < 0.999 or r["total_dataset"] < 150:
            axes[1].annotate(r["class_name"], (r["total_dataset"], r["onnx_test_f1"]), fontsize=7.5, xytext=(5, -3), textcoords="offset points")
    axes[1].axhline(0.85, color="red", linestyle="--", linewidth=1.1, label="Aspirational min F1 (0.85)")
    axes[1].set_xlabel("Total Images in Class (FreshWaterFishBD-28)")
    axes[1].set_ylabel("Held-Out Test F1 (INT8 ONNX)")
    axes[1].set_title("Class Sample Size vs. Held-Out Test F1 (Robustness to Imbalance)", fontsize=11, fontweight="bold")
    axes[1].set_ylim(0.84, 1.01)
    axes[1].legend(loc="lower right")
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def build_per_class_full_table(
    pred_df: pd.DataFrame,
    dedup_report: dict[str, Any],
    fp32_test_report: pd.DataFrame,
) -> pd.DataFrame:
    class_names = sorted(dedup_report["per_class"].keys())
    y_true = pred_df["true_idx"].to_numpy()
    y_pred = pred_df["pred_top1_idx"].to_numpy()
    f1s = f1_score(y_true, y_pred, average=None, labels=list(range(len(class_names))), zero_division=0)
    precs = precision_score(y_true, y_pred, average=None, labels=list(range(len(class_names))), zero_division=0)
    recs = recall_score(y_true, y_pred, average=None, labels=list(range(len(class_names))), zero_division=0)

    fp32_map = fp32_test_report.set_index("class_name")["f1"].to_dict()
    rows = []
    for idx, cname in enumerate(class_names):
        sub = pred_df[pred_df["true_label"] == cname]
        ds_stats = dedup_report["per_class"][cname]
        rows.append(
            {
                "class_name": cname,
                "total_dataset": ds_stats["total"],
                "train_n": ds_stats["train"],
                "val_n": ds_stats["val"],
                "test_n": ds_stats["test"],
                "test_correct": int(sub["top1_correct"].sum()),
                "test_errors": int((~sub["top1_correct"]).sum()),
                "fp32_test_f1": round(float(fp32_map.get(cname, 0.0)), 4),
                "onnx_test_f1": round(float(f1s[idx]), 4),
                "onnx_precision": round(float(precs[idx]), 4),
                "onnx_recall": round(float(recs[idx]), 4),
                "mean_conf_pct": round(float(sub["pred_top1_conf"].mean() * 100), 2),
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "per_class_test_metrics_full.csv", index=False)
    return df


def build_updated_pdf(
    pdf_path: Path,
    dedup_report: dict[str, Any],
    bc_df: pd.DataFrame,
    per_class_full_df: pd.DataFrame,
    onnx_metrics: dict[str, float],
    pred_df: pd.DataFrame,
    chart_pages: list[tuple[str, Path]],
) -> None:
    err_n = int((~pred_df["top1_correct"]).sum())
    corr_n = int(pred_df["top1_correct"].sum())

    with PdfPages(pdf_path) as pdf:
        # Page 1: Executive Summary + PyTorch FP32 vs INT8 ONNX Parity Proof + Top Models Table
        fig = plt.figure(figsize=(11, 8.5))
        fig.patch.set_facecolor("white")
        ax = fig.add_axes([0.04, 0.04, 0.92, 0.92])
        ax.axis("off")

        ax.text(0.5, 0.97, "FishLens: Comprehensive Experimental & Prediction Proof Report", ha="center", va="top", fontsize=17, fontweight="bold", color="#1F3A60")
        ax.text(0.5, 0.92, "28 Bangladeshi Freshwater Fish Species | 31,606 Images | Complete 4,740-Image Held-Out Test Verification", ha="center", va="top", fontsize=10.5, color="#555555")

        summary = [
            "1. Strict Leakage-Free Data Protocol:",
            f"   • Scanned {dedup_report['valid_images']:,} images across 28 species (0 corrupt). Isolated {dedup_report['multi_image_duplicate_groups']:,} duplicate groups ({dedup_report['images_inside_duplicate_groups']:,} imgs) + 1 cross-class dup.",
            f"   • Splits (hash {dedup_report['splits_hash']}): Train={dedup_report['split_counts']['train']:,} | Val={dedup_report['split_counts']['val']:,} | Test={dedup_report['split_counts']['test']:,}",
            "",
            "2. Held-Out Test Proof (All 4,740 Unseen Test Images — PyTorch FP32 vs. Deployed INT8 ONNX):",
            "   • PyTorch FP32 (final_test): Macro-F1=0.9984 | Top-1 Acc=0.9989 | Top-3 Acc=0.9996 | Min Class F1=0.9752",
            f"   • Deployed INT8 ONNX (83.25 MB): Macro-F1={onnx_metrics['onnx_test_macro_f1']:.4f} | Top-1 Acc={onnx_metrics['onnx_test_accuracy']:.4f} | Top-3 Acc={onnx_metrics['onnx_test_top3_accuracy']:.4f}",
            f"   • Exact Test Image Outcomes: {corr_n:,} / {len(pred_df):,} correct ({corr_n/len(pred_df)*100:.2f}%), only {err_n} errors across 4,740 unseen images.",
            "   • Full per-image proof CSV: results/all_test_predictions.csv (contains true species & top-3 predictions for all 4,740 test photos).",
        ]
        ax.text(0.02, 0.85, "\n".join(summary), ha="left", va="top", fontsize=9.2, family="monospace", linespacing=1.45)

        top_models = bc_df.sort_values("best_val_macro_f1", ascending=False).head(9)[
            ["run_name", "stage", "best_val_macro_f1", "val_accuracy", "val_lowest_class_f1", "gpu_latency_ms", "total_params"]
        ].copy()
        top_models["best_val_macro_f1"] = top_models["best_val_macro_f1"].map(lambda x: f"{x:.4f}")
        top_models["val_accuracy"] = top_models["val_accuracy"].map(lambda x: f"{x:.4f}")
        top_models["val_lowest_class_f1"] = top_models["val_lowest_class_f1"].map(lambda x: f"{x:.4f}")
        top_models["gpu_latency_ms"] = top_models["gpu_latency_ms"].map(lambda x: f"{x:.2f} ms")
        top_models["total_params"] = top_models["total_params"].map(lambda x: f"{x/1e6:.2f}M")
        top_models.columns = ["Model Run", "Stage", "Val Macro-F1", "Val Acc", "Worst-Cls F1", "GPU Lat", "Params"]

        tbl = ax.table(cellText=top_models.values, colLabels=top_models.columns, loc="bottom", bbox=[0.01, 0.02, 0.98, 0.36], cellLoc="center")
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(7.6)
        tbl.auto_set_column_width(list(range(len(top_models.columns))))
        pdf.savefig(fig)
        plt.close(fig)

        # Page 2: Complete 28-Species Held-Out Test Metrics Table
        fig = plt.figure(figsize=(11, 8.5))
        fig.patch.set_facecolor("white")
        ax = fig.add_axes([0.03, 0.04, 0.94, 0.90])
        ax.axis("off")
        ax.set_title("Complete Held-Out Test Metrics for All 28 Bangladeshi Freshwater Fish Species", fontsize=13, fontweight="bold", pad=12)

        disp = per_class_full_df.copy()
        disp.columns = [
            "Species", "Total", "Train", "Val", "Test", "Correct", "Errors",
            "FP32 F1", "ONNX F1", "Prec", "Rec", "Mean Conf%"
        ]
        tbl2 = ax.table(cellText=disp.values, colLabels=disp.columns, loc="center", bbox=[0.0, 0.02, 1.0, 0.94], cellLoc="center")
        tbl2.auto_set_font_size(False)
        tbl2.set_fontsize(7.4)
        tbl2.auto_set_column_width(list(range(len(disp.columns))))
        pdf.savefig(fig)
        plt.close(fig)

        # Subsequent pages: All high-res charts & prediction visuals
        for title, img_path in chart_pages:
            if not img_path.exists():
                continue
            fig = plt.figure(figsize=(11, 8.5))
            fig.patch.set_facecolor("white")
            ax = fig.add_axes([0.03, 0.03, 0.94, 0.90])
            ax.imshow(mpimg.imread(img_path))
            ax.axis("off")
            fig.suptitle(title, fontsize=13, fontweight="bold", y=0.97)
            pdf.savefig(fig, dpi=180)
            plt.close(fig)


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    dedup_report = json.loads((PROJECT_ROOT / "artifacts" / "splits" / "dedup_report.json").read_text(encoding="utf-8"))
    bc_df = pd.read_csv(PROJECT_ROOT / "artifacts" / "model_comparison_val.csv")
    fp32_test_report = pd.read_csv(PROJECT_ROOT / "artifacts" / "final_test_report.csv")
    species_info = json.loads((PROJECT_ROOT / "configs" / "species_names.json").read_text(encoding="utf-8"))
    onnx_meta = json.loads((PROJECT_ROOT / "models" / "fishlens_model.json").read_text(encoding="utf-8"))
    threshold = float(onnx_meta.get("confidence_threshold", 0.70))

    pred_df, onnx_metrics = run_onnx_all_test(
        PROJECT_ROOT / "models" / "fishlens_model.onnx",
        PROJECT_ROOT / "artifacts" / "splits" / "test.csv",
        PROJECT_ROOT / "data" / "processed",
        species_info,
        threshold=threshold,
    )
    print(f"ONNX INT8 Full Test Metrics (n={len(pred_df)}):", onnx_metrics)

    per_class_full_df = build_per_class_full_table(pred_df, dedup_report, fp32_test_report)
    p10, p11 = make_all_28_species_grids(pred_df, PROJECT_ROOT / "data" / "processed", species_info)
    make_all_28_individual_cards(pred_df, PROJECT_ROOT / "data" / "processed", species_info)

    p12 = RESULTS_DIR / "12_error_and_hard_cases_analysis.png"
    p13 = RESULTS_DIR / "13_confidence_calibration_and_support.png"
    make_error_and_hard_cases_grid(pred_df, PROJECT_ROOT / "data" / "processed", p12)
    make_confidence_and_support_chart(pred_df, per_class_full_df, threshold, p13)

    chart_pages = [
        ("Dataset Distribution & Leakage-Free 70/15/15 Splits", RESULTS_DIR / "01_dataset_distribution.png"),
        ("Stage A: Frozen Backbone Feature Extraction Comparison", RESULTS_DIR / "02_stage_a_frozen_comparison.png"),
        ("Stage B & Stage C: Model Comparison & Latency Trade-off", RESULTS_DIR / "03_stage_bc_model_comparison.png"),
        ("Stage C: Architectural Ablation Progression", RESULTS_DIR / "04_ablation_progression.png"),
        ("All 28 Species Held-Out Test Predictions (Part 1: Species 1–16)", p10),
        ("All 28 Species Held-Out Test Predictions (Part 2: Species 17–28)", p11),
        ("Honest Error & Hard-Case Inspection on 4,740 Held-Out Test Images", p12),
        ("Confidence Distribution & Class Sample Size vs. Test F1", p13),
        ("Final Held-Out Test: Per-Class F1 Across All 28 Species", RESULTS_DIR / "05_final_test_per_class_f1.png"),
        ("Final Held-Out Test: Normalized Confusion Matrix", RESULTS_DIR / "06_test_confusion_matrix.png"),
        ("Explainability: Grad-CAM Attention Overlays on Validation Photos", RESULTS_DIR / "07_gradcam_visualizations.png"),
        ("Feature Space Adaptation: Frozen Stage A vs. Fine-Tuned Stage C t-SNE", RESULTS_DIR / "08_tsne_frozen_vs_finetuned.png"),
    ]
    pdf_path = RESULTS_DIR / "FishLens_Comprehensive_Results_Report.pdf"
    build_updated_pdf(pdf_path, dedup_report, bc_df, per_class_full_df, onnx_metrics, pred_df, chart_pages)
    print(f"Updated comprehensive PDF with full 4,740-image proof at {pdf_path}")


if __name__ == "__main__":
    main()
