"""Generate comprehensive visual charts, original-vs-prediction image grids, and a full PDF report in results/."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.image as mpimg
import numpy as np
import onnxruntime as ort
import pandas as pd
import seaborn as sns
from PIL import Image

from src.predict import preprocess_image, softmax
from src.utils import PROJECT_ROOT

RESULTS_DIR = PROJECT_ROOT / "results"
SAMPLES_DIR = RESULTS_DIR / "sample_predictions"


def make_dataset_distribution_chart(dedup_report: dict[str, Any], out_path: Path) -> None:
    per_cls = dedup_report["per_class"]
    rows = []
    for cname, stats in per_cls.items():
        rows.append({"species": cname, **stats})
    df = pd.DataFrame(rows).sort_values("total", ascending=True)

    fig, ax = plt.subplots(figsize=(11, 8.5))
    y = np.arange(len(df))
    ax.barh(y, df["train"], label="Train (70%)", color="#4C78A8")
    ax.barh(y, df["val"], left=df["train"], label="Validation (15%)", color="#F58518")
    ax.barh(y, df["test"], left=df["train"] + df["val"], label="Test (15%)", color="#54A24B")

    ax.set_yticks(y)
    ax.set_yticklabels(df["species"], fontsize=9)
    ax.set_xlabel("Number of Images")
    ax.set_title(
        f"FreshWaterFishBD-28 Class Distribution & Deduplicated 70/15/15 Splits\n"
        f"(Total={dedup_report['valid_images']:,} imgs, 28 classes, {dedup_report['multi_image_duplicate_groups']:,} dup groups isolated)",
        fontsize=12,
        fontweight="bold",
    )
    for idx, total in enumerate(df["total"]):
        ax.text(total + 25, idx, f"{total:,}", va="center", fontsize=8)
    ax.set_xlim(0, df["total"].max() * 1.12)
    ax.legend(loc="lower right")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def make_stage_a_chart(stage_a_df: pd.DataFrame, out_path: Path) -> None:
    pivot = stage_a_df.pivot(index="backbone", columns="classifier", values="val_macro_f1")
    pivot = pivot.sort_values("mlp", ascending=True)

    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    y = np.arange(len(pivot))
    h = 0.25
    ax.barh(y - h, pivot["knn"], height=h, label="k-NN (k=5)", color="#72B7B2")
    ax.barh(y, pivot["linear"], height=h, label="Linear Probe", color="#4C78A8")
    ax.barh(y + h, pivot["mlp"], height=h, label="MLP Head", color="#F58518")

    for i, bb in enumerate(pivot.index):
        ax.text(pivot.loc[bb, "mlp"] + 0.0008, i + h, f"{pivot.loc[bb, 'mlp']:.4f}", va="center", fontsize=8, fontweight="bold")
        ax.text(pivot.loc[bb, "linear"] + 0.0008, i, f"{pivot.loc[bb, 'linear']:.4f}", va="center", fontsize=8)

    ax.set_yticks(y)
    ax.set_yticklabels(pivot.index, fontsize=9)
    ax.set_xlim(0.95, 1.004)
    ax.set_xlabel("Validation Macro-F1")
    ax.set_title("Stage A: Frozen Backbone Feature Extraction Comparison (6 Backbones x 3 Probes)", fontsize=11.5, fontweight="bold")
    ax.legend(loc="lower right")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def make_stage_bc_comparison_chart(bc_df: pd.DataFrame, out_path: Path) -> None:
    df = bc_df.sort_values("best_val_macro_f1", ascending=True).copy()

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.2), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Left: Validation Macro-F1 & Worst-Class F1
    y = np.arange(len(df))
    h = 0.36
    axes[0].barh(y + h / 2, df["best_val_macro_f1"], height=h, label="Val Macro-F1", color="#4C78A8")
    axes[0].barh(y - h / 2, df["val_lowest_class_f1"], height=h, label="Worst-Class Val F1", color="#E45756")
    for i, (_, row) in enumerate(df.iterrows()):
        axes[0].text(row["best_val_macro_f1"] + 0.001, i + h / 2, f"{row['best_val_macro_f1']:.4f}", va="center", fontsize=7.5)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(df["run_name"], fontsize=8)
    axes[0].set_xlim(0.88, 1.012)
    axes[0].set_xlabel("Score")
    axes[0].set_title("Model Accuracy & Worst-Class F1 (Validation)", fontsize=11, fontweight="bold")
    axes[0].legend(loc="lower left", fontsize=8)
    axes[0].grid(axis="x", alpha=0.3)

    # Right: Accuracy vs GPU Latency scatter sized by parameter count
    for stage, color, marker in [("B", "#4C78A8", "o"), ("C", "#F58518", "D")]:
        sub = df[df["stage"] == stage]
        sizes = (sub["total_params"] / 1e6) * 4.5 + 40
        axes[1].scatter(
            sub["gpu_latency_ms"],
            sub["best_val_macro_f1"],
            s=sizes,
            color=color,
            marker=marker,
            alpha=0.82,
            edgecolors="black",
            linewidths=0.6,
            label=f"Stage {stage}",
        )
    for _, row in df.iterrows():
        short = row["run_name"].replace("stageB_", "").replace("stageC_", "").replace("_patch16_224", "")
        dy = -9 if "avg_customhead" in row["run_name"] else 4
        dx = -35 if "cross_attn" in row["run_name"] else 5
        axes[1].annotate(short, (row["gpu_latency_ms"], row["best_val_macro_f1"]), fontsize=7, xytext=(dx, dy), textcoords="offset points")

    axes[1].set_xlabel("GPU Latency (ms / image)")
    axes[1].set_ylabel("Validation Macro-F1")
    axes[1].set_title("Performance vs. Inference Latency (bubble size = params)", fontsize=11, fontweight="bold")
    axes[1].set_xlim(5.0, 26.0)
    axes[1].set_ylim(0.988, 1.0018)
    axes[1].legend(loc="lower left", fontsize=8)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def make_ablation_chart(ablation_df: pd.DataFrame, out_path: Path) -> None:
    df = ablation_df.copy()
    fig, ax = plt.subplots(figsize=(11, 5.0))
    x = np.arange(len(df))
    colors = ["#4C78A8", "#54A24B", "#54A24B", "#F58518", "#F58518", "#F58518"]
    bars = ax.bar(x, df["best_val_macro_f1"], color=colors[: len(df)], width=0.55)
    for bar, v in zip(bars, df["best_val_macro_f1"]):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.00015, f"{v:.4f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    labels = [s.replace("vit_base_patch16_224", "ViT-B/16").replace("efficientnet_b0", "EffNet-B0") for s in df["ablation_step"]]
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=18, ha="right", fontsize=8.5)
    ax.set_ylim(0.996, 1.001)
    ax.set_ylabel("Validation Macro-F1")
    ax.set_title("Stage C Architectural Ablation: Custom Head, Pooling & CNN+ViT Fusion", fontsize=11.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def make_final_test_per_class_chart(test_report_df: pd.DataFrame, out_path: Path) -> None:
    df = test_report_df.sort_values("f1", ascending=True).copy()
    fig, ax = plt.subplots(figsize=(11, 8.2))
    y = np.arange(len(df))
    colors = ["#E45756" if v < 0.99 else "#54A24B" for v in df["f1"]]
    ax.barh(y, df["f1"], color=colors)
    ax.axvline(0.85, color="red", linestyle="--", linewidth=1.2, label="Aspirational min class target (0.85)")
    ax.axvline(0.95, color="orange", linestyle=":", linewidth=1.2, label="Aspirational Macro-F1 target (0.95)")
    for i, (_, row) in enumerate(df.iterrows()):
        ax.text(row["f1"] + 0.001, i, f"{row['f1']:.4f} (n={int(row['support'])})", va="center", fontsize=8)
    ax.set_yticks(y)
    ax.set_yticklabels(df["class_name"], fontsize=9)
    ax.set_xlim(0.82, 1.035)
    ax.set_xlabel("Held-Out Test F1 Score")
    ax.set_title("Final Held-Out Test Per-Class F1 Across All 28 Species (Overall Test Macro-F1 = 0.9984)", fontsize=11.5, fontweight="bold")
    ax.legend(loc="lower left")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def run_onnx_on_test_samples(
    onnx_path: Path,
    test_csv: Path,
    processed_dir: Path,
    species_info: dict[str, Any],
) -> pd.DataFrame:
    """Run the frozen deployed ONNX model on held-out test images to produce visual prediction cards."""
    meta = json.loads(onnx_path.with_suffix(".json").read_text(encoding="utf-8"))
    class_names: list[str] = meta["class_names"]
    image_size = int(meta.get("image_size", 224))
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    test_df = pd.read_csv(test_csv)
    # Pick 12 diverse species including minority classes & major classes
    priority_species = [
        "Rui", "Ilish", "Katla", "Aair", "Taki", "Boal",
        "Grass Carp", "Black Roi", "Mrigel", "Shorputi", "Shing", "Telapiya",
    ]
    selected_rows = []
    for sp in priority_species:
        sub = test_df[test_df["label"] == sp]
        if len(sub):
            selected_rows.append(sub.iloc[0])

    records = []
    for row in selected_rows:
        img_path = processed_dir / row["rel_path"]
        with Image.open(img_path) as im:
            x = preprocess_image(im, image_size=image_size)
        logits = sess.run(["logits"], {"input": x})[0]
        probs = softmax(logits)[0]
        top3_idx = np.argsort(probs)[::-1][:3]
        top_preds = [
            {
                "species": class_names[int(i)],
                "english": species_info.get(class_names[int(i)], {}).get("english", class_names[int(i)]),
                "prob": float(probs[int(i)]),
            }
            for i in top3_idx
        ]
        records.append(
            {
                "img_path": str(img_path),
                "rel_path": row["rel_path"],
                "true_label": row["label"],
                "true_english": species_info.get(row["label"], {}).get("english", row["label"]),
                "true_scientific": species_info.get(row["label"], {}).get("scientific", ""),
                "pred_label": top_preds[0]["species"],
                "pred_prob": top_preds[0]["prob"],
                "correct": row["label"] == top_preds[0]["species"],
                "top3": top_preds,
            }
        )
    return pd.DataFrame(records)


def make_original_vs_prediction_grid(samples_df: pd.DataFrame, out_path: Path) -> None:
    """Create a 3x4 visual grid of Original Fish Photos vs Top-3 Model Predictions."""
    n = len(samples_df)
    cols = 4
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(15.5, 5.2 * rows))
    axes_flat = axes.flatten()

    for idx, (_, rec) in enumerate(samples_df.iterrows()):
        ax = axes_flat[idx]
        img = Image.open(rec["img_path"]).convert("RGB")
        ax.imshow(img)
        ax.axis("off")

        top_lines = "\n".join(
            [f"#{r+1} {p['species']} ({p['prob']*100:.1f}%)" for r, p in enumerate(rec["top3"])]
        )
        status = "MATCH" if rec["correct"] else "MISMATCH"
        title_color = "#1B7837" if rec["correct"] else "#B2182B"
        ax.set_title(
            f"Original: {rec['true_label']} ({rec['true_english']})\n"
            f"Predicted [{status}]:\n{top_lines}",
            fontsize=8.5,
            color=title_color,
            pad=8,
        )

    for idx in range(n, len(axes_flat)):
        axes_flat[idx].axis("off")

    fig.suptitle(
        "Held-Out Test Images: Original Species vs. Deployed FishLens INT8 ONNX Predictions",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )
    plt.subplots_adjust(top=0.90, bottom=0.02, left=0.02, right=0.98, hspace=0.42, wspace=0.12)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def make_individual_prediction_cards(samples_df: pd.DataFrame, out_dir: Path) -> None:
    """Save standalone input-photo + prediction-bar-chart cards for sample species."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for _, rec in samples_df.iloc[:6].iterrows():
        fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), gridspec_kw={"width_ratios": [1.0, 1.3]})
        img = Image.open(rec["img_path"]).convert("RGB")
        axes[0].imshow(img)
        axes[0].axis("off")
        axes[0].set_title(
            f"Original Test Image\n{rec['true_label']} ({rec['true_english']})\n[{rec['true_scientific']}]",
            fontsize=9.5,
            fontweight="bold",
        )

        top3 = rec["top3"][::-1]
        names = [f"{p['species']} ({p['english']})" for p in top3]
        probs = [p["prob"] * 100.0 for p in top3]
        bar_colors = ["#B0B0B0", "#72B7B2", "#2CA02C" if rec["correct"] else "#D62728"]
        bars = axes[1].barh(names, probs, color=bar_colors, height=0.5)
        for bar, pr in zip(bars, probs):
            axes[1].text(pr + 1.2, bar.get_y() + bar.get_height() / 2, f"{pr:.2f}%", va="center", fontsize=9, fontweight="bold")
        axes[1].set_xlim(0, 115)
        axes[1].set_xlabel("Confidence (%)")
        axes[1].set_title(f"Model Top-3 Prediction ({'CORRECT' if rec['correct'] else 'INCORRECT'})", fontsize=10, fontweight="bold")
        axes[1].grid(axis="x", alpha=0.3)

        plt.tight_layout()
        safe_name = rec["true_label"].replace(" ", "_")
        fig.savefig(out_dir / f"predict_{safe_name}.png", dpi=160)
        plt.close(fig)


def build_comprehensive_pdf(
    pdf_path: Path,
    dedup_report: dict[str, Any],
    stage_a_df: pd.DataFrame,
    bc_df: pd.DataFrame,
    test_report_df: pd.DataFrame,
    chart_paths: list[tuple[str, Path]],
) -> None:
    """Assemble all executive tables, charts, and original-vs-prediction visuals into one PDF."""
    with PdfPages(pdf_path) as pdf:
        # Page 1: Executive Summary & KPI Overview
        fig = plt.figure(figsize=(11, 8.5))
        fig.patch.set_facecolor("white")
        ax = fig.add_axes([0.05, 0.05, 0.9, 0.9])
        ax.axis("off")

        ax.text(0.5, 0.95, "FishLens: Comprehensive Experimental & Prediction Results", ha="center", va="top", fontsize=18, fontweight="bold", color="#1F3A60")
        ax.text(0.5, 0.90, "28 Bangladeshi Freshwater Fish Species | FreshWaterFishBD-28 | SICIP Final Project", ha="center", va="top", fontsize=11, color="#555555")

        summary_lines = [
            "1. Dataset & Leakage-Free Splits:",
            f"   • Total images scanned: {dedup_report['valid_images']:,} across {dedup_report['num_classes']} species (0 corrupt files)",
            f"   • Perceptual-hash dedup (threshold<=6): {dedup_report['multi_image_duplicate_groups']:,} duplicate groups ({dedup_report['images_inside_duplicate_groups']:,} images) + 1 cross-class dup isolated",
            f"   • Group-safe 70/15/15 splits: Train={dedup_report['split_counts']['train']:,} | Val={dedup_report['split_counts']['val']:,} | Test={dedup_report['split_counts']['test']:,}",
            "",
            "2. Model Selection & Architecture Winner (Selected Strictly on Validation Macro-F1):",
            "   • Stage A Winner (Frozen Features): MobileNetV3-Large MLP (0.9944), ViT-B/16 Linear (0.9908) & MLP (0.9942)",
            "   • Stage B Winner (Fine-Tuning Depth): ViT-B/16 Full Fine-Tune + Linear (0.9992 Val Macro-F1)",
            "   • Stage C Winner (Custom Architecture): ViT-B/16 Full Fine-Tune + FishLensHead (1.0000 Val Macro-F1, 7.69 ms GPU)",
            "   • FishLensFusion (EfficientNet-B0 + ViT-B/16, partial): concat=0.9984, gated=0.9981, cross_attn=0.9978",
            "",
            "3. Final Held-Out Test Assessment (Evaluated Once on 4,740 Test Images) & Deployment:",
            "   • Test Macro-F1: 0.9984 (Target >= 0.95 MET)   |   Test Top-1 Accuracy: 0.9989   |   Top-3 Accuracy: 0.9996",
            "   • Test Macro Precision: 0.9989   |   Test Macro Recall: 0.9979   |   Lowest Class Test F1: 0.9752 (Grass Carp, Target >= 0.85 MET)",
            "   • Deployed INT8 ONNX: 83.25 MB (<100 MB limit) | 74.63 ms/img CPU latency | Confidence threshold: 0.70",
        ]
        ax.text(0.03, 0.82, "\n".join(summary_lines), ha="left", va="top", fontsize=9.8, family="monospace", linespacing=1.45)

        # Compact Top Models Table at bottom of Page 1
        top_models = bc_df.sort_values("best_val_macro_f1", ascending=False).head(8)[
            ["run_name", "stage", "best_val_macro_f1", "val_accuracy", "val_lowest_class_f1", "gpu_latency_ms", "total_params"]
        ].copy()
        top_models["best_val_macro_f1"] = top_models["best_val_macro_f1"].map(lambda x: f"{x:.4f}")
        top_models["val_accuracy"] = top_models["val_accuracy"].map(lambda x: f"{x:.4f}")
        top_models["val_lowest_class_f1"] = top_models["val_lowest_class_f1"].map(lambda x: f"{x:.4f}")
        top_models["gpu_latency_ms"] = top_models["gpu_latency_ms"].map(lambda x: f"{x:.2f} ms")
        top_models["total_params"] = top_models["total_params"].map(lambda x: f"{x/1e6:.2f}M")
        top_models.columns = ["Model Run", "Stage", "Val Macro-F1", "Val Acc", "Worst-Cls F1", "GPU Lat", "Params"]

        tbl = ax.table(
            cellText=top_models.values,
            colLabels=top_models.columns,
            loc="bottom",
            bbox=[0.02, 0.02, 0.96, 0.30],
            cellLoc="center",
        )
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(7.5)
        tbl.auto_set_column_width(list(range(len(top_models.columns))))
        pdf.savefig(fig)
        plt.close(fig)

        # Subsequent Pages: High-res embedded visualizations
        for title, img_path in chart_paths:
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
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)

    dedup_report = json.loads((PROJECT_ROOT / "artifacts" / "splits" / "dedup_report.json").read_text(encoding="utf-8"))
    stage_a_df = pd.read_csv(PROJECT_ROOT / "artifacts" / "stage_a_results.csv")
    bc_df = pd.read_csv(PROJECT_ROOT / "artifacts" / "model_comparison_val.csv")
    ablation_df = pd.read_csv(PROJECT_ROOT / "artifacts" / "ablation_val.csv")
    test_report_df = pd.read_csv(PROJECT_ROOT / "artifacts" / "final_test_report.csv")
    species_info = json.loads((PROJECT_ROOT / "configs" / "species_names.json").read_text(encoding="utf-8"))

    # Save unified comparison CSV in results/
    bc_df.to_csv(RESULTS_DIR / "model_comparison_summary.csv", index=False)

    p1 = RESULTS_DIR / "01_dataset_distribution.png"
    p2 = RESULTS_DIR / "02_stage_a_frozen_comparison.png"
    p3 = RESULTS_DIR / "03_stage_bc_model_comparison.png"
    p4 = RESULTS_DIR / "04_ablation_progression.png"
    p5 = RESULTS_DIR / "05_final_test_per_class_f1.png"
    p6 = RESULTS_DIR / "06_test_confusion_matrix.png"
    p7 = RESULTS_DIR / "07_gradcam_visualizations.png"
    p8 = RESULTS_DIR / "08_tsne_frozen_vs_finetuned.png"
    p9 = RESULTS_DIR / "09_original_vs_prediction_grid.png"

    make_dataset_distribution_chart(dedup_report, p1)
    make_stage_a_chart(stage_a_df, p2)
    make_stage_bc_comparison_chart(bc_df, p3)
    make_ablation_chart(ablation_df, p4)
    make_final_test_per_class_chart(test_report_df, p5)

    # Copy existing confusion matrix, Grad-CAM, and t-SNE into results/ for one-stop browsing
    for src_name, dst in [
        ("test_confusion_matrix.png", p6),
        ("gradcam_examples.png", p7),
        ("tsne_finetuned_comparison.png", p8),
    ]:
        src = PROJECT_ROOT / "screenshots" / src_name
        if src.exists():
            dst.write_bytes(src.read_bytes())

    # Run deployed INT8 ONNX model on 12 diverse held-out test images
    samples_df = run_onnx_on_test_samples(
        PROJECT_ROOT / "models" / "fishlens_model.onnx",
        PROJECT_ROOT / "artifacts" / "splits" / "test.csv",
        PROJECT_ROOT / "data" / "processed",
        species_info,
    )
    make_original_vs_prediction_grid(samples_df, p9)
    make_individual_prediction_cards(samples_df, SAMPLES_DIR)

    # Build comprehensive multi-page PDF
    pdf_path = RESULTS_DIR / "FishLens_Comprehensive_Results_Report.pdf"
    charts_for_pdf = [
        ("Dataset Distribution & Leakage-Free 70/15/15 Splits", p1),
        ("Stage A: Frozen Backbone Feature Extraction Comparison", p2),
        ("Stage B & Stage C: Model Comparison & Latency Trade-off", p3),
        ("Stage C: Architectural Ablation Progression", p4),
        ("Held-Out Test: Original Fish Photos vs. Model Predictions", p9),
        ("Final Held-Out Test: Per-Class F1 Across All 28 Species", p5),
        ("Final Held-Out Test: Normalized Confusion Matrix", p6),
        ("Explainability: Grad-CAM Attention Overlays on Validation Photos", p7),
        ("Feature Space Adaptation: Frozen Stage A vs. Fine-Tuned Stage C t-SNE", p8),
    ]
    build_comprehensive_pdf(pdf_path, dedup_report, stage_a_df, bc_df, test_report_df, charts_for_pdf)

    print(f"Generated all results in {RESULTS_DIR}")
    print(f"Comprehensive PDF saved to {pdf_path}")


if __name__ == "__main__":
    main()
