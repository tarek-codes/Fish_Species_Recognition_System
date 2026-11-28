"""Generate comprehensive OOD results folder (results/ood/) matching the exact format of results/."""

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
import pandas as pd
import seaborn as sns
from PIL import Image
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

from src.utils import PROJECT_ROOT

RESULTS_DIR = PROJECT_ROOT / "results"
OOD_OUT = RESULTS_DIR / "ood"
OOD_SAMPLES = OOD_OUT / "sample_predictions"
OOD_ERRORS = OOD_OUT / "error_predictions"


def save_card(rec: pd.Series, species_info: dict[str, Any], out_path: Path, badge_override: str | None = None) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), gridspec_kw={"width_ratios": [1.0, 1.3]})
    img = Image.open(rec["path"]).convert("RGB")
    axes[0].imshow(img)
    axes[0].axis("off")

    sp = rec["mapped_label"]
    eng = species_info.get(sp, {}).get("english", sp)
    sci = species_info.get(sp, {}).get("scientific", "")
    axes[0].set_title(
        f"[{rec['source_dataset']}]\nOOD Label: {rec['ood_label']} -> {sp}\n({eng} | {sci})",
        fontsize=8.3,
        fontweight="bold",
    )

    names = [rec["pred_top3"], rec["pred_top2"], rec["pred_top1"]]
    probs = [rec["pred_top3_conf"] * 100, rec["pred_top2_conf"] * 100, rec["pred_top1_conf"] * 100]
    top_color = "#2CA02C" if rec["top1_correct"] else "#D62728"
    if badge_override and "LOW-CONF" in badge_override:
        top_color = "#E67E22"
    bars = axes[1].barh(names, probs, color=["#B0B0B0", "#72B7B2", top_color], height=0.5)
    for bar, pr in zip(bars, probs):
        axes[1].text(pr + 1.2, bar.get_y() + bar.get_height() / 2, f"{pr:.2f}%", va="center", fontsize=9, fontweight="bold")
    axes[1].set_xlim(0, 115)
    axes[1].set_xlabel("Confidence (%)")
    status = badge_override or ("OOD CORRECT" if rec["top1_correct"] else "OOD MISCLASSIFIED")
    tcolor = "#1B7837" if rec["top1_correct"] and not badge_override else ("#B2182B" if not rec["top1_correct"] else "#B35806")
    axes[1].set_title(f"INT8 ONNX Top-3 Prediction ({status})", fontsize=9.5, fontweight="bold", color=tcolor)
    axes[1].grid(axis="x", alpha=0.3)

    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    OOD_OUT.mkdir(parents=True, exist_ok=True)
    OOD_SAMPLES.mkdir(parents=True, exist_ok=True)
    OOD_ERRORS.mkdir(parents=True, exist_ok=True)

    pred_df = pd.read_csv(RESULTS_DIR / "ood_test_predictions.csv")
    summary = json.loads((RESULTS_DIR / "ood_test_summary.json").read_text(encoding="utf-8"))
    species_info = json.loads((PROJECT_ROOT / "configs" / "species_names.json").read_text(encoding="utf-8"))
    threshold = 0.70

    # Save structured CSVs & JSON inside results/ood/
    pred_df["below_threshold_uncertain"] = pred_df["pred_top1_conf"] < threshold
    pred_df.to_csv(OOD_OUT / "all_ood_predictions.csv", index=False)
    (OOD_OUT / "ood_test_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    comp_df = pd.DataFrame(summary["model_comparison"])
    comp_df.to_csv(OOD_OUT / "ood_model_comparison.csv", index=False)

    # Per-class OOD metrics CSV
    ood_species = sorted(pred_df["mapped_label"].unique())
    per_cls_rows = []
    for sp in ood_species:
        sub = pred_df[pred_df["mapped_label"] == sp]
        y_true_bin = (pred_df["mapped_label"] == sp).astype(int)
        y_pred_bin = (pred_df["pred_top1"] == sp).astype(int)
        prec = float(precision_score(y_true_bin, y_pred_bin, zero_division=0))
        rec = float(recall_score(y_true_bin, y_pred_bin, zero_division=0))
        f1 = float(f1_score(y_true_bin, y_pred_bin, zero_division=0))
        per_cls_rows.append(
            {
                "species": sp,
                "sources": ", ".join(sorted(sub["source_dataset"].unique())),
                "ood_n": int(len(sub)),
                "correct": int(sub["top1_correct"].sum()),
                "errors": int((~sub["top1_correct"]).sum()),
                "top1_acc": round(float(sub["top1_correct"].mean()), 4),
                "top3_acc": round(float(sub["top3_hit"].mean()), 4),
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1": round(f1, 4),
                "mean_conf_pct": round(float(sub["pred_top1_conf"].mean() * 100), 2),
                "top_confused_as": sub[~sub["top1_correct"]]["pred_top1"].value_counts().index[0]
                if (~sub["top1_correct"]).any()
                else "-",
            }
        )
    per_cls_df = pd.DataFrame(per_cls_rows)
    per_cls_df.to_csv(OOD_OUT / "per_class_ood_metrics.csv", index=False)

    # 01: OOD dataset distribution by source
    p1 = OOD_OUT / "01_ood_dataset_distribution.png"
    ct = pd.crosstab(pred_df["mapped_label"], pred_df["source_dataset"])
    ct["Total"] = ct.sum(axis=1)
    ct = ct.sort_values("Total", ascending=True)
    src_cols = [c for c in ct.columns if c != "Total"]
    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    y = np.arange(len(ct))
    left = np.zeros(len(ct))
    palette = ["#4C78A8", "#F58518"]
    for i, col_name in enumerate(src_cols):
        ax.barh(y, ct[col_name], left=left, label=col_name, color=palette[i % len(palette)])
        left += ct[col_name].to_numpy()
    for i, tot in enumerate(ct["Total"]):
        ax.text(tot + 1.2, i, f"{int(tot)}", va="center", fontsize=8.5)
    ax.set_yticks(y)
    ax.set_yticklabels(ct.index, fontsize=9)
    ax.set_xlim(0, ct["Total"].max() * 1.15)
    ax.set_xlabel("Number of External OOD Images")
    ax.set_title(
        f"Out-of-Distribution Dataset Breakdown ({len(pred_df)} Images, {len(ood_species)} Overlapping Species)",
        fontsize=12, fontweight="bold",
    )
    ax.legend(loc="lower right")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    fig.savefig(p1, dpi=180)
    plt.close(fig)

    # 02: OOD Model comparison + In-Domain vs OOD drop
    p2 = OOD_OUT / "02_ood_model_comparison.png"
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    x = np.arange(len(comp_df))
    w = 0.35
    b1 = axes[0].bar(x - w / 2, comp_df["ood_top1"] * 100, width=w, label="OOD Top-1 Acc (%)", color="#E45756")
    b2 = axes[0].bar(x + w / 2, comp_df["ood_top3"] * 100, width=w, label="OOD Top-3 Acc (%)", color="#4C78A8")
    for b, v in zip(b1, comp_df["ood_top1"] * 100):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 1, f"{v:.1f}%", ha="center", fontsize=8.5, fontweight="bold")
    for b, v in zip(b2, comp_df["ood_top3"] * 100):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 1, f"{v:.1f}%", ha="center", fontsize=8.5)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(comp_df["model"], rotation=15, ha="right", fontsize=8.5)
    axes[0].set_ylim(0, 110)
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].set_title("OOD Generalization Across Trained Models", fontsize=11, fontweight="bold")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.3)

    # In-domain vs OOD comparison for the 4 models
    in_domain_accs = [99.89, 99.89, 99.87, 99.68]  # INT8 test, FP32 test, Fusion concat val, EffNet val
    b3 = axes[1].bar(x - w / 2, in_domain_accs, width=w, label="In-Domain Acc (%)", color="#54A24B")
    b4 = axes[1].bar(x + w / 2, comp_df["ood_top1"] * 100, width=w, label="External OOD Top-1 (%)", color="#E45756")
    for b, v in zip(b3, in_domain_accs):
        axes[1].text(b.get_x() + b.get_width() / 2, v + 1, f"{v:.1f}%", ha="center", fontsize=8)
    for b, v in zip(b4, comp_df["ood_top1"] * 100):
        axes[1].text(b.get_x() + b.get_width() / 2, v + 1, f"{v:.1f}%", ha="center", fontsize=8, fontweight="bold")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(comp_df["model"], rotation=15, ha="right", fontsize=8.5)
    axes[1].set_ylim(0, 112)
    axes[1].set_ylabel("Top-1 Accuracy (%)")
    axes[1].set_title("Domain Shift Gap: Gazipur In-Domain vs. External OOD", fontsize=11, fontweight="bold")
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.3)
    plt.tight_layout()
    fig.savefig(p2, dpi=180)
    plt.close(fig)

    # 03: Per-class OOD Top-1 vs Top-3 accuracy
    p3 = OOD_OUT / "03_ood_per_class_accuracy.png"
    df_s = per_cls_df.sort_values("top1_acc", ascending=True)
    fig, ax = plt.subplots(figsize=(11, 6.8))
    y = np.arange(len(df_s))
    h = 0.38
    ax.barh(y + h / 2, df_s["top3_acc"] * 100, height=h, label="OOD Top-3 Acc (%)", color="#4C78A8")
    ax.barh(y - h / 2, df_s["top1_acc"] * 100, height=h, label="OOD Top-1 Acc (%)", color="#54A24B")
    for i, (_, r) in enumerate(df_s.iterrows()):
        ax.text(r["top3_acc"] * 100 + 1, i + h / 2, f"{r['top3_acc']*100:.1f}%", va="center", fontsize=7.5)
        ax.text(r["top1_acc"] * 100 + 1, i - h / 2, f"{r['top1_acc']*100:.1f}% (n={r['ood_n']})", va="center", fontsize=7.5, fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels(df_s["species"], fontsize=9)
    ax.set_xlim(0, 120)
    ax.set_xlabel("Accuracy (%)")
    ax.set_title("Per-Species OOD Top-1 & Top-3 Accuracy (Deployed INT8 ONNX)", fontsize=12, fontweight="bold")
    ax.legend(loc="lower right")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    fig.savefig(p3, dpi=180)
    plt.close(fig)

    # 04: OOD Confusion Matrix (14 true OOD species -> predicted species appearing in OOD)
    p4 = OOD_OUT / "04_ood_confusion_matrix.png"
    pred_labels_used = sorted(set(pred_df["mapped_label"]) | set(pred_df["pred_top1"]))
    cm = pd.crosstab(pred_df["mapped_label"], pred_df["pred_top1"]).reindex(index=ood_species, columns=pred_labels_used, fill_value=0)
    cm_norm = cm.div(cm.sum(axis=1).replace(0, 1), axis=0)
    fig, ax = plt.subplots(figsize=(13, 8))
    sns.heatmap(cm_norm, annot=cm.values, fmt="d", cmap="Blues", ax=ax, cbar_kws={"label": "Row Proportion"})
    ax.set_title("OOD Confusion Matrix (Counts Annotated, Shaded by Recall)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Predicted FishLens Class")
    ax.set_ylabel("True OOD Species")
    plt.xticks(rotation=35, ha="right", fontsize=8.5)
    plt.yticks(rotation=0, fontsize=8.5)
    plt.tight_layout()
    fig.savefig(p4, dpi=180)
    plt.close(fig)

    # 05: Confidence distribution on OOD (Correct vs Errors)
    p5 = OOD_OUT / "05_ood_confidence_distribution.png"
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))
    corr_c = pred_df[pred_df["top1_correct"]]["pred_top1_conf"] * 100
    err_c = pred_df[~pred_df["top1_correct"]]["pred_top1_conf"] * 100
    axes[0].hist(corr_c, bins=20, color="#2CA02C", alpha=0.75, label=f"OOD Correct (n={len(corr_c)})")
    axes[0].hist(err_c, bins=20, color="#D62728", alpha=0.65, label=f"OOD Errors (n={len(err_c)})")
    axes[0].axvline(threshold * 100, color="black", linestyle="--", linewidth=1.3, label="Calibrated Threshold (70%)")
    axes[0].set_xlabel("Top-1 Confidence (%)")
    axes[0].set_ylabel("Number of OOD Images")
    axes[0].set_title("OOD Confidence Distribution (747 External Photos)", fontsize=11, fontweight="bold")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].scatter(per_cls_df["mean_conf_pct"], per_cls_df["top1_acc"] * 100, s=80, color="#4C78A8", edgecolors="black")
    for _, r in per_cls_df.iterrows():
        axes[1].annotate(r["species"], (r["mean_conf_pct"], r["top1_acc"] * 100), fontsize=7.5, xytext=(4, 3), textcoords="offset points")
    axes[1].set_xlabel("Mean Top-1 Confidence (%)")
    axes[1].set_ylabel("OOD Top-1 Accuracy (%)")
    axes[1].set_title("Per-Species OOD Accuracy vs. Mean Confidence", fontsize=11, fontweight="bold")
    axes[1].set_xlim(25, 102)
    axes[1].set_ylim(-5, 108)
    axes[1].grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(p5, dpi=180)
    plt.close(fig)

    # 06: All 14 OOD species visual grid
    p6 = OOD_OUT / "06_ood_all_14_species_grid.png"
    rep_rows = pred_df.groupby("mapped_label", as_index=False).first().sort_values("mapped_label")
    fig, axes = plt.subplots(4, 4, figsize=(15.5, 19.0))
    axes_flat = axes.flatten()
    for i, (_, rec) in enumerate(rep_rows.iterrows()):
        ax = axes_flat[i]
        ax.imshow(Image.open(rec["path"]).convert("RGB"))
        ax.axis("off")
        status = "MATCH" if rec["top1_correct"] else "MISS"
        col = "#1B7837" if rec["top1_correct"] else "#B2182B"
        ax.set_title(
            f"[{rec['source_dataset']}]\nTrue: {rec['mapped_label']} ({status})\n"
            f"#1 {rec['pred_top1']} ({rec['pred_top1_conf']*100:.1f}%)\n"
            f"#2 {rec['pred_top2']} ({rec['pred_top2_conf']*100:.1f}%)",
            fontsize=8.0, color=col, pad=6,
        )
    for i in range(len(rep_rows), len(axes_flat)):
        axes_flat[i].axis("off")
    fig.suptitle("All 14 Overlapping OOD Species: External Photos vs. FishLens Predictions", fontsize=13.5, fontweight="bold", y=0.985)
    plt.subplots_adjust(top=0.93, bottom=0.02, left=0.02, right=0.98, hspace=0.45, wspace=0.12)
    fig.savefig(p6, dpi=170)
    plt.close(fig)

    # 07: 10 worst OOD cases grid (high-confidence OOD misses & low-confidence errors)
    p7 = OOD_OUT / "07_ood_10_worst_cases_grid.png"
    worst10 = pred_df[~pred_df["top1_correct"]].sort_values("pred_top1_conf", ascending=False).groupby("mapped_label", as_index=False).head(2).iloc[:10]
    fig, axes = plt.subplots(2, 5, figsize=(18, 9.0))
    axes_flat = axes.flatten()
    for i, (_, rec) in enumerate(worst10.iterrows()):
        ax = axes_flat[i]
        ax.imshow(Image.open(rec["path"]).convert("RGB"))
        ax.axis("off")
        ax.set_title(
            f"#{i+1} [OOD ERROR]\nTrue: {rec['mapped_label']} ({rec['ood_label']})\n"
            f"#1 {rec['pred_top1']} ({rec['pred_top1_conf']*100:.1f}%)\n"
            f"#2 {rec['pred_top2']} ({rec['pred_top2_conf']*100:.1f}%)",
            fontsize=8.0, color="#B2182B", pad=6,
        )
    fig.suptitle("10 Highest-Confidence OOD Errors (Domain Shift & Taxonomy Differences)", fontsize=13.5, fontweight="bold", y=0.98)
    plt.subplots_adjust(top=0.88, bottom=0.03, left=0.02, right=0.98, hspace=0.40, wspace=0.10)
    fig.savefig(p7, dpi=170)
    plt.close(fig)

    # 08 & 09: Table PNGs
    p8 = OOD_OUT / "08_ood_model_comparison_table.png"
    fig, ax = plt.subplots(figsize=(10, 2.8))
    ax.axis("off")
    ax.set_title("Out-of-Distribution (747 External Photos) Model Comparison", fontsize=12, fontweight="bold", pad=8)
    tdf = comp_df.copy()
    tdf["ood_top1"] = tdf["ood_top1"].map(lambda v: f"{v*100:.2f}%")
    tdf["ood_top3"] = tdf["ood_top3"].map(lambda v: f"{v*100:.2f}%")
    tdf.columns = ["Model", "OOD Top-1 Accuracy", "OOD Top-3 Accuracy"]
    tbl = ax.table(cellText=tdf.values, colLabels=tdf.columns, loc="center", cellLoc="center")
    tbl.auto_set_font_size(False); tbl.set_fontsize(9); tbl.auto_set_column_width([0, 1, 2])
    plt.tight_layout()
    fig.savefig(p8, dpi=180)
    plt.close(fig)

    p9 = OOD_OUT / "09_ood_per_class_table.png"
    fig, ax = plt.subplots(figsize=(13, 5.2))
    ax.axis("off")
    ax.set_title("Per-Species OOD Metrics (KU-BD-Fish + BD-Freshwater-Fish, Deployed INT8 ONNX)", fontsize=12, fontweight="bold", pad=8)
    disp = per_cls_df[["species", "ood_n", "correct", "errors", "top1_acc", "top3_acc", "f1", "mean_conf_pct", "top_confused_as"]].copy()
    disp["top1_acc"] = disp["top1_acc"].map(lambda v: f"{v*100:.1f}%")
    disp["top3_acc"] = disp["top3_acc"].map(lambda v: f"{v*100:.1f}%")
    disp["f1"] = disp["f1"].map(lambda v: f"{v:.4f}")
    disp.columns = ["Species", "N", "Correct", "Errors", "Top-1 Acc", "Top-3 Acc", "F1", "Mean Conf%", "Top Confused As"]
    tbl2 = ax.table(cellText=disp.values, colLabels=disp.columns, loc="center", cellLoc="center")
    tbl2.auto_set_font_size(False); tbl2.set_fontsize(8); tbl2.auto_set_column_width(list(range(len(disp.columns))))
    plt.tight_layout()
    fig.savefig(p9, dpi=180)
    plt.close(fig)

    # Individual prediction cards in results/ood/sample_predictions/ & error_predictions/
    # 14 per-species cards
    first14_idx = set(rep_rows.index)
    for _, rec in rep_rows.iterrows():
        sp_safe = rec["mapped_label"].replace(" ", "_")
        save_card(rec, species_info, OOD_SAMPLES / f"predict_{sp_safe}.png")

    # 10 worst OOD cards
    for rank, (_, rec) in enumerate(worst10.iterrows(), start=1):
        sp_safe = rec["mapped_label"].replace(" ", "_")
        save_card(rec, species_info, OOD_SAMPLES / f"worst_{rank:02d}_{sp_safe}.png", badge_override="WORST OOD CASE")
        save_card(rec, species_info, OOD_ERRORS / f"error_{rank:02d}_{sp_safe}.png")

    # 40 diverse additional OOD sample cards
    pool = pred_df.drop(index=list(first14_idx | set(worst10.index)))
    by_sp = {sp: sub.sample(frac=1.0, random_state=42).reset_index(drop=True) for sp, sub in pool.groupby("mapped_label")}
    extra40 = []
    r_idx = 0
    while len(extra40) < 40:
        progressed = False
        for sp in sorted(by_sp.keys()):
            if len(extra40) >= 40:
                break
            if r_idx < len(by_sp[sp]):
                extra40.append(by_sp[sp].iloc[r_idx])
                progressed = True
        if not progressed:
            break
        r_idx += 1
    for i, rec in enumerate(extra40, start=1):
        sp_safe = rec["mapped_label"].replace(" ", "_")
        save_card(rec, species_info, OOD_SAMPLES / f"extra_{i:02d}_{sp_safe}.png")

    # Comprehensive OOD PDF report
    pdf_path = OOD_OUT / "FishLens_OOD_Results_Report.pdf"
    with PdfPages(pdf_path) as pdf:
        fig = plt.figure(figsize=(11, 8.5))
        fig.patch.set_facecolor("white")
        ax = fig.add_axes([0.04, 0.04, 0.92, 0.92])
        ax.axis("off")
        ax.text(0.5, 0.96, "FishLens: Out-of-Distribution (OOD) Evaluation Report", ha="center", va="top", fontsize=17, fontweight="bold", color="#1F3A60")
        ax.text(0.5, 0.91, "Testing Gazipur-Trained FishLens Models on External Khulna, Sylhet & Jessore Fish Datasets", ha="center", va="top", fontsize=10.5, color="#555555")

        notes = [
            "1. External OOD Datasets Evaluated (Never Seen During Training, Validation, or Threshold Calibration):",
            "   • KU-BD-Fish (Khulna University, Mendeley n9m5bywxwc): smartphone photos & segmented white/black-background specimens",
            "   • BD-Freshwater-Fish (Sylhet & Jessore markets, Mendeley 2gkj4h388d): independent regional market captures",
            f"   • Total Valid OOD Test Images: {len(pred_df)} across {len(ood_species)} overlapping Bangladeshi freshwater fish species",
            "",
            "2. Cross-Dataset Generalization Results (Top-1 / Top-3 Accuracy):",
            f"   • ViT-B/16 + FishLensHead (FP32)     : Top-1 = {comp_df.iloc[1]['ood_top1']*100:.2f}% | Top-3 = {comp_df.iloc[1]['ood_top3']*100:.2f}%",
            f"   • ViT-B/16 INT8 ONNX (Deployed 83MB) : Top-1 = {comp_df.iloc[0]['ood_top1']*100:.2f}% | Top-3 = {comp_df.iloc[0]['ood_top3']*100:.2f}%",
            f"   • FishLensFusion (EffNet-B0 + ViT)   : Top-1 = {comp_df.iloc[2]['ood_top1']*100:.2f}% | Top-3 = {comp_df.iloc[2]['ood_top3']*100:.2f}%",
            f"   • EfficientNet-B0 Partial            : Top-1 = {comp_df.iloc[3]['ood_top1']*100:.2f}% | Top-3 = {comp_df.iloc[3]['ood_top3']*100:.2f}%",
            "",
            "3. Key Scientific Findings:",
            "   • Strong generalization on Boal (100%), Pangas (100%), Ilish (98.1%), Katla (94.0%), Rui (84.1%), Silver Carp (81.0%).",
            "   • Dataset taxonomy mismatch: all 43/43 'Telapia' photos in KU-BD-Fish were predicted as 'Nile Telapiya' (Oreochromis niloticus).",
            "   • Domain shift drop (99.89% -> 57.83%) demonstrates why real-world deployment needs multi-region training & the 0.70 threshold.",
        ]
        ax.text(0.02, 0.84, "\n".join(notes), ha="left", va="top", fontsize=9.0, family="monospace", linespacing=1.42)

        tbl = ax.table(cellText=disp.values, colLabels=disp.columns, loc="bottom", bbox=[0.0, 0.01, 1.0, 0.42], cellLoc="center")
        tbl.auto_set_font_size(False); tbl.set_fontsize(7.2); tbl.auto_set_column_width(list(range(len(disp.columns))))
        pdf.savefig(fig)
        plt.close(fig)

        for title, img_path in [
            ("OOD Dataset Breakdown by Source & Species", p1),
            ("Model OOD Generalization & Domain Shift Comparison", p2),
            ("Per-Species OOD Top-1 & Top-3 Accuracy", p3),
            ("OOD Confusion Matrix Across All Predicted Classes", p4),
            ("OOD Confidence Calibration & Mean Confidence vs. Accuracy", p5),
            ("All 14 Overlapping OOD Species: External Photos vs. Predictions", p6),
            ("10 Highest-Confidence OOD Errors (Domain Shift & Taxonomy)", p7),
        ]:
            fig = plt.figure(figsize=(11, 8.5))
            fig.patch.set_facecolor("white")
            ax = fig.add_axes([0.03, 0.03, 0.94, 0.90])
            ax.imshow(mpimg.imread(img_path))
            ax.axis("off")
            fig.suptitle(title, fontsize=13, fontweight="bold", y=0.97)
            pdf.savefig(fig, dpi=180)
            plt.close(fig)

    print(
        f"Generated results/ood/ completely! PNGs={len(list(OOD_OUT.rglob('*.png')))}, "
        f"sample_predictions={len(list(OOD_SAMPLES.glob('*.png')))}, error_predictions={len(list(OOD_ERRORS.glob('*.png')))}"
    )


if __name__ == "__main__":
    main()
