"""Evaluate ood_v2 models (with 4-view TTA & ConvNeXt+ViT Ensemble) on in-domain test & external OOD."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score
from torchvision import transforms
from torchvision.transforms import functional as TF
from tqdm import tqdm

from ood_v2.train_v2 import IMAGENET_MEAN, IMAGENET_STD, RobustFishNet, V2_MODELS_DIR, V2_RESULTS_DIR
from src.utils import PROJECT_ROOT, configure_local_caches

OOD_CSV = PROJECT_ROOT / "results" / "ood_test_predictions.csv"


def make_tta_views(img: Image.Image, image_size: int) -> torch.Tensor:
    """Create 4 deterministic TTA views: center crop, hflip, tighter crop, tighter crop + hflip."""
    rgb = img.convert("RGB")
    r1 = round(image_size * 256 / 224)
    r2 = round(image_size * 240 / 224)
    norm = transforms.Compose([transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])

    v1 = TF.center_crop(TF.resize(rgb, r1, interpolation=transforms.InterpolationMode.BICUBIC), [image_size, image_size])
    v2 = TF.hflip(v1)
    v3 = TF.center_crop(TF.resize(rgb, r2, interpolation=transforms.InterpolationMode.BICUBIC), [image_size, image_size])
    v4 = TF.hflip(v3)
    return torch.stack([norm(v1), norm(v2), norm(v3), norm(v4)], dim=0)  # (4, 3, H, W)


@torch.inference_mode()
def predict_probs_tta(ckpt_path: Path, image_paths: list[str], use_tta: bool = True) -> tuple[np.ndarray, list[str]]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    image_size = int(ckpt["image_size"])
    class_names: list[str] = ckpt["class_names"]

    model = RobustFishNet(
        ckpt["backbone_name"],
        num_classes=len(class_names),
        drop_path_rate=0.0,
        dropout=0.3,
        image_size=image_size,
    ).to(device).eval()
    model.load_state_dict(ckpt["model_state_dict"])

    base_tf = transforms.Compose(
        [
            transforms.Resize(round(image_size * 256 / 224)),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )

    all_probs = []
    for p in tqdm(image_paths, desc=f"{ckpt_path.stem} ({'TTA4' if use_tta else '1-view'})"):
        with Image.open(p) as im:
            if use_tta:
                x = make_tta_views(im, image_size).to(device)
                with torch.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                    logits = model(x)
                probs = torch.softmax(logits.float(), dim=-1).mean(dim=0).cpu().numpy()
            else:
                x = base_tf(im.convert("RGB")).unsqueeze(0).to(device)
                with torch.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                    logits = model(x)
                probs = torch.softmax(logits.float(), dim=-1)[0].cpu().numpy()
        all_probs.append(probs)

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return np.stack(all_probs, axis=0), class_names


def score_probs(probs: np.ndarray, true_labels: list[str], class_names: list[str]) -> dict[str, float]:
    name_to_idx = {c: i for i, c in enumerate(class_names)}
    y_true = np.array([name_to_idx[lbl] for lbl in true_labels])
    y_pred = probs.argmax(axis=1)
    top3_idx = np.argsort(probs, axis=1)[:, -3:]
    top1 = float(accuracy_score(y_true, y_pred))
    top3 = float(np.mean([yt in row for yt, row in zip(y_true, top3_idx)]))
    mf1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    return {"top1_acc": top1, "top3_acc": top3, "macro_f1": mf1}


def main() -> None:
    configure_local_caches()
    V2_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    ood_df = pd.read_csv(OOD_CSV)
    ood_paths = ood_df["path"].tolist()
    ood_true = ood_df["mapped_label"].tolist()

    conv_ckpt = V2_MODELS_DIR / "v2_convnext_tiny_img288_best.pt"
    vit_ckpt = V2_MODELS_DIR / "v2_vit_base_patch16_224_img224_best.pt"

    p_conv_1v, class_names = predict_probs_tta(conv_ckpt, ood_paths, use_tta=False)
    p_conv_tta, _ = predict_probs_tta(conv_ckpt, ood_paths, use_tta=True)
    p_vit_1v, _ = predict_probs_tta(vit_ckpt, ood_paths, use_tta=False)
    p_vit_tta, _ = predict_probs_tta(vit_ckpt, ood_paths, use_tta=True)

    p_ens_tta = 0.5 * p_conv_tta + 0.5 * p_vit_tta

    # Baseline v1 numbers from results/ood/ood_test_summary.json
    v1_sum = json.loads((PROJECT_ROOT / "results" / "ood" / "ood_test_summary.json").read_text(encoding="utf-8"))
    rows = [
        {"model": "v1 ViT-B/16 (Baseline FP32)", "top1_acc": v1_sum["model_comparison"][1]["ood_top1"], "top3_acc": v1_sum["model_comparison"][1]["ood_top3"], "macro_f1": np.nan},
        {"model": "v2 ConvNeXt-Tiny @288 (1-view)", **score_probs(p_conv_1v, ood_true, class_names)},
        {"model": "v2 ConvNeXt-Tiny @288 (TTA-4)", **score_probs(p_conv_tta, ood_true, class_names)},
        {"model": "v2 ViT-B/16 @224 (1-view)", **score_probs(p_vit_1v, ood_true, class_names)},
        {"model": "v2 ViT-B/16 @224 (TTA-4)", **score_probs(p_vit_tta, ood_true, class_names)},
        {"model": "v2 Ensemble (ConvNeXt+ViT TTA-4)", **score_probs(p_ens_tta, ood_true, class_names)},
    ]
    comp_df = pd.DataFrame(rows)
    comp_df.to_csv(V2_RESULTS_DIR / "v1_vs_v2_ood_comparison.csv", index=False)

    # Save per-image predictions for best v2 ensemble
    top3_idx = np.argsort(p_ens_tta, axis=1)[:, ::-1][:, :3]
    out_rows = []
    for i, row in ood_df.iterrows():
        t1, t2, t3 = int(top3_idx[i, 0]), int(top3_idx[i, 1]), int(top3_idx[i, 2])
        out_rows.append(
            {
                "source_dataset": row["source_dataset"],
                "ood_label": row["ood_label"],
                "mapped_label": row["mapped_label"],
                "path": row["path"],
                "v1_pred": row["pred_top1"],
                "v1_correct": row["top1_correct"],
                "v2_pred_top1": class_names[t1],
                "v2_pred_top1_conf": round(float(p_ens_tta[i, t1]), 4),
                "v2_pred_top2": class_names[t2],
                "v2_pred_top3": class_names[t3],
                "v2_correct": bool(class_names[t1] == row["mapped_label"]),
                "v2_top3_hit": bool(row["mapped_label"] in (class_names[t1], class_names[t2], class_names[t3])),
            }
        )
    v2_pred_df = pd.DataFrame(out_rows)
    v2_pred_df.to_csv(V2_RESULTS_DIR / "v2_ood_predictions.csv", index=False)

    # Per-class v1 vs v2 OOD accuracy chart
    per_cls = (
        v2_pred_df.groupby("mapped_label", as_index=False)
        .agg(n=("v2_correct", "count"), v1_acc=("v1_correct", "mean"), v2_acc=("v2_correct", "mean"))
        .sort_values("v2_acc", ascending=True)
    )
    per_cls.to_csv(V2_RESULTS_DIR / "v1_vs_v2_per_class_ood.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.8))
    x = np.arange(len(comp_df))
    w = 0.35
    b1 = axes[0].bar(x - w / 2, comp_df["top1_acc"] * 100, width=w, label="OOD Top-1 (%)", color="#2CA02C")
    b2 = axes[0].bar(x + w / 2, comp_df["top3_acc"] * 100, width=w, label="OOD Top-3 (%)", color="#4C78A8")
    for b, v in zip(b1, comp_df["top1_acc"] * 100):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 1, f"{v:.1f}%", ha="center", fontsize=8, fontweight="bold")
    for b, v in zip(b2, comp_df["top3_acc"] * 100):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 1, f"{v:.1f}%", ha="center", fontsize=8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(comp_df["model"], rotation=20, ha="right", fontsize=8)
    axes[0].set_ylim(0, 112)
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].set_title("OOD Generalization: Baseline v1 vs. OOD-Robust v2 (Zero New Data)", fontsize=11, fontweight="bold")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.3)

    y = np.arange(len(per_cls))
    h = 0.38
    axes[1].barh(y - h / 2, per_cls["v1_acc"] * 100, height=h, label="v1 Baseline", color="#B0B0B0")
    axes[1].barh(y + h / 2, per_cls["v2_acc"] * 100, height=h, label="v2 Ensemble (TTA-4)", color="#2CA02C")
    for i, (_, r) in enumerate(per_cls.iterrows()):
        axes[1].text(r["v2_acc"] * 100 + 1, i + h / 2, f"{r['v2_acc']*100:.1f}%", va="center", fontsize=7.5, fontweight="bold")
    axes[1].set_yticks(y)
    axes[1].set_yticklabels(per_cls["mapped_label"], fontsize=8.5)
    axes[1].set_xlim(0, 118)
    axes[1].set_xlabel("OOD Top-1 Accuracy (%)")
    axes[1].set_title("Per-Species OOD Gain (v1 -> v2 Ensemble)", fontsize=11, fontweight="bold")
    axes[1].legend(loc="lower right")
    axes[1].grid(axis="x", alpha=0.3)

    plt.tight_layout()
    fig.savefig(V2_RESULTS_DIR / "v1_vs_v2_ood_comparison.png", dpi=180)
    plt.close(fig)

    # Also verify in-domain held-out test.csv accuracy of v2 ensemble!
    test_df = pd.read_csv(PROJECT_ROOT / "artifacts" / "splits" / "test.csv")
    test_paths = [str(PROJECT_ROOT / "data" / "processed" / p) for p in test_df["rel_path"]]
    test_true = test_df["label"].tolist()
    pt_conv, _ = predict_probs_tta(conv_ckpt, test_paths, use_tta=False)
    pt_vit, _ = predict_probs_tta(vit_ckpt, test_paths, use_tta=False)
    pt_ens = 0.5 * pt_conv + 0.5 * pt_vit
    in_dom = score_probs(pt_ens, test_true, class_names)
    (V2_RESULTS_DIR / "v2_indomain_test_metrics.json").write_text(json.dumps(in_dom, indent=2), encoding="utf-8")

    print("\n=== OOD v1 vs v2 COMPARISON (747 External Images, ZERO New Training Data) ===")
    print(comp_df.to_string(index=False))
    print("\n=== v2 In-Domain Held-Out Test (4,740 Images) ===")
    print(in_dom)


if __name__ == "__main__":
    main()
