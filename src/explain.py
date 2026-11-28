"""Stage C / Section 10.2 explainability: Grad-CAM & frozen vs fine-tuned t-SNE on validation ONLY."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import normalize

from src.dataset import build_transforms, make_dataloader
from src.evaluate import load_checkpoint_model
from src.utils import PROJECT_ROOT, configure_local_caches


def vit_reshape_transform(tensor: torch.Tensor, height: int = 14, width: int = 14) -> torch.Tensor:
    """Reshape ViT token tensor (B, 1+HW, C) into spatial (B, C, H, W) for Grad-CAM."""
    result = tensor[:, 1:, :].reshape(tensor.size(0), height, width, tensor.size(2))
    return result.permute(0, 3, 1, 2).contiguous()


def generate_gradcam_grid(ckpt_path: Path, out_path: Path, num_samples: int = 6) -> None:
    """Generate Grad-CAM overlays on diverse validation images."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg, class_names = load_checkpoint_model(ckpt_path, device)

    splits_dir = PROJECT_ROOT / cfg["paths"]["splits_dir"]
    processed_dir = PROJECT_ROOT / cfg["paths"]["processed_dir"]
    val_df = pd.read_csv(splits_dir / "val.csv")
    image_size = int(cfg["data"]["image_size"])
    tf = build_transforms(image_size=image_size, is_train=False)

    # Pick 6 diverse species from validation set
    chosen_rows = val_df.groupby("label", as_index=False).first().iloc[:num_samples]

    # Determine target layer for Grad-CAM
    is_vit = "vit" in ckpt_path.stem
    if is_vit and hasattr(model, "backbone") and hasattr(model.backbone, "blocks"):
        target_layers = [model.backbone.blocks[-1].norm1]
        cam = GradCAM(model=model, target_layers=target_layers, reshape_transform=vit_reshape_transform)
    elif hasattr(model, "cnn"):
        # FishLensFusion CNN branch
        target_layers = [model.cnn.conv_head if hasattr(model.cnn, "conv_head") else list(model.cnn.children())[-2]]
        cam = GradCAM(model=model, target_layers=target_layers)
    else:
        target_layers = [list(model.backbone.children())[-2]]
        cam = GradCAM(model=model, target_layers=target_layers)

    fig, axes = plt.subplots(2, num_samples, figsize=(3.2 * num_samples, 6.5))
    for col, (_, row) in enumerate(chosen_rows.iterrows()):
        img_path = processed_dir / row["rel_path"]
        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
        x = tf(rgb).unsqueeze(0).to(device)

        with torch.no_grad():
            logits = model(x)
            probs = torch.softmax(logits, dim=-1)[0]
            pred_idx = int(probs.argmax().item())
            conf = float(probs[pred_idx].item())

        grayscale_cam = cam(input_tensor=x, targets=[ClassifierOutputTarget(pred_idx)])[0]
        vis_img = np.asarray(rgb.resize((image_size, image_size)), dtype=np.float32) / 255.0
        overlay = show_cam_on_image(vis_img, grayscale_cam, use_rgb=True)

        axes[0, col].imshow(vis_img)
        axes[0, col].set_title(f"True: {row['label']}", fontsize=9)
        axes[0, col].axis("off")

        axes[1, col].imshow(overlay)
        axes[1, col].set_title(f"Pred: {class_names[pred_idx]} ({conf*100:.1f}%)", fontsize=9)
        axes[1, col].axis("off")

    fig.suptitle(f"Grad-CAM Validation Explanations ({ckpt_path.stem})", fontsize=12)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved Grad-CAM grid to {out_path}")


@torch.inference_mode()
def generate_frozen_vs_finetuned_tsne(
    frozen_npz: Path,
    ckpt_path: Path,
    out_path: Path,
    seed: int = 42,
) -> None:
    """Plot Stage A frozen vs Stage C fine-tuned validation embeddings side by side."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg, class_names = load_checkpoint_model(ckpt_path, device)
    splits_dir = PROJECT_ROOT / cfg["paths"]["splits_dir"]
    processed_dir = PROJECT_ROOT / cfg["paths"]["processed_dir"]

    val_loader = make_dataloader(
        splits_dir / "val.csv",
        processed_dir,
        image_size=int(cfg["data"]["image_size"]),
        batch_size=64,
        is_train=False,
        num_workers=int(cfg["data"]["num_workers"]),
    )

    ft_feats, ft_labels = [], []
    for imgs, targets in val_loader:
        imgs = imgs.to(device, non_blocking=True)
        emb = model.extract_embedding(imgs)
        ft_feats.append(emb.cpu().numpy())
        ft_labels.append(targets.numpy())
    x_ft = normalize(np.concatenate(ft_feats, axis=0).astype(np.float32), norm="l2")
    y_val = np.concatenate(ft_labels, axis=0)

    frozen = np.load(frozen_npz)
    x_fr = normalize(frozen["X_val"].astype(np.float32), norm="l2")

    sil_fr = float(silhouette_score(x_fr, y_val, metric="cosine", sample_size=min(3000, len(y_val)), random_state=seed))
    sil_ft = float(silhouette_score(x_ft, y_val, metric="cosine", sample_size=min(3000, len(y_val)), random_state=seed))

    rng = np.random.default_rng(seed)
    idx = np.arange(len(y_val))
    if len(idx) > 3000:
        idx = rng.choice(idx, size=3000, replace=False)

    emb_fr = TSNE(n_components=2, perplexity=30, init="pca", learning_rate="auto", random_state=seed).fit_transform(x_fr[idx])
    emb_ft = TSNE(n_components=2, perplexity=30, init="pca", learning_rate="auto", random_state=seed).fit_transform(x_ft[idx])

    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5))
    palette = sns.color_palette("husl", len(class_names))
    for c_idx, cname in enumerate(class_names):
        m = y_val[idx] == c_idx
        if m.any():
            axes[0].scatter(emb_fr[m, 0], emb_fr[m, 1], s=8, alpha=0.7, color=palette[c_idx], label=cname)
            axes[1].scatter(emb_ft[m, 0], emb_ft[m, 1], s=8, alpha=0.7, color=palette[c_idx], label=cname)

    axes[0].set_title(f"Stage A Frozen ViT-B/16 (cosine silhouette={sil_fr:.3f})")
    axes[1].set_title(f"Stage C Fine-tuned ViT-B/16 + FishLensHead (cosine silhouette={sil_ft:.3f})")
    axes[1].legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=7, markerscale=1.8)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved frozen vs fine-tuned t-SNE comparison to {out_path} (sil: {sil_fr:.3f} -> {sil_ft:.3f})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Grad-CAM and t-SNE explainability plots on validation.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--frozen-npz", default="artifacts/features/vit_base_patch16_224.npz")
    args = parser.parse_args()

    configure_local_caches()
    ckpt = Path(args.checkpoint)
    if not ckpt.is_absolute():
        ckpt = PROJECT_ROOT / ckpt
    screenshots_dir = PROJECT_ROOT / "screenshots"

    generate_gradcam_grid(ckpt, screenshots_dir / "gradcam_examples.png")
    generate_frozen_vs_finetuned_tsne(
        PROJECT_ROOT / args.frozen_npz,
        ckpt,
        screenshots_dir / "tsne_finetuned_comparison.png",
    )


if __name__ == "__main__":
    main()
