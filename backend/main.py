"""Multi-Model FastAPI REST API backend for FishLens (supports single, batch, and 1-click all-model comparison)."""

from __future__ import annotations

import base64
import io
import json
import math
import os
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import pandas as pd
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from PIL import Image
from torchvision import transforms

from src.models import FishLensHead, build_model_from_config
from src.utils import PROJECT_ROOT, configure_local_caches


class _RobustFishNetInfer(nn.Module):
    """Lightweight inference wrapper matching ood_v2.train_v2.RobustFishNet without training deps."""

    def __init__(
        self,
        backbone_name: str,
        num_classes: int = 28,
        drop_path_rate: float = 0.0,
        dropout: float = 0.3,
        image_size: int = 224,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        kwargs: dict[str, Any] = {"pretrained": False, "num_classes": 0, "drop_path_rate": drop_path_rate}
        if "vit_" in backbone_name or "swin_" in backbone_name:
            kwargs["img_size"] = image_size
        self.backbone = timm.create_model(backbone_name, **kwargs)
        with torch.no_grad():
            dim = int(self.backbone(torch.zeros(1, 3, image_size, image_size)).shape[-1])
        self.head = FishLensHead(dim, num_classes=num_classes, hidden_dim=512, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x))


def _load_v1_checkpoint(ckpt_path: Path, device: torch.device) -> tuple[nn.Module, dict[str, Any], list[str]]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    model = build_model_from_config(cfg, pretrained=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    return model, cfg, ckpt["class_names"]

configure_local_caches()

ROOT = PROJECT_ROOT
SPECIES_PATH = ROOT / "configs" / "species_names.json"
SPLITS_DIR = ROOT / "artifacts" / "splits"
RESULTS_DIR = ROOT / "results"
PROCESSED_DIR = ROOT / "data" / "processed"

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
IMAGENET_MEAN_NP = np.array(IMAGENET_MEAN, dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD_NP = np.array(IMAGENET_STD, dtype=np.float32).reshape(3, 1, 1)

DEFAULT_MODEL_ID = "vit_customhead_onnx"

MODEL_REGISTRY: list[dict[str, Any]] = [
    {
        "id": "vit_customhead_onnx",
        "name": "ViT-B/16 + FishLensHead (INT8 ONNX)",
        "short_name": "ViT-B/16 ONNX (Best)",
        "family": "Vision Transformer",
        "stage": "Stage C (Deployed)",
        "badge": "Best Overall (Default)",
        "is_default": True,
        "runtime": "onnx_cpu",
        "path": "models/fishlens_model.onnx",
        "image_size": 224,
        "val_macro_f1": 0.9996,
        "test_macro_f1": 0.9985,
        "ood_top1_acc": 0.5689,
        "params_m": 86.21,
        "size_mb": 83.25,
        "threshold": 0.70,
        "description": "Selected winner: full fine-tuned ViT-B/16 with custom FishLensHead, quantized to INT8 ONNX (83.25 MB). Highest held-out test Macro-F1 (0.9985).",
    },
    {
        "id": "v2_vit_ood",
        "name": "OOD-Robust ViT-B/16 (v2)",
        "short_name": "ViT-B/16 OOD-v2",
        "family": "Vision Transformer",
        "stage": "OOD v2",
        "badge": "Best OOD Generalization",
        "is_default": False,
        "runtime": "torch_v2",
        "path": "ood_v2/models/v2_vit_base_patch16_224_img224_best.pt",
        "image_size": 224,
        "val_macro_f1": 0.9972,
        "test_macro_f1": 0.9972,
        "ood_top1_acc": 0.5957,
        "params_m": 86.21,
        "size_mb": 329.0,
        "threshold": 0.65,
        "description": "Trained with MixUp/CutMix, RandomCanvasScale, TrivialAugment, EMA, and gentle class weights. Strongest accuracy on external unseen OOD fish datasets.",
    },
    {
        "id": "v2_convnext_ood",
        "name": "OOD-Robust ConvNeXt-Tiny @288 (v2)",
        "short_name": "ConvNeXt-Tiny OOD-v2",
        "family": "Modern CNN",
        "stage": "OOD v2",
        "badge": "High-Res CNN (288px)",
        "is_default": False,
        "runtime": "torch_v2",
        "path": "ood_v2/models/v2_convnext_tiny_img288_best.pt",
        "image_size": 288,
        "val_macro_f1": 0.9965,
        "test_macro_f1": 0.9965,
        "ood_top1_acc": 0.5569,
        "params_m": 28.22,
        "size_mb": 108.0,
        "threshold": 0.65,
        "description": "ImageNet-12k pretrained ConvNeXt-Tiny trained at higher 288x288 resolution with domain-generalization augmentations. Scored 100% on OOD Katla.",
    },
    {
        "id": "stagec_vit_attn",
        "name": "ViT-B/16 + AttentionPool + FishLensHead",
        "short_name": "ViT-B/16 AttnPool",
        "family": "Vision Transformer",
        "stage": "Stage C",
        "badge": "1.0000 Val F1",
        "is_default": False,
        "runtime": "torch_v1",
        "path": "models/stageC_vit_base_patch16_224_attn_customhead_best.pt",
        "image_size": 224,
        "val_macro_f1": 1.0000,
        "test_macro_f1": None,
        "ood_top1_acc": None,
        "params_m": 86.50,
        "size_mb": 330.06,
        "threshold": 0.70,
        "description": "Full fine-tuned ViT-B/16 replacing average token pooling with a learned gated AttentionPool before FishLensHead.",
    },
    {
        "id": "stagec_fusion_concat",
        "name": "FishLensFusion Concat (EffNet-B0 + ViT-B/16)",
        "short_name": "Fusion Concat",
        "family": "CNN + ViT Fusion",
        "stage": "Stage C",
        "badge": "Dual-Branch Fusion",
        "is_default": False,
        "runtime": "torch_v1",
        "path": "models/stageC_fusion_concat_best.pt",
        "image_size": 224,
        "val_macro_f1": 0.9984,
        "test_macro_f1": None,
        "ood_top1_acc": 0.4926,
        "params_m": 91.17,
        "size_mb": 348.13,
        "threshold": 0.70,
        "description": "Dual-backbone architecture fusing EfficientNet-B0 local texture (GeM pooling) with ViT-B/16 global shape (Attention pooling) via concatenation.",
    },
    {
        "id": "stagec_fusion_gated",
        "name": "FishLensFusion Gated (EffNet-B0 + ViT-B/16)",
        "short_name": "Fusion Gated",
        "family": "CNN + ViT Fusion",
        "stage": "Stage C",
        "badge": "Learned Gate Fusion",
        "is_default": False,
        "runtime": "torch_v1",
        "path": "models/stageC_fusion_gated_best.pt",
        "image_size": 224,
        "val_macro_f1": 0.9981,
        "test_macro_f1": None,
        "ood_top1_acc": None,
        "params_m": 92.22,
        "size_mb": 352.15,
        "threshold": 0.70,
        "description": "Dual-backbone CNN + ViT model using a learned sigmoid gate to dynamically weight texture vs. shape branches per image.",
    },
    {
        "id": "stageb_efficientnet_b0",
        "name": "EfficientNet-B0 (Partial Fine-Tune)",
        "short_name": "EfficientNet-B0",
        "family": "Lightweight CNN",
        "stage": "Stage B",
        "badge": "Lightweight (4.0M)",
        "is_default": False,
        "runtime": "torch_v1",
        "path": "models/stageB_efficientnet_b0_partial_best.pt",
        "image_size": 224,
        "val_macro_f1": 0.9937,
        "test_macro_f1": None,
        "ood_top1_acc": 0.4177,
        "params_m": 4.04,
        "size_mb": 15.72,
        "threshold": 0.65,
        "description": "Compact compound-scaled CNN (only 4.04M params, 15.7 MB) ideal for edge/mobile comparison against heavy transformers.",
    },
    {
        "id": "stageb_mobilenetv3",
        "name": "MobileNetV3-Large (Partial Fine-Tune)",
        "short_name": "MobileNetV3-Large",
        "family": "Lightweight CNN",
        "stage": "Stage B",
        "badge": "Edge / Mobile (4.2M)",
        "is_default": False,
        "runtime": "torch_v1",
        "path": "models/stageB_mobilenetv3_large_100_partial_best.pt",
        "image_size": 224,
        "val_macro_f1": 0.9931,
        "test_macro_f1": None,
        "ood_top1_acc": None,
        "params_m": 4.24,
        "size_mb": 16.39,
        "threshold": 0.65,
        "description": "Mobile-optimized CNN (4.24M params, 16.4 MB); ranked #1 in Stage A frozen-feature MLP probes.",
    },
]

REGISTRY_MAP: dict[str, dict[str, Any]] = {m["id"]: m for m in MODEL_REGISTRY}

SAMPLE_SPECIES_ORDER = ["Ilish", "Rui", "Katla", "Boal", "Taki", "Pangas", "Aair", "Pabda"]


def preprocess_onnx(image: Image.Image, image_size: int = 224) -> np.ndarray:
    img = image.convert("RGB")
    resize_target = round(image_size * 256 / 224)
    w, h = img.size
    if w <= h:
        new_w, new_h = resize_target, max(1, round(h * (resize_target / w)))
    else:
        new_h, new_w = resize_target, max(1, round(w * (resize_target / h)))
    img = img.resize((new_w, new_h), Image.Resampling.BICUBIC)
    left = (new_w - image_size) // 2
    top = (new_h - image_size) // 2
    img = img.crop((left, top, left + image_size, top + image_size))

    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = np.transpose(arr, (2, 0, 1))
    arr = (arr - IMAGENET_MEAN_NP) / IMAGENET_STD_NP
    return arr[None, ...]


def make_torch_transform(image_size: int) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize(round(image_size * 256 / 224)),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def softmax_np(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


def _apply_turbo_colormap(gray_01: np.ndarray) -> np.ndarray:
    """Map a 2D array in [0, 1] to an RGB uint8 heatmap using a smooth Turbo-like palette."""
    v = np.clip(gray_01, 0.0, 1.0).astype(np.float32)
    # 5-stop vivid perceptual palette: deep navy -> teal -> yellow -> orange -> crimson
    stops = np.array([0.0, 0.25, 0.5, 0.75, 1.0], dtype=np.float32)
    r_vals = np.array([18, 22, 180, 249, 185], dtype=np.float32)
    g_vals = np.array([32, 150, 222, 130, 28], dtype=np.float32)
    b_vals = np.array([95, 175, 85, 32, 28], dtype=np.float32)
    r = np.interp(v, stops, r_vals)
    g = np.interp(v, stops, g_vals)
    b = np.interp(v, stops, b_vals)
    return np.stack([r, g, b], axis=-1).clip(0, 255).astype(np.uint8)


def _pil_to_b64_png(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _crop_vis_image(image: Image.Image, image_size: int) -> np.ndarray:
    """Return the exact center-cropped RGB uint8 image (H, W, 3) matching model input."""
    img = image.convert("RGB")
    resize_target = round(image_size * 256 / 224)
    w, h = img.size
    if w <= h:
        new_w, new_h = resize_target, max(1, round(h * (resize_target / w)))
    else:
        new_h, new_w = resize_target, max(1, round(w * (resize_target / h)))
    img = img.resize((new_w, new_h), Image.Resampling.BICUBIC)
    left = (new_w - image_size) // 2
    top = (new_h - image_size) // 2
    img = img.crop((left, top, left + image_size, top + image_size))
    return np.asarray(img, dtype=np.uint8)


def _resolve_gradcam_target(model: nn.Module) -> tuple[nn.Module, bool, str]:
    """Return (target_layer, is_vit_tokens, human_readable_name) for any FishLens model."""
    if hasattr(model, "cnn"):
        # FishLensFusion: hook CNN spatial feature map
        layer = model.cnn.conv_head if hasattr(model.cnn, "conv_head") else list(model.cnn.children())[-2]
        return layer, False, "cnn.conv_head (CNN spatial branch)"
    if hasattr(model, "backbone"):
        bb = model.backbone
        if hasattr(bb, "blocks") and hasattr(bb, "patch_embed"):
            return bb.blocks[-1].norm1, True, "backbone.blocks[-1].norm1 (ViT last block)"
        if hasattr(bb, "stages"):
            return bb.stages[-1], False, "backbone.stages[-1] (ConvNeXt final stage)"
        if hasattr(bb, "conv_head"):
            return bb.conv_head, False, "backbone.conv_head (CNN final conv)"
        return list(bb.children())[-2], False, "backbone.final_block"
    raise HTTPException(status_code=400, detail="Unsupported model architecture for Grad-CAM.")


def _to_spatial_bchw(tensor: torch.Tensor, is_vit_tokens: bool) -> torch.Tensor:
    """Convert hooked layer activation/gradient to (B, C, H, W)."""
    if is_vit_tokens:
        # (B, 1 + H*W, C) -> drop CLS token -> (B, C, H, W)
        tokens = tensor[:, 1:, :]
        b, n, c = tokens.shape
        side = int(round(math.sqrt(n)))
        return tokens.reshape(b, side, side, c).permute(0, 3, 1, 2).contiguous()
    if tensor.ndim == 4:
        return tensor
    raise HTTPException(status_code=500, detail=f"Unexpected feature tensor shape: {tuple(tensor.shape)}")


class ModelManager:
    """Thread-safe lazy loader & inference runner across ONNX and PyTorch models."""

    def __init__(self) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.lock = threading.Lock()
        self.loaded: dict[str, dict[str, Any]] = {}
        self.species_info: dict[str, Any] = json.loads(SPECIES_PATH.read_text(encoding="utf-8"))
        class_map_path = SPLITS_DIR / "class_mapping.json"
        if class_map_path.exists():
            class_map = json.loads(class_map_path.read_text(encoding="utf-8"))
            self.class_names: list[str] = [k for k, _ in sorted(class_map.items(), key=lambda kv: kv[1])]
        else:
            self.class_names = sorted(self.species_info.keys())
        self.samples: dict[str, dict[str, str]] = self._discover_samples()

    def _discover_samples(self) -> dict[str, dict[str, str]]:
        test_csv = SPLITS_DIR / "test.csv"
        if not test_csv.exists():
            return {}
        df = pd.read_csv(test_csv)
        out: dict[str, dict[str, str]] = {}
        for sp in SAMPLE_SPECIES_ORDER:
            sub = df[df["label"] == sp]
            if len(sub):
                rel = str(sub.iloc[0]["rel_path"])
                full = PROCESSED_DIR / rel
                if full.exists():
                    sid = sp.lower().replace(" ", "_")
                    info = self.species_info.get(sp, {})
                    out[sid] = {
                        "id": sid,
                        "species": sp,
                        "english": info.get("english", sp),
                        "bangla": info.get("bangla", sp),
                        "path": str(full),
                        "filename": full.name,
                    }
        return out

    def available_models(self) -> list[dict[str, Any]]:
        items = []
        for entry in MODEL_REGISTRY:
            full_path = ROOT / entry["path"]
            if full_path.exists():
                items.append({**entry, "loaded": entry["id"] in self.loaded})
        return items

    def get_runner(self, model_id: str) -> dict[str, Any]:
        if model_id not in REGISTRY_MAP:
            raise HTTPException(status_code=404, detail=f"Unknown model_id '{model_id}'.")
        if model_id in self.loaded:
            return self.loaded[model_id]

        with self.lock:
            if model_id in self.loaded:
                return self.loaded[model_id]

            entry = REGISTRY_MAP[model_id]
            full_path = ROOT / entry["path"]
            if not full_path.exists():
                raise HTTPException(status_code=404, detail=f"Model weights missing at {entry['path']}.")

            runtime = entry["runtime"]
            if runtime == "onnx_cpu":
                so = ort.SessionOptions()
                so.intra_op_num_threads = 4
                sess = ort.InferenceSession(str(full_path), sess_options=so, providers=["CPUExecutionProvider"])
                meta = json.loads(full_path.with_suffix(".json").read_text(encoding="utf-8"))
                runner = {
                    "runtime": runtime,
                    "session": sess,
                    "class_names": meta["class_names"],
                    "image_size": int(meta.get("image_size", 224)),
                    "entry": entry,
                }
            elif runtime == "torch_v1":
                model, cfg, cnames = _load_v1_checkpoint(full_path, self.device)
                if self.device.type == "cuda":
                    model = model.half()
                img_size = int(cfg["data"]["image_size"])
                runner = {
                    "runtime": runtime,
                    "model": model.eval(),
                    "transform": make_torch_transform(img_size),
                    "class_names": cnames,
                    "image_size": img_size,
                    "entry": entry,
                }
            elif runtime == "torch_v2":
                ckpt = torch.load(full_path, map_location="cpu", weights_only=False)
                img_size = int(ckpt["image_size"])
                cnames = ckpt["class_names"]
                model = _RobustFishNetInfer(
                    ckpt["backbone_name"],
                    num_classes=len(cnames),
                    drop_path_rate=0.0,
                    dropout=0.3,
                    image_size=img_size,
                )
                model.load_state_dict(ckpt["model_state_dict"])
                model = model.to(self.device).eval()
                if self.device.type == "cuda":
                    model = model.half()
                runner = {
                    "runtime": runtime,
                    "model": model,
                    "transform": make_torch_transform(img_size),
                    "class_names": cnames,
                    "image_size": img_size,
                    "entry": entry,
                }
            else:
                raise HTTPException(status_code=500, detail=f"Unsupported runtime {runtime}")

            self.loaded[model_id] = runner
            return runner

    @torch.inference_mode()
    def predict_one(self, image: Image.Image, model_id: str, top_k: int = 3) -> dict[str, Any]:
        runner = self.get_runner(model_id)
        entry = runner["entry"]
        cnames: list[str] = runner["class_names"]
        threshold = float(entry.get("threshold", 0.70))

        t0 = time.perf_counter()
        if runner["runtime"] == "onnx_cpu":
            x = preprocess_onnx(image, image_size=runner["image_size"])
            logits = runner["session"].run(["logits"], {"input": x})[0]
            probs = softmax_np(logits)[0]
        else:
            x_t = runner["transform"](image.convert("RGB")).unsqueeze(0).to(self.device)
            if self.device.type == "cuda":
                x_t = x_t.half()
            logits_t = runner["model"](x_t)
            probs = torch.softmax(logits_t.float(), dim=-1)[0].cpu().numpy()
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        k = max(1, min(top_k, len(cnames)))
        top_indices = np.argsort(probs)[::-1][:k]
        predictions = []
        for rank, idx in enumerate(top_indices, start=1):
            cname = cnames[int(idx)]
            info = self.species_info.get(cname, {})
            predictions.append(
                {
                    "rank": rank,
                    "species": cname,
                    "english": info.get("english", cname),
                    "bangla": info.get("bangla", cname),
                    "scientific": info.get("scientific", ""),
                    "confidence": round(float(probs[int(idx)]), 6),
                    "confidence_pct": round(float(probs[int(idx)]) * 100.0, 2),
                }
            )

        return {
            "model_id": entry["id"],
            "model_name": entry["name"],
            "short_name": entry["short_name"],
            "family": entry["family"],
            "badge": entry["badge"],
            "is_default": entry["is_default"],
            "val_macro_f1": entry["val_macro_f1"],
            "ood_top1_acc": entry["ood_top1_acc"],
            "params_m": entry["params_m"],
            "top_prediction": predictions[0],
            "top_k": predictions,
            "is_uncertain": predictions[0]["confidence"] < threshold,
            "confidence_threshold": threshold,
            "latency_ms": latency_ms,
            "device": "CPU (ONNX INT8)" if runner["runtime"] == "onnx_cpu" else f"PyTorch ({self.device.type.upper()})",
        }

    def _get_explain_runner(self, model_id: str) -> tuple[dict[str, Any], str | None]:
        """Return a PyTorch runner suitable for Grad-CAM and feature extraction."""
        if model_id == "vit_customhead_onnx":
            cache_key = "_explain_vit_customhead_pt"
            paired_path = ROOT / "models" / "stageC_vit_base_patch16_224_avg_customhead_best.pt"
            if not paired_path.exists():
                raise HTTPException(
                    status_code=404,
                    detail="Paired PyTorch checkpoint (stageC_vit_base_patch16_224_avg_customhead_best.pt) not found for ONNX Grad-CAM. Select any PyTorch model instead.",
                )
            if cache_key not in self.loaded:
                with self.lock:
                    if cache_key not in self.loaded:
                        model, cfg, cnames = _load_v1_checkpoint(paired_path, self.device)
                        img_size = int(cfg["data"]["image_size"])
                        self.loaded[cache_key] = {
                            "runtime": "torch_v1",
                            "model": model.eval(),
                            "transform": make_torch_transform(img_size),
                            "class_names": cnames,
                            "image_size": img_size,
                            "entry": REGISTRY_MAP[model_id],
                        }
            return (
                self.loaded[cache_key],
                "Computed on paired FP32 PyTorch checkpoint (exact source of the INT8 ONNX model).",
            )
        return self.get_runner(model_id), None

    def explain_one(
        self,
        image: Image.Image,
        model_id: str,
        target_class: int | None = None,
        num_feature_maps: int = 6,
    ) -> dict[str, Any]:
        """Compute Grad-CAM, top spatial feature maps, and extracted embedding fingerprint."""
        runner, explain_note = self._get_explain_runner(model_id)
        entry = runner["entry"]
        cnames: list[str] = runner["class_names"]
        image_size: int = runner["image_size"]
        model: nn.Module = runner["model"]

        t0 = time.perf_counter()
        target_layer, is_vit_tokens, layer_label = _resolve_gradcam_target(model)

        # Identify final linear classification layer for feature-to-logit attribution
        final_linear: nn.Linear | None = None
        if hasattr(model, "head"):
            if hasattr(model.head, "net") and isinstance(model.head.net[-1], nn.Linear):
                final_linear = model.head.net[-1]
            elif isinstance(model.head, nn.Linear):
                final_linear = model.head

        captured: dict[str, torch.Tensor] = {}

        def _fwd_hook(_mod: nn.Module, _inp: Any, out: torch.Tensor) -> None:
            captured["act"] = out

        def _bwd_hook(_mod: nn.Module, _grad_in: Any, grad_out: tuple[torch.Tensor, ...]) -> None:
            captured["grad"] = grad_out[0]

        def _head_in_hook(_mod: nn.Module, inp: tuple[torch.Tensor, ...], _out: torch.Tensor) -> None:
            captured["pre_logit"] = inp[0].detach()

        with self.lock:
            was_half = next(model.parameters()).dtype == torch.float16
            if was_half:
                model.float()

            h_fwd = target_layer.register_forward_hook(_fwd_hook)
            h_bwd = target_layer.register_full_backward_hook(_bwd_hook)
            h_head = final_linear.register_forward_hook(_head_in_hook) if final_linear is not None else None

            try:
                x_t = runner["transform"](image.convert("RGB")).unsqueeze(0).to(self.device, dtype=torch.float32)
                x_t.requires_grad_(True)
                model.zero_grad(set_to_none=True)

                with torch.enable_grad():
                    logits = model(x_t)
                    probs = torch.softmax(logits.detach(), dim=-1)[0].cpu().numpy()
                    pred_idx = int(np.argmax(probs))
                    chosen_idx = pred_idx if target_class is None else int(np.clip(target_class, 0, len(cnames) - 1))
                    score = logits[0, chosen_idx]
                    score.backward()

                # Also extract raw backbone pooled embedding (before FishLensHead)
                with torch.no_grad():
                    if hasattr(model, "extract_embedding"):
                        backbone_emb = model.extract_embedding(x_t.detach())[0].cpu().numpy().astype(np.float32)
                    else:
                        backbone_emb = model.backbone(x_t.detach())[0].cpu().numpy().astype(np.float32)

                act_bchw = _to_spatial_bchw(captured["act"].detach(), is_vit_tokens)
                grad_bchw = _to_spatial_bchw(captured["grad"].detach(), is_vit_tokens)

                # Standard Grad-CAM: channel weights = spatial average of gradients
                weights = grad_bchw.mean(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)
                cam = F.relu((weights * act_bchw).sum(dim=1, keepdim=True))  # (1, 1, H, W)
                cam_up = F.interpolate(cam, size=(image_size, image_size), mode="bilinear", align_corners=False)
                cam_np = cam_up[0, 0].cpu().numpy()
                cam_max = float(cam_np.max())
                cam_norm = (cam_np - float(cam_np.min())) / (cam_max - float(cam_np.min()) + 1e-8)

                # Build Grad-CAM overlay & pure heatmap
                vis_rgb = _crop_vis_image(image, image_size)
                heat_rgb = _apply_turbo_colormap(cam_norm)
                overlay_rgb = (0.55 * vis_rgb.astype(np.float32) + 0.45 * heat_rgb.astype(np.float32)).clip(0, 255).astype(np.uint8)

                # Top-K most influential spatial feature channels (ranked by positive Grad-CAM contribution)
                act_np = act_bchw[0].cpu().numpy()  # (C, H, W)
                w_np = weights[0, :, 0, 0].cpu().numpy()  # (C,)
                chan_scores = w_np * np.maximum(act_np, 0.0).mean(axis=(1, 2))
                top_chan_indices = np.argsort(chan_scores)[::-1][:num_feature_maps]
                pos_total = float(np.maximum(chan_scores, 0.0).sum()) + 1e-8

                feature_maps: list[dict[str, Any]] = []
                for rank_i, ch in enumerate(top_chan_indices, start=1):
                    ch_i = int(ch)
                    fmap = act_np[ch_i]
                    fmap_t = torch.from_numpy(fmap)[None, None, :, :]
                    fmap_up = F.interpolate(fmap_t, size=(112, 112), mode="bilinear", align_corners=False)[0, 0].numpy()
                    fmin, fmax = float(fmap_up.min()), float(fmap_up.max())
                    fmap_norm = (fmap_up - fmin) / (fmax - fmin + 1e-8)
                    fmap_rgb = _apply_turbo_colormap(fmap_norm)
                    feature_maps.append(
                        {
                            "rank": rank_i,
                            "channel_idx": ch_i,
                            "importance_pct": round(float(max(0.0, chan_scores[ch_i]) / pos_total) * 100.0, 2),
                            "grad_weight": round(float(w_np[ch_i]), 5),
                            "mean_activation": round(float(fmap.mean()), 4),
                            "max_activation": round(float(fmap.max()), 4),
                            "image_b64": _pil_to_b64_png(Image.fromarray(fmap_rgb)),
                        }
                    )

                # Embedding fingerprint (64-bin pooled profile for clean bar visualization)
                emb_dim = int(backbone_emb.shape[0])
                l2_norm = float(np.linalg.norm(backbone_emb))
                bins = 64
                chunks = np.array_split(backbone_emb, bins)
                sparkline = [round(float(np.mean(c)), 4) for c in chunks]

                # Top contributing pre-logit head features (activation_i * W[target_class, i])
                top_head_dims: list[dict[str, Any]] = []
                head_dim = 0
                if final_linear is not None and "pre_logit" in captured:
                    pre_vec = captured["pre_logit"][0].cpu().numpy().astype(np.float32)
                    cls_w = final_linear.weight[chosen_idx].detach().cpu().numpy().astype(np.float32)
                    contrib = pre_vec * cls_w
                    head_dim = int(pre_vec.shape[0])
                    top_d = np.argsort(contrib)[::-1][:8]
                    for d_idx in top_d:
                        di = int(d_idx)
                        top_head_dims.append(
                            {
                                "dim_idx": di,
                                "activation": round(float(pre_vec[di]), 4),
                                "class_weight": round(float(cls_w[di]), 4),
                                "logit_contribution": round(float(contrib[di]), 4),
                            }
                        )
            finally:
                h_fwd.remove()
                h_bwd.remove()
                if h_head is not None:
                    h_head.remove()
                model.zero_grad(set_to_none=True)
                if was_half:
                    model.half()

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        top3_idx = np.argsort(probs)[::-1][:3]
        top_k_list = []
        for rank, idx in enumerate(top3_idx, start=1):
            cname = cnames[int(idx)]
            info = self.species_info.get(cname, {})
            top_k_list.append(
                {
                    "rank": rank,
                    "class_idx": int(idx),
                    "species": cname,
                    "english": info.get("english", cname),
                    "bangla": info.get("bangla", cname),
                    "scientific": info.get("scientific", ""),
                    "confidence_pct": round(float(probs[int(idx)]) * 100.0, 2),
                }
            )

        target_name = cnames[chosen_idx]
        target_info = self.species_info.get(target_name, {})
        c_count, h_grid, w_grid = int(act_bchw.shape[1]), int(act_bchw.shape[2]), int(act_bchw.shape[3])

        return {
            "model_id": entry["id"],
            "model_name": entry["name"],
            "short_name": entry["short_name"],
            "explain_note": explain_note,
            "target_layer": f"{layer_label} ({h_grid}×{w_grid} grid, {c_count} channels)",
            "target_class": {
                "class_idx": chosen_idx,
                "species": target_name,
                "english": target_info.get("english", target_name),
                "bangla": target_info.get("bangla", target_name),
                "scientific": target_info.get("scientific", ""),
                "confidence_pct": round(float(probs[chosen_idx]) * 100.0, 2),
            },
            "top_k": top_k_list,
            "gradcam": {
                "input_b64": _pil_to_b64_png(Image.fromarray(vis_rgb)),
                "overlay_b64": _pil_to_b64_png(Image.fromarray(overlay_rgb)),
                "heatmap_b64": _pil_to_b64_png(Image.fromarray(heat_rgb)),
                "spatial_grid": f"{h_grid}×{w_grid}",
                "peak_intensity": round(cam_max, 4),
            },
            "feature_maps": feature_maps,
            "embedding": {
                "backbone_dim": emb_dim,
                "head_dim": head_dim,
                "l2_norm": round(l2_norm, 3),
                "mean": round(float(backbone_emb.mean()), 4),
                "std": round(float(backbone_emb.std()), 4),
                "sparsity_pct": round(float(np.mean(np.abs(backbone_emb) < 0.05)) * 100.0, 1),
                "sparkline": sparkline,
                "top_contributing_dims": top_head_dims,
            },
            "latency_ms": latency_ms,
        }


app = FastAPI(title="FishLens Multi-Model REST API", version="2.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

manager = ModelManager()


@app.on_event("startup")
def warm_default_model() -> None:
    # Preload the default best model at startup if weights are mounted/present
    if (ROOT / REGISTRY_MAP[DEFAULT_MODEL_ID]["path"]).exists():
        manager.get_runner(DEFAULT_MODEL_ID)
    else:
        print(f"[warn] Default model weights not found at {REGISTRY_MAP[DEFAULT_MODEL_ID]['path']}. Mount models/ to enable inference.")


def _decode_image_bytes(raw: bytes) -> Image.Image:
    try:
        return Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}") from exc


@app.get("/api/health")
def health() -> dict[str, Any]:
    default_entry = REGISTRY_MAP[DEFAULT_MODEL_ID]
    return {
        "status": "ok",
        "device": manager.device.type,
        "default_model_id": DEFAULT_MODEL_ID,
        "default_model_name": default_entry["name"],
        "available_models_count": len(manager.available_models()),
        "loaded_models_count": len(manager.loaded),
        "num_classes": len(manager.class_names),
        "final_test_macro_f1": default_entry["test_macro_f1"],
        "onnx_size_mb": default_entry["size_mb"],
    }


@app.get("/api/models")
def list_models() -> dict[str, Any]:
    return {
        "default_model_id": DEFAULT_MODEL_ID,
        "models": manager.available_models(),
    }


@app.get("/api/species")
def list_species() -> dict[str, Any]:
    items = []
    for cname in manager.class_names:
        info = manager.species_info.get(cname, {})
        items.append(
            {
                "id": cname,
                "english": info.get("english", cname),
                "bangla": info.get("bangla", cname),
                "scientific": info.get("scientific", ""),
            }
        )
    return {"count": len(items), "species": items}


@app.get("/api/samples")
def list_samples() -> dict[str, Any]:
    return {
        "samples": [
            {k: v for k, v in s.items() if k != "path"}
            for s in manager.samples.values()
        ]
    }


@app.get("/api/samples/{sample_id}")
def get_sample_image(sample_id: str) -> FileResponse:
    if sample_id not in manager.samples:
        raise HTTPException(status_code=404, detail="Sample not found")
    return FileResponse(manager.samples[sample_id]["path"], media_type="image/jpeg")


@app.get("/api/metrics")
def get_metrics() -> dict[str, Any]:
    out: dict[str, Any] = {"health": health(), "models": manager.available_models()}
    comp_csv = RESULTS_DIR / "model_comparison_summary.csv"
    if comp_csv.exists():
        df = pd.read_csv(comp_csv).sort_values("best_val_macro_f1", ascending=False)
        out["model_comparison"] = df[
            ["run_name", "stage", "best_val_macro_f1", "val_accuracy", "val_lowest_class_f1", "gpu_latency_ms", "total_params"]
        ].to_dict(orient="records")
    ood_json = RESULTS_DIR / "ood_test_summary.json"
    if ood_json.exists():
        out["ood_evaluation"] = json.loads(ood_json.read_text(encoding="utf-8"))
    return out


@app.post("/api/predict")
async def predict_single(
    file: UploadFile = File(...),
    model_id: str = Query(default=DEFAULT_MODEL_ID),
    top_k: int = Query(default=3, ge=1, le=10),
) -> dict[str, Any]:
    raw = await file.read()
    image = _decode_image_bytes(raw)
    res = manager.predict_one(image, model_id=model_id, top_k=top_k)
    return {
        "filename": file.filename,
        "image_dimensions": {"width": image.width, "height": image.height},
        **res,
    }


@app.post("/api/predict/batch")
async def predict_batch(
    files: list[UploadFile] = File(...),
    model_id: str = Query(default=DEFAULT_MODEL_ID),
    top_k: int = Query(default=3, ge=1, le=10),
) -> dict[str, Any]:
    if not files:
        raise HTTPException(status_code=400, detail="Upload at least one image.")
    results = []
    t0 = time.perf_counter()
    for f in files:
        raw = await f.read()
        image = _decode_image_bytes(raw)
        pred = manager.predict_one(image, model_id=model_id, top_k=top_k)
        results.append(
            {
                "filename": f.filename,
                "image_dimensions": {"width": image.width, "height": image.height},
                **pred,
            }
        )
    return {
        "model_id": model_id,
        "count": len(results),
        "total_latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "results": results,
    }


@app.post("/api/predict/compare-all")
async def compare_all_models(
    file: UploadFile = File(...),
    top_k: int = Query(default=3, ge=1, le=5),
) -> dict[str, Any]:
    raw = await file.read()
    image = _decode_image_bytes(raw)

    available = manager.available_models()
    t0 = time.perf_counter()
    results = []
    for entry in available:
        pred = manager.predict_one(image, model_id=entry["id"], top_k=top_k)
        results.append(pred)
    total_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    votes = Counter(r["top_prediction"]["species"] for r in results)
    consensus_species, consensus_count = votes.most_common(1)[0]
    agree_confs = [r["top_prediction"]["confidence_pct"] for r in results if r["top_prediction"]["species"] == consensus_species]
    info = manager.species_info.get(consensus_species, {})

    for r in results:
        r["agrees_with_consensus"] = r["top_prediction"]["species"] == consensus_species

    return {
        "filename": file.filename,
        "image_dimensions": {"width": image.width, "height": image.height},
        "models_compared": len(results),
        "total_latency_ms": total_ms,
        "consensus": {
            "species": consensus_species,
            "english": info.get("english", consensus_species),
            "bangla": info.get("bangla", consensus_species),
            "scientific": info.get("scientific", ""),
            "votes": consensus_count,
            "total_models": len(results),
            "agreement_pct": round((consensus_count / max(1, len(results))) * 100.0, 1),
            "avg_confidence_pct": round(float(np.mean(agree_confs)), 2),
            "vote_breakdown": dict(votes.most_common()),
        },
        "results": results,
    }


@app.post("/api/explain")
async def explain_prediction(
    file: UploadFile = File(...),
    model_id: str = Query(default=DEFAULT_MODEL_ID),
    target_class: int | None = Query(default=None),
) -> dict[str, Any]:
    raw = await file.read()
    image = _decode_image_bytes(raw)
    res = manager.explain_one(image, model_id=model_id, target_class=target_class)
    return {
        "filename": file.filename,
        "image_dimensions": {"width": image.width, "height": image.height},
        **res,
    }
