"""Streamlit upload-and-predict web app for FishLens (ONNX Runtime CPU only)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import streamlit as st
from PIL import Image

APP_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ONNX_PATH = Path(os.environ.get("FISHLENS_MODEL_PATH", APP_ROOT / "models" / "fishlens_model.onnx"))
SPECIES_NAMES_PATH = APP_ROOT / "configs" / "species_names.json"

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def preprocess_image(image: Image.Image, image_size: int = 224) -> np.ndarray:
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
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return arr[None, ...]


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


@st.cache_resource
def load_resources() -> tuple[ort.InferenceSession, dict[str, Any], dict[str, Any]]:
    if not DEFAULT_ONNX_PATH.exists():
        raise FileNotFoundError(
            f"ONNX model not found at {DEFAULT_ONNX_PATH}. Export the selected model first using src/export_onnx.py."
        )
    meta_path = DEFAULT_ONNX_PATH.with_suffix(".json")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    species_info = json.loads(SPECIES_NAMES_PATH.read_text(encoding="utf-8"))
    sess = ort.InferenceSession(str(DEFAULT_ONNX_PATH), providers=["CPUExecutionProvider"])
    return sess, meta, species_info


def main() -> None:
    st.set_page_config(page_title="FishLens - BD Freshwater Fish ID", page_icon="🐟", layout="centered")
    st.title("FishLens: Bangladeshi Freshwater Fish Identifier")
    st.caption("Upload a photo of one of 28 Bangladeshi freshwater fish species to view the top-3 predictions.")

    try:
        sess, meta, species_info = load_resources()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

    threshold = float(meta.get("confidence_threshold", 0.55))
    arch_name = meta.get("architecture", "FishLens")
    test_f1 = meta.get("final_test_macro_f1", "Pending final evaluation")

    with st.sidebar:
        st.header("Model Info")
        st.write(f"**Architecture:** `{arch_name}`")
        st.write(f"**Final Test Macro-F1:** `{test_f1}`")
        st.write(f"**Uncertainty threshold:** `{threshold:.2f}` (calibrated on validation)")
        st.markdown("---")
        st.subheader("Limitations")
        st.write(
            "Trained on 28 Bangladeshi freshwater species from Gazipur markets (FreshWaterFishBD-28). "
            "Predictions on non-target species, heavily occluded fish, or poor lighting may be uncertain."
        )

    tab_upload, tab_camera = st.tabs(["Upload Photo", "Camera"])
    uploaded = tab_upload.file_uploader("Choose a fish photo (JPG / PNG)", type=["jpg", "jpeg", "png"])
    cam_img = tab_camera.camera_input("Take a photo")
    img_source = uploaded or cam_img

    if img_source is None:
        st.info("Upload an image above to classify a fish species.")
        return

    image = Image.open(img_source)
    st.image(image, caption="Input Image", use_container_width=True)

    image_size = int(meta.get("image_size", 224))
    x = preprocess_image(image, image_size=image_size)
    logits = sess.run(["logits"], {"input": x})[0]
    probs = softmax(logits)[0]
    class_names: list[str] = meta["class_names"]

    top3_idx = np.argsort(probs)[::-1][:3]
    top1_prob = float(probs[int(top3_idx[0])])

    if top1_prob < threshold:
        st.warning(
            f"Not sure — top confidence ({top1_prob * 100:.1f}%) is below the calibrated threshold ({threshold * 100:.0f}%). "
            "Try a clearer, well-lit full-body photo."
        )

    st.subheader("Top-3 Predicted Species")
    for rank, idx in enumerate(top3_idx, start=1):
        cname = class_names[int(idx)]
        prob = float(probs[int(idx)])
        info = species_info.get(cname, {})
        eng = info.get("english", cname)
        bn = info.get("bangla", cname)
        sci = info.get("scientific", "")

        st.markdown(f"**#{rank} {cname}** — {eng} | {bn} (*{sci}*)")
        st.progress(min(max(prob, 0.0), 1.0), text=f"Confidence: {prob * 100:.2f}%")


if __name__ == "__main__":
    main()
