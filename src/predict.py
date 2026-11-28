"""CLI single-image inference using the exported ONNX model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from PIL import Image

from src.utils import PROJECT_ROOT

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def preprocess_image(image: Image.Image, image_size: int = 224) -> np.ndarray:
    """Apply deterministic validation preprocessing (resize short side, center crop, normalize)."""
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


def predict_image(
    image_path: Path,
    onnx_path: Path,
    species_names_path: Path,
    top_k: int = 3,
) -> list[dict[str, Any]]:
    meta = json.loads(onnx_path.with_suffix(".json").read_text(encoding="utf-8"))
    species_info = json.loads(species_names_path.read_text(encoding="utf-8"))
    class_names: list[str] = meta["class_names"]
    image_size = int(meta.get("image_size", 224))

    with Image.open(image_path) as im:
        x = preprocess_image(im, image_size=image_size)

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    logits = sess.run(["logits"], {"input": x})[0]
    probs = softmax(logits)[0]

    top_indices = np.argsort(probs)[::-1][:top_k]
    results: list[dict[str, Any]] = []
    for idx in top_indices:
        cname = class_names[int(idx)]
        info = species_info.get(cname, {})
        results.append(
            {
                "species": cname,
                "english": info.get("english", cname),
                "bangla": info.get("bangla", cname),
                "scientific": info.get("scientific", ""),
                "confidence": float(probs[int(idx)]),
            }
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict fish species from a photo using ONNX.")
    parser.add_argument("--input", required=True, help="Path to fish image")
    parser.add_argument("--model", default="models/fishlens_model.onnx")
    parser.add_argument("--species-names", default="configs/species_names.json")
    args = parser.parse_args()

    onnx_path = Path(args.model)
    if not onnx_path.is_absolute():
        onnx_path = PROJECT_ROOT / onnx_path
    names_path = Path(args.species_names)
    if not names_path.is_absolute():
        names_path = PROJECT_ROOT / names_path

    preds = predict_image(Path(args.input), onnx_path, names_path, top_k=3)
    print(f"Top-3 predictions for {args.input}:")
    for rank, item in enumerate(preds, start=1):
        print(
            f"  #{rank}: {item['species']} | {item['english']} | {item['bangla']} "
            f"({item['scientific']}) -> {item['confidence'] * 100:.2f}%"
        )


if __name__ == "__main__":
    main()
