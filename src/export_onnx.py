"""Export the selected FishLens PyTorch checkpoint to ONNX, verify parity/CPU latency, and calibrate threshold on val."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic

from src.evaluate import load_checkpoint_model, predict_split
from src.train_probe import evaluate_predictions
from src.utils import PROJECT_ROOT


def calibrate_val_threshold(probs: np.ndarray, y_true: np.ndarray) -> float:
    """Choose a conservative 'not sure' confidence threshold from validation predictions."""
    max_probs = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    correct_probs = max_probs[preds == y_true]
    # Use 1st percentile of correct validation confidences, bounded in [0.45, 0.70]
    q01 = float(np.percentile(correct_probs, 1)) if len(correct_probs) else 0.55
    return round(float(np.clip(q01, 0.45, 0.70)), 3)


def evaluate_onnx_val(onnx_path: Path, cfg: dict, class_names: list[str]) -> tuple[float, float]:
    """Verify exported ONNX model on validation set and calibrate threshold."""
    import pandas as pd
    from PIL import Image
    from src.predict import preprocess_image, softmax

    splits_dir = PROJECT_ROOT / cfg["paths"]["splits_dir"]
    processed_dir = PROJECT_ROOT / cfg["paths"]["processed_dir"]
    val_df = pd.read_csv(splits_dir / "val.csv")
    image_size = int(cfg["data"]["image_size"])
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    probs_list = []
    batch = []
    for rel_p in val_df["rel_path"]:
        with Image.open(processed_dir / rel_p) as im:
            batch.append(preprocess_image(im, image_size=image_size)[0])
        if len(batch) == 64:
            logits = sess.run(["logits"], {"input": np.stack(batch, axis=0)})[0]
            probs_list.append(softmax(logits))
            batch.clear()
    if batch:
        logits = sess.run(["logits"], {"input": np.stack(batch, axis=0)})[0]
        probs_list.append(softmax(logits))

    probs = np.concatenate(probs_list, axis=0)
    y_true = val_df["class_idx"].to_numpy()
    metrics, _, _ = evaluate_predictions(y_true, probs, class_names)
    threshold = calibrate_val_threshold(probs, y_true)
    return metrics["val_macro_f1"], threshold


def export_to_onnx(ckpt_path: Path, out_path: Path, opset: int = 17, quantize_int8: bool = False) -> Path:
    device = torch.device("cpu")
    model, cfg, class_names = load_checkpoint_model(ckpt_path, device)
    image_size = int(cfg["data"]["image_size"])
    dummy = torch.randn(1, 3, image_size, image_size, device=device)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw_onnx = out_path if not quantize_int8 else out_path.with_name(f"{out_path.stem}_fp32.onnx")
    torch.onnx.export(
        model,
        dummy,
        str(raw_onnx),
        export_params=True,
        opset_version=opset,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch_size"}, "logits": {0: "batch_size"}},
        dynamo=False,
    )

    onnx_model = onnx.load(str(raw_onnx))
    onnx.checker.check_model(onnx_model)

    if quantize_int8:
        quantize_dynamic(str(raw_onnx), str(out_path), weight_type=QuantType.QUInt8)
        raw_onnx.unlink(missing_ok=True)

    # Verify numerical parity (fp32) or output correlation + CPU latency
    with torch.no_grad():
        pt_out = model(dummy).numpy()
    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    ort_out = sess.run(["logits"], {"input": dummy.numpy()})[0]
    max_diff = float(np.max(np.abs(pt_out - ort_out)))

    for _ in range(5):
        _ = sess.run(["logits"], {"input": dummy.numpy()})
    t0 = time.perf_counter()
    for _ in range(30):
        _ = sess.run(["logits"], {"input": dummy.numpy()})
    cpu_ms = ((time.perf_counter() - t0) / 30) * 1000.0

    val_f1, threshold = evaluate_onnx_val(out_path, cfg, class_names)
    size_mb = out_path.stat().st_size / (1024 * 1024)

    meta = {
        "class_names": class_names,
        "image_size": image_size,
        "architecture": ckpt_path.stem.replace("_best", ""),
        "quantized_int8": quantize_int8,
        "onnx_size_mb": round(size_mb, 2),
        "onnx_cpu_latency_ms": round(cpu_ms, 2),
        "onnx_val_macro_f1": round(val_f1, 6),
        "confidence_threshold": threshold,
    }
    out_path.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"Exported ONNX: {out_path} ({size_mb:.2f} MB)")
    print(f"Parity check max|PyTorch - ONNX| = {max_diff:.6f}")
    print(f"ONNX CPU latency: {cpu_ms:.2f} ms / image | Val Macro-F1={val_f1:.6f} | Calibrated threshold={threshold}")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Export FishLens checkpoint to ONNX.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", default="models/fishlens_model.onnx")
    parser.add_argument("--quantize-int8", action="store_true", help="Apply dynamic INT8 quantization to keep ONNX under 100 MB")
    args = parser.parse_args()

    ckpt = Path(args.checkpoint)
    if not ckpt.is_absolute():
        ckpt = PROJECT_ROOT / ckpt
    out = Path(args.output)
    if not out.is_absolute():
        out = PROJECT_ROOT / out
    export_to_onnx(ckpt, out, quantize_int8=args.quantize_int8)


if __name__ == "__main__":
    main()
