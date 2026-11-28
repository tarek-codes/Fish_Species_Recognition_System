# FishLens Architecture & Feature Extraction Guide

This document details the **model architecture**, **feature extraction pipeline**, **fine-tuning strategy**, **representation explainability**, and **ONNX deployment architecture** of **FishLens** — a 28-class Bangladeshi freshwater fish species identification system trained on *FreshWaterFishBD-28*.

---

## 1. System Overview

FishLens follows a **three-stage, validation-driven architecture progression** built on `timm` pretrained vision backbones, PyTorch, and ONNX Runtime:

1. **Stage A — Frozen Feature Extraction & Probing (`src/extract_features.py`, `src/train_probe.py`):** Extracts cached embeddings from 6 pretrained CNN and Vision Transformer (ViT) backbones on `train` and `val` splits to benchmark out-of-the-box representation quality.
2. **Stage B — Fine-Tuning Depth Study (`src/train.py`, `src/run_stage_bc.py`):** Compares `partial` (last 2 blocks/stages) vs. `full` (head warm-up + full network) fine-tuning across the top 3 Stage A backbones (`vit_base_patch16_224`, `mobilenetv3_large_100`, `efficientnet_b0`).
3. **Stage C — Custom Architecture & Fusion Design (`src/models.py`, `src/run_stage_bc.py`):** Evaluates custom pooling (`GeMPool2d`, `AttentionPool`), a custom normalized classification head (`FishLensHead`), and three dual-backbone CNN + ViT fusion designs (`FishLensFusion`: `concat`, `gated`, `cross_attn`).

```mermaid
flowchart LR
    A["Input RGB Image"] --> B["Preprocessing<br/>Resize(256) + Crop(224)<br/>ImageNet Normalize"]
    B --> C["Stage A: Frozen Backbones<br/>(6 CNN & ViT Models)"]
    C --> D["Cached FP16 Embeddings<br/>Linear / k-NN / MLP Probes"]
    B --> E["Stage B & C: Fine-Tuned Models<br/>FishLensSingleModel / FishLensFusion"]
    E --> F["Pooling & Fusion<br/>Avg / GeMPool2d / AttentionPool<br/>Concat / Gated / Cross-Attn"]
    F --> G["FishLensHead<br/>Linear(D->512) -> BN -> GELU<br/>-> Dropout(0.3) -> Linear(512->28)"]
    G --> H["Selected Winner<br/>ViT-B/16 + Avg + FishLensHead"]
    H --> I["Dynamic INT8 ONNX Export<br/>83.25 MB | 74.63 ms CPU"]
```

---

## 2. Input Preprocessing & Augmentation Pipeline

Defined in `src/dataset.py` (training/validation) and `src/predict.py` (ONNX inference).

### 2.1 Offline Pre-Resizing
Raw dataset images (`448×448`) are pre-resized offline so their shorter side is `256 px` and stored in `data/processed/` to minimize disk I/O bottlenecks during training and feature extraction.

### 2.2 Transforms

| Mode | Transform Sequence | Purpose |
|---|---|---|
| **Training (`is_train=True`)** | `RandomResizedCrop(224, scale=(0.75, 1.0))` → `RandomHorizontalFlip(p=0.5)` → `RandomRotation(±15°)` → `ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15, hue=0.05)` → `ToTensor()` → `Normalize(IMAGENET_MEAN, IMAGENET_STD)` | Regularization against scale, orientation, and marketplace lighting variations |
| **Feature Extraction / Val / Test (`is_train=False`)** | `Resize(256)` (short side) → `CenterCrop(224)` → `ToTensor()` → `Normalize(IMAGENET_MEAN, IMAGENET_STD)` | Deterministic evaluation and consistent feature extraction |
| **ONNX Inference (`src/predict.py`)** | `PIL.Image.convert("RGB")` → Bicubic short-side resize to `256` → `CenterCrop(224)` → `/ 255.0` → `HWC → CHW` → `(x - mean) / std` → `[1, 3, 224, 224]` | Exact parity with PyTorch validation preprocessing without PyTorch dependency |

- **ImageNet Normalization Constants:**
  - `mean = (0.485, 0.456, 0.406)`
  - `std  = (0.229, 0.224, 0.225)`

---

## 3. Feature Extraction Process

Feature extraction occurs at two levels in FishLens: **offline frozen embedding extraction** (Stage A) and **unified in-graph token/embedding extraction** (Stages B & C).

### 3.1 Stage A: Offline Frozen Feature Extraction (`src/extract_features.py`)

To evaluate pretrained representations without data leakage:

1. **Strict Split Isolation:** Only `artifacts/splits/train.csv` (`22,124` images) and `artifacts/splits/val.csv` (`4,742` images) are loaded. `test.csv` (`4,740` images) is never touched during feature extraction or model selection.
2. **Deterministic Forward Pass:** Both train and val dataloaders use `is_train=False` (no random augmentations) with `batch_size=128`.
3. **Headless Backbone Loading:** Each backbone is instantiated via `timm.create_model(backbone_name, pretrained=True, num_classes=0)`, which strips the ImageNet-1k classification head and outputs the backbone's native pooled feature vector.
4. **Mixed-Precision Caching:** Embeddings are computed under `torch.inference_mode()` and `torch.autocast("cuda")`, cast to `float16`, and saved as compressed archives in `artifacts/features/<backbone_name>.npz` containing `X_train`, `y_train`, `X_val`, and `y_val`.

#### Benchmarked Pretrained Backbones

| Backbone (`timm` ID) | Family | Raw Feature Layout | Pooled Embedding Dim ($D$) | Stage A Best Val Macro-F1 | Cosine Silhouette |
|---|---|---|---:|---:|---:|
| `mobilenetv3_large_100` | CNN (Inverted Residual + SE) | `(B, 960, 7, 7)` → head conv | `1280` | **0.9944** (MLP) | 0.049 |
| `vit_base_patch16_224` | Vision Transformer (12 blocks, 16×16 patches) | `(B, 197, 768)` | `768` | 0.9942 (MLP) / **0.9908** (Linear) | 0.004 |
| `efficientnet_b0` | CNN (MBConv + SE) | `(B, 1280, 7, 7)` | `1280` | 0.9940 (MLP) / **0.9835** (k-NN) | **0.054** |
| `convnext_tiny` | Modern CNN (7×7 depthwise conv) | `(B, 768, 7, 7)` | `768` | 0.9929 (MLP) | 0.023 |
| `swin_tiny_patch4_window7_224` | Hierarchical Shifted-Window ViT | `(B, 7, 7, 768)` | `768` | 0.9910 (MLP) | 0.004 |
| `resnet50` | Classic Residual CNN | `(B, 2048, 7, 7)` | `2048` | 0.9774 (MLP) | -0.017 |

### 3.2 Stage A Feature Probes (`src/train_probe.py`)

Each cached `.npz` embedding file is evaluated with three lightweight classifiers trained exclusively on `X_train` and scored on `X_val`:

1. **Linear Probe:** `StandardScaler` fit on `X_train` → L2-regularized `LogisticRegression(C=1.0, max_iter=1000)`. Measures linear separability of the frozen feature space.
2. **k-NN Probe:** L2 row-normalization → `KNeighborsClassifier(n_neighbors=5, metric="cosine", weights="distance")`. Measures local neighborhood geometry without parametric training.
3. **MLP Probe:** `StandardScaler` → 1-hidden-layer PyTorch MLP (`Linear(D, 512, bias=False) -> BatchNorm1d(512) -> GELU -> Dropout(0.3) -> Linear(512, 28)`), trained for 30 epochs (`batch_size=256`, AdamW `lr=1e-3`, `weight_decay=1e-2`, CosineAnnealingLR, inverse-sqrt class weights, label smoothing `0.05`).
4. **Embedding Geometry Audit:** Computes L2-normalized **cosine silhouette score** (up to 3,000 val points) and generates 2D **t-SNE** (`perplexity=30`, `init="pca"`) projections.

### 3.3 Unified Multi-Family Feature Extraction (`_extract_tokens_and_pooled` in `src/models.py`)

Because `timm` backbones return different tensor layouts from `backbone.forward_features(x)`, FishLens uses a unified adapter `_extract_tokens_and_pooled(backbone, x, pool)` that produces **both** a token sequence `(B, N, C)` and a pooled feature vector `(B, C)` for any architecture:

```mermaid
flowchart TD
    X["Input Tensor<br/>(B, 3, 224, 224)"] --> FF["backbone.forward_features(x)"]
    FF --> Check{"Tensor Layout?"}

    Check -->|"4D BHWC (Swin)<br/>(B, H, W, C)"| Swin["Reshape -> Tokens (B, H*W, C)<br/>Pool: AttentionPool / GeMPool2d(BCHW) / Mean"]
    Check -->|"4D BCHW (CNN)<br/>(B, C, H, W)"| CNN["Flatten+Transpose -> Tokens (B, H*W, C)<br/>Pool: GeMPool2d / AttentionPool / forward_head(pre_logits=True)"]
    Check -->|"3D BNC (ViT)<br/>(B, N, C)"| ViT["Tokens = feats (B, 197, 768)<br/>Pool: AttentionPool / forward_head(pre_logits=True)"]

    Swin --> Out["Returns: (tokens, pooled)"]
    CNN --> Out
    ViT --> Out
```

- **Standard CNNs (`ResNet`, `EfficientNet`, `MobileNetV3`, `ConvNeXt`):** `forward_features(x)` returns `(B, C, H, W)`. Spatial dimensions are flattened and transposed to `(B, H·W, C)` tokens (e.g., `(B, 49, 1280)` for `EfficientNet-B0`).
- **Swin Transformer:** Detected via `hasattr(backbone, "layers") and not hasattr(backbone, "conv_stem")`; `BHWC` is reshaped to `(B, H·W, C)` (or permuted to `BCHW` if `GeMPool2d` is selected).
- **Vision Transformer (`ViT-B/16`):** `forward_features(x)` directly yields `(B, 197, 768)` (`1` `[CLS]` token + `14×14 = 196` patch tokens). When `pool=None` (`pooling_type="avg"`), `backbone.forward_head(feats, pre_logits=True)` applies the backbone's native pooling to produce `(B, 768)`.

---

## 4. Model Architecture Components (`src/models.py`)

### 4.1 Custom Pooling Layers

#### `GeMPool2d` (Generalized Mean Pooling — CNN Branch)
Replaces standard global average pooling over spatial feature maps $\mathbf{X} \in \mathbb{R}^{B \times C \times H \times W}$ with a learnable exponent $p$ (initialized to $3.0$, clamped to $[1.0, 6.0]$, $\epsilon = 10^{-6}$):

$$\text{GeM}(\mathbf{X})_c = \left( \frac{1}{HW} \sum_{h=1}^{H} \sum_{w=1}^{W} \max(\mathbf{X}_{c,h,w}, \epsilon)^p \right)^{1/p}$$

- When $p \to 1$, `GeMPool2d` behaves like global average pooling; as $p$ increases, it smoothly interpolates toward max pooling to emphasize discriminative fish anatomy (fins, scales, head shape).

#### `AttentionPool` (Gated Token Attention Pooling — ViT Branch)
Learns per-token importance weights over a token sequence $\mathbf{T} \in \mathbb{R}^{B \times N \times C}$:

$$\mathbf{w} = \text{Softmax}_N\big(W_2 \tanh(W_1 \mathbf{T})\big), \quad W_1 \in \mathbb{R}^{C \times (C/2)},\; W_2 \in \mathbb{R}^{(C/2) \times 1}$$
$$\mathbf{z} = \sum_{n=1}^{N} w_n \mathbf{T}_n \in \mathbb{R}^{B \times C}$$

### 4.2 Custom Classification Head (`FishLensHead`)

Replaces a single linear layer (`Linear(D, 28)`) with a bottleneck normalization block designed to stabilize gradients and improve margin separation across imbalanced species:

```text
Pooled / Fused Embedding (B, D)
  │
  ▼
Linear(D -> 512, bias=False)
  │
  ▼
BatchNorm1d(512)
  │
  ▼
GELU()
  │
  ▼
Dropout(p=0.3)
  │
  ▼
Linear(512 -> 28)
  │
  ▼
Logits (B, 28)
```

- Removing bias in the first linear layer avoids redundancy with `BatchNorm1d`.
- In Stage C ablations, replacing `Linear(768, 28)` with `FishLensHead` on full fine-tuned `ViT-B/16` raised validation Macro-F1 from `0.9992` to `1.0000` and worst-class F1 from `0.9841` to `1.0000`.

### 4.3 Selected Production Architecture (`FishLensSingleModel`)

The frozen winning architecture (`artifacts/final_selection.yaml`, run `stageC_vit_base_patch16_224_avg_customhead`) is a single-backbone `FishLensSingleModel`:

- **Backbone:** `vit_base_patch16_224` (ImageNet-pretrained, 12 Transformer blocks, 12 attention heads, patch size `16×16`, hidden dim `768`, fully fine-tuned).
- **Pooling:** Native `timm` pre-logits pooling (`pooling_type="avg"`).
- **Head:** `FishLensHead(in_dim=768, hidden_dim=512, dropout=0.3, num_classes=28)`.
- **Total Parameters:** `86,207,260` (`86.21M`).
- **GPU Latency:** `7.69 ms/image` (batch size 1, FP32/AMP eval).

#### Tensor Shape Trace (Production Model)

| Stage | Module / Operation | Output Tensor Shape |
|---|---|---|
| Input | Normalized RGB image | `(B, 3, 224, 224)` |
| Patch Embedding | 16×16 Conv2d + positional encoding + `[CLS]` token | `(B, 197, 768)` |
| Transformer Encoder | 12 × Multi-Head Self-Attention + MLP blocks + LayerNorm | `(B, 197, 768)` |
| Pooling | `backbone.forward_head(feats, pre_logits=True)` | `(B, 768)` |
| `FishLensHead` (Projection) | `Linear(768 → 512, bias=False)` → `BatchNorm1d(512)` → `GELU` → `Dropout(0.3)` | `(B, 512)` |
| `FishLensHead` (Classifier) | `Linear(512 → 28)` | `(B, 28)` |
| Inference Post-Processing | `Softmax(dim=-1)` + Top-3 ranking + `0.70` confidence threshold | Top-3 species + probabilities |

### 4.4 Dual-Backbone Fusion Architecture (`FishLensFusion`)

To test whether combining local convolutional texture features with global self-attention improves fine-grained species separation, Stage C implemented `FishLensFusion` pairing the best Stage B CNN (`efficientnet_b0`, `1280`-d) and best Stage B ViT (`vit_base_patch16_224`, `768`-d):

```mermaid
flowchart TD
    In["Input Image (B, 3, 224, 224)"]
    In --> CNN["CNN Branch: EfficientNet-B0<br/>Tokens: (B, 49, 1280)"]
    In --> ViT["ViT Branch: ViT-B/16<br/>Tokens: (B, 197, 768)"]

    CNN --> GeM["GeMPool2d -> (B, 1280)"]
    ViT --> AttnP["AttentionPool -> (B, 768)"]

    GeM --> F1["concat: [cnn_p, vit_p] -> (B, 2048)"]
    AttnP --> F1

    GeM --> F2["gated: Proj(512) + Sigmoid Gate g<br/>[g * fc, (1-g) * fv] -> (B, 1024)"]
    AttnP --> F2

    CNN --> F3["cross_attn: Token Proj(512) + Bidirectional 8-Head MHA<br/>Residual LayerNorm + Mean Pool -> (B, 1024)"]
    ViT --> F3

    F1 --> Head["FishLensHead (D -> 512 -> 28)"]
    F2 --> Head
    F3 --> Head
```

#### Fusion Variants Implemented

| Variant | Mechanism | Fused Dim | Params | GPU Latency | Val Macro-F1 |
|---|---|---:|---:|---:|---:|
| **`concat`** | Direct concatenation `torch.cat([cnn_pooled, vit_pooled], dim=-1)` | `2048` | `91.17M` | `18.27 ms` | `0.9984` |
| **`gated`** | Projects each pooled vector via `Linear -> LayerNorm -> GELU` to `512`-d (`fc`, `fv`); computes learned sigmoid gate `g = σ(Linear(1024 → 512)([fc, fv]))`; outputs `[g ⊙ fc, (1 - g) ⊙ fv]` | `1024` | `92.22M` | `20.03 ms` | `0.9981` |
| **`cross_attn`** | Projects CNN tokens `(B, 49, 1280)` and ViT tokens `(B, 197, 768)` via `Linear -> LayerNorm` to `512`-d (`tc`, `tv`); runs bidirectional 8-head `MultiheadAttention` (`CNN→ViT` and `ViT→CNN`); applies residual `LayerNorm` + mean token pooling; concatenates `[fc, fv]` | `1024` | `93.80M` | `22.19 ms` | `0.9978` |

> **Why single-branch ViT-B/16 won over `FishLensFusion`:** Under partial fine-tuning, `FishLensFusion (concat)` (`0.9984`) beat partially fine-tuned single backbones (`0.9977` ViT, `0.9937` EfficientNet-B0). However, **full fine-tuning** of `ViT-B/16 + FishLensHead` achieved `1.0000` validation Macro-F1 at **less than half the GPU latency** (`7.69 ms` vs. `18.27 ms`) and stayed under the `100 MB` INT8 ONNX deployment budget.

---

## 5. Fine-Tuning & Optimization Strategy (`src/train.py`)

### 5.1 Progressive Unfreezing (`configure_backbone_grad`)

| Mode | Behavior |
|---|---|
| `frozen` | All backbone parameters have `requires_grad = False`; only pooling/fusion/head train. |
| `partial` | Freezes backbone, then unfreezes the last `unfrozen_blocks=2` blocks/stages plus final norm/head conv (`layer3`/`layer4` for ResNet, last 2 `stages` + `norm_pre` for ConvNeXt, last 2 `blocks` + `conv_head`/`bn2`/`norm` for EfficientNet/MobileNetV3/ViT, last 2 `layers` + `norm` for Swin). |
| `full` | **Epoch 1 (Head Warm-Up):** Backbone is frozen while `FishLensHead` initializes to the 28 fish classes. **Epochs 2–10:** All backbone parameters are unfrozen and optimizer + cosine scheduler are rebuilt for full-network adaptation. |

### 5.2 Optimization & Imbalance Handling

- **Differential Learning Rates (`build_optimizer`):** Parameters prefixed with `backbone.`, `cnn.`, or `vit.` receive `lr * backbone_lr_mult` (`2e-5` for full fine-tuning, `6e-5` for partial), while pooling/fusion/head parameters receive full `lr` (`2e-4` full, `3e-4` partial).
- **Optimizer & Schedule:** `AdamW` (`weight_decay=0.01`) with `CosineAnnealingLR` and gradient norm clipping (`max_norm=2.0`).
- **Mixed Precision:** PyTorch CUDA AMP (`torch.autocast` + `GradScaler`) with TF32 enabled on Ampere+ GPUs.
- **Class-Balanced Loss (`compute_class_weights`):** Because class counts range from `3,240` (*Rui*) down to `44` (*Shorputi*), training uses `CrossEntropyLoss` with **inverse-square-root class weights** computed strictly from `train.csv`:
  $$w_c = \frac{1 / \sqrt{n_c}}{\frac{1}{C} \sum_{j=1}^{C} 1 / \sqrt{n_j}}$$
  combined with `label_smoothing=0.1` to prevent overconfident logits.
- **Checkpoint Selection & Early Stopping:** Best checkpoint is saved strictly by `val_macro_f1` with patience `4` (Stage B/C orchestrator) or `5` (default config).

---

## 6. Representation Quality & Explainability (`src/explain.py`)

1. **Frozen vs. Fine-Tuned Embedding Space (t-SNE & Silhouette):**
   - Extracting embeddings via `model.extract_embedding(imgs)` on `val.csv` confirms that full fine-tuning reshapes the ViT-B/16 representation space dramatically:
     - **Stage A (Frozen ViT-B/16):** Cosine silhouette = `0.004`
     - **Stage C (Fine-Tuned ViT-B/16 + `FishLensHead`):** Cosine silhouette = **`0.714`**
   - Saved visually in `screenshots/tsne_finetuned_comparison.png`.

2. **Grad-CAM Visual Explanations:**
   - For `ViT-B/16`, Grad-CAM hooks into the final transformer block's input normalization layer (`model.backbone.blocks[-1].norm1`).
   - `vit_reshape_transform` drops the `[CLS]` token and reshapes the remaining `196` patch tokens from `(B, 196, 768)` into a spatial `(B, 768, 14, 14)` grid before projecting heatmaps back onto the `224×224` fish image.
   - For `FishLensFusion`, Grad-CAM hooks into the CNN branch's `conv_head` layer.
   - Saved visually in `screenshots/gradcam_examples.png`.

---

## 7. Production Export & Serving Architecture (`src/export_onnx.py`, `app/app.py`)

1. **ONNX Export:**
   - Exports the frozen best PyTorch checkpoint (`models/stageC_vit_base_patch16_224_avg_customhead_best.pt`) with `opset_version=17`, constant folding, and a dynamic batch dimension (`input: [batch_size, 3, 224, 224]` → `logits: [batch_size, 28]`).
   - Validates graph integrity with `onnx.checker.check_model`.
2. **Dynamic INT8 Quantization:**
   - Applies `onnxruntime.quantization.quantize_dynamic(..., weight_type=QuantType.QUInt8)`, shrinking the checkpoint from `~345 MB` (FP32 PyTorch) to **`83.25 MB`** (`models/fishlens_model.onnx`) while preserving `0.9996` validation Macro-F1.
3. **Validation-Calibrated Uncertainty Threshold:**
   - `calibrate_val_threshold` computes the 1st percentile of maximum softmax probabilities across correctly classified validation samples and clips it to `[0.45, 0.70]`, yielding **`0.70`**.
   - Predictions with top-1 confidence `< 0.70` trigger a `"Not sure"` uncertainty warning in the Streamlit UI (`app/app.py`).
4. **Metadata Sidecar (`models/fishlens_model.json`):**
   - Stores ordered `class_names` (28 species), `image_size` (`224`), `confidence_threshold` (`0.70`), and benchmark metrics (`onnx_size_mb`, `onnx_cpu_latency_ms`, `onnx_val_macro_f1`, `final_test_macro_f1`).
5. **Lightweight Runtime Container (`Dockerfile`):**
   - Runs on `python:3.11-slim` with only `streamlit`, `onnxruntime`, `pillow`, and `numpy` (no PyTorch or CUDA dependencies in production).

---

## 8. Architecture Benchmark Summary

| Architecture | Stage | Fine-Tune Mode | Pooling | Head | Params | GPU Latency | Val Macro-F1 | Held-Out Test Macro-F1 |
|---|---|---|---|:---|---:|---:|---:|---:|
| **`ViT-B/16` (Selected Winner)** | **C** | **Full (1 ep warmup)** | **Avg (native)** | **`FishLensHead`** | **86.21M** | **7.69 ms** | **1.0000** | **0.9984** *(Top-1: 0.9989, Min-Cls: 0.9752)* |
| `ViT-B/16` | C | Full (1 ep warmup) | `AttentionPool` | `FishLensHead` | 86.50M | 7.67 ms | 1.0000 | — |
| `ViT-B/16` | B | Full (1 ep warmup) | Avg (native) | Linear | 85.82M | 6.67 ms | 0.9992 | — |
| `FishLensFusion` (`concat`) | C | Partial (last 2 blocks) | `GeM` + `Attn` | `FishLensHead` | 91.17M | 18.27 ms | 0.9984 | — |
| `FishLensFusion` (`gated`) | C | Partial (last 2 blocks) | `GeM` + `Attn` | `FishLensHead` | 92.22M | 20.03 ms | 0.9981 | — |
| `FishLensFusion` (`cross_attn`) | C | Partial (last 2 blocks) | Token MHA | `FishLensHead` | 93.80M | 22.19 ms | 0.9978 | — |
| `ViT-B/16` | B | Partial (last 2 blocks) | Avg (native) | Linear | 85.82M | 6.68 ms | 0.9977 | — |
| `EfficientNet-B0` | B | Partial (last 2 blocks) | Avg (native) | Linear | 4.04M | 10.83 ms | 0.9937 | — |
| `MobileNetV3-Large` | B | Partial (last 2 blocks) | Avg (native) | Linear | 4.24M | 7.64 ms | 0.9931 | — |
| `MobileNetV3-Large` (Frozen) | A | Frozen | Avg (native) | MLP Probe | — | — | 0.9944 | — |
