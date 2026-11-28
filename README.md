# FishLens: Bangladeshi Freshwater Fish Species Identification

Deep learning system to identify **28 Bangladeshi freshwater fish species** from photos, built for the SICIP Final Project (Machine Learning & Deep Learning Certification, BRAC University).

## 1. Project Overview
- **Goal:** Study ImageNet-pretrained CNN and Vision Transformer feature representations on freshwater fish photos, design a custom classification architecture (`FishLensHead` / `FishLensFusion`), track all experiments in MLflow, evaluate once on a strictly held-out test set, and serve the exported ONNX model in a Dockerized Streamlit app.
- **Input:** RGB fish photo (`.jpg` / `.png`).
- **Output:** Top-3 predicted species (English, Bangla, and scientific names) with confidence bars and a validation-calibrated `"Not sure"` uncertainty warning.

## 2. Dataset
- **Source:** [FreshWaterFishBD-28: A Dataset of 28 Freshwater Fish Species in Bangladesh](https://data.mendeley.com/datasets/97vrvc5bf2/1) (Mendeley Data, DOI: `10.17632/97vrvc5bf2.1`, CC BY 4.0, Sajib Bormon & MD Hasan Ahmad, Jan 2026).
- **Size:** 31,606 images across 28 species collected from four marketplaces in Gazipur, Bangladesh (`0` corrupt files; severe class imbalance ranging from `3,240` images for *Rui* to `44` images for *Shorputi*).
- **Data Fetching & Pre-resizing:**
  ```bash
  python -m src.data_download
  ```
  Raw dataset files are gitignored (`data/`, `FreshWaterFishBD-28*/`, `*.zip`).

## 3. Leakage-Free Evaluation Protocol
1. **Perceptual-Hash Deduplication Before Splitting (`src/make_splits.py`):**
   - Computed SHA-256 and 64-bit perceptual hashes (`imagehash.phash`, Hamming threshold `<= 6`) across all 31,606 images.
   - Identified **3,234 multi-image duplicate/near-duplicate groups** covering **11,605 images** (plus **1 exact cross-class duplicate**: `Grass Carp (363).jpg` and `Mrigal (149).jpg`).
   - All images belonging to the same duplicate group are locked into the **same split** so zero near-duplicates leak across `train`, `val`, and `test`.
2. **Strict 70 / 15 / 15 Splits (`artifacts/splits/`, hash `b2284bc40731b4f8`):**
   - `train.csv`: **22,124** images (parameter optimization, Stage A probes, class weights)
   - `val.csv`: **4,742** images (backbone ranking, Stage B depth selection, Stage C ablations, ONNX threshold calibration)
   - `test.csv`: **4,740** images (never touched during development; evaluated **once** via `python -m src.evaluate --final` only after freezing and committing `artifacts/final_selection.yaml`).

## 4. Methodology & Architecture

Three-stage validation-driven methodology:
- **Stage A (Frozen Feature Study):** Extracted embeddings once for `train` and `val` across 6 pretrained backbones (`resnet50`, `efficientnet_b0`, `mobilenetv3_large_100`, `convnext_tiny`, `vit_base_patch16_224`, `swin_tiny_patch4_window7_224`) and evaluated Linear Probe, k-NN (`k=5`), and a small MLP head.
- **Stage B (Fine-Tuning Depth Study):** Selected the top 3 backbones mixing CNN & ViT (`vit_base_patch16_224`, `mobilenetv3_large_100`, `efficientnet_b0`) and compared `partial` (last 2 blocks/stages) vs `full` (head warmup + full network update) fine-tuning.
- **Stage C (Custom Architecture Design):**
  - Replaced the linear head on the Stage B winner (`vit_base_patch16_224`) with **`FishLensHead`** (`Linear -> BatchNorm1d -> GELU -> Dropout -> Linear(28)`) and compared `avg` vs `AttentionPool`.
  - Built **`FishLensFusion`** pairing the best CNN (`efficientnet_b0` + `GeMPool2d`) and best ViT (`vit_base_patch16_224` + `AttentionPool`) via `concat`, `gated`, and `cross_attn` fusion.

```
                 input image (224x224)
                    /            \
     CNN branch (EfficientNet-B0) ViT branch (ViT-B/16)
            |                        |
       GeM pooling             Attention pooling
             \                      /
          fusion (concat | gated | cross-attention)   <-- Stage C Dual-Branch
                        |
                        v
     Selected Winner (Stage C Single-Branch):
     ViT-B/16 (full fine-tune) -> Avg Token Pool
                        |
     Linear(768->512) -> BN -> GELU -> Dropout(0.3) -> Linear(512->28)
                        |
               softmax over 28 species
```

## 5. Setup & Commands

```bash
# 1. Create environment and install dependencies
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

# 2. Fetch/pre-resize data and generate deduplicated splits
python -m src.data_download
python -m src.make_splits

# 3. Stage A: Frozen feature extraction and probes (train + val only)
python -m src.extract_features --backbone all
python -m src.train_probe --backbone all --classifier all

# 4. Stage B & C: Fine-tuning depth study, FishLensHead & FishLensFusion ablations
python -m src.run_stage_bc --epochs 10 --batch-size 48

# 5. Export INT8 ONNX & calibrate validation confidence threshold
python -m src.export_onnx --checkpoint models/stageC_vit_base_patch16_224_avg_customhead_best.pt --quantize-int8

# 6. Generate Grad-CAM & frozen-vs-fine-tuned t-SNE plots (val only)
python -m src.explain --checkpoint models/stageC_vit_base_patch16_224_avg_customhead_best.pt

# 7. Final held-out test evaluation (runs once, requires artifacts/final_selection.yaml)
python -m src.evaluate --final

# 8. CLI single-image inference
python -m src.predict --input data/processed/Aair/Aair10.jpg
```

## 6. MLflow Tracking

All 30 runs (18 Stage A + 6 Stage B + 5 Stage C + 1 `final_test`) are logged to `file:./mlruns` under experiment `FishLens` with stage tags (`stage=A`, `B`, `C`, `final_test`), parameters, per-epoch curves, confusion matrices, per-class CSVs, and the deployed INT8 ONNX model (`83.25 MB`).

```bash
set MLFLOW_ALLOW_FILE_STORE=true
mlflow ui --backend-store-uri file:./mlruns --host 0.0.0.0 --port 5000
```

## 7. Course Techniques

| Technique | Where used |
|---|---|
| Data preprocessing and augmentation | [src/data_download.py](src/data_download.py), [src/dataset.py](src/dataset.py) |
| Leakage-free train / val / test protocol | [src/make_splits.py](src/make_splits.py), `artifacts/splits/`, [src/evaluate.py](src/evaluate.py) |
| Transfer learning (ImageNet-pretrained backbones) | [src/models.py](src/models.py), [src/train.py](src/train.py) |
| Feature extraction with frozen backbones | [src/extract_features.py](src/extract_features.py), [src/train_probe.py](src/train_probe.py) |
| CNNs (ResNet-50, EfficientNet-B0, MobileNetV3-Large, ConvNeXt-Tiny) | [src/models.py](src/models.py) |
| Vision Transformers (ViT-B/16, Swin-Tiny) | [src/models.py](src/models.py) |
| Custom architecture design (`FishLensHead`, `GeMPool2d`, `AttentionPool`, `FishLensFusion`) | [src/models.py](src/models.py) |
| Fine-tuning strategies (partial vs full + head warm-up) | [src/train.py](src/train.py), [src/run_stage_bc.py](src/run_stage_bc.py) |
| MLflow experiment tracking | [src/train_probe.py](src/train_probe.py), [src/train.py](src/train.py), [src/evaluate.py](src/evaluate.py) |
| Model evaluation, Grad-CAM explainability, error analysis | [src/evaluate.py](src/evaluate.py), [src/explain.py](src/explain.py), [notebooks/exploration.ipynb](notebooks/exploration.ipynb) |
| Model serving with UI (ONNX Runtime + Streamlit) | [app/app.py](app/app.py), [src/predict.py](src/predict.py), [src/export_onnx.py](src/export_onnx.py) |
| Dockerization | [Dockerfile](Dockerfile), [.dockerignore](.dockerignore) |
| Reproducible project structure | [configs/](configs/), `artifacts/final_selection.yaml` |

## 8. Experimental Results

### Stage A: Frozen Backbones (Validation Set)

| Backbone | Linear Val Macro-F1 | k-NN Val Macro-F1 | MLP Val Macro-F1 | Cosine Silhouette |
|---|---|---|---|---|
| `mobilenetv3_large_100` | 0.9899 | 0.9818 | **0.9944** | 0.049 |
| `vit_base_patch16_224` | **0.9908** | 0.9769 | 0.9942 | 0.004 |
| `efficientnet_b0` | 0.9887 | **0.9835** | 0.9940 | **0.054** |
| `convnext_tiny` | 0.9890 | 0.9801 | 0.9929 | 0.023 |
| `swin_tiny_patch4_window7_224` | 0.9817 | 0.9643 | 0.9910 | 0.004 |
| `resnet50` | 0.9760 | 0.9684 | 0.9774 | -0.017 |

### Stage B & Stage C Comparison and Ablations (Validation Set)

| Run / Ablation | Stage | Val Macro-F1 | Val Accuracy | Worst-Class F1 | GPU Latency | Params |
|---|---|---|---|---|---|---|
| `vit_base_patch16_224` (`avg + FishLensHead`, full) | C | **1.0000** | **1.0000** | **1.0000** | 7.69 ms | 86.21M |
| `vit_base_patch16_224` (`AttentionPool + FishLensHead`, full) | C | **1.0000** | **1.0000** | **1.0000** | 7.67 ms | 86.50M |
| `vit_base_patch16_224` (`avg + Linear`, full) | B | 0.9992 | 0.9994 | 0.9841 | **6.67 ms** | 85.82M |
| `FishLensFusion` (`concat`: EfficientNet-B0 + ViT-B/16, partial) | C | 0.9984 | 0.9987 | 0.9841 | 18.27 ms | 91.17M |
| `FishLensFusion` (`gated`: EfficientNet-B0 + ViT-B/16, partial) | C | 0.9981 | 0.9983 | 0.9688 | 20.03 ms | 92.22M |
| `FishLensFusion` (`cross_attn`: EfficientNet-B0 + ViT-B/16, partial) | C | 0.9978 | 0.9979 | 0.9688 | 22.19 ms | 93.80M |
| `vit_base_patch16_224` (`avg + Linear`, partial) | B | 0.9977 | 0.9983 | 0.9841 | 6.68 ms | 85.82M |
| `efficientnet_b0` (`avg + Linear`, partial) | B | 0.9937 | 0.9968 | 0.9466 | 10.83 ms | 4.04M |
| `mobilenetv3_large_100` (`avg + Linear`, partial) | B | 0.9931 | 0.9954 | 0.9466 | 7.64 ms | 4.24M |

![Stage B vs Stage C Comparison](screenshots/training_result.png)
![Frozen vs Fine-tuned t-SNE](screenshots/tsne_finetuned_comparison.png)
![Grad-CAM Examples](screenshots/gradcam_examples.png)

### Final Held-Out Test Assessment (`4,740` Test Images, Run Once)

- **Selected Model:** `vit_base_patch16_224_avg_custom` (frozen in `artifacts/final_selection.yaml`, INT8 ONNX size `83.25 MB`, CPU latency `74.63 ms/image`, INT8 val Macro-F1 `0.9996`, calibrated confidence threshold `0.70`).
- **Validation vs Test Comparison:**
  - **Validation Macro-F1:** `1.0000`
  - **Test Macro-F1:** **`0.9984`**
  - **Test Top-1 Accuracy:** **`0.9989`**
  - **Test Top-3 Accuracy:** **`0.9996`**
  - **Test Macro Precision / Recall:** **`0.9989`** / **`0.9979`**
  - **Lowest Class Test F1:** **`0.9752`** (*Grass Carp*, `support=61`)
- **Aspirational Targets:** Test Macro-F1 >= 0.95 (**MET**: `0.9984`) and Every Class Test F1 >= 0.85 (**MET**: min `0.9752`).

![Final Test Confusion Matrix](screenshots/test_confusion_matrix.png)

## 9. Dockerized Prediction App

Build and run the lightweight ONNX Runtime Streamlit container (`python:3.11-slim`, no PyTorch inside image):

```bash
docker build -t fishlens-app:1.0 .
docker run -p 8501:8501 fishlens-app:1.0
```

Or run locally without Docker:

```bash
streamlit run app/app.py
```

Then open `http://localhost:8501` and upload a fish photo (`.jpg`/`.png`) to inspect top-3 species predictions (English, Bangla, scientific name) and confidence scores.

## 10. Limitations & Future Improvements
- **Dataset domain shift:** All 31,606 images were captured at four marketplaces in Gazipur under controlled square crops (`448x448`); real-world phone photos with cluttered backgrounds, ice/water glare, or partial occlusion may drop confidence.
- **Small minority classes:** *Shorputi* (`44` total, `6` test) and *Shing* (`60` total, `9` test) have very small held-out test supports; collecting more diverse market photos for rare species will improve statistical certainty.
- **Model footprint vs mobile speed:** INT8 quantized ViT-B/16 (`83.25 MB`, `74.63 ms` CPU) meets the `<100 MB` limit, while a lightweight `EfficientNet-B0` (`~16 MB`) could be used for ultra-low-power edge devices.

## 11. Final Report & Visual Proof Pack
- Detailed written report: [final_report.md](final_report.md)
- Comprehensive visual charts, 4,740-image ONNX prediction logs, all 28 species & 10 worst-case prediction cards, and multi-page PDF: [results/FishLens_Comprehensive_Results_Report.pdf](results/FishLens_Comprehensive_Results_Report.pdf)
