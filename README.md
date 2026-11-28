# 🐟 FishLens - **Deep Learning Based Freshwater Fish Species Identification System**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-timm-EE4C2C?logo=pytorch&logoColor=white)
![ONNX](https://img.shields.io/badge/ONNX-INT8-005CED?logo=onnx&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-30%20runs-0194E2?logo=mlflow&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B?logo=streamlit&logoColor=white)

Built as the final capstone project for the SICIP Machine Learning & Deep Learning Certification (Advanced Training on Semiconductor and ICT Technology, BRAC University).

Sorting look-alike species such as Rui, Katla and Mrigal by eye is slow and error-prone. FishLens takes an RGB fish photo and returns the top predicted species with English, Bangla and scientific names, confidence scores, a "Not sure" warning for low-confidence inputs, and Grad-CAM heatmaps showing which parts of the fish drove the prediction.

---

## ✨ Highlights

| | |
|---|---|
| **Test Macro-F1** | **0.9984** on 4,740 held-out images (evaluated once) |
| **Test Top-1 / Top-3 accuracy** | **99.89% / 99.96%** |
| **Weakest class F1** | 0.9752 (Grass Carp) |
| **Deployed model** | ViT-B/16 + FishLensHead, INT8 ONNX, **83.25 MB** |
| **CPU latency** | **74.63 ms / image** (ONNX Runtime) |
| **Data hygiene** | pHash deduplication before splitting, zero near-duplicate leakage |
| **Experiments** | 30 MLflow runs across 6 backbones and 3 study stages |

---

## 📑 Contents

- [Dataset](#-dataset)
- [Leakage-free evaluation protocol](#-leakage-free-evaluation-protocol)
- [Method](#-method)
- [Results](#-results)
- [Quick start](#-quick-start)
- [Full training pipeline](#-full-training-pipeline)
- [MLflow tracking](#-mlflow-tracking)
- [Project structure](#-project-structure)
- [Course techniques](#-course-techniques)
- [Limitations and future work](#-limitations-and-future-work)
- [Acknowledgements](#-acknowledgements)

---

## 📦 Dataset

**[FreshWaterFishBD-28](https://data.mendeley.com/datasets/97vrvc5bf2/1)** (Mendeley Data, DOI `10.17632/97vrvc5bf2.1`, CC BY 4.0, Sajib Bormon & MD Hasan Ahmad, 2026)

- **31,606** RGB images, **28** species, collected at four markets in Gazipur, Bangladesh
- 448 × 448 originals, 0 corrupt files
- Heavily imbalanced: from **3,240** images (Rui) down to **44** (Shorputi)

The dataset is **not** committed to this repo. Download and pre-resize it with:

```bash
python -m src.data_download
```

Raw data is gitignored (`data/`, `FreshWaterFishBD-28*/`, `*.zip`). Only the split manifests in `artifacts/splits/` are committed, so anyone can rebuild the exact same splits.

---

## 🔒 Leakage-free evaluation protocol

Market photos contain many near-identical shots of the same fish. A random split would let near-duplicates appear in both train and test and inflate the scores, so the splits are built in two steps.

**1. Deduplicate before splitting** (`src/make_splits.py`)

- SHA-256 and 64-bit perceptual hashes (`imagehash.phash`, Hamming distance ≤ 6, including flips and rotations) computed for every image
- Found **3,234 duplicate / near-duplicate groups** covering **11,605 images**, plus 1 exact cross-class duplicate (`Grass Carp (363).jpg` = `Mrigal (149).jpg`)
- Groups merged with Union-Find, and every group is locked into a single split

**2. Stratified 70 / 15 / 15 split** (split hash `b2284bc40731b4f8`)

| Split | Images | Used for |
|---|---|---|
| `train.csv` | 22,124 | Model training, Stage A probes, class weights |
| `val.csv` | 4,742 | Backbone ranking, fine-tuning depth, ablations, confidence threshold |
| `test.csv` | 4,740 | **Touched once**, after the final model was frozen in `artifacts/final_selection.yaml` |

---

## 🧠 Method

Three validation-driven stages:

| Stage | Question | What was done |
|---|---|---|
| **A. Frozen features** | Which pretrained backbone gives the best features out of the box? | Embeddings from 6 ImageNet backbones (ResNet-50, EfficientNet-B0, MobileNetV3-Large, ConvNeXt-Tiny, ViT-B/16, Swin-Tiny), scored with Linear, k-NN (k=5) and MLP probes |
| **B. Fine-tuning depth** | How much of the network should be retrained? | Top 3 backbones (ViT-B/16, MobileNetV3-Large, EfficientNet-B0), **partial** (last 2 blocks) vs **full** fine-tuning with head warm-up |
| **C. Custom architecture** | Can a better head, pooling or fusion help? | `FishLensHead`, `GeMPool2d`, `AttentionPool`, and `FishLensFusion` (EfficientNet-B0 + ViT-B/16 via concat, gated or cross-attention fusion) |

### Selected architecture

```mermaid
flowchart LR
    A["Input image<br/>224 × 224 RGB"] --> B["ViT-B/16<br/>(full fine-tune)"]
    B --> C["Average token pooling<br/>768-d embedding"]
    C --> D["FishLensHead<br/>Linear 768→512 · BN · GELU<br/>Dropout 0.3 · Linear 512→28"]
    D --> E["Softmax<br/>top-k species"]
    E --> F{"confidence<br/>≥ 0.70?"}
    F -- yes --> G["Prediction"]
    F -- no --> H["'Not sure' warning"]
```

**Training setup:** cross-entropy with inverse-square-root class weights and label smoothing 0.1, AdamW (head lr 3e-4, backbone 0.1×, weight decay 1e-2), 2-epoch warm-up + cosine annealing, batch size 48, mixed precision, early stopping on validation Macro-F1 (patience 5).

**Augmentation:** RandomResizedCrop(224), horizontal flip, ±15° rotation, colour jitter. Val/test use resize + center crop + ImageNet normalisation.

---

## 📊 Results

### Stage A: frozen backbones (validation)

| Backbone | Linear F1 | k-NN F1 | MLP F1 | Cosine silhouette |
|---|---|---|---|---|
| MobileNetV3-Large | 0.9899 | 0.9818 | **0.9944** | 0.049 |
| ViT-B/16 | **0.9908** | 0.9769 | 0.9942 | 0.004 |
| EfficientNet-B0 | 0.9887 | **0.9835** | 0.9940 | **0.054** |
| ConvNeXt-Tiny | 0.9890 | 0.9801 | 0.9929 | 0.023 |
| Swin-Tiny | 0.9817 | 0.9643 | 0.9910 | 0.004 |
| ResNet-50 | 0.9760 | 0.9684 | 0.9774 | -0.017 |

### Stages B and C: fine-tuning and ablations (validation)

| Model | Stage | Macro-F1 | Accuracy | Worst-class F1 | GPU latency | Params |
|---|---|---|---|---|---|---|
| **ViT-B/16, avg + FishLensHead, full** ⭐ | C | **1.0000** | **1.0000** | **1.0000** | 7.69 ms | 86.21M |
| ViT-B/16, AttentionPool + FishLensHead, full | C | **1.0000** | **1.0000** | **1.0000** | 7.67 ms | 86.50M |
| ViT-B/16, avg + Linear, full | B | 0.9992 | 0.9994 | 0.9841 | **6.67 ms** | 85.82M |
| FishLensFusion (concat), partial | C | 0.9984 | 0.9987 | 0.9841 | 18.27 ms | 91.17M |
| FishLensFusion (gated), partial | C | 0.9981 | 0.9983 | 0.9688 | 20.03 ms | 92.22M |
| FishLensFusion (cross-attn), partial | C | 0.9978 | 0.9979 | 0.9688 | 22.19 ms | 93.80M |
| ViT-B/16, avg + Linear, partial | B | 0.9977 | 0.9983 | 0.9841 | 6.68 ms | 85.82M |
| EfficientNet-B0, avg + Linear, partial | B | 0.9937 | 0.9968 | 0.9466 | 10.83 ms | 4.04M |
| MobileNetV3-Large, avg + Linear, partial | B | 0.9931 | 0.9954 | 0.9466 | 7.64 ms | 4.24M |

⭐ Selected model. It ties the AttentionPool variant on accuracy with slightly fewer parameters; the fusion models are 2 to 3 times slower without beating it.

<p align="center">
  <img src="screenshots/training_result.png" alt="Stage B vs Stage C comparison" width="85%">
</p>

### Final held-out test (4,740 images, run once)

| Metric | FP32 | INT8 ONNX (deployed) |
|---|---|---|
| Macro-F1 | **0.9984** | **0.9985** |
| Top-1 accuracy | 0.9989 | |
| Top-3 accuracy | 0.9996 | |
| Macro precision / recall | 0.9989 / 0.9979 | |
| Lowest class F1 | 0.9752 (Grass Carp, n=61) | |
| Size | | 83.25 MB |
| Latency | 7.69 ms (GPU) | 74.63 ms (CPU) |

Both targets were met: test Macro-F1 ≥ 0.95 and every class F1 ≥ 0.85. INT8 quantization caused no measurable accuracy loss.

<p align="center">
  <img src="screenshots/test_confusion_matrix.png" alt="Held-out test confusion matrix" width="70%">
</p>

### What fine-tuning changed

Frozen ViT-B/16 features barely separate the species (silhouette **0.004**). After fine-tuning with FishLensHead the clusters become clean (silhouette **0.714**).

<p align="center">
  <img src="screenshots/tsne_finetuned_comparison.png" alt="Frozen vs fine-tuned t-SNE" width="85%">
</p>

### Explainability

Grad-CAM shows the model focusing on the fish body, fins and head rather than the background.

<p align="center">
  <img src="screenshots/gradcam_examples.png" alt="Grad-CAM examples" width="85%">
</p>

### Out-of-distribution check

On **747** images of 14 overlapping species from other regions (KU-BD-Fish, Khulna, and BD-Freshwater-Fish, Sylhet / Jessore), top-1 accuracy drops to **56.89%** (top-3 **76.71%**). The near-perfect in-distribution scores reflect the Gazipur capture conditions, not every market. See [Limitations](#-limitations-and-future-work).

---

## 🚀 Quick start

### Option 1: Full web workbench (Docker Compose)

FastAPI backend + Next.js frontend, with single and batch prediction, 8-model consensus comparison, Grad-CAM and feature-map inspection, benchmarks and a 28-species atlas.

```bash
docker compose up --build
```

| Service | URL |
|---|---|
| Frontend | http://localhost:4000 |
| Backend API | http://localhost:8000 (health check: `/api/health`) |

### Option 2: Lightweight Streamlit app (Docker)

ONNX Runtime only, `python:3.11-slim`, no PyTorch in the image.

```bash
docker build -t fishlens-app:1.0 .
docker run -p 8501:8501 fishlens-app:1.0
```

Open http://localhost:8501 and upload a `.jpg` or `.png` fish photo.

### Option 3: Run locally

```bash
pip install -r requirements-app.txt
streamlit run app/app.py
```

### Single-image prediction from the CLI

```bash
python -m src.predict --input data/processed/Aair/Aair10.jpg
```

---

## 🔁 Full training pipeline

```bash
# 1. Environment
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux
pip install -r requirements.txt

# 2. Data and deduplicated splits
python -m src.data_download
python -m src.make_splits

# 3. Stage A: frozen features and probes (train + val only)
python -m src.extract_features --backbone all
python -m src.train_probe --backbone all --classifier all

# 4. Stages B and C: fine-tuning depth, FishLensHead and FishLensFusion ablations
python -m src.run_stage_bc --epochs 10 --batch-size 48

# 5. Export INT8 ONNX and calibrate the confidence threshold on val
python -m src.export_onnx --checkpoint models/stageC_vit_base_patch16_224_avg_customhead_best.pt --quantize-int8

# 6. Grad-CAM and frozen vs fine-tuned t-SNE (val only)
python -m src.explain --checkpoint models/stageC_vit_base_patch16_224_avg_customhead_best.pt

# 7. Final held-out test evaluation (runs once, needs artifacts/final_selection.yaml)
python -m src.evaluate --final
```

---

## 📈 MLflow tracking

All **30 runs** (18 Stage A, 6 Stage B, 5 Stage C, 1 `final_test`) are logged to `./mlruns` under the `FishLens` experiment, tagged by stage, with parameters, per-epoch curves, confusion matrices, per-class reports and the deployed ONNX model. The `mlruns/` folder is committed as training evidence.

```bash
# Windows
set MLFLOW_ALLOW_FILE_STORE=true
# macOS / Linux
# export MLFLOW_ALLOW_FILE_STORE=true

mlflow ui --backend-store-uri file:./mlruns --host 0.0.0.0 --port 5000
```

Then open http://localhost:5000.

---

## 🗂️ Project structure

```
FishLens/
├── src/                    # Pipeline: data_download, make_splits, dataset, models,
│                           # extract_features, train_probe, train, run_stage_bc,
│                           # evaluate, explain, export_onnx, predict
├── app/                    # Streamlit app (ONNX Runtime)
├── backend/                # FastAPI multi-model REST API
├── frontend/               # Next.js workbench
├── configs/                # Configs and species names (EN / BN / scientific)
├── artifacts/              # Split manifests, final_selection.yaml
├── models/                 # Exported ONNX / PyTorch weights
├── mlruns/                 # MLflow tracking (committed)
├── results/                # Evaluation outputs and reports
├── screenshots/            # Figures used in this README
├── notebooks/              # Exploration notebook
├── Dockerfile              # Streamlit + ONNX image
├── docker-compose.yml      # FastAPI + Next.js stack
├── requirements.txt        # Training
├── requirements-app.txt    # Streamlit app
├── requirements-backend.txt# FastAPI backend
└── final_report.md
```

---

## 🎓 Course techniques

| Technique | Where |
|---|---|
| Data preprocessing and augmentation | [`src/data_download.py`](src/data_download.py), [`src/dataset.py`](src/dataset.py) |
| Leakage-free train / val / test protocol | [`src/make_splits.py`](src/make_splits.py), `artifacts/splits/`, [`src/evaluate.py`](src/evaluate.py) |
| Transfer learning (ImageNet backbones) | [`src/models.py`](src/models.py), [`src/train.py`](src/train.py) |
| Frozen feature extraction and probes | [`src/extract_features.py`](src/extract_features.py), [`src/train_probe.py`](src/train_probe.py) |
| CNNs and Vision Transformers | [`src/models.py`](src/models.py) |
| Custom architecture (`FishLensHead`, `GeMPool2d`, `AttentionPool`, `FishLensFusion`) | [`src/models.py`](src/models.py) |
| Fine-tuning strategies (partial vs full, head warm-up) | [`src/train.py`](src/train.py), [`src/run_stage_bc.py`](src/run_stage_bc.py) |
| MLflow experiment tracking | [`src/train_probe.py`](src/train_probe.py), [`src/train.py`](src/train.py), [`src/evaluate.py`](src/evaluate.py) |
| Evaluation, Grad-CAM, error analysis | [`src/evaluate.py`](src/evaluate.py), [`src/explain.py`](src/explain.py), [`notebooks/exploration.ipynb`](notebooks/exploration.ipynb) |
| INT8 ONNX export and serving | [`src/export_onnx.py`](src/export_onnx.py), [`src/predict.py`](src/predict.py), [`app/app.py`](app/app.py), [`backend/`](backend/) |
| Dockerization | [`Dockerfile`](Dockerfile), [`docker-compose.yml`](docker-compose.yml), [`.dockerignore`](.dockerignore) |

---

## ⚠️ Limitations and future work

**Limitations**

- **Domain shift.** All training images come from four Gazipur markets as clean square crops. On images from other regions accuracy falls to 56.89% top-1, and cluttered backgrounds, glare or partial occlusion can lower confidence further.
- **Rare classes.** Shorputi (44 images, 6 in test) and Shing (60 images, 9 in test) have very small test sets, so their scores are less certain.
- **Model size.** The INT8 ViT-B/16 fits the 100 MB limit but is heavy for low-power devices, and running all 8 models in consensus mode is slow on CPU-only hosts.

**Next steps**

- Collect more varied photos (home, field, other markets), especially for rare species, and add stronger domain-generalization augmentation
- Segment or crop the fish before classification to reduce background bias
- Benchmark a lightweight INT8 EfficientNet-B0 (~16 MB) for mobile and edge use
- Add quantitative checks of Grad-CAM quality (deletion / insertion tests)

---

## 🙏 Acknowledgements

- Dataset: Sajib Bormon and MD Hasan Ahmad, *FreshWaterFishBD-28: A Dataset of 28 Freshwater Fish Species in Bangladesh*, Mendeley Data, 2026. DOI [10.17632/97vrvc5bf2.1](https://doi.org/10.17632/97vrvc5bf2.1) (CC BY 4.0)
- Out-of-distribution benchmark: KU-BD-Fish and BD-Freshwater-Fish datasets
- Pretrained backbones via [timm](https://github.com/huggingface/pytorch-image-models)
- SICIP Machine Learning & Deep Learning Certification, BRAC University

📄 Full write-up: [`final_report.md`](final_report.md) · Visual results pack: [`results/FishLens_Comprehensive_Results_Report.pdf`](results/FishLens_Comprehensive_Results_Report.pdf)

---

**Author:** Tarek Alam Bhuiyan
