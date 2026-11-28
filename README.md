<div align="center">

<br>

<img src="screenshots/sicip_banner.png" alt="Government of Bangladesh, ADB, BRAC University and SICIP logos" width="85%">

<br>

<h1 align="center">🐟 FishLens: Deep Learning Based Freshwater Fish Species Identification System</h1>

<h1 <p><b>Name: Tarek Alam Bhuiyan</b><br>Trainee ID: 1000129291</p> </h1>

<p>Final Capstone Project · Advanced Training on Semiconductor and ICT Technology, BRAC University · SICIP Batch 2</p>

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-timm-EE4C2C?logo=pytorch&logoColor=white)
![ONNX](https://img.shields.io/badge/ONNX-INT8-005CED?logo=onnx&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-30%20runs-0194E2?logo=mlflow&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-backend-009688?logo=fastapi&logoColor=white)
![Next.js](https://img.shields.io/badge/Next.js-frontend-000000?logo=nextdotjs&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)

**Test Macro-F1 0.9984** · **99.89% accuracy** · **83.25 MB INT8 ONNX** · **~75 ms on CPU** · **Grad-CAM explainability**

<img src="screenshots/ui_prediction_rui.png" alt="FishLens predicting Rui (Labeo rohita) in the web workbench" width="90%">

<sub>Live prediction in the FishLens workbench: <i>Rui / Rohu (Labeo rohita)</i> identified with English, Bangla and scientific names.</sub>

</div>

---

## 📌 About

Fish markets, farms and online grocers in Bangladesh still sort fish by eye. That is slow and error-prone, especially for look-alike species such as **Rui, Katla, Mrigal, KalBaush, Puti, DeshiPuti and Shorputi**.

FishLens takes one RGB fish photo (JPEG / PNG / WebP) and returns:

- ✅ the **top-k species** with English, Bangla and scientific names
- 📊 **confidence scores** for each prediction
- ⚠️ a **"Not sure"** warning when confidence falls below the validation-calibrated **0.70** threshold
- 🔥 **Grad-CAM heatmaps** showing which parts of the fish drove the decision

It was built as the final capstone project for the **SICIP Machine Learning & Deep Learning Certification** (Advanced Training on Semiconductor and ICT Technology, BRAC University).

---

## ✨ Highlights

<table>
<tr>
<td width="50%" valign="top">

**🎯 Accuracy (held-out test, run once)**

| Metric | Value |
|---|---|
| Macro-F1 | **0.9984** |
| Top-1 / Top-3 accuracy | **99.89% / 99.96%** |
| Weakest class F1 | 0.9752 (Grass Carp) |
| Errors | 5 of 4,740 images |

</td>
<td width="50%" valign="top">

**⚡ Deployment**

| Metric | Value |
|---|---|
| Model | ViT-B/16 + FishLensHead |
| Size | **83.25 MB** (INT8 ONNX) |
| CPU latency | **74.63 ms / image** |
| GPU latency (FP32) | 7.69 ms / image |

</td>
</tr>
</table>

- 🔒 **Leakage-free splits:** perceptual-hash deduplication found 3,234 near-duplicate groups before splitting
- 🧪 **30 MLflow runs** across 6 pretrained backbones and 3 study stages
- 🐳 **Two Dockerized apps:** a full FastAPI + Next.js workbench and a lightweight Streamlit app

---

## 🖥️ Demo

The **FishLens workbench** (Next.js + FastAPI) supports single and batch prediction, one-click **8-model consensus** comparison, Grad-CAM and feature-map inspection, benchmarks, and a 28-species atlas.

<table>
<tr>
<td width="50%" align="center"><img src="screenshots/ui_identify_upload.png" alt="Upload screen"><br><sub><b>Upload</b>: drop a photo or pick a sample (8 models loaded)</sub></td>
<td width="50%" align="center"><img src="screenshots/ui_prediction_rui.png" alt="Prediction result"><br><sub><b>Predict</b>: top species, confidence bars, bilingual names</sub></td>
</tr>
<tr>
<td width="50%" align="center"><img src="screenshots/ui_gradcam_features.png" alt="Grad-CAM and feature maps"><br><sub><b>Explain</b>: Grad-CAM overlay, attention heatmap, top-6 feature maps</sub></td>
<td width="50%" align="center"><img src="screenshots/ui_gradcam_details.png" alt="Embedding fingerprint"><br><sub><b>Inspect</b>: 768-d embedding fingerprint and top logit-driving features</sub></td>
</tr>
</table>

### How a prediction works

1. **Upload** a fish photo (JPEG / PNG / WebP) or choose a built-in sample
2. **Preprocess:** decode to RGB, resize and center-crop to 224 × 224, normalize with ImageNet mean / std
3. **Infer:** CPU ONNX Runtime with the default ViT-B/16 INT8 model, or any of the 8 registered models
4. **Return** top-k species, confidence bars, a "Not sure" warning below 0.70, and optional Grad-CAM heatmaps

---

## 📦 Dataset

**[FreshWaterFishBD-28](https://data.mendeley.com/datasets/97vrvc5bf2/1)** (Mendeley Data, DOI `10.17632/97vrvc5bf2.1`, CC BY 4.0, Sajib Bormon & MD Hasan Ahmad, 2026)

| | |
|---|---|
| Images | **31,606** RGB, 448 × 448, 0 corrupt |
| Classes | **28** freshwater species |
| Source | Four markets in Gazipur, Bangladesh |
| Imbalance | **3,240** images (Rui) down to **44** (Shorputi) |
| OOD benchmark | 747 extra images, 14 species, from Khulna, Sylhet and Jessore |

The dataset is **not** committed. Download and pre-resize it (short side 256 px) with:

```bash
python -m src.data_download
```

Raw data is gitignored (`data/`, `FreshWaterFishBD-28*/`, `*.zip`). Only the split manifests in `artifacts/splits/` are committed, so anyone can rebuild the exact same splits.

---

## 🔒 Leakage-free evaluation protocol

Market photos contain many near-identical shots of the same fish. A random split would put near-duplicates in both train and test and inflate the scores, so splitting happens in two steps.

**1. Deduplicate first** (`src/make_splits.py`)

- SHA-256 and 64-bit perceptual hashes (`imagehash.phash`, Hamming distance ≤ 6, including flips and rotations) for every image
- **3,234 duplicate groups** covering **11,605 images**, plus 1 exact cross-class duplicate (`Grass Carp (363).jpg` = `Mrigal (149).jpg`)
- Groups merged with Union-Find; each group goes into exactly one split

**2. Stratified 70 / 15 / 15 split** (integrity hash `b2284bc40731b4f8`)

| Split | Images | Used for |
|---|---|---|
| `train.csv` | 22,124 | Training, Stage A probes, class weights |
| `val.csv` | 4,742 | Model selection, ablations, confidence threshold |
| `test.csv` | 4,740 | **Used once**, after freezing the winner in `artifacts/final_selection.yaml` |

---

## 🧠 Method

Three validation-driven stages, each answering one question:

| Stage | Question | What was done |
|---|---|---|
| **A** · Frozen features | Which pretrained backbone gives the best features out of the box? | Embeddings from 6 ImageNet backbones (ResNet-50, EfficientNet-B0, MobileNetV3-Large, ConvNeXt-Tiny, ViT-B/16, Swin-Tiny) scored with Linear, k-NN (k=5) and MLP probes |
| **B** · Fine-tuning depth | How much of the network should be retrained? | Top 3 backbones, **partial** (last 2 blocks) vs **full** fine-tuning with head warm-up |
| **C** · Custom architecture | Can a better head, pooling or fusion help? | `FishLensHead`, `GeMPool2d`, `AttentionPool`, and `FishLensFusion` (EfficientNet-B0 + ViT-B/16 via concat, gated or cross-attention) |

### Selected architecture

<p align="center">
  <img src="screenshots/architecture.png" alt="FishLens architecture: ViT-B/16 backbone with average pooling and FishLensHead" width="95%">
</p>

| Component | Details |
|---|---|
| Backbone | ViT-B/16, ImageNet-1k pretrained (timm), full fine-tune |
| Pooling | Average over tokens → 768-d embedding |
| Head (`FishLensHead`) | Linear(768→512, no bias) → BatchNorm1d → GELU → Dropout(0.3) → Linear(512→28) |
| Loss | Cross-entropy, inverse-square-root class weights, label smoothing 0.1 |
| Optimizer | AdamW: head lr 3e-4, backbone 0.1×, weight decay 1e-2 |
| Schedule | 2-epoch warm-up + cosine annealing, batch 48, mixed precision |
| Selection | Validation Macro-F1 only, early stopping (patience 5) |
| Augmentation | RandomResizedCrop(224), horizontal flip, ±15° rotation, color jitter |

**Why the custom head?** Replacing the single linear layer with BatchNorm + GELU + Dropout stabilizes the features and widens the margins between imbalanced classes. Worst-class validation F1 rose from 0.9841 to 1.0000.

### Model size and latency

| Property | Value |
|---|---|
| Parameters | 86.21M (backbone ≈ 85.80M + FishLensHead ≈ 0.41M) |
| FP32 checkpoint | ≈ 345 MB |
| Deployed INT8 ONNX | **83.25 MB** (about 76% smaller, under the 100 MB target) |
| FP32 latency (GPU) | 7.69 ms / image |
| INT8 latency (CPU) | 74.63 ms / image |
| Test Macro-F1, FP32 vs INT8 | 0.9984 vs **0.9985** (no accuracy loss) |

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

⭐ Selected. It ties the AttentionPool variant with slightly fewer parameters; the fusion models are 2 to 3 times slower without beating it.

<table>
<tr>
<td width="50%" align="center"><img src="screenshots/training_result.png" alt="Stage B vs Stage C validation Macro-F1"><br><sub>Stage B (blue) vs Stage C (orange) validation Macro-F1</sub></td>
<td width="50%" align="center"><img src="screenshots/04_ablation_progression.png" alt="Ablation progression"><br><sub>Ablation progression from frozen probe to ViT-B/16 + FishLensHead</sub></td>
</tr>
</table>

### Final held-out test (4,740 images, run once)

<table>
<tr>
<td width="45%" valign="top">

| Metric | Score |
|---|---|
| Macro-F1 | **0.9984** |
| Top-1 accuracy | **0.9989** |
| Top-3 accuracy | 0.9996 |
| Macro precision | 0.9989 |
| Macro recall | 0.9979 |
| Lowest class F1 | 0.9752 (Grass Carp, n=61) |
| INT8 ONNX Macro-F1 | **0.9985** |

✅ Target Macro-F1 ≥ 0.95: **met**<br>
✅ Target every class F1 ≥ 0.85: **met**

</td>
<td width="55%" align="center">
<img src="screenshots/test_confusion_matrix.png" alt="Held-out test confusion matrix" width="100%"><br>
<sub>Test confusion matrix, all 28 species</sub>
</td>
</tr>
</table>

### What fine-tuning changed

Frozen ViT-B/16 features barely separate the species (silhouette **0.004**). After fine-tuning with FishLensHead the clusters become clean (silhouette **0.714**).

<p align="center">
  <img src="screenshots/tsne_finetuned_comparison.png" alt="t-SNE: frozen vs fine-tuned ViT-B/16" width="90%">
</p>

### Explainability

Grad-CAM shows the model looking at the fish body, fins and head rather than the market background.

<p align="center">
  <img src="screenshots/gradcam_examples.png" alt="Grad-CAM examples" width="95%">
</p>

### Out-of-distribution check

On **747** images of 14 shared species from other regions (KU-BD-Fish, Khulna; BD-Freshwater-Fish, Sylhet / Jessore), top-1 accuracy drops to **56.89%** (top-3 **76.71%**; best OOD-v2 ViT 59.57%).

> [!NOTE]
> The near-perfect in-distribution scores reflect the Gazipur capture conditions, not every market. Closing this gap is the main next step (see Limitations and future work below).

---

## 🚀 Quick start

### Option 1: Full web workbench (Docker Compose)

```bash
docker compose up --build
```

| Service | URL |
|---|---|
| Frontend (Next.js) | http://localhost:4000 |
| Backend (FastAPI) | http://localhost:8000 · health check `/api/health` |

Model weights are mounted read-only from your local `models/` folder.

<table>
<tr>
<td width="50%" align="center"><img src="screenshots/docker_desktop_running.png" alt="Docker Desktop images"><br><sub>fishlens-frontend (1.15 GB) and fishlens-backend (1.9 GB) images</sub></td>
<td width="50%" align="center"><img src="screenshots/docker_compose_logs.png" alt="Docker Compose logs"><br><sub>Compose stack running with healthy <code>/api/health</code> 200 OK logs</sub></td>
</tr>
</table>

### Option 2: Lightweight Streamlit app (Docker)

ONNX Runtime only, `python:3.11-slim`, no PyTorch in the image.

```bash
docker build -t fishlens-app:1.0 .
docker run -p 8501:8501 fishlens-app:1.0
```

Open http://localhost:8501 and upload a fish photo.

### Option 3: Run locally

```bash
pip install -r requirements-app.txt
streamlit run app/app.py
```

### CLI prediction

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

All **30 runs** (18 Stage A, 6 Stage B, 5 Stage C, 1 `final_test`) are logged to `./mlruns` under the `FishLens` experiment.

| Logged | Details |
|---|---|
| Parameters | Backbone, stage, unfreeze mode, head / pooling / fusion type, lr, weight decay, dropout, label smoothing, batch and image size |
| Metrics | Per-epoch loss, accuracy, Macro-F1, top-3 accuracy, precision, recall, lowest class F1, GPU latency, silhouette |
| Artifacts | Confusion matrices, per-class CSVs, t-SNE plots, Grad-CAM images, the INT8 ONNX model |
| Best run | `stageC_vit_base_patch16_224_avg_customhead` (`fda16ea47b1e4321ba5fecaa0c3c2fac`) |

<p align="center">
  <img src="screenshots/mlflow_runs.png" alt="MLflow UI with all 30 FishLens runs" width="90%">
</p>

```bash
set MLFLOW_ALLOW_FILE_STORE=true          # Windows
# export MLFLOW_ALLOW_FILE_STORE=true     # macOS / Linux
mlflow ui --backend-store-uri file:./mlruns --host 0.0.0.0 --port 5000
```

The `mlruns/` folder is committed as verifiable training evidence.

---

## 🗂️ Project structure

```
FishLens/
├── src/                     # Pipeline: data_download, make_splits, dataset, models,
│                            # extract_features, train_probe, train, run_stage_bc,
│                            # evaluate, explain, export_onnx, predict
├── app/                     # Streamlit app (ONNX Runtime)
├── backend/                 # FastAPI multi-model REST API
├── frontend/                # Next.js workbench
├── configs/                 # Configs, species names (EN / BN / scientific)
├── artifacts/               # Split manifests, final_selection.yaml
├── models/                  # Exported ONNX / PyTorch weights
├── mlruns/                  # MLflow tracking (committed)
├── results/                 # Evaluation outputs and reports
├── screenshots/             # Figures used in this README
├── notebooks/               # Exploration notebook
├── Dockerfile               # Streamlit + ONNX image
├── docker-compose.yml       # FastAPI + Next.js stack
├── requirements.txt         # Training
├── requirements-app.txt     # Streamlit app
├── requirements-backend.txt # FastAPI backend
└── final_report.md
```

<details>
<summary><b>🎓 Course techniques and where they are used</b></summary>

| Technique | Where |
|---|---|
| Data preprocessing and augmentation | [`src/data_download.py`](src/data_download.py), [`src/dataset.py`](src/dataset.py) |
| Leakage-free train / val / test protocol | [`src/make_splits.py`](src/make_splits.py), `artifacts/splits/`, [`src/evaluate.py`](src/evaluate.py) |
| Transfer learning (ImageNet backbones) | [`src/models.py`](src/models.py), [`src/train.py`](src/train.py) |
| Frozen feature extraction and probes | [`src/extract_features.py`](src/extract_features.py), [`src/train_probe.py`](src/train_probe.py) |
| CNNs and Vision Transformers | [`src/models.py`](src/models.py), [`src/run_stage_bc.py`](src/run_stage_bc.py) |
| Custom architecture (`FishLensHead`, `GeMPool2d`, `AttentionPool`, `FishLensFusion`) | [`src/models.py`](src/models.py) |
| Fine-tuning strategies (partial vs full, head warm-up) | [`src/train.py`](src/train.py), [`src/run_stage_bc.py`](src/run_stage_bc.py) |
| MLflow experiment tracking | [`src/train_probe.py`](src/train_probe.py), [`src/train.py`](src/train.py), [`src/evaluate.py`](src/evaluate.py) |
| Evaluation, Grad-CAM, t-SNE, error analysis | [`src/evaluate.py`](src/evaluate.py), [`src/explain.py`](src/explain.py), [`notebooks/exploration.ipynb`](notebooks/exploration.ipynb) |
| INT8 ONNX export and serving | [`src/export_onnx.py`](src/export_onnx.py), [`src/predict.py`](src/predict.py), [`app/app.py`](app/app.py), [`backend/main.py`](backend/main.py) |
| Dockerization | [`Dockerfile`](Dockerfile), [`docker-compose.yml`](docker-compose.yml), [`.dockerignore`](.dockerignore) |

</details>

---

## ⚠️ Limitations and future work

| Limitation | Next step |
|---|---|
| **Domain shift:** all training images come from four Gazipur markets as clean square crops; accuracy falls to 56.89% on images from other regions | Collect varied photos (home, field, other markets) and add stronger domain-generalization augmentation |
| **Background bias:** market backgrounds may carry signal the model should not rely on | Segment or crop the fish before classification |
| **Rare classes:** Shorputi (6 test images) and Shing (9) have very small test sets | Gather more photos of rare species, especially Shorputi, Shing and Grass Carp |
| **Model size:** INT8 ViT-B/16 fits the 100 MB limit but is heavy for edge devices; 8-model consensus is slow on CPU | Benchmark an INT8 EfficientNet-B0 (~16 MB) for sub-20 ms mobile inference |
| **Explanation quality is judged by eye** | Add deletion / insertion tests to measure Grad-CAM faithfulness |

---

## 🙏 Acknowledgements

- **Dataset:** Sajib Bormon and MD Hasan Ahmad, *FreshWaterFishBD-28: A Dataset of 28 Freshwater Fish Species in Bangladesh*, Mendeley Data, 2026. DOI [10.17632/97vrvc5bf2.1](https://doi.org/10.17632/97vrvc5bf2.1) (CC BY 4.0)
- **OOD benchmark:** KU-BD-Fish and BD-Freshwater-Fish datasets
- **Backbones:** [timm](https://github.com/huggingface/pytorch-image-models)
- **Program:** SICIP Machine Learning & Deep Learning Certification, BRAC University

📄 Full write-up: [`final_report.md`](final_report.md) · Visual results pack: [`results/FishLens_Comprehensive_Results_Report.pdf`](results/FishLens_Comprehensive_Results_Report.pdf)

---

<div align="center">

**Built by Tarek Alam Bhuiyan** · SICIP Batch 2

</div>
