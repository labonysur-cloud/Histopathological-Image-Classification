# Histopathological Image Classification (LC25000)

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Cloudflare%20Workers-F38020?logo=cloudflare&logoColor=white)](https://histopathological-image-classification.labonysur473.workers.dev)
[![ONNX Model](https://img.shields.io/badge/ONNX%20Model-Hugging%20Face-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/Labony/histopathology-resnet50-onnx)
[![Dataset](https://img.shields.io/badge/Dataset-LC25000%20(25k%20tiles)-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/datasets/andrewmvd/lung-and-colon-cancer-histopathological-images)
[![Runtime](https://img.shields.io/badge/Inference-ONNX%20Runtime%20Web-2dd4bf)](https://onnxruntime.ai/)
[![Hosting Cost](https://img.shields.io/badge/Hosting-%240%2Fmonth%20%C2%B7%20No%20Sleep-10b981)](https://histopathological-image-classification.labonysur473.workers.dev)

Automated lung and colon cancer histopathology classification using a **leakage-controlled source-tile group split**, **five pretrained CNN backbones** (`EfficientNetB0`, `VGG16`, `ResNet50`, `MobileNetV2`, `DenseNet121`), **CLAHE-Otsu preprocessing ablation**, **controlled fine-tuning**, **soft-voting ensemble**, **exact Grad-CAM explainability**, and a **zero-server live web application** running **100% in the visitor's browser**.

- **Live Web App (Instant, No Cold Sleep):** [histopathological-image-classification.labonysur473.workers.dev](https://histopathological-image-classification.labonysur473.workers.dev)
- **ONNX Model Weights (FP16 + Grad-CAM Head):** [huggingface.co/Labony/histopathology-resnet50-onnx](https://huggingface.co/Labony/histopathology-resnet50-onnx)

> **Medical Disclaimer:** This project is an educational and research prototype trained on the LC25000 dataset. It is **not** a certified medical device and must **not** be used for clinical diagnosis or patient treatment decisions.

---

## System Architecture ($0/month · Zero-Server · Client-Side AI)

Instead of relying on paid Python/GPU servers or sleeping free containers, the live app separates **code**, **model storage**, and **compute** for permanent, privacy-preserving browser inference:

```mermaid
flowchart LR
    subgraph Training ["1. Offline Training (Kaggle 2× GPU)"]
        A["LC25000 Dataset (25,000 tiles)"] --> B["Source-Tile Group Split (70/15/15)"]
        B --> C["5 CNN Backbones + Fine-Tuning + Ensemble"]
        C --> D["best_model.keras (219.25 MB)"]
    end

    subgraph Export ["2. Optimization & Validation"]
        D --> E["scripts/export_onnx.py"]
        E --> F["model_fp16.onnx (46.90 MB)"]
        E --> G["gradcam_head.bin (2.01 MB)"]
        E --> H["model_meta.json"]
    end

    subgraph Hosting ["3. Zero-Cost Cloud Hosting"]
        I["GitHub Repo (Code, Notebook, Results)"]
        J["Cloudflare Workers (Static React + Vite CDN)"]
        K["Hugging Face Model Hub (Public Weights)"]
    end

    subgraph Browser ["4. Visitor's Browser (100% Private)"]
        L["Upload Histopathology Tile"] --> M["ONNX Runtime Web (WASM)"]
        M --> N["Prediction + Confidence Scores"]
        M --> O["Exact Analytical Grad-CAM Overlay"]
    end

    I --> J
    F & G & H --> K
    J --> Browser
    K -->|"Cached once via Cache API"| M
```

### Why This Architecture?
- **\$0/month & Always On:** Static frontend served globally via Cloudflare Workers (no cold-start sleep).
- **100% Image Privacy:** Uploaded histopathology images never leave the user's device.
- **Exact Explainability:** A single forward pass returns `predictions [1, 5]`, `resnet50 [1, 7, 7, 2048]`, and `classifier_dense [1, 256]`. Using the exported head weights (`gradcam_head.bin`), the browser computes **exact analytical Grad-CAM** mathematically identical to TensorFlow `GradientTape`.
- **Fast Repeat Visits:** The 46.90 MB FP16 model is downloaded once from Hugging Face and cached locally in the browser.

---

## Dataset & Leakage-Controlled Split

- **Dataset:** [AndrewMVD Lung and Colon Cancer Histopathological Images (LC25000)](https://www.kaggle.com/datasets/andrewmvd/lung-and-colon-cancer-histopathological-images)
- **Total Images:** 25,000 balanced images (5,000 per class), resized to `224 × 224`
- **Classes:**
  1. `colon_aca` — Colon adenocarcinoma
  2. `colon_n` — Benign colon tissue
  3. `lung_aca` — Lung adenocarcinoma
  4. `lung_n` — Benign lung tissue
  5. `lung_scc` — Lung squamous cell carcinoma
- **Split Method:** `source_tile_group_70_15_15` using `lc25000_image_groups.csv` so augmented copies of the same original tile remain strictly within one split (**zero cross-split leakage**):
  - **Train:** `17,606` | **Validation:** `3,821` | **Test:** `3,573`
- **Preprocessing Ablation Cache:** Grayscale → 5×5 Gaussian Blur → CLAHE (`clipLimit=3.0`, `tileGridSize=(8, 8)`) → Otsu binary inverse thresholding (`25,000/25,000` processed, **0 failures**)

---

## Test Results (Untouched Test Split: 3,573 images)

All runs were executed on Kaggle with **TensorFlow 2.21.0**, **2× GPU (`mixed_float16`)**, `batch_size=16`, `dropout=0.35`, and `label_smoothing=0.05`.

| Model | Mode | Stage | Test Acc | Macro Precision | Macro Recall | Macro F1 | Val Loss | Val Acc |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **RGB Soft-Voting Ensemble** (5 models) | RGB | Ensemble | **0.9782** | **0.9786** | **0.9785** | **0.9782** | — | — |
| **ResNet50** *(Live Web Model)* | RGB | Fine-tuned | **0.9765** | **0.9765** | **0.9767** | **0.9766** | 0.2516 | 0.9885 |
| DenseNet121 | RGB | Frozen | 0.9740 | 0.9742 | 0.9742 | 0.9741 | 0.3305 | 0.9655 |
| EfficientNetB0 | RGB | Frozen | 0.9695 | 0.9701 | 0.9699 | 0.9694 | 0.3129 | 0.9717 |
| ResNet50 | RGB | Frozen | 0.9647 | 0.9655 | 0.9650 | 0.9649 | 0.2873 | 0.9780 |
| MobileNetV2 | RGB | Frozen | 0.9589 | 0.9591 | 0.9593 | 0.9592 | 0.3106 | 0.9691 |
| VGG16 | RGB | Frozen | 0.9563 | 0.9564 | 0.9569 | 0.9561 | 0.3531 | 0.9628 |
| EfficientNetB0 | OTSU | Frozen | 0.8545 | 0.8634 | 0.8561 | 0.8550 | 0.5186 | 0.8744 |

### Per-Class F1 Scores (Test Split)

| Class | Category | Support | Fine-tuned ResNet50 (Precision / Recall / F1) | RGB Ensemble (F1) |
|---|---|---:|---:|---:|
| `colon_aca` | Malignant | 735 | 1.0000 / 0.9973 / **0.9986** | **0.9993** |
| `colon_n` | Benign | 677 | 0.9971 / 1.0000 / **0.9985** | **0.9993** |
| `lung_n` | Benign | 719 | 0.9809 / 1.0000 / **0.9904** | **0.9897** |
| `lung_scc` | Malignant | 714 | 0.9549 / 0.9496 / **0.9522** | **0.9575** |
| `lung_aca` | Malignant | 728 | 0.9499 / 0.9368 / **0.9433** | **0.9454** |

Colon and benign lung classes achieve ~99–100% F1. Most remaining misclassifications occur between `lung_aca` and `lung_scc` due to overlapping glandular/squamous morphology (`78` total errors for the ensemble vs. `84` for fine-tuned ResNet50).

---

## ONNX Export & Numerical Parity Verification

Exported via [scripts/export_onnx.py](scripts/export_onnx.py) (training augmentation and dropout stripped; ResNet50 Caffe preprocessing baked into the ONNX graph):

| Artifact | Size | Max \|Diff\| vs Keras FP32 | Role |
|---|---:|---:|---|
| `models/best_model.keras` | 219.25 MB | — | Original Kaggle checkpoint (git-ignored) |
| `onnx_export/model_fp32.onnx` | 91.73 MB | `1.49e-07` | Full precision dual-output validation model |
| **`onnx_export/model_fp16.onnx`** | **46.90 MB** | **`9.72e-05`** | **Deployed web model** (4.7× smaller; classifier head kept in FP32) |
| **`onnx_export/gradcam_head.bin`** | **2.01 MB** | `6.51e-05` | Packed head weights for exact analytical browser Grad-CAM |

---

## Visual Highlights

| RGB Ensemble Confusion Matrix | Fine-tuned ResNet50 Grad-CAM (`lung_aca`) |
| :---: | :---: |
| ![Ensemble Confusion Matrix](histopathology_all_models_results/figures/confusion_matrix_rgb_ensemble.png) | ![Grad-CAM lung_aca](histopathology_all_models_results/figures/gradcam_lung_aca.png) |

---

## Repository Structure

```text
├── web/                                  # Production React + TypeScript + ONNX Runtime Web app (Cloudflare Workers)
│   ├── src/
│   │   ├── App.tsx                       # Interactive predictor, Grad-CAM explorer, benchmarks & gallery UI
│   │   └── lib/
│   │       ├── model.ts                  # ONNX Runtime Web loader, progress bar, Cache API & inference
│   │       ├── gradcam.ts                # Exact analytical Grad-CAM & jet heatmap overlay renderer
│   │       └── data.ts                   # Verified test metrics, per-class scores & figure catalog
│   ├── public/figures/                   # Exported Kaggle confusion matrices, curves & Grad-CAM plots
│   ├── .env.example                      # VITE_MODEL_BASE_URL configuration template
│   ├── package.json
│   └── vite.config.ts
├── scripts/
│   └── export_onnx.py                    # Keras -> ONNX (FP32 + FP16) + Grad-CAM head exporter & validator
├── histopathology-classification.ipynb   # Main Kaggle training, evaluation, ensemble & Grad-CAM notebook
├── histopathology_all_models_results/    # Exported Kaggle metrics, reports, logs, predictions & figures
│   ├── figures/                          # Confusion matrices, training curves & Grad-CAM plots
│   ├── logs/                             # Per-stage training history CSVs
│   ├── reports/                          # Classification reports, confusion matrices & ensemble JSON
│   ├── run_metadata.json
│   ├── split_manifest.csv
│   ├── test_metrics.csv
│   ├── test_predictions_all_models.csv
│   ├── test_predictions_rgb_ensemble.csv
│   └── validation_model_comparison.csv
├── src/                                  # Modular Python ML pipeline (preprocess, train, evaluate, predict, gradcam, report)
├── tests/                                # Python pipeline unit tests
├── app.py                                # Optional local Streamlit dashboard
├── models/                               # Local .keras model directory (git-ignored)
├── DEPLOY_CLOUDFLARE_HF.md               # Step-by-step Hugging Face + Cloudflare deployment guide
├── PROJECT_GUIDE.md                      # Local Python setup & usage guide
├── requirements.txt                      # Streamlit app dependencies
└── requirements-train.txt                # Training & TensorFlow inference dependencies
```

---

## Quick Start

### 1. Try the Live Web App (No Installation)
Open **[histopathological-image-classification.labonysur473.workers.dev](https://histopathological-image-classification.labonysur473.workers.dev)**, click **Load AI Model**, upload any PNG/JPG histopathology tile, and click **Run Prediction + Grad-CAM**.

### 2. Run the Web App Locally
```bash
cd web
npm install
cp .env.example .env
# Set VITE_MODEL_BASE_URL=https://huggingface.co/Labony/histopathology-resnet50-onnx/resolve/main
npm run dev
```

### 3. Re-export the ONNX Model from Keras (Optional)
```bash
python scripts/export_onnx.py
```

### 4. Run the Optional Local Streamlit Dashboard
```bash
pip install -r requirements.txt
streamlit run app.py
```
For live TensorFlow inference inside Streamlit, install `requirements-train.txt` (Python 3.10–3.12) and place `best_model.keras` in `models/`.
