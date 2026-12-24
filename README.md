# Histopathological Image Classification (LC25000)

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Cloudflare%20Workers-F38020?logo=cloudflare&logoColor=white)](https://histopathological-image-classification.labonysur473.workers.dev)
[![ONNX Model](https://img.shields.io/badge/ONNX%20Model-Hugging%20Face-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/Labony/histopathology-resnet50-onnx)

> **Live Web App (Free, Zero-Server, 100% In-Browser AI):** [histopathological-image-classification.labonysur473.workers.dev](https://histopathological-image-classification.labonysur473.workers.dev)  
> **ONNX Model Weights:** [huggingface.co/Labony/histopathology-resnet50-onnx](https://huggingface.co/Labony/histopathology-resnet50-onnx)

Automated lung and colon cancer histopathology classification using a **leakage-controlled source-tile group split**, **five pretrained CNN backbones** (`EfficientNetB0`, `VGG16`, `ResNet50`, `MobileNetV2`, `DenseNet121`), **CLAHE-Otsu preprocessing comparison**, **controlled fine-tuning**, **soft-voting ensemble**, **Grad-CAM explainability**, and a **Streamlit web application**.

> **Disclaimer:** Research and educational prototype only; not intended for clinical diagnosis.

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
- **Split Method:** `source_tile_group_70_15_15` using `lc25000_image_groups.csv` so augmented copies of the same original tile stay strictly within one split (zero cross-split leakage):
  - **Train:** 17,606 | **Validation:** 3,821 | **Test:** 3,573
- **Preprocessing Cache:** Grayscale → 5×5 Gaussian Blur → CLAHE (`clipLimit=3.0`, `tileGridSize=(8, 8)`) → Otsu binary inverse thresholding (25,000/25,000 processed, **0 failures**)

---

## Test Results (Untouched Test Split: 3,573 images)

All runs were executed on Kaggle with **TensorFlow 2.21.0**, **2× GPU (`mixed_float16`)**, `batch_size=16`, `dropout=0.35`, and `label_smoothing=0.05`.

| Model | Mode | Stage | Test Acc | Macro Precision | Macro Recall | Macro F1 | Val Loss | Val Acc |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **RGB Soft-Voting Ensemble** (5 models) | RGB | — | **0.9782** | **0.9786** | **0.9785** | **0.9782** | — | — |
| **ResNet50** (selected best single model) | RGB | Fine-tuned | **0.9765** | **0.9765** | **0.9767** | **0.9766** | 0.2516 | 0.9885 |
| DenseNet121 | RGB | Frozen | 0.9740 | 0.9742 | 0.9742 | 0.9741 | 0.3305 | 0.9655 |
| EfficientNetB0 | RGB | Frozen | 0.9695 | 0.9701 | 0.9699 | 0.9694 | 0.3129 | 0.9717 |
| ResNet50 | RGB | Frozen | 0.9647 | 0.9655 | 0.9650 | 0.9649 | 0.2873 | 0.9780 |
| MobileNetV2 | RGB | Frozen | 0.9589 | 0.9591 | 0.9593 | 0.9592 | 0.3106 | 0.9691 |
| VGG16 | RGB | Frozen | 0.9563 | 0.9564 | 0.9569 | 0.9561 | 0.3531 | 0.9628 |
| EfficientNetB0 | OTSU | Frozen | 0.8545 | 0.8634 | 0.8561 | 0.8550 | 0.5186 | 0.8744 |

### Per-Class F1 Scores (Test Split)

| Class | Support | Fine-tuned ResNet50 (F1) | RGB Ensemble (F1) |
|---|---:|---:|---:|
| `colon_aca` | 735 | 0.9986 | 0.9993 |
| `colon_n` | 677 | 0.9985 | 0.9993 |
| `lung_n` | 719 | 0.9904 | 0.9897 |
| `lung_scc` | 714 | 0.9522 | 0.9575 |
| `lung_aca` | 728 | 0.9433 | 0.9454 |

Colon and benign lung classes achieve ~99–100% F1. Most remaining misclassifications occur between `lung_aca` and `lung_scc` due to overlapping glandular/squamous morphology (78 total errors for the ensemble vs. 84 for fine-tuned ResNet50).

---

## Visual Highlights

| RGB Ensemble Confusion Matrix | Fine-tuned ResNet50 Grad-CAM (`lung_aca`) |
| :---: | :---: |
| ![Ensemble Confusion Matrix](histopathology_all_models_results/figures/confusion_matrix_rgb_ensemble.png) | ![Grad-CAM lung_aca](histopathology_all_models_results/figures/gradcam_lung_aca.png) |

---

## Repository Structure

```text
├── histopathology-classification.ipynb   # Main Kaggle training, evaluation, ensemble & Grad-CAM notebook
├── app.py                                # Streamlit screening & analysis dashboard
├── src/                                  # Modular pipeline (config, preprocess, model_builder, train, evaluate, predict, gradcam, ablation, report_generator)
├── tests/                                # Pipeline unit tests
├── models/                               # Place downloaded best_model.keras here (git-ignored)
├── histopathology_all_models_results/    # Exported Kaggle metrics, reports, logs, predictions & figures (large .keras models git-ignored)
│   ├── figures/                          # Confusion matrices, training curves, Grad-CAM plots
│   ├── logs/                             # Per-stage training history CSVs
│   ├── reports/                          # Classification reports, confusion matrices & ensemble JSON
│   ├── class_names.json
│   ├── image_metrics.csv
│   ├── run_metadata.json
│   ├── split_manifest.csv
│   ├── test_metrics.csv
│   ├── test_predictions_all_models.csv
│   ├── test_predictions_rgb_ensemble.csv
│   └── validation_model_comparison.csv
├── requirements.txt                      # Streamlit app dependencies
├── requirements-train.txt                # Training & TensorFlow inference dependencies
└── PROJECT_GUIDE.md                      # Setup & usage guide
```

---

## Zero-Cost Live Web Architecture (Recommended)

Because Hugging Face deprecated native Streamlit Spaces and requires **PRO ($9/month)** for new Docker/CPU Spaces, this repository uses a strictly **$0/month, no-sleep, privacy-preserving** client-side AI architecture:

- **Source & Results:** GitHub (this repository)
- **Web Frontend:** Cloudflare Pages (`web/` — React + TypeScript + Vite static build, global CDN, never sleeps)
- **Model Storage:** Hugging Face **Model Repository** (`model_fp16.onnx`, `gradcam_head.bin`, `model_meta.json`)
- **AI Inference & Explainability:** **ONNX Runtime Web (WASM)** inside the visitor's browser + exact analytical Grad-CAM (images never leave the user's device)

### Exported ONNX Model Validation (`scripts/export_onnx.py`)

| Artifact | Size | Max Abs Diff vs Keras FP32 | Notes |
|---|---:|---:|---|
| `models/best_model.keras` | 219.25 MB | — | Original Kaggle checkpoint (with optimizer state) |
| `onnx_export/model_fp32.onnx` | 91.73 MB | `1.49e-07` | Dual-output inference graph (`predictions`, `resnet50`, `classifier_dense`) |
| `onnx_export/model_fp16.onnx` | **46.90 MB** | **`9.72e-05`** | **Recommended web model** (4.7× smaller; head kept in FP32) |
| `onnx_export/gradcam_head.bin` | 2.01 MB | `6.51e-05` | Packed head weights for exact analytical browser Grad-CAM |

See [DEPLOY_CLOUDFLARE_HF.md](DEPLOY_CLOUDFLARE_HF.md) for step-by-step free deployment instructions.

---

## Running the Streamlit App (Local Python)

```bash
pip install -r requirements.txt
streamlit run app.py
```

For **live CNN inference & Grad-CAM** inside `app.py`:
1. Install training/inference dependencies: `pip install -r requirements-train.txt`
2. Place `best_model.keras` (and optionally `class_names.json`) from your Kaggle output archive into `models/`.
3. `src/predict.py` and `src/evaluate.py` automatically register the notebook's `ApplicationPreprocess` custom Keras layer and accept both list and `{"class_names": [...]}` JSON formats.
