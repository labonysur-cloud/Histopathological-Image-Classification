# Histopathological Image Classification — End-to-End Project Guide

## Project Structure

```text
e:\hitopahological\
├── histopathology-classification.ipynb  # Main Kaggle training, evaluation, ensemble & Grad-CAM notebook
├── app.py                               # Interactive Streamlit Web App (authentic results & live inference)
├── src/
│   ├── config.py                        # Central paths, classes, defaults, authentic benchmark data
│   ├── preprocess.py                    # 4-stage pipeline (OpenCV + NumPy/Pillow fallback) + float64 metrics
│   ├── model_builder.py                 # Transfer learning builder (per-backbone preprocess_input + 2-stage fine-tuning)
│   ├── train.py                         # Stratified 70/15/15 training + test evaluation + model saving
│   ├── evaluate.py                      # Standalone test-set evaluation (supports ApplicationPreprocess layer)
│   ├── ablation.py                      # Reproducible preprocessing ablation script (RGB/Gray/CLAHE/Otsu)
│   ├── gradcam.py                       # Grad-CAM utility (supports nested & flat Keras backbones)
│   ├── predict.py                       # Auto-detecting live inference wrapper (supports ApplicationPreprocess)
│   └── report_generator.py              # ReportLab PDF & CSV report export
├── models/
│   ├── best_model.keras                 # Fine-tuned ResNet50 RGB (local, git-ignored)
│   ├── class_names.json                 # Class mapping
│   └── README.md
├── histopathology_all_models_results/   # Authentic Kaggle export (CSVs, JSONs, figures, logs; .keras git-ignored)
├── tests/
│   └── test_pipeline.py                 # Unit tests (shapes, float64 MSE trap, PDF/CSV export)
├── requirements.txt                     # Lightweight app dependencies
├── requirements-train.txt               # Full TF/Keras training & inference dependencies (Python 3.10–3.12)
└── .gitignore
```

## Quick Start (Run Web App)

```bash
python -m streamlit run app.py
```

The app opens with four tabs:
1. **Single Image Analyzer** — Upload any biopsy image (or click **Load Demo Patch**), tune Blur/CLAHE live, inspect all 5 stages, view corrected `float64` metrics, run live CNN prediction + Grad-CAM (when TensorFlow is available), and download a PDF or CSV report.
2. **Batch Screening** — Upload multiple images, review the summary table, and export combined PDF/CSV reports.
3. **Benchmarks and Results** — Dynamically loads authentic Kaggle results from `histopathology_all_models_results/`: 5-model RGB soft-voting ensemble (**97.82%**), fine-tuned ResNet50 (**97.65%**), all frozen baselines, per-class F1 tables, confusion matrices, training curves, Grad-CAM samples, and the `image_metrics.csv` summary.
4. **Architecture and Setup** — Target classes, authentic `run_metadata.json` hyperparameters & split details, and run commands.

## Live CNN Inference + Grad-CAM

1. `models/best_model.keras` (fine-tuned ResNet50, RGB) and `models/class_names.json` are already copied locally.
2. TensorFlow requires **Python 3.10–3.12** (`pip install -r requirements-train.txt`). On Python 3.13+ without TensorFlow wheels, the app automatically runs in **Preprocessing and Quality Analysis Mode** and displays all authentic Kaggle benchmarks and Grad-CAM figures.
3. Default `Model Input Mode` is set to **`rgb`** to match `best_model.keras`.

## Run Unit Tests

```bash
python -m tests.test_pipeline
```

## Disclaimer

This is an educational and research screening prototype built on the LC25000 dataset. It is **not** a certified medical device and must **not** be used for clinical diagnosis.
