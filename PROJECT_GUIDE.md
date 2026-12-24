# Histopathological Image Classification — End-to-End Project Guide

## Project Structure

```text
e:\hitopahological\
├── app.py                        # Interactive Streamlit Web App (ready to run now!)
├── src/
│   ├── config.py                 # Central paths, classes, defaults, benchmark data
│   ├── preprocess.py             # 4-stage pipeline (OpenCV + NumPy/Pillow fallback) + float64 metrics
│   ├── model_builder.py          # Transfer learning builder (per-backbone preprocess_input + 2-stage fine-tuning)
│   ├── train.py                  # Full 70/15/15 stratified training + test evaluation + model saving
│   ├── evaluate.py               # Standalone test-set evaluation script
│   ├── ablation.py               # Reproducible preprocessing ablation study (RGB/Gray/CLAHE/Otsu)
│   ├── gradcam.py                # Grad-CAM explainability heatmap overlay
│   ├── predict.py                # Auto-detecting live inference wrapper
│   └── report_generator.py       # ReportLab PDF & CSV report export
├── models/
│   └── README.md                 # Drop best_model.keras & class_names.json here
├── tests/
│   └── test_pipeline.py          # Unit tests (shapes, float64 MSE trap, PDF/CSV export)
├── requirements.txt              # Lightweight app dependencies
├── requirements-train.txt        # Full TF/Keras training dependencies (Python 3.10–3.12 / Colab)
└── .gitignore
```

Original repository files (`README.md`, `.ipynb`, `.pdf`, `image_metrics.csv`, `download.png`, `download (1).png`) are untouched.

## Quick Start (Run Web App Right Now)

```bash
streamlit run app.py
```

The app opens in your browser with:
1. **Single Image Analyzer** — Upload any biopsy image (or click **Load Synthetic Demo Patch**), tune Blur/CLAHE live, inspect all 5 stages, view corrected `float64` metrics, and download a PDF or CSV report.
2. **Batch Screening & Report** — Upload multiple images, review the summary table, and export combined PDF/CSV reports.
3. **Benchmarks & Ablation Lab** — View backbone comparison, ablation results, original accuracy/loss curves, confusion matrix, and the `image_metrics.csv` audit.
4. **Architecture & Setup Guide** — Target classes, bug-fix summary, and training commands.

## Train the Model (Live Inference + Grad-CAM)

Run on **Google Colab / Kaggle (GPU)** or a **Python 3.10–3.12** environment:

```bash
pip install -r requirements-train.txt

# 1. Preprocess + 2-stage fine-tuning + stratified 70/15/15 test evaluation
python -m src.train --data-dir /path/to/lung_colon_image_set --backbone EfficientNetB0 --mode otsu --preprocess-first

# 2. Optional: compare RGB vs Grayscale vs CLAHE vs Otsu
python -m src.ablation --data-dir /path/to/lung_colon_image_set --epochs 5
```

Then copy `models/best_model.keras` and `models/class_names.json` into `e:\hitopahological\models\`. Restart `streamlit run app.py` and it will automatically switch to **Live Inference + Grad-CAM** mode.

## Disclaimer

This is an educational and research screening prototype built on the LC25000 dataset. It is **not** a certified medical device and must **not** be used for clinical diagnosis.
