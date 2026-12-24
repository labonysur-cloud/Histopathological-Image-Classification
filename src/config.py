"""Central configuration for the Histopathological Image Classification project."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"
OUTPUTS_DIR = ROOT_DIR / "outputs"
DEFAULT_MODEL_PATH = MODELS_DIR / "best_model.keras"
CLASS_NAMES_PATH = MODELS_DIR / "class_names.json"
METRICS_CSV_PATH = ROOT_DIR / "image_metrics.csv"
ACCURACY_PLOT_PATH = ROOT_DIR / "download.png"
CONFUSION_MATRIX_PATH = ROOT_DIR / "download (1).png"

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 123

# Preprocessing defaults (matching original study)
GAUSSIAN_KERNEL_SIZE = 5
CLAHE_CLIP_LIMIT = 3.0
CLAHE_TILE_GRID = (8, 8)

CLASS_NAMES = [
    "colon_aca",
    "colon_n",
    "lung_aca",
    "lung_n",
    "lung_scc",
]

CLASS_METADATA = {
    "colon_aca": {
        "label": "Colon Adenocarcinoma",
        "organ": "Colon",
        "category": "Malignant",
        "risk": "High",
        "description": "Malignant glandular epithelial tumor of the colon.",
    },
    "colon_n": {
        "label": "Benign Colon Tissue",
        "organ": "Colon",
        "category": "Benign",
        "risk": "Low",
        "description": "Normal, healthy colon histopathological tissue.",
    },
    "lung_aca": {
        "label": "Lung Adenocarcinoma",
        "organ": "Lung",
        "category": "Malignant",
        "risk": "High",
        "description": "Malignant lung tumor showing glandular differentiation.",
    },
    "lung_n": {
        "label": "Benign Lung Tissue",
        "organ": "Lung",
        "category": "Benign",
        "risk": "Low",
        "description": "Normal, healthy lung histopathological tissue.",
    },
    "lung_scc": {
        "label": "Lung Squamous Cell Carcinoma",
        "organ": "Lung",
        "category": "Malignant",
        "risk": "High",
        "description": "Malignant lung tumor arising from squamous epithelial cells.",
    },
}

# Baseline benchmark results from the original report (Table 2)
BACKBONE_BENCHMARK = [
    {"Model": "EfficientNetB0", "Train Acc (%)": 96.51, "Val Acc (%)": 96.26, "Train Loss": 0.0917, "Val Loss": 0.1005},
    {"Model": "VGG16", "Train Acc (%)": 95.07, "Val Acc (%)": 93.96, "Train Loss": 0.1251, "Val Loss": 0.1562},
    {"Model": "ResNet50", "Train Acc (%)": 94.01, "Val Acc (%)": 92.08, "Train Loss": 0.1510, "Val Loss": 0.2106},
    {"Model": "MobileNetV2", "Train Acc (%)": 91.82, "Val Acc (%)": 88.42, "Train Loss": 0.2094, "Val Loss": 0.3017},
    {"Model": "DenseNet121", "Train Acc (%)": 87.56, "Val Acc (%)": 86.36, "Train Loss": 0.3530, "Val Loss": 0.3824},
]

# Component-removal ablation results from the original report (Table 3)
ABLATION_RESULTS = [
    {"Configuration": "Full Pipeline (Best)", "Val Acc (%)": 97.84},
    {"Configuration": "Without Fine-Tuning", "Val Acc (%)": 96.26},
    {"Configuration": "Without CLAHE", "Val Acc (%)": 96.21},
    {"Configuration": "Without Gaussian Blur", "Val Acc (%)": 95.97},
    {"Configuration": "Without Otsu Thresholding", "Val Acc (%)": 95.84},
]

MEDICAL_DISCLAIMER = (
    "DISCLAIMER: This application is an educational and research screening prototype "
    "built on the LC25000 dataset. It is NOT a certified medical device and must NOT "
    "be used for clinical diagnosis or patient treatment decisions."
)
