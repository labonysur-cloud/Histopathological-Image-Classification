"""Central configuration for the Histopathological Image Classification project."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"
OUTPUTS_DIR = ROOT_DIR / "outputs"
RESULTS_DIR = ROOT_DIR / "histopathology_all_models_results"

DEFAULT_MODEL_PATH = MODELS_DIR / "best_model.keras"
CLASS_NAMES_PATH = MODELS_DIR / "class_names.json"

# Exported Kaggle artifacts (authentic leakage-controlled LC25000 run)
FIGURES_DIR = RESULTS_DIR / "figures"
LOGS_DIR = RESULTS_DIR / "logs"
REPORTS_DIR = RESULTS_DIR / "reports"
METRICS_CSV_PATH = RESULTS_DIR / "image_metrics.csv"
TEST_METRICS_PATH = RESULTS_DIR / "test_metrics.csv"
VAL_COMPARISON_PATH = RESULTS_DIR / "validation_model_comparison.csv"
RUN_METADATA_PATH = RESULTS_DIR / "run_metadata.json"
ENSEMBLE_METRICS_PATH = REPORTS_DIR / "rgb_soft_voting_ensemble.json"
ENSEMBLE_REPORT_PATH = REPORTS_DIR / "rgb_soft_voting_classification_report.json"
BEST_MODEL_REPORT_PATH = REPORTS_DIR / "classification_report_resnet50_rgb_finetuned.json"
ENSEMBLE_CM_PATH = FIGURES_DIR / "confusion_matrix_rgb_ensemble.png"
BEST_MODEL_CM_PATH = FIGURES_DIR / "confusion_matrix_resnet50_rgb_finetuned.png"
BEST_MODEL_CURVES_PATH = FIGURES_DIR / "training_curves_resnet50_rgb_finetuned.png"

IMG_SIZE = (224, 224)
BATCH_SIZE = 16
SEED = 42
DEFAULT_INPUT_MODE = "rgb"  # best_model.keras (fine-tuned ResNet50) was trained on RGB

# Preprocessing defaults (matching the Kaggle notebook pipeline)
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

# Authentic test-set benchmark results (source_tile_group_70_15_15, untouched test split: 3,573 images)
BACKBONE_BENCHMARK = [
    {"Model": "RGB Soft-Voting Ensemble (5 models)", "Mode": "RGB", "Stage": "Ensemble", "Test Acc": 0.9782, "Macro F1": 0.9782, "Val Loss": None, "Val Acc": None},
    {"Model": "ResNet50", "Mode": "RGB", "Stage": "Fine-tuned", "Test Acc": 0.9765, "Macro F1": 0.9766, "Val Loss": 0.2516, "Val Acc": 0.9885},
    {"Model": "DenseNet121", "Mode": "RGB", "Stage": "Frozen", "Test Acc": 0.9740, "Macro F1": 0.9741, "Val Loss": 0.3305, "Val Acc": 0.9655},
    {"Model": "EfficientNetB0", "Mode": "RGB", "Stage": "Frozen", "Test Acc": 0.9695, "Macro F1": 0.9694, "Val Loss": 0.3129, "Val Acc": 0.9717},
    {"Model": "ResNet50", "Mode": "RGB", "Stage": "Frozen", "Test Acc": 0.9647, "Macro F1": 0.9649, "Val Loss": 0.2873, "Val Acc": 0.9780},
    {"Model": "MobileNetV2", "Mode": "RGB", "Stage": "Frozen", "Test Acc": 0.9589, "Macro F1": 0.9592, "Val Loss": 0.3106, "Val Acc": 0.9691},
    {"Model": "VGG16", "Mode": "RGB", "Stage": "Frozen", "Test Acc": 0.9563, "Macro F1": 0.9561, "Val Loss": 0.3531, "Val Acc": 0.9628},
    {"Model": "EfficientNetB0", "Mode": "OTSU", "Stage": "Frozen", "Test Acc": 0.8545, "Macro F1": 0.8550, "Val Loss": 0.5186, "Val Acc": 0.8744},
]

MEDICAL_DISCLAIMER = (
    "DISCLAIMER: This application is an educational and research screening prototype "
    "built on the LC25000 dataset. It is NOT a certified medical device and must NOT "
    "be used for clinical diagnosis or patient treatment decisions."
)
