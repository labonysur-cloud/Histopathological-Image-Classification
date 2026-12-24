"""Inference wrapper that auto-detects whether a trained Keras model is available."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from .config import CLASS_NAMES, CLASS_NAMES_PATH, DEFAULT_MODEL_PATH, IMG_SIZE
from .gradcam import compute_gradcam_heatmap, overlay_heatmap_on_rgb
from .preprocess import PreprocessingResult, prepare_model_input

try:
    import tensorflow as tf  # type: ignore

    HAS_TF = True
except ImportError:
    tf = None  # type: ignore
    HAS_TF = False


@dataclass
class PredictionResult:
    predicted_class: str
    confidence: float
    probabilities: Dict[str, float]
    gradcam_overlay: Optional[np.ndarray] = None


class HistopathologyPredictor:
    """Loads a saved `.keras` model when available for live predictions + Grad-CAM."""

    def __init__(
        self,
        model_path: Path = DEFAULT_MODEL_PATH,
        class_names_path: Path = CLASS_NAMES_PATH,
    ) -> None:
        self.model_path = Path(model_path)
        self.class_names_path = Path(class_names_path)
        self.model = None
        self.class_names: List[str] = list(CLASS_NAMES)
        self.status_message = ""
        self._load()

    def _load(self) -> None:
        if not self.model_path.exists():
            self.status_message = (
                f"No trained model found at `{self.model_path.name}`. "
                "Running in Preprocessing & Quality Analysis Mode."
            )
            return
        if not HAS_TF:
            self.status_message = (
                "Model file found, but TensorFlow is not installed in this Python environment. "
                "Install `requirements-train.txt` in Python 3.10–3.12 for live inference."
            )
            return
        try:
            self.model = tf.keras.models.load_model(str(self.model_path))
            if self.class_names_path.exists():
                self.class_names = json.loads(self.class_names_path.read_text(encoding="utf-8"))
            self.status_message = f"Loaded model: {self.model_path.name}"
        except Exception as exc:
            self.model = None
            self.status_message = f"Failed to load model: {exc}"

    @property
    def is_ready(self) -> bool:
        return self.model is not None

    def predict(
        self,
        prep: PreprocessingResult,
        input_mode: str = "otsu",
        with_gradcam: bool = True,
    ) -> Optional[PredictionResult]:
        if not self.is_ready:
            return None

        batch = prepare_model_input(prep, mode=input_mode, img_size=IMG_SIZE)
        probs = self.model.predict(batch, verbose=0)[0]
        pred_idx = int(np.argmax(probs))
        pred_class = self.class_names[pred_idx]
        prob_map = {
            name: float(probs[i]) for i, name in enumerate(self.class_names)
        }

        overlay = None
        if with_gradcam:
            heatmap = compute_gradcam_heatmap(self.model, batch, class_index=pred_idx)
            if heatmap is not None:
                overlay = overlay_heatmap_on_rgb(prep.rgb, heatmap)

        return PredictionResult(
            predicted_class=pred_class,
            confidence=float(probs[pred_idx]),
            probabilities=prob_map,
            gradcam_overlay=overlay,
        )
