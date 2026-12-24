"""Standalone evaluation script for a trained model on an unseen test directory."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .config import CLASS_NAMES_PATH, DEFAULT_MODEL_PATH, OUTPUTS_DIR
from .predict import _custom_objects, _load_class_names
from .train import build_tf_datasets


def evaluate(data_dir: Path, model_path: Path = DEFAULT_MODEL_PATH) -> None:
    import tensorflow as tf  # type: ignore
    from sklearn.metrics import classification_report, confusion_matrix  # type: ignore

    _, _, test_ds, class_names = build_tf_datasets(data_dir)
    if CLASS_NAMES_PATH.exists():
        class_names = _load_class_names(CLASS_NAMES_PATH)

    model = tf.keras.models.load_model(
        str(model_path), custom_objects=_custom_objects()
    )
    test_loss, test_acc = model.evaluate(test_ds, verbose=1)

    y_true, y_pred = [], []
    for imgs, lbls in test_ds:
        preds = model.predict(imgs, verbose=0)
        y_true.extend(np.argmax(lbls.numpy(), axis=1))
        y_pred.extend(np.argmax(preds, axis=1))

    report = classification_report(y_true, y_pred, target_names=class_names)
    cm = confusion_matrix(y_true, y_pred)

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    summary = {
        "model_path": str(model_path),
        "test_accuracy": float(test_acc),
        "test_loss": float(test_loss),
        "class_names": class_names,
        "confusion_matrix": cm.tolist(),
    }
    (OUTPUTS_DIR / "test_evaluation.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Test Accuracy: {test_acc:.4f} | Test Loss: {test_loss:.4f}\n")
    print(report)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate saved model on stratified test split.")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    args = parser.parse_args()
    evaluate(args.data_dir, args.model_path)


if __name__ == "__main__":
    main()
