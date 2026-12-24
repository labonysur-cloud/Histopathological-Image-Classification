"""End-to-end training script (run on Colab/Kaggle or Python 3.10–3.12 with GPU).

Fixes every major issue from the original notebook:
- Stratified 70 / 15 / 15 train / val / test split (instead of unstratified 80/20)
- Proper per-backbone `preprocess_input`
- Data augmentation
- True two-stage fine-tuning (frozen head -> unfreeze top N layers with low LR)
- Float64 image quality metrics (MSE/RMSE/PSNR/SSIM)
- Saves `models/best_model.keras`, `models/class_names.json`, and `outputs/history.json`

Usage:
    python -m src.train --data-dir /path/to/lung_colon_image_set --backbone EfficientNetB0 --mode otsu
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
from PIL import Image

from .config import (
    BATCH_SIZE,
    CLASS_NAMES_PATH,
    DEFAULT_MODEL_PATH,
    IMG_SIZE,
    MODELS_DIR,
    OUTPUTS_DIR,
    SEED,
)
from .model_builder import build_classifier, unfreeze_for_fine_tuning
from .preprocess import compute_image_quality_metrics, run_preprocessing_pipeline


def collect_image_paths(data_dir: Path) -> Tuple[List[Path], List[int], List[str]]:
    """Collect image paths and integer labels from class subdirectories."""
    valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    class_names = sorted(d.name for d in data_dir.iterdir() if d.is_dir())
    paths: List[Path] = []
    labels: List[int] = []
    for idx, cname in enumerate(class_names):
        cdir = data_dir / cname
        for fp in sorted(cdir.iterdir()):
            if fp.suffix.lower() in valid_exts:
                paths.append(fp)
                labels.append(idx)
    return paths, labels, class_names


def preprocess_dataset(
    raw_dir: Path,
    out_dir: Path,
    mode: str = "otsu",
    save_metrics_csv: Path | None = None,
) -> Path:
    """Create a preprocessed copy of the dataset and optionally save float64 metrics."""
    paths, _, class_names = collect_image_paths(raw_dir)
    metrics_rows = []
    for fp in paths:
        cname = fp.parent.name
        dest_dir = out_dir / cname
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_path = dest_dir / fp.name

        with Image.open(fp) as im:
            res = run_preprocessing_pipeline(im)

        if mode == "rgb":
            out_arr = res.rgb
        elif mode == "clahe":
            out_arr = res.clahe
        elif mode == "grayscale":
            out_arr = res.grayscale
        else:
            out_arr = res.otsu

        Image.fromarray(out_arr).save(dest_path)

        if save_metrics_csv is not None and mode != "rgb":
            m = compute_image_quality_metrics(res.grayscale, out_arr)
            metrics_rows.append({"Image": fp.name, "Class": cname, **m})

    if save_metrics_csv is not None and metrics_rows:
        save_metrics_csv.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(metrics_rows).to_csv(save_metrics_csv, index=False)
        print(f"Saved corrected float64 metrics to {save_metrics_csv}")

    print(f"Preprocessed {len(paths)} images across {len(class_names)} classes into {out_dir}")
    return out_dir


def build_tf_datasets(
    data_dir: Path,
    img_size: Tuple[int, int] = IMG_SIZE,
    batch_size: int = BATCH_SIZE,
    seed: int = SEED,
):
    """Build stratified 70 / 15 / 15 train / val / test tf.data.Datasets."""
    import tensorflow as tf  # type: ignore
    from sklearn.model_selection import train_test_split  # type: ignore

    paths, labels, class_names = collect_image_paths(data_dir)
    path_strs = [str(p) for p in paths]
    num_classes = len(class_names)

    x_train, x_temp, y_train, y_temp = train_test_split(
        path_strs, labels, test_size=0.30, stratify=labels, random_state=seed
    )
    x_val, x_test, y_val, y_test = train_test_split(
        x_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=seed
    )

    def _load(path, label):
        raw = tf.io.read_file(path)
        img = tf.image.decode_image(raw, channels=3, expand_animations=False)
        img = tf.image.resize(img, img_size)
        img = tf.cast(img, tf.float32)  # [0, 255]; backbone Lambda handles scaling
        return img, tf.one_hot(label, depth=num_classes)

    def _make_ds(xs, ys, shuffle: bool):
        ds = tf.data.Dataset.from_tensor_slices((xs, ys))
        if shuffle:
            ds = ds.shuffle(buffer_size=len(xs), seed=seed)
        ds = ds.map(_load, num_parallel_calls=tf.data.AUTOTUNE)
        return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)

    return (
        _make_ds(x_train, y_train, shuffle=True),
        _make_ds(x_val, y_val, shuffle=False),
        _make_ds(x_test, y_test, shuffle=False),
        class_names,
    )


def train(
    data_dir: Path,
    backbone: str = "EfficientNetB0",
    mode: str = "otsu",
    head_epochs: int = 5,
    fine_tune_epochs: int = 20,
    unfreeze_layers: int = 30,
    preprocess_first: bool = False,
) -> None:
    """Run two-stage transfer learning training and save best model + test metrics."""
    import tensorflow as tf  # type: ignore
    from sklearn.metrics import classification_report, confusion_matrix  # type: ignore

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    target_dir = data_dir
    if preprocess_first:
        target_dir = OUTPUTS_DIR / f"processed_{mode}"
        preprocess_dataset(
            data_dir,
            target_dir,
            mode=mode,
            save_metrics_csv=OUTPUTS_DIR / f"metrics_{mode}_float64.csv",
        )

    train_ds, val_ds, test_ds, class_names = build_tf_datasets(target_dir)
    CLASS_NAMES_PATH.write_text(json.dumps(class_names, indent=2), encoding="utf-8")

    model, base_model = build_classifier(
        backbone_name=backbone,
        num_classes=len(class_names),
        img_size=IMG_SIZE,
    )

    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=3, restore_best_weights=True, verbose=1
    )
    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        filepath=str(DEFAULT_MODEL_PATH),
        monitor="val_loss",
        save_best_only=True,
        verbose=1,
    )

    print(f"\n=== Stage 1: Training classification head ({backbone}, frozen base) ===")
    h1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=head_epochs,
        callbacks=[early_stop, checkpoint],
    )

    print(f"\n=== Stage 2: Fine-tuning top {unfreeze_layers} layers of {backbone} ===")
    model = unfreeze_for_fine_tuning(model, base_model, unfreeze_last_n=unfreeze_layers, fine_tune_lr=1e-5)
    h2 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=fine_tune_epochs,
        callbacks=[early_stop, checkpoint],
    )

    print("\n=== Unseen Test Set Evaluation ===")
    best_model = tf.keras.models.load_model(str(DEFAULT_MODEL_PATH))
    test_loss, test_acc = best_model.evaluate(test_ds, verbose=1)
    y_true, y_pred = [], []
    for imgs, lbls in test_ds:
        preds = best_model.predict(imgs, verbose=0)
        y_true.extend(np.argmax(lbls.numpy(), axis=1))
        y_pred.extend(np.argmax(preds, axis=1))

    report = classification_report(y_true, y_pred, target_names=class_names)
    cm = confusion_matrix(y_true, y_pred).tolist()
    print(f"Test Accuracy: {test_acc:.4f} | Test Loss: {test_loss:.4f}\n")
    print(report)

    history_payload = {
        "backbone": backbone,
        "mode": mode,
        "stage1": {k: [float(v) for v in vals] for k, vals in h1.history.items()},
        "stage2": {k: [float(v) for v in vals] for k, vals in h2.history.items()},
        "test_accuracy": float(test_acc),
        "test_loss": float(test_loss),
        "confusion_matrix": cm,
        "class_names": class_names,
    }
    (OUTPUTS_DIR / "training_history.json").write_text(
        json.dumps(history_payload, indent=2), encoding="utf-8"
    )
    print(f"Saved best model to {DEFAULT_MODEL_PATH}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train histopathological image classifier.")
    parser.add_argument("--data-dir", type=Path, required=True, help="Path to LC25000 class folders.")
    parser.add_argument("--backbone", default="EfficientNetB0")
    parser.add_argument("--mode", default="otsu", choices=["rgb", "grayscale", "clahe", "otsu"])
    parser.add_argument("--head-epochs", type=int, default=5)
    parser.add_argument("--fine-tune-epochs", type=int, default=20)
    parser.add_argument("--unfreeze-layers", type=int, default=30)
    parser.add_argument("--preprocess-first", action="store_true")
    args = parser.parse_args()
    train(
        data_dir=args.data_dir,
        backbone=args.backbone,
        mode=args.mode,
        head_epochs=args.head_epochs,
        fine_tune_epochs=args.fine_tune_epochs,
        unfreeze_layers=args.unfreeze_layers,
        preprocess_first=args.preprocess_first,
    )


if __name__ == "__main__":
    main()
