"""Component-removal ablation study script (missing from the original notebook).

Compares:
- Full Pipeline (RGB -> Gray -> Blur -> CLAHE -> Otsu + Fine-Tuning)
- Original RGB (no binary thresholding)
- CLAHE grayscale only (no Otsu)
- Grayscale only (no Blur, CLAHE, or Otsu)

Usage:
    python -m src.ablation --data-dir /path/to/lung_colon_image_set --epochs 5
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .config import IMG_SIZE, OUTPUTS_DIR
from .model_builder import build_classifier
from .train import build_tf_datasets, preprocess_dataset


def run_ablation(data_dir: Path, backbone: str = "EfficientNetB0", epochs: int = 5) -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    modes = ["rgb", "grayscale", "clahe", "otsu"]
    rows = []

    for mode in modes:
        print(f"\n=== Ablation Experiment: mode={mode} ===")
        proc_dir = OUTPUTS_DIR / f"ablation_{mode}"
        if not proc_dir.exists():
            preprocess_dataset(data_dir, proc_dir, mode=mode)

        train_ds, val_ds, test_ds, class_names = build_tf_datasets(proc_dir)
        model, _ = build_classifier(backbone_name=backbone, num_classes=len(class_names), img_size=IMG_SIZE)
        history = model.fit(train_ds, validation_data=val_ds, epochs=epochs, verbose=1)
        test_loss, test_acc = model.evaluate(test_ds, verbose=0)

        rows.append(
            {
                "Mode": mode,
                "Best_Val_Acc": float(max(history.history["val_accuracy"])),
                "Test_Acc": float(test_acc),
                "Test_Loss": float(test_loss),
            }
        )

    df = pd.DataFrame(rows).sort_values("Test_Acc", ascending=False)
    out_csv = OUTPUTS_DIR / "ablation_results.csv"
    df.to_csv(out_csv, index=False)
    (OUTPUTS_DIR / "ablation_results.json").write_text(df.to_json(orient="records", indent=2), encoding="utf-8")
    print(f"\nAblation results saved to {out_csv}")
    print(df.to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run preprocessing ablation study.")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--backbone", default="EfficientNetB0")
    parser.add_argument("--epochs", type=int, default=5)
    args = parser.parse_args()
    run_ablation(args.data_dir, args.backbone, args.epochs)


if __name__ == "__main__":
    main()
