"""Unit tests for the preprocessing, float64 metrics, and PDF/CSV report pipeline."""

from __future__ import annotations

import numpy as np
from PIL import Image

from src.preprocess import (
    compute_image_quality_metrics,
    prepare_model_input,
    run_preprocessing_pipeline,
)
from src.report_generator import generate_pdf_report, records_to_csv_bytes


def _sample_image(size: int = 128) -> Image.Image:
    rng = np.random.default_rng(7)
    arr = rng.integers(30, 230, size=(size, size, 3), dtype=np.uint8)
    return Image.fromarray(arr, mode="RGB")


def test_preprocessing_pipeline_shapes_and_dtype() -> None:
    img = _sample_image(128)
    res = run_preprocessing_pipeline(img, gaussian_kernel=5, clip_limit=3.0, tile_grid=(8, 8))
    assert res.rgb.shape == (128, 128, 3)
    assert res.grayscale.shape == (128, 128)
    assert res.blurred.shape == (128, 128)
    assert res.clahe.shape == (128, 128)
    assert res.otsu.shape == (128, 128)
    assert set(np.unique(res.otsu)).issubset({0, 255})
    assert 0.0 <= res.otsu_threshold <= 255.0


def test_metrics_float64_no_uint8_underflow() -> None:
    # Classic trap: uint8(10) - uint8(200) wraps around to 66 in uint8!
    ref = np.full((64, 64), 10, dtype=np.uint8)
    proc = np.full((64, 64), 200, dtype=np.uint8)
    m = compute_image_quality_metrics(ref, proc)
    expected_mse = (190.0) ** 2
    assert abs(m["MSE"] - expected_mse) < 1e-6
    assert abs(m["RMSE"] - 190.0) < 1e-6
    expected_psnr = 10.0 * np.log10((255.0 ** 2) / expected_mse)
    assert abs(m["PSNR"] - expected_psnr) < 1e-4


def test_prepare_model_input_shape() -> None:
    img = _sample_image(128)
    res = run_preprocessing_pipeline(img)
    batch = prepare_model_input(res, mode="otsu", img_size=(224, 224))
    assert batch.shape == (1, 224, 224, 3)
    assert batch.dtype == np.float32


def test_pdf_and_csv_report_generation() -> None:
    records = [
        {
            "Image": "test_patch.png",
            "Prediction": "lung_aca",
            "Confidence": 0.945,
            "Otsu_Threshold": 122.0,
            "MSE": 29360.5,
            "RMSE": 171.35,
            "PSNR": 3.45,
            "SSIM": 0.04,
        }
    ]
    pdf_bytes = generate_pdf_report(records, mode_label="Test Mode")
    assert pdf_bytes.startswith(b"%PDF")
    assert len(pdf_bytes) > 500

    csv_bytes = records_to_csv_bytes(records)
    text = csv_bytes.decode("utf-8")
    assert "test_patch.png" in text
    assert "lung_aca" in text


if __name__ == "__main__":
    test_preprocessing_pipeline_shapes_and_dtype()
    test_metrics_float64_no_uint8_underflow()
    test_prepare_model_input_shape()
    test_pdf_and_csv_report_generation()
    print("All pipeline unit tests PASSED!")
