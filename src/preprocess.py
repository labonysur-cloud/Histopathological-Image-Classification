"""Sequential histopathological image preprocessing and quality metrics.

Uses OpenCV / scikit-image when installed, with accurate pure NumPy/Pillow fallbacks
so the Streamlit app works cleanly in lightweight environments too.

Fixes the uint8 underflow bug from the original notebook by computing MSE/RMSE/PSNR
in float64.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
from PIL import Image, ImageFilter

from .config import CLAHE_CLIP_LIMIT, CLAHE_TILE_GRID, GAUSSIAN_KERNEL_SIZE

try:
    import cv2  # type: ignore

    HAS_CV2 = True
except ImportError:
    cv2 = None  # type: ignore
    HAS_CV2 = False

try:
    from skimage.metrics import peak_signal_noise_ratio as _sk_psnr  # type: ignore
    from skimage.metrics import structural_similarity as _sk_ssim  # type: ignore

    HAS_SKIMAGE = True
except ImportError:
    _sk_psnr = None  # type: ignore
    _sk_ssim = None  # type: ignore
    HAS_SKIMAGE = False


@dataclass
class PreprocessingResult:
    """Outputs of each step in the 4-stage sequential preprocessing pipeline."""

    rgb: np.ndarray          # (H, W, 3) uint8
    grayscale: np.ndarray    # (H, W) uint8
    blurred: np.ndarray      # (H, W) uint8
    clahe: np.ndarray        # (H, W) uint8
    otsu: np.ndarray         # (H, W) uint8 (inverted binary mask)
    otsu_threshold: float
    backend: str             # "opencv" or "numpy-pillow"


def to_rgb_uint8(image: Image.Image | np.ndarray) -> np.ndarray:
    """Convert a PIL Image or ndarray into an (H, W, 3) uint8 RGB array."""
    if isinstance(image, Image.Image):
        return np.asarray(image.convert("RGB"), dtype=np.uint8)
    arr = np.asarray(image)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    elif arr.shape[-1] == 4:
        arr = arr[..., :3]
    return np.clip(arr, 0, 255).astype(np.uint8)


def _rgb_to_gray_fallback(rgb: np.ndarray) -> np.ndarray:
    r = rgb[..., 0].astype(np.float64)
    g = rgb[..., 1].astype(np.float64)
    b = rgb[..., 2].astype(np.float64)
    gray = 0.299 * r + 0.587 * g + 0.114 * b
    return np.clip(np.round(gray), 0, 255).astype(np.uint8)


def _gaussian_blur_fallback(gray: np.ndarray, kernel_size: int) -> np.ndarray:
    radius = max(1, kernel_size // 3)
    return np.asarray(
        Image.fromarray(gray, mode="L").filter(ImageFilter.GaussianBlur(radius=radius)),
        dtype=np.uint8,
    )


def _clahe_tile_lut(tile: np.ndarray, clip_limit: float) -> np.ndarray:
    hist = np.bincount(tile.ravel(), minlength=256).astype(np.float64)
    n_pixels = float(tile.size)
    if n_pixels == 0:
        return np.arange(256, dtype=np.uint8)

    limit = max(1.0, clip_limit * (n_pixels / 256.0))
    excess = np.maximum(hist - limit, 0.0).sum()
    clipped = np.minimum(hist, limit) + (excess / 256.0)
    cdf = np.cumsum(clipped)
    cdf_min = cdf[cdf > 0].min() if np.any(cdf > 0) else 0.0
    denom = max(n_pixels - cdf_min, 1.0)
    lut = np.clip(np.round((cdf - cdf_min) * 255.0 / denom), 0, 255)
    return lut.astype(np.uint8)


def _clahe_fallback(
    gray: np.ndarray,
    clip_limit: float = CLAHE_CLIP_LIMIT,
    tile_grid: Tuple[int, int] = CLAHE_TILE_GRID,
) -> np.ndarray:
    """Pure NumPy CLAHE approximation with tile-wise clipped histograms."""
    h, w = gray.shape
    rows, cols = tile_grid
    tile_h = max(1, h // rows)
    tile_w = max(1, w // cols)
    out = np.empty_like(gray)

    for r in range(rows):
        y0 = r * tile_h
        y1 = h if r == rows - 1 else (r + 1) * tile_h
        for c in range(cols):
            x0 = c * tile_w
            x1 = w if c == cols - 1 else (c + 1) * tile_w
            tile = gray[y0:y1, x0:x1]
            lut = _clahe_tile_lut(tile, clip_limit)
            out[y0:y1, x0:x1] = lut[tile]
    return out


def _otsu_threshold_fallback(gray: np.ndarray) -> Tuple[float, np.ndarray]:
    """Compute Otsu's threshold and return (threshold, inverted binary mask)."""
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    total = float(gray.size)
    if total == 0:
        return 0.0, np.zeros_like(gray)

    prob = hist / total
    omega = np.cumsum(prob)
    mu = np.cumsum(prob * np.arange(256, dtype=np.float64))
    mu_total = mu[-1]

    denom = omega * (1.0 - omega)
    with np.errstate(divide="ignore", invalid="ignore"):
        sigma_b2 = ((mu_total * omega - mu) ** 2) / denom
    sigma_b2[~np.isfinite(sigma_b2)] = -1.0

    thresh = float(np.argmax(sigma_b2))
    # Matches cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU: pixels <= thresh -> 255
    mask = np.where(gray <= thresh, 255, 0).astype(np.uint8)
    return thresh, mask


def run_preprocessing_pipeline(
    image: Image.Image | np.ndarray,
    gaussian_kernel: int = GAUSSIAN_KERNEL_SIZE,
    clip_limit: float = CLAHE_CLIP_LIMIT,
    tile_grid: Tuple[int, int] = CLAHE_TILE_GRID,
) -> PreprocessingResult:
    """Run Grayscale -> Gaussian Blur -> CLAHE -> Otsu Thresholding."""
    if gaussian_kernel % 2 == 0:
        gaussian_kernel += 1
    rgb = to_rgb_uint8(image)

    if HAS_CV2:
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (gaussian_kernel, gaussian_kernel), 0)
        clahe_op = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
        clahe_img = clahe_op.apply(blurred)
        thresh_val, otsu_img = cv2.threshold(
            clahe_img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )
        return PreprocessingResult(
            rgb=rgb,
            grayscale=gray,
            blurred=blurred,
            clahe=clahe_img,
            otsu=otsu_img,
            otsu_threshold=float(thresh_val),
            backend="opencv",
        )

    gray = _rgb_to_gray_fallback(rgb)
    blurred = _gaussian_blur_fallback(gray, gaussian_kernel)
    clahe_img = _clahe_fallback(blurred, clip_limit=clip_limit, tile_grid=tile_grid)
    thresh_val, otsu_img = _otsu_threshold_fallback(clahe_img)
    return PreprocessingResult(
        rgb=rgb,
        grayscale=gray,
        blurred=blurred,
        clahe=clahe_img,
        otsu=otsu_img,
        otsu_threshold=thresh_val,
        backend="numpy-pillow",
    )


def compute_image_quality_metrics(
    reference: np.ndarray, processed: np.ndarray
) -> Dict[str, float]:
    """Compute MSE, RMSE, PSNR, and SSIM accurately in float64.

    Fixes the uint8 subtraction wraparound bug present in the original notebook.
    """
    ref = np.asarray(reference, dtype=np.float64)
    proc = np.asarray(processed, dtype=np.float64)
    if ref.shape != proc.shape:
        raise ValueError(f"Shape mismatch: {ref.shape} vs {proc.shape}")

    mse = float(np.mean((ref - proc) ** 2))
    rmse = float(np.sqrt(mse))

    if HAS_SKIMAGE:
        psnr_val = float(_sk_psnr(ref, proc, data_range=255.0))
        ssim_val = float(_sk_ssim(ref, proc, data_range=255.0))
    else:
        psnr_val = float("inf") if mse == 0.0 else float(10.0 * np.log10((255.0 ** 2) / mse))
        # Global SSIM formula (standard fallback when scikit-image is unavailable)
        c1 = (0.01 * 255.0) ** 2
        c2 = (0.03 * 255.0) ** 2
        mu_x = ref.mean()
        mu_y = proc.mean()
        var_x = ref.var()
        var_y = proc.var()
        cov_xy = float(np.mean((ref - mu_x) * (proc - mu_y)))
        ssim_val = float(
            ((2 * mu_x * mu_y + c1) * (2 * cov_xy + c2))
            / ((mu_x ** 2 + mu_y ** 2 + c1) * (var_x + var_y + c2))
        )

    return {
        "MSE": mse,
        "RMSE": rmse,
        "PSNR": psnr_val,
        "SSIM": ssim_val,
    }


def prepare_model_input(
    result: PreprocessingResult,
    mode: str = "otsu",
    img_size: Tuple[int, int] = (224, 224),
) -> np.ndarray:
    """Prepare a (1, H, W, 3) float32 tensor in [0, 255] for Keras inference."""
    if mode == "rgb":
        arr = result.rgb
    elif mode == "clahe":
        arr = np.stack([result.clahe] * 3, axis=-1)
    elif mode == "grayscale":
        arr = np.stack([result.grayscale] * 3, axis=-1)
    elif mode == "no_clahe":
        # Gray -> Blur -> Otsu
        _, mask = (
            cv2.threshold(result.blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            if HAS_CV2
            else _otsu_threshold_fallback(result.blurred)
        )
        arr = np.stack([mask] * 3, axis=-1)
    else:  # default "otsu" (full pipeline)
        arr = np.stack([result.otsu] * 3, axis=-1)

    resized = Image.fromarray(arr, mode="RGB").resize(img_size, Image.Resampling.BILINEAR)
    return np.expand_dims(np.asarray(resized, dtype=np.float32), axis=0)
