"""Grad-CAM explainability utility for Keras CNN classifiers."""

from __future__ import annotations

from typing import Optional

import numpy as np
from PIL import Image


def _find_last_conv_layer(model) -> Optional[str]:
    for layer in reversed(model.layers):
        if hasattr(layer, "output") and len(getattr(layer.output, "shape", ())) == 4:
            return layer.name
    return None


def compute_gradcam_heatmap(
    model,
    img_batch: np.ndarray,
    class_index: Optional[int] = None,
    last_conv_layer_name: Optional[str] = None,
) -> Optional[np.ndarray]:
    """Compute a normalized (H, W) Grad-CAM heatmap in [0, 1]."""
    try:
        import tensorflow as tf  # type: ignore
    except ImportError:
        return None

    target_layer = last_conv_layer_name or _find_last_conv_layer(model)
    if target_layer is None:
        return None

    grad_model = tf.keras.models.Model(
        inputs=model.inputs,
        outputs=[model.get_layer(target_layer).output, model.output],
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_batch, training=False)
        if class_index is None:
            class_index = int(tf.argmax(predictions[0]))
        class_channel = predictions[:, class_index]

    grads = tape.gradient(class_channel, conv_outputs)
    if grads is None:
        return None

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_out = conv_outputs[0]
    heatmap = conv_out @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy()


def overlay_heatmap_on_rgb(
    rgb_image: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.45,
) -> np.ndarray:
    """Blend a [0, 1] Grad-CAM heatmap onto an RGB uint8 image without OpenCV."""
    h, w = rgb_image.shape[:2]
    hm_resized = np.asarray(
        Image.fromarray(np.uint8(np.clip(heatmap, 0.0, 1.0) * 255.0)).resize(
            (w, h), Image.Resampling.BILINEAR
        ),
        dtype=np.float32,
    ) / 255.0

    # Simple jet-like colormap in pure NumPy
    r = np.clip(1.5 - np.abs(4.0 * hm_resized - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * hm_resized - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * hm_resized - 1.0), 0.0, 1.0)
    color_hm = np.stack([r, g, b], axis=-1) * 255.0

    blended = (1.0 - alpha) * rgb_image.astype(np.float32) + alpha * color_hm
    return np.clip(blended, 0, 255).astype(np.uint8)
