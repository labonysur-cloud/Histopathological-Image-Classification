"""Grad-CAM explainability utility for Keras CNN classifiers (flat & nested backbones)."""

from __future__ import annotations

from typing import Optional

import numpy as np
from PIL import Image


def _find_last_conv_recursive(layer, conv_cls):
    if isinstance(layer, conv_cls):
        return layer
    for child in reversed(getattr(layer, "layers", [])):
        found = _find_last_conv_recursive(child, conv_cls)
        if found is not None:
            return found
    return None


def _compute_nested_gradcam(tf, model, img_batch: np.ndarray, class_index: Optional[int]):
    """Grad-CAM for the Kaggle notebook architecture with a nested backbone model."""
    backbone = next(
        (
            layer
            for layer in model.layers
            if isinstance(layer, tf.keras.Model) and layer.name != "training_augmentation"
        ),
        None,
    )
    if backbone is None:
        return None

    last_conv = _find_last_conv_recursive(backbone, tf.keras.layers.Conv2D)
    if last_conv is None:
        return None

    backbone_grad_model = tf.keras.Model(
        backbone.input, [last_conv.output, backbone.output]
    )
    with tf.GradientTape() as tape:
        x = tf.convert_to_tensor(img_batch, dtype=tf.float32)
        for layer in model.layers:
            if layer.name in {"image", "training_augmentation"}:
                continue
            if layer is backbone:
                conv_outputs, x = backbone_grad_model(x, training=False)
            else:
                x = layer(x, training=False)
        predictions = x
        if class_index is None:
            class_index = int(tf.argmax(predictions[0]))
        class_channel = predictions[:, class_index]

    grads = tape.gradient(class_channel, conv_outputs)
    if grads is None:
        return None

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_out = conv_outputs[0]
    heatmap = tf.reduce_sum(conv_out * pooled_grads, axis=-1)
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + tf.keras.backend.epsilon())
    return heatmap.numpy()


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

    # Prefer nested-backbone path when no explicit layer name is supplied
    if last_conv_layer_name is None:
        try:
            nested = _compute_nested_gradcam(tf, model, img_batch, class_index)
            if nested is not None:
                return nested
        except Exception:
            pass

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
