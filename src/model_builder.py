"""Transfer learning model builder with proper per-backbone preprocessing.

Fixes two major issues from the original notebook:
1. Applies each backbone's official Keras `preprocess_input` inside the model graph.
2. Supports genuine two-stage fine-tuning (unfreezing top N backbone layers).
"""

from __future__ import annotations

from typing import Tuple


def build_classifier(
    backbone_name: str = "EfficientNetB0",
    num_classes: int = 5,
    img_size: Tuple[int, int] = (224, 224),
    dropout_rate: float = 0.3,
    learning_rate: float = 1e-3,
):
    """Build a Keras transfer learning classifier with frozen backbone."""
    import tensorflow as tf  # type: ignore
    from tensorflow.keras import layers, models  # type: ignore
    from tensorflow.keras.applications import (  # type: ignore
        DenseNet121,
        EfficientNetB0,
        MobileNetV2,
        ResNet50,
        VGG16,
        densenet,
        efficientnet,
        mobilenet_v2,
        resnet50,
        vgg16,
    )

    registry = {
        "EfficientNetB0": (EfficientNetB0, efficientnet.preprocess_input),
        "VGG16": (VGG16, vgg16.preprocess_input),
        "ResNet50": (ResNet50, resnet50.preprocess_input),
        "MobileNetV2": (MobileNetV2, mobilenet_v2.preprocess_input),
        "DenseNet121": (DenseNet121, densenet.preprocess_input),
    }
    if backbone_name not in registry:
        raise ValueError(f"Unsupported backbone '{backbone_name}'. Choose from {list(registry)}")

    model_cls, preprocess_fn = registry[backbone_name]
    input_shape = (img_size[0], img_size[1], 3)

    data_augmentation = tf.keras.Sequential(
        [
            layers.RandomFlip("horizontal_and_vertical"),
            layers.RandomRotation(0.1),
            layers.RandomZoom(0.1),
        ],
        name="data_augmentation",
    )

    base_model = model_cls(weights="imagenet", include_top=False, input_shape=input_shape)
    base_model.trainable = False

    inputs = layers.Input(shape=input_shape, name="input_image")
    x = data_augmentation(inputs)
    x = layers.Lambda(preprocess_fn, name=f"{backbone_name.lower()}_preprocess")(x)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(dropout_rate, name="head_dropout")(x)
    x = layers.Dense(128, activation="relu", name="head_dense")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name=f"{backbone_name}_classifier")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model, base_model


def unfreeze_for_fine_tuning(
    model,
    base_model,
    unfreeze_last_n: int = 30,
    fine_tune_lr: float = 1e-5,
):
    """Unfreeze the top N layers of the backbone (keeping BatchNorm frozen)."""
    import tensorflow as tf  # type: ignore

    base_model.trainable = True
    cutoff = max(0, len(base_model.layers) - unfreeze_last_n)
    for layer in base_model.layers[:cutoff]:
        layer.trainable = False
    for layer in base_model.layers[cutoff:]:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=fine_tune_lr),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
