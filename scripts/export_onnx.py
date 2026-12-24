"""Export fine-tuned ResNet50 (.keras) to ONNX (FP32 + INT8) with exact Grad-CAM head weights.

Outputs (written to `web/public/model/` and `onnx_export/`):
  - model_fp32.onnx       : Dual-output ONNX model ([probs, conv_out, hidden])
  - model_fp16.onnx       : Smaller FP16 ONNX model for faster browser loading (~50 MB)
  - gradcam_head.bin      : Raw float32 packed head weights [W1(2048x256), b1(256), W2(256x5), b2(5)]
  - model_meta.json       : Class names, shapes, input spec, and validation diffs
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf

ROOT = Path(__file__).resolve().parent.parent
KERAS_MODEL_PATH = ROOT / "models" / "best_model.keras"
CLASS_NAMES_PATH = ROOT / "models" / "class_names.json"
OUT_DIR = ROOT / "onnx_export"
OUT_DIR.mkdir(parents=True, exist_ok=True)


@tf.keras.utils.register_keras_serializable(package="Histopathology")
class ApplicationPreprocess(tf.keras.layers.Layer):
    def __init__(self, model_name: str, **kwargs) -> None:
        super().__init__(**kwargs)
        self.model_name = model_name

    def call(self, inputs):
        if self.model_name == "EfficientNetB0":
            return inputs
        if self.model_name == "VGG16":
            return tf.keras.applications.vgg16.preprocess_input(inputs)
        if self.model_name == "ResNet50":
            return tf.keras.applications.resnet50.preprocess_input(inputs)
        if self.model_name == "MobileNetV2":
            return tf.keras.applications.mobilenet_v2.preprocess_input(inputs)
        if self.model_name == "DenseNet121":
            return tf.keras.applications.densenet.preprocess_input(inputs)
        raise ValueError(f"Unsupported model: {self.model_name}")

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"model_name": self.model_name})
        return cfg


def load_class_names() -> list[str]:
    data = json.loads(CLASS_NAMES_PATH.read_text(encoding="utf-8"))
    return list(data["class_names"] if isinstance(data, dict) else data)


def build_inference_model(full_model: tf.keras.Model) -> tuple[tf.keras.Model, tf.keras.layers.Dense, tf.keras.layers.Dense]:
    """Strip training_augmentation & dropout; expose (probs, conv_out, hidden)."""
    preprocess = full_model.get_layer("application_preprocess")
    backbone = full_model.get_layer("resnet50")
    gap = full_model.get_layer("global_pool")
    dense_hidden = full_model.get_layer("classifier_dense")
    dense_out = full_model.get_layer("predictions")

    inp = tf.keras.Input(shape=(224, 224, 3), dtype=tf.float32, name="image")
    x = preprocess(inp)
    conv_out = backbone(x, training=False)
    pooled = gap(conv_out)
    hidden = dense_hidden(pooled)
    probs = dense_out(hidden)

    inf_model = tf.keras.Model(
        inputs=inp,
        outputs={
            "probs": probs,
            "conv_out": conv_out,
            "hidden": hidden,
        },
        name="resnet50_inference",
    )
    return inf_model, dense_hidden, dense_out


def export_head_weights(dense_hidden: tf.keras.layers.Dense, dense_out: tf.keras.layers.Dense) -> dict:
    w1, b1 = dense_hidden.get_weights()  # (2048, 256), (256,)
    w2, b2 = dense_out.get_weights()     # (256, 5), (5,)
    w1 = w1.astype(np.float32)
    b1 = b1.astype(np.float32)
    w2 = w2.astype(np.float32)
    b2 = b2.astype(np.float32)

    head_path = OUT_DIR / "gradcam_head.bin"
    with head_path.open("wb") as f:
        f.write(w1.tobytes(order="C"))
        f.write(b1.tobytes(order="C"))
        f.write(w2.tobytes(order="C"))
        f.write(b2.tobytes(order="C"))

    return {
        "file": "gradcam_head.bin",
        "w1_shape": list(w1.shape),
        "b1_shape": list(b1.shape),
        "w2_shape": list(w2.shape),
        "b2_shape": list(b2.shape),
        "dtype": "float32",
        "byte_length": head_path.stat().st_size,
    }


def main() -> None:
    import onnx
    import onnxruntime as ort
    import tf2onnx

    print(f"Loading Keras model: {KERAS_MODEL_PATH}")
    full_model = tf.keras.models.load_model(
        str(KERAS_MODEL_PATH),
        custom_objects={"ApplicationPreprocess": ApplicationPreprocess},
        compile=False,
    )

    inf_model, dense_hidden, dense_out = build_inference_model(full_model)
    head_meta = export_head_weights(dense_hidden, dense_out)
    print(f"Exported Grad-CAM head weights: {head_meta['byte_length'] / 1024 / 1024:.2f} MB")

    # Convert to ONNX FP32
    spec = (tf.TensorSpec((1, 224, 224, 3), tf.float32, name="image"),)
    fp32_path = OUT_DIR / "model_fp32.onnx"
    print(f"Converting to ONNX FP32 (opset 17) -> {fp32_path}")
    model_proto, _ = tf2onnx.convert.from_keras(
        inf_model,
        input_signature=spec,
        opset=17,
        output_path=str(fp32_path),
    )
    fp32_mb = fp32_path.stat().st_size / (1024 * 1024)
    print(f"Saved model_fp32.onnx: {fp32_mb:.2f} MB")

    # Check output names & validate against Keras
    rng = np.random.default_rng(42)
    sample = rng.uniform(0.0, 255.0, size=(1, 224, 224, 3)).astype(np.float32)

    keras_out = inf_model(sample, training=False)
    keras_full = full_model(sample, training=False).numpy()
    k_probs = keras_out["probs"].numpy()
    k_conv = keras_out["conv_out"].numpy()
    k_hidden = keras_out["hidden"].numpy()

    sess = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    output_names = [o.name for o in sess.get_outputs()]
    ort_outs = dict(zip(output_names, sess.run(output_names, {input_name: sample})))

    # Map ONNX output tensor names by shape (tf2onnx uses Keras layer names)
    def find_out_name(shape: tuple[int, ...]) -> str:
        for o in sess.get_outputs():
            if tuple(o.shape) == shape:
                return o.name
        raise KeyError(f"Could not find ONNX output with shape {shape} in {output_names}")

    name_probs = find_out_name((1, k_probs.shape[1]))
    name_conv = find_out_name(tuple(k_conv.shape))
    name_hidden = find_out_name(tuple(k_hidden.shape))

    max_diff_full_vs_inf = float(np.max(np.abs(keras_full - k_probs)))
    max_diff_probs = float(np.max(np.abs(k_probs - ort_outs[name_probs])))
    max_diff_conv = float(np.max(np.abs(k_conv - ort_outs[name_conv])))
    max_diff_hidden = float(np.max(np.abs(k_hidden - ort_outs[name_hidden])))

    print(f"ONNX output map: probs={name_probs}, conv_out={name_conv}, hidden={name_hidden}")
    print(f"Validation vs full Keras probs  max|diff|: {max_diff_full_vs_inf:.3e}")
    print(f"Validation ONNX FP32 probs      max|diff|: {max_diff_probs:.3e}")
    print(f"Validation ONNX FP32 conv_out   max|diff|: {max_diff_conv:.3e}")
    print(f"Validation ONNX FP32 hidden     max|diff|: {max_diff_hidden:.3e}")

    # Convert to FP16 for smaller download (~46 MB)
    fp16_path = OUT_DIR / "model_fp16.onnx"
    fp16_mb = None
    fp16_diff_probs = None
    try:
        from onnxconverter_common import float16

        fp16_model = float16.convert_float_to_float16(
            onnx.load(str(fp32_path)),
            keep_io_types=True,
            op_block_list=["Gemm", "Softmax", "ReduceMean"],
        )
        onnx.save(fp16_model, str(fp16_path))
        fp16_mb = fp16_path.stat().st_size / (1024 * 1024)
        print(f"Saved model_fp16.onnx: {fp16_mb:.2f} MB")

        sess16 = ort.InferenceSession(str(fp16_path), providers=["CPUExecutionProvider"])
        ort16 = dict(zip(output_names, sess16.run(output_names, {input_name: sample})))
        fp16_diff_probs = float(np.max(np.abs(k_probs - ort16[name_probs])))
        print(f"Validation ONNX FP16 probs      max|diff|: {fp16_diff_probs:.3e}")
    except Exception as exc:
        print(f"Skipping FP16 conversion: {exc}", file=sys.stderr)
        if fp16_path.exists():
            fp16_path.unlink()
        fp16_mb = None
        fp16_diff_probs = None

    # Save metadata JSON
    meta = {
        "model_name": "ResNet50 (Fine-tuned, LC25000)",
        "class_names": load_class_names(),
        "input": {
            "name": input_name,
            "shape": [1, 224, 224, 3],
            "dtype": "float32",
            "range": "[0, 255] RGB (preprocessing baked into ONNX graph)",
        },
        "outputs": {
            "probs": {"name": name_probs, "shape": list(k_probs.shape)},
            "conv_out": {"name": name_conv, "shape": list(k_conv.shape)},
            "hidden": {"name": name_hidden, "shape": list(k_hidden.shape)},
        },
        "gradcam_head": head_meta,
        "artifacts": {
            "fp32": {"file": "model_fp32.onnx", "size_mb": round(fp32_mb, 2)},
            "fp16": (
                {"file": "model_fp16.onnx", "size_mb": round(fp16_mb, 2)}
                if fp16_mb is not None
                else None
            ),
        },
        "validation": {
            "full_keras_vs_inf_probs_max_diff": max_diff_full_vs_inf,
            "fp32_probs_max_diff": max_diff_probs,
            "fp32_conv_max_diff": max_diff_conv,
            "fp32_hidden_max_diff": max_diff_hidden,
            "fp16_probs_max_diff": fp16_diff_probs,
        },
    }
    meta_path = OUT_DIR / "model_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved metadata: {meta_path}")


if __name__ == "__main__":
    main()
