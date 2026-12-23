"""
Convert the trained Keras MobileNetV2 model (.keras) to ONNX format (.onnx)
and verify output parity with ONNX Runtime CPU.
"""

import argparse
import os
from pathlib import Path

import numpy as np
import onnxruntime as ort
import tensorflow as tf
import tf2onnx

DEFAULT_KERAS_PATH = Path(__file__).resolve().parent / "model" / "cats_vs_dogs_mobilenetv2.keras"
DEFAULT_ONNX_PATH = Path(__file__).resolve().parent / "model" / "cats_vs_dogs_mobilenetv2.onnx"


def convert_keras_to_onnx(keras_path: Path, onnx_path: Path, opset: int = 17):
    if not keras_path.exists():
        raise FileNotFoundError(
            f"Keras model not found at '{keras_path}'. Train or place the model first."
        )

    print(f"Loading Keras model from {keras_path}...")
    keras_model = tf.keras.models.load_model(keras_path)

    onnx_path.parent.mkdir(parents=True, exist_ok=True)

    # Wrap inference with training=False so augmentation & dropout are excluded
    @tf.function(input_signature=[tf.TensorSpec((None, 224, 224, 3), tf.float32, name="input")])
    def infer_fn(x):
        return keras_model(x, training=False)

    print(f"Converting model to ONNX (opset {opset})...")
    tf2onnx.convert.from_function(
        infer_fn,
        input_signature=[tf.TensorSpec((None, 224, 224, 3), tf.float32, name="input")],
        opset=opset,
        output_path=str(onnx_path),
    )

    print(f"ONNX model saved to {onnx_path}")

    # Verify ONNX Runtime CPU inference matches Keras
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name

    sample = np.random.default_rng(42).uniform(0, 255, size=(1, 224, 224, 3)).astype(np.float32)
    keras_pred = float(keras_model.predict(sample, verbose=0)[0][0])
    onnx_pred = float(session.run(None, {input_name: sample})[0][0][0])
    diff = abs(keras_pred - onnx_pred)

    keras_mb = os.path.getsize(keras_path) / (1024 * 1024)
    onnx_mb = os.path.getsize(onnx_path) / (1024 * 1024)

    print(f"Verification -> Keras: {keras_pred:.6f}, ONNX: {onnx_pred:.6f}, Abs diff: {diff:.6e}")
    print(f"Model sizes  -> Keras: {keras_mb:.2f} MB, ONNX: {onnx_mb:.2f} MB")


def main():
    parser = argparse.ArgumentParser(description="Convert Keras Cats vs Dogs model to ONNX.")
    parser.add_argument(
        "--keras-model",
        type=Path,
        default=DEFAULT_KERAS_PATH,
        help="Path to trained .keras model.",
    )
    parser.add_argument(
        "--onnx-model",
        type=Path,
        default=DEFAULT_ONNX_PATH,
        help="Output path for .onnx model.",
    )
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset version (default: 17).")
    args = parser.parse_args()

    convert_keras_to_onnx(args.keras_model, args.onnx_model, opset=args.opset)


if __name__ == "__main__":
    main()
