"""
Benchmark inference latency and prediction parity between Keras (.keras)
and ONNX Runtime CPU (.onnx) using real test images.
"""

import argparse
import os
import statistics
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image
import tensorflow as tf

DEFAULT_KERAS_PATH = Path(__file__).resolve().parent / "model" / "cats_vs_dogs_mobilenetv2.keras"
DEFAULT_ONNX_PATH = Path(__file__).resolve().parent / "model" / "cats_vs_dogs_mobilenetv2.onnx"
DEFAULT_REPORT_PATH = Path(__file__).resolve().parent / "benchmark_report.md"
IMG_SIZE = (224, 224)
VALID_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def load_image_tensor(image_path: Path) -> np.ndarray:
    with Image.open(image_path) as img:
        rgb = img.convert("RGB").resize(IMG_SIZE, Image.Resampling.BILINEAR)
        arr = np.asarray(rgb, dtype=np.float32)
    return np.expand_dims(arr, axis=0)


def collect_images(image_dir: Path, max_images: int = 20):
    paths = [
        p for p in sorted(image_dir.rglob("*")) if p.is_file() and p.suffix.lower() in VALID_EXTS
    ]
    if not paths:
        raise ValueError(f"No valid images found in {image_dir}")
    return paths[:max_images]


def run_benchmark(
    keras_path: Path,
    onnx_path: Path,
    image_dir: Path,
    runs: int = 50,
    warmup: int = 5,
    report_path: Path = DEFAULT_REPORT_PATH,
):
    if not keras_path.exists():
        raise FileNotFoundError(f"Keras model not found: {keras_path}")
    if not onnx_path.exists():
        raise FileNotFoundError(f"ONNX model not found: {onnx_path}")

    image_paths = collect_images(image_dir)
    tensors = [load_image_tensor(p) for p in image_paths]

    keras_model = tf.keras.models.load_model(keras_path)
    ort_session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_input_name = ort_session.get_inputs()[0].name

    # Warmup
    for _ in range(warmup):
        _ = keras_model.predict(tensors[0], verbose=0)
        _ = ort_session.run(None, {ort_input_name: tensors[0]})

    # Prediction comparison
    max_prob_diff = 0.0
    class_matches = 0
    for tensor in tensors:
        k_prob = float(keras_model.predict(tensor, verbose=0)[0][0])
        o_prob = float(ort_session.run(None, {ort_input_name: tensor})[0][0][0])
        max_prob_diff = max(max_prob_diff, abs(k_prob - o_prob))
        if (k_prob >= 0.5) == (o_prob >= 0.5):
            class_matches += 1

    # Latency benchmark
    keras_times_ms = []
    onnx_times_ms = []

    for i in range(runs):
        tensor = tensors[i % len(tensors)]

        t0 = time.perf_counter()
        _ = keras_model.predict(tensor, verbose=0)
        keras_times_ms.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        _ = ort_session.run(None, {ort_input_name: tensor})
        onnx_times_ms.append((time.perf_counter() - t0) * 1000.0)

    keras_avg = statistics.mean(keras_times_ms)
    onnx_avg = statistics.mean(onnx_times_ms)
    speedup = keras_avg / onnx_avg if onnx_avg > 0 else 0.0

    keras_size_mb = os.path.getsize(keras_path) / (1024 * 1024)
    onnx_size_mb = os.path.getsize(onnx_path) / (1024 * 1024)
    agreement_pct = (class_matches / len(tensors)) * 100.0

    report = f"""# Keras vs ONNX Runtime (CPU) Benchmark Report

- **Test Images**: {len(tensors)}
- **Timed Runs per Engine**: {runs} (after {warmup} warmup runs)
- **Class Agreement**: {class_matches}/{len(tensors)} ({agreement_pct:.2f}%)
- **Max Probability Difference**: {max_prob_diff:.6e}

| Metric | Keras (`.keras`) | ONNX Runtime CPU (`.onnx`) |
| --- | ---: | ---: |
| Model File Size | {keras_size_mb:.2f} MB | {onnx_size_mb:.2f} MB |
| Average Inference Latency | {keras_avg:.2f} ms | {onnx_avg:.2f} ms |
| Speedup vs Keras | 1.00x | {speedup:.2f}x |
"""

    report_path.write_text(report, encoding="utf-8")
    print(report)
    print(f"Saved benchmark report to {report_path}")


def main():
    parser = argparse.ArgumentParser(description="Benchmark Keras vs ONNX Runtime CPU.")
    parser.add_argument("--keras-model", type=Path, default=DEFAULT_KERAS_PATH)
    parser.add_argument("--onnx-model", type=Path, default=DEFAULT_ONNX_PATH)
    parser.add_argument(
        "--image-dir",
        type=Path,
        required=True,
        help="Directory containing sample cat/dog images for benchmarking.",
    )
    parser.add_argument("--runs", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH)
    args = parser.parse_args()

    run_benchmark(
        keras_path=args.keras_model,
        onnx_path=args.onnx_model,
        image_dir=args.image_dir,
        runs=args.runs,
        warmup=args.warmup,
        report_path=args.report,
    )


if __name__ == "__main__":
    main()
