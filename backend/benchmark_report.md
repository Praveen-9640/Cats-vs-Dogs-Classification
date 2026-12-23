# Keras vs ONNX Runtime (CPU) Benchmark Report

- **Test Images**: 10
- **Timed Runs per Engine**: 50 (after 5 warmup runs)
- **Class Agreement**: 10/10 (100.00%)
- **Max Probability Difference**: 2.443790e-06

| Metric | Keras (`.keras`) | ONNX Runtime CPU (`.onnx`) |
| --- | ---: | ---: |
| Model File Size | 9.21 MB | 8.51 MB |
| Average Inference Latency | 3641.88 ms | 25.97 ms |
| Speedup vs Keras | 1.00x | 140.23x |
