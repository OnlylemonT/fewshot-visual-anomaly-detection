# Experiment Audit & Efficiency Benchmarks

This page summarizes the independent audit checks, cross-method verification records, and serial CPU/GPU inference timing supporting the final CVPR report. Machine-readable evidence resides in [docs/tables/final_audit/](tables/final_audit/).

## 1. Audit Scope & Verified Invariants

- **Full-precision Part 1 replay**: Rerunning all 72 template-difference configurations with full IEEE-754 float CSV precision and saved calibration scores matched all frozen image AUROC/AP, pixel AUROC, and Q95 thresholds (`max |diff| = 0.0`), while verifying all 23,040 Part 1 + Part 2 per-image records ([cross_method_audit.json](tables/final_audit/cross_method_audit.json)).
- **Independent DINO pixel AUROC recomputation**: Recomputed exact positive-negative pair counts (half credit for ties) directly from saved `32 x 32` patch maps upsampled to `448 x 448` across all 72 configurations, matching all reported pixel AUROC figures ([dino_pixel_audit.json](tables/final_audit/dino_pixel_audit.json)).
- **Independent Part 3 replay & analytical random expectation**: Replayed all 792 count/ROC rows and 14,400 random-draw rows independently ([part3_independent_audit.json](tables/final_audit/part3_independent_audit.json)), confirming analytical matched-random leak `13.29 +/- 1.89%` against the 100-draw Monte Carlo mean `13.32 +/- 1.91%` ([analytic_random_summary.csv](tables/final_audit/analytic_random_summary.csv)).
- **Conditional vs. total rates**: Separately recorded conditional automatic-subset FNR/FPR (`9.82% / 12.92%` for 4-shot Distance 9:1 at 15% target budget) so they are never conflated with total-population leak (`7.94%`) and rejection (`8.83%`) ([conditional_rates.csv](tables/final_audit/conditional_rates.csv)).

## 2. Serial End-to-End Inference Timing

Measured serially on a single laptop (**AMD Ryzen 9 8945HS**, **NVIDIA RTX 4060 Laptop GPU**, 4 CPU threads, `float32`, `PyTorch 2.7.1+cu118`, `NumPy 1.26.0`, `FAISS CPU 1.7.4`) over all 120 held-out normal calibration images (20 per category, 4-shot / seed 0, one warmup per category).

Timing spans **image decode through `448 x 448` anomaly map production** (including DINOv2 feature extraction, content hashing, PCA foreground masking, and CPU FAISS retrieval). Excludes model loading, memory-bank construction, calibration, disk cache I/O, HTTP/UI rendering, and metric computation. Peak GPU memory counts allocated PyTorch tensors only (excluding CUDA driver overhead and the CPU reference bank).

| Method | Device | Mean Latency (ms/img) | Peak PyTorch GPU Memory (MiB) |
| --- | --- | ---: | ---: |
| Template difference | CPU | 96.1 | N/A |
| AnomalyDINO | CPU | 710.0 | N/A |
| AnomalyDINO + online review | CPU | 686.3 | N/A |
| AnomalyDINO | RTX 4060 | 218.6 | 111.6 |
| AnomalyDINO + online review | RTX 4060 | 223.9 | 111.6 |

- CPU reference vectors occupy `48 MiB` at 4 shots and `96 MiB` at 8 shots (excluding FAISS index copies and temporaries).
- Separate sequential runs explain minor timing variation between `DINO` and `DINO + online` on CPU.
- Raw benchmark summaries: [benchmark_cpu.json](tables/final_audit/benchmark_cpu.json) · [benchmark_gpu.json](tables/final_audit/benchmark_gpu.json).

## 3. Reproduction Commands for Audit & Timing

```bash
python scripts/audit_report.py \
  --data-root "$DATA_ROOT" \
  --references results_part1/references.json \
  --baseline-results results_report/audit/part1 \
  --legacy-baseline results_part1 \
  --part2-results "$PART2_ROOT" \
  --part3-results "$PART3_ROOT" \
  --output results_report/audit/combined_audit --pixels

python scripts/benchmark_report.py \
  --data-root "$DATA_ROOT" \
  --references results_part1/references.json \
  --weights "$WEIGHTS_PATH" \
  --official-root . \
  --part2-results "$PART2_ROOT" \
  --feature-cache "$CACHE_ROOT" \
  --output results_report/audit/benchmark_cpu --device cpu

python scripts/benchmark_report.py \
  --data-root "$DATA_ROOT" \
  --references results_part1/references.json \
  --weights "$WEIGHTS_PATH" \
  --official-root . \
  --part2-results "$PART2_ROOT" \
  --feature-cache "$CACHE_ROOT" \
  --output results_report/audit/benchmark_gpu --device cuda:0
```
