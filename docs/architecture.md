# System Architecture

All methods share the same VisA six-category `1cls` split, deterministic reference manifest (`config/references.json`), 20-image normal calibration set, `448 x 448` square input geometry, and evaluation metrics (`part1_baseline/metrics.py`).

## Technical Pipeline

1. **Part 1 — Template Difference (`part1_baseline/`)**:
   - PIL bicubic resize to `448 x 448`; select the closest reference template by mean absolute RGB difference on `64 x 64` downsampled copies.
   - Compute per-pixel mean absolute RGB difference, apply separable Gaussian smoothing (`sigma = 4`), and take the maximum value as the image anomaly score.
   - Optional ECC translation alignment and gradient cues are implemented but disabled in the reported configuration.
2. **Optional Exploratory Baseline — PatchCore-lite (`part1b_patchcore/`)**:
   - Frozen ImageNet-1K ResNet18 (`layer2`, first 20 fixed channels, L2-normalized) with exact CPU FAISS cosine retrieval and `sigma = 4` smoothing.
   - Reported as exploratory context only; does not replace Part 1 or count as Part 3.
3. **Part 2 — Adapted AnomalyDINO (`part2_anomalydino/`)**:
   - Frozen official DINOv2 ViT-S/14 features on `448 x 448` inputs (`32 x 32` patch grid, 384-D normalized features) with 8-angle reference rotation (`8192 * k` memory patches), official PCA foreground masking on test/calibration images, exact CPU FAISS nearest-neighbor search, top-1% (`10` patches) image scoring, and bilinear + `sigma = 4` pixel maps.
4. **Part 3 — Selective Review (`part3_selective/`)**:
   - Preserves all Part 2 scores, thresholds, and pixel maps unchanged.
   - Ranks decisions by IQR-normalized distance to the Q95 calibration threshold (`d(x) = |s(x) - t| / u`) under a fixed batch review budget (10% / 15%) with 9:1 OK/NG allocation, compared against matched-budget random review, 10:0 allocation, and a paired local heatmap contrast ablation.
   - Also provides a single-image online review rule (`OK <= 0.25`, `NG <= 0.05`) used by the interactive demo.

## Directory Layout

| Directory | Purpose | Tracked in Git |
| --- | --- | :---: |
| `part1_baseline/` | Template baseline, dataset loader, and shared tie-aware metrics | Yes |
| `part1b_patchcore/` | Optional ResNet18 PatchCore-lite exploratory baseline | Yes |
| `part2_anomalydino/` | Protocol-checked AnomalyDINO runner and backend | Yes |
| `part3_selective/` | Frozen cache replay, label-blind selective review, and evaluation | Yes |
| `anomaly_demo/` | Local interactive web UI, inference engine, and QA harness | Yes |
| `scripts/` | Data preparation, auditing, benchmarking, and report generation | Yes |
| `config/` | Frozen reference manifest, Part 3 protocol, and pinned requirements | Yes |
| `report/` | CVPR LaTeX source, frozen tables/figures, bibliography, and `main.pdf` | Yes |
| `docs/` | English technical documentation, audit tables, and derived figures | Yes |
| `submission/` | Canvas packaging script and checksum manifest | Yes |
| `tests/` | Offline unit and protocol tests | Yes |
| `data/`, `results_*`, `third_party/`, `output/` | Local datasets, runtime outputs, upstream clones, and local build exports | No |
