# Shared Evaluation Protocol & Data Contract

All compared methods adhere to this shared contract so image-level detection, pixel-level localization, calibration thresholds, and selective review results remain strictly comparable.

## 1. Dataset Scope

- **Dataset**: Amazon VisA, official `1cls` normal-training / test split.
- **Categories (6 required)**: `candle`, `capsules`, `cashew`, `chewinggum`, `fryum`, `pipe_fryum` (960 distinct test images total; 11,520 evaluation records per detector across 4 shots x 3 reference sets).
- **Layout**: `data/VisA_pytorch/1cls/<category>/{train/good, test/good, test/bad, ground_truth/bad}`.

## 2. Reference Selection & Normal Calibration

- Within each category, sort `train/good` filenames lexicographically.
- Reserve the **first 20 sorted normal training files** strictly for threshold calibration; exclude them from all reference memory banks.
- From the remaining sorted pool `P`, select `P[s*k : (s+1)*k]` for shot count `k in {1, 2, 4, 8}` and reference index `s in {0, 1, 2}`. This matches upstream deterministic slicing after calibration exclusion; indices `0, 1, 2` identify three fixed reference sets rather than independent random draws.
- The 72-configuration filename manifest is archived in [config/references.json](../config/references.json) (SHA-256: `5918de6acb0f0d4849512ce2ce4e0ab46abf72e89804cdbf75321ab377563d53`). Run `python scripts/generate_references.py` after preparing VisA to verify local files and write `results_part1/references.json`.
- **OK/NG threshold**: Linear-interpolated 95th percentile (`Q95`) of the 20 calibration scores for each `(category, shot, seed)` configuration. Strict `score > threshold` produces `NG`; otherwise `OK`. Test labels are never used to tune or select thresholds.

## 3. Preprocessing & Scoring

- **Shared geometry**: PIL bicubic resize to `448 x 448` for images; PIL nearest-neighbor resize to `448 x 448` for ground-truth binary masks. Because upstream AnomalyDINO uses short-edge resizing and cropping, the shared square geometry is explicitly documented as a project adaptation (see [part2_geometry_check.md](part2_geometry_check.md)).
- **Part 1 (Template Difference)**: Closest template by `64 x 64` mean absolute RGB difference -> `448 x 448` mean absolute RGB difference -> separable Gaussian smoothing (`sigma = 4`) -> maximum value image score. Historical test feedback informed the choice of max aggregation and disabled alignment/gradient cues; the template comparison is therefore reported as an exploratory baseline, while reference selection and Q95 calibration use normal training images only.
- **Part 2 (Adapted AnomalyDINO)**: Official DINOv2 ViT-S/14 (`dinov2_vits14`), 8-angle reference rotations (unmasked reference patches), official PCA foreground masking on test/calibration images (seeded from image content and rotation, never labels), exact CPU FAISS squared-L2/2 nearest-neighbor distance, top-1% (`10` of `1024`) patch mean for image score, and official bilinear upsampling + `sigma = 4` smoothing for pixel maps.
- **Part 3 (Selective Review)**: Read-only replay of frozen Part 2 scores, calibration statistics, and patch maps; no modification to scores, thresholds, or full-test AUROC (details in [part3_selective.md](part3_selective.md)).

## 4. Per-Image CSV Schema

Each configuration writes a six-column CSV preserving full floating-point precision:

```text
file,label,score,threshold,pred,error
```

- `label`: `0` = normal, `1` = defective.
- `pred`: `0` = OK, `1` = NG.
- `error`: `FP`, `FN`, or empty string.
- Display colormaps never alter raw evaluation scores.

## 5. Metric Aggregation

- **Image-level**: Image AUROC (primary metric) and AP computed on raw unthresholded scores.
- **Pixel-level**: Pixel AUROC computed over all test images, including normal images with all-zero masks, without per-image score rescaling.
- **Tie handling**: Shared `part1_baseline.metrics` assigns mid-ranks / complete tied-score groups and is verified against `scikit-learn`.
- **Macro aggregation**: Within each reference index `s in {0, 1, 2}`, compute the unweighted mean across the six categories; report the mean and sample standard deviation (`ddof = 1`) across the three macro values.
- **Efficiency**: Report serial per-image latency and peak PyTorch GPU memory on the same hardware, explicitly stating input resolution and timing boundaries.
