# Optional Part 1b: PatchCore-lite Exploratory Baseline

PatchCore-lite is an optional exploratory baseline evaluated under the exact same 72-configuration protocol (`448 x 448` inputs, frozen reference manifest, 20-image normal calibration). It is provided solely for additional context between pixel-space template matching and DINOv2 foundation features; it neither replaces the required template baseline nor serves as the Part 3 improvement.

## Design Boundaries

- **Backbone**: Frozen ImageNet-1K ResNet18 (`layer2`, `56 x 56` feature map on `448 x 448` inputs, 128 channels).
- **Channel slice**: Fixed first 20 channels (`dim=20`), L2-normalized (no PCA, no learned projection).
- **Memory bank & scoring**: All normal reference patches stored without coreset subsampling; exact cosine nearest-neighbor retrieval via CPU FAISS `IndexFlatIP`; distance `1 - max(sim)` bilinearly upsampled, smoothed with `sigma = 4`, and aggregated by maximum image score.
- **Differences from full PatchCore**: Omits multi-layer aggregation, coreset selection, and PatchCore image reweighting; development also involved historical test feedback.

## Three-Method Summary (Macro Mean +/- SD across 3 Reference Sets)

### Image AUROC

| Shot | Template Difference (Required) | PatchCore-lite (Optional) | AnomalyDINO (Required) |
| ---: | ---: | ---: | ---: |
| 1 | 0.5240 +/- 0.0166 | 0.6512 +/- 0.0044 | 0.9426 +/- 0.0095 |
| 2 | 0.5380 +/- 0.0338 | 0.6553 +/- 0.0077 | 0.9509 +/- 0.0048 |
| 4 | 0.5611 +/- 0.0420 | 0.6569 +/- 0.0117 | 0.9602 +/- 0.0022 |
| 8 | 0.6045 +/- 0.0220 | 0.6646 +/- 0.0101 | 0.9641 +/- 0.0062 |

### Pixel AUROC

| Shot | Template Difference (Required) | PatchCore-lite (Optional) | AnomalyDINO (Required) |
| ---: | ---: | ---: | ---: |
| 1 | 0.7884 +/- 0.0093 | 0.8675 +/- 0.0037 | 0.9823 +/- 0.0011 |
| 2 | 0.7931 +/- 0.0058 | 0.8702 +/- 0.0011 | 0.9839 +/- 0.0009 |
| 4 | 0.7914 +/- 0.0034 | 0.8732 +/- 0.0003 | 0.9856 +/- 0.0005 |
| 8 | 0.7919 +/- 0.0046 | 0.8739 +/- 0.0008 | 0.9867 +/- 0.0004 |

### Per-Category 8-Shot AUROC

| Category | Image AUROC (PatchCore-lite) | Pixel AUROC (PatchCore-lite) |
| --- | ---: | ---: |
| candle | 0.7542 +/- 0.0054 | 0.9116 +/- 0.0009 |
| capsules | 0.5681 +/- 0.0098 | 0.7927 +/- 0.0033 |
| cashew | 0.7376 +/- 0.0184 | 0.8270 +/- 0.0010 |
| chewinggum | 0.4949 +/- 0.0760 | 0.8971 +/- 0.0010 |
| fryum | 0.6453 +/- 0.0121 | 0.8848 +/- 0.0009 |
| pipe_fryum | 0.7876 +/- 0.0143 | 0.9300 +/- 0.0013 |

## Threshold Decisions & Timing (`cuda:0` Feature Extraction + CPU FAISS)

| Shot | Test Normal FPR | Test Defect FNR | Feature ms/img | Search+Smooth ms/img | Total ms/img | Peak GPU MiB | Memory Bank MiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.0843 | 0.7911 | 53.4 | 30.2 | 83.5 | 80.2 | 0.24 |
| 2 | 0.0861 | 0.7589 | 53.4 | 36.4 | 89.7 | 54.3 | 0.48 |
| 4 | 0.1280 | 0.7183 | 53.4 | 49.9 | 103.2 | 54.3 | 0.96 |
| 8 | 0.0878 | 0.7461 | 53.4 | 75.6 | 129.0 | 54.3 | 1.91 |

## Visual Comparisons (4-Shot / Seed 0)

Each figure compares Input, Ground Truth, Template Difference, PatchCore-lite, and AnomalyDINO on the six difficult false-negative examples (`candle/bad/058.JPG`, `capsules/bad/071.JPG`, `cashew/bad/058.JPG`, `chewinggum/bad/031.JPG`, `fryum/bad/096.JPG`, `pipe_fryum/bad/064.JPG`), with zoomed crops in the bottom row. Colormaps are scaled per image for display only.

![candle three-method comparison](figures/part1b/candle.jpg)

![capsules three-method comparison](figures/part1b/capsules.jpg)

![cashew three-method comparison](figures/part1b/cashew.jpg)

![chewinggum three-method comparison](figures/part1b/chewinggum.jpg)

![fryum three-method comparison](figures/part1b/fryum.jpg)

![pipe_fryum three-method comparison](figures/part1b/pipe_fryum.jpg)

## Provenance

- Reference manifest SHA-256: `5918de6acb0f0d4849512ce2ce4e0ab46abf72e89804cdbf75321ab377563d53`
- ResNet18 weights SHA-256: `f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec`
- Audited run identity: `1426b9f1d5af6b8f014c28ea13c60faae461dbf3cfe60f4e3f72dbf20f40b107` (72 configs, 11,520 records & patch maps verified).
