# Part 2: Adapted AnomalyDINO Reproduction

This document records the complete 72-configuration reproduction of AnomalyDINO (`dinov2_vits14`, `448 x 448` shared geometry, `agnostic` preprocessing) under the common project protocol ([contracts.md](contracts.md)).

## Method & Protocol

- Extract 384-D normalized patch features (`32 x 32` grid) using frozen official DINOv2 ViT-S/14 (`commit 7764ea0`).
- Augment each normal reference image with 8 rotations (`8192 * k` memory patches; reference patches unmasked).
- Apply official PCA foreground masking on test and calibration images (seeded deterministically from image content and rotation, never labels); background patch distances are zero.
- Compute exact CPU FAISS squared-L2/2 nearest-neighbor distance per retained patch.
- Aggregate the top `floor(0.01 * 1024) = 10` patch distances for the image score; upsample bilinearly to `448 x 448` and apply `sigma = 4` Gaussian smoothing for the pixel map.
- Because the shared `448 x 448` square resize differs from upstream short-edge resizing and excludes 20 calibration images per category, this reproduction is explicitly noted as a common-protocol adaptation (see [part2_geometry_check.md](part2_geometry_check.md)).

## Comparison Against Part 1 (Macro Mean +/- SD across 3 Reference Sets)

| Shot | Part 1 Image AUROC | DINO Image AUROC | Part 1 Pixel AUROC | DINO Pixel AUROC |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.5240 +/- 0.0166 | 0.9426 +/- 0.0095 | 0.7884 +/- 0.0093 | 0.9823 +/- 0.0011 |
| 2 | 0.5380 +/- 0.0338 | 0.9509 +/- 0.0048 | 0.7931 +/- 0.0058 | 0.9839 +/- 0.0009 |
| 4 | 0.5611 +/- 0.0420 | 0.9602 +/- 0.0022 | 0.7914 +/- 0.0034 | 0.9856 +/- 0.0005 |
| 8 | 0.6045 +/- 0.0220 | 0.9641 +/- 0.0062 | 0.7919 +/- 0.0046 | 0.9867 +/- 0.0004 |

### Operating Error Rates at Calibrated Q95 Thresholds

| Shot | DINO Normal FPR | DINO Defect FNR |
| ---: | ---: | ---: |
| 1 | 0.0987 | 0.2406 |
| 2 | 0.1276 | 0.1856 |
| 4 | 0.1059 | 0.1789 |
| 8 | 0.1206 | 0.1489 |

Despite strong ranking performance (`96.02%` 4-shot image AUROC), the normal-only Q95 threshold misses `17.89%` of defective images at 4 shots—directly motivating Part 3 selective review.

## Per-Category Results (Mean +/- Sample SD across 3 Reference Sets)

### Image AUROC

| Category | 1-shot | 2-shot | 4-shot | 8-shot |
| --- | ---: | ---: | ---: | ---: |
| candle | 0.9223 +/- 0.0205 | 0.9391 +/- 0.0112 | 0.9447 +/- 0.0105 | 0.9472 +/- 0.0028 |
| capsules | 0.9608 +/- 0.0100 | 0.9629 +/- 0.0092 | 0.9701 +/- 0.0058 | 0.9721 +/- 0.0086 |
| cashew | 0.9203 +/- 0.0057 | 0.9353 +/- 0.0070 | 0.9327 +/- 0.0221 | 0.9498 +/- 0.0071 |
| chewinggum | 0.9803 +/- 0.0079 | 0.9844 +/- 0.0029 | 0.9845 +/- 0.0063 | 0.9867 +/- 0.0040 |
| fryum | 0.9488 +/- 0.0180 | 0.9577 +/- 0.0039 | 0.9665 +/- 0.0033 | 0.9703 +/- 0.0040 |
| pipe_fryum | 0.9233 +/- 0.0280 | 0.9261 +/- 0.0231 | 0.9625 +/- 0.0181 | 0.9582 +/- 0.0281 |
| **MACRO** | **0.9426 +/- 0.0095** | **0.9509 +/- 0.0048** | **0.9602 +/- 0.0022** | **0.9641 +/- 0.0062** |

### Pixel AUROC

| Category | 1-shot | 2-shot | 4-shot | 8-shot |
| --- | ---: | ---: | ---: | ---: |
| candle | 0.9814 +/- 0.0003 | 0.9826 +/- 0.0007 | 0.9842 +/- 0.0006 | 0.9848 +/- 0.0002 |
| capsules | 0.9747 +/- 0.0033 | 0.9768 +/- 0.0030 | 0.9803 +/- 0.0017 | 0.9819 +/- 0.0018 |
| cashew | 0.9907 +/- 0.0009 | 0.9931 +/- 0.0009 | 0.9940 +/- 0.0005 | 0.9946 +/- 0.0002 |
| chewinggum | 0.9953 +/- 0.0001 | 0.9954 +/- 0.0003 | 0.9955 +/- 0.0001 | 0.9955 +/- 0.0002 |
| fryum | 0.9609 +/- 0.0028 | 0.9646 +/- 0.0027 | 0.9678 +/- 0.0022 | 0.9708 +/- 0.0006 |
| pipe_fryum | 0.9909 +/- 0.0005 | 0.9910 +/- 0.0009 | 0.9921 +/- 0.0002 | 0.9927 +/- 0.0002 |
| **MACRO** | **0.9823 +/- 0.0011** | **0.9839 +/- 0.0009** | **0.9856 +/- 0.0005** | **0.9867 +/- 0.0004** |

### Image AP

| Category | 1-shot | 2-shot | 4-shot | 8-shot |
| --- | ---: | ---: | ---: | ---: |
| candle | 0.9237 +/- 0.0226 | 0.9388 +/- 0.0114 | 0.9460 +/- 0.0095 | 0.9501 +/- 0.0026 |
| capsules | 0.9771 +/- 0.0054 | 0.9794 +/- 0.0051 | 0.9829 +/- 0.0032 | 0.9842 +/- 0.0043 |
| cashew | 0.9609 +/- 0.0054 | 0.9692 +/- 0.0044 | 0.9677 +/- 0.0105 | 0.9765 +/- 0.0033 |
| chewinggum | 0.9913 +/- 0.0032 | 0.9929 +/- 0.0012 | 0.9931 +/- 0.0026 | 0.9940 +/- 0.0019 |
| fryum | 0.9775 +/- 0.0080 | 0.9819 +/- 0.0021 | 0.9855 +/- 0.0009 | 0.9871 +/- 0.0015 |
| pipe_fryum | 0.9589 +/- 0.0186 | 0.9616 +/- 0.0136 | 0.9809 +/- 0.0095 | 0.9776 +/- 0.0158 |
| **MACRO** | **0.9649 +/- 0.0077** | **0.9706 +/- 0.0037** | **0.9760 +/- 0.0016** | **0.9783 +/- 0.0033** |

## Difficult False-Negative Cases (4-Shot / Seed 0)

One actual threshold-adjacent false negative per category (all six masks are fully retained by the upsampled PCA foreground):

| Category | File | Error | DINO Score | Q95 Threshold |
| --- | --- | :---: | ---: | ---: |
| candle | `bad/058.JPG` | FN | 0.17685 | 0.18264 |
| capsules | `bad/071.JPG` | FN | 0.17412 | 0.17413 |
| cashew | `bad/058.JPG` | FN | 0.16956 | 0.16963 |
| chewinggum | `bad/031.JPG` | FN | 0.16784 | 0.17173 |
| fryum | `bad/096.JPG` | FN | 0.13452 | 0.13777 |
| pipe_fryum | `bad/064.JPG` | FN | 0.20622 | 0.20691 |

![candle difficult case](figures/part2/candle.jpg)

![capsules difficult case](figures/part2/capsules.jpg)

![cashew difficult case](figures/part2/cashew.jpg)

![chewinggum difficult case](figures/part2/chewinggum.jpg)

![fryum difficult case](figures/part2/fryum.jpg)

![pipe_fryum difficult case](figures/part2/pipe_fryum.jpg)

## CPU vs. GPU Cross-Check & Provenance

Independent full 72-configuration runs on CPU and RTX 4060 GPU (11,520 records each) agreed on **all OK/NG decisions (0 disagreements)**:
- Max absolute image score difference: `3.69548798e-06`
- Max single-config metric differences: image AUROC `0.0001`, pixel AUROC `5.68e-08`, image AP `1.24e-04`
- Pinned AnomalyDINO commit: `b9d1c2648e3a5247437d4d953d907a8f3d994457`; DINOv2 commit: `7764ea0f912e53c92e82eb78a2a1631e92725fc8`
- Weights SHA-256: `b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9`
- GPU run ID: `366923315c22a87e0a65d502f4b28cdb2af85fc0618ba57165ecec59020c612e`

See [experiment_audit.md](experiment_audit.md) for clean serial CPU/GPU end-to-end inference timing.
