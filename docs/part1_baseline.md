# Part 1: Template Difference Baseline

This document summarizes the required classical normality baseline evaluated across all 72 configurations (6 categories x 4 shots x 3 reference sets).

## Method & Protocol

- Select 1/2/4/8 defect-free reference images per category from the frozen manifest [config/references.json](../config/references.json).
- Resize all inputs via PIL bicubic to `448 x 448` and ground-truth masks via PIL nearest-neighbor.
- For each test image, choose the closest template by mean absolute RGB difference on `64 x 64` downsampled copies, compute the `448 x 448` mean absolute RGB residual map, apply separable Gaussian smoothing (`sigma = 4`), and take the maximum smoothed value as the image anomaly score.
- Reserve the first 20 sorted normal training files per category solely for Q95 threshold calibration (excluded from all templates).
- ECC translation alignment and gradient cues are implemented in `part1_baseline/` but disabled in the reported configuration. Because earlier test feedback influenced the choice of maximum aggregation and leaving alignment disabled, the template comparison is explicitly reported as an exploratory baseline; reference selection and Q95 thresholds use normal training images only.

## Quantitative Results

Mean +/- sample standard deviation (`ddof = 1`) across the three reference sets. `MACRO` averages the six categories within each reference index before computing mean and standard deviation.

### Image AUROC

| Category | 1-shot | 2-shot | 4-shot | 8-shot |
| --- | ---: | ---: | ---: | ---: |
| candle | 0.5154 +/- 0.0285 | 0.5664 +/- 0.1496 | 0.5803 +/- 0.1389 | 0.6987 +/- 0.0561 |
| capsules | 0.4685 +/- 0.0056 | 0.5100 +/- 0.0442 | 0.5492 +/- 0.0607 | 0.5874 +/- 0.0314 |
| cashew | 0.4983 +/- 0.1275 | 0.5123 +/- 0.0909 | 0.5353 +/- 0.0256 | 0.5440 +/- 0.0589 |
| chewinggum | 0.5181 +/- 0.0095 | 0.5238 +/- 0.0737 | 0.5290 +/- 0.0694 | 0.5786 +/- 0.0490 |
| fryum | 0.6025 +/- 0.0450 | 0.5912 +/- 0.0428 | 0.6693 +/- 0.0343 | 0.6984 +/- 0.0578 |
| pipe_fryum | 0.5412 +/- 0.0278 | 0.5241 +/- 0.0470 | 0.5035 +/- 0.0400 | 0.5201 +/- 0.0540 |
| **MACRO** | **0.5240 +/- 0.0166** | **0.5380 +/- 0.0338** | **0.5611 +/- 0.0420** | **0.6045 +/- 0.0220** |

### Pixel AUROC

| Category | 1-shot | 2-shot | 4-shot | 8-shot |
| --- | ---: | ---: | ---: | ---: |
| candle | 0.7724 +/- 0.0087 | 0.7806 +/- 0.0181 | 0.8005 +/- 0.0104 | 0.8075 +/- 0.0047 |
| capsules | 0.7365 +/- 0.0170 | 0.7573 +/- 0.0065 | 0.7669 +/- 0.0105 | 0.7679 +/- 0.0049 |
| cashew | 0.7828 +/- 0.0165 | 0.7940 +/- 0.0249 | 0.7812 +/- 0.0267 | 0.7663 +/- 0.0150 |
| chewinggum | 0.6295 +/- 0.0388 | 0.6096 +/- 0.0322 | 0.5786 +/- 0.0129 | 0.5855 +/- 0.0092 |
| fryum | 0.8557 +/- 0.0109 | 0.8573 +/- 0.0053 | 0.8601 +/- 0.0041 | 0.8631 +/- 0.0105 |
| pipe_fryum | 0.9534 +/- 0.0071 | 0.9599 +/- 0.0017 | 0.9613 +/- 0.0029 | 0.9613 +/- 0.0039 |
| **MACRO** | **0.7884 +/- 0.0093** | **0.7931 +/- 0.0058** | **0.7914 +/- 0.0034** | **0.7919 +/- 0.0046** |

## Failure Analysis (4-shot / seed 0)

Because template residuals compare aligned pixel positions directly, pose shifts, background variations, and illumination differences produce large boundary responses that frequently overwhelm subtle surface defects. Below are the 21 extreme FP/FN cases (up to two highest-scoring FPs and two lowest-scoring FNs per category) extracted from the audited 4-shot / seed 0 CSVs:

| Category | File | Error | Raw Score | Q95 Threshold |
| --- | --- | :---: | ---: | ---: |
| candle | `bad/021.JPG` | FN | 70.244133 | 176.277293 |
| candle | `bad/017.JPG` | FN | 79.386078 | 176.277293 |
| capsules | `good/237.JPG` | FP | 146.083405 | 139.407410 |
| capsules | `good/488.JPG` | FP | 144.081726 | 139.407410 |
| capsules | `bad/018.JPG` | FN | 103.130135 | 139.407410 |
| capsules | `bad/024.JPG` | FN | 103.322357 | 139.407410 |
| cashew | `good/398.JPG` | FP | 165.079651 | 160.544860 |
| cashew | `good/260.JPG` | FP | 162.794556 | 160.544860 |
| cashew | `bad/062.JPG` | FN | 71.116554 | 160.544860 |
| cashew | `bad/084.JPG` | FN | 76.466850 | 160.544860 |
| chewinggum | `good/148.JPG` | FP | 212.029053 | 211.714765 |
| chewinggum | `bad/066.JPG` | FN | 98.764336 | 211.714765 |
| chewinggum | `bad/030.JPG` | FN | 112.600327 | 211.714765 |
| fryum | `good/484.JPG` | FP | 183.216644 | 173.278054 |
| fryum | `good/460.JPG` | FP | 180.171600 | 173.278054 |
| fryum | `bad/009.JPG` | FN | 86.433342 | 173.278054 |
| fryum | `bad/060.JPG` | FN | 98.181908 | 173.278054 |
| pipe_fryum | `good/484.JPG` | FP | 156.028244 | 150.571467 |
| pipe_fryum | `good/272.JPG` | FP | 154.699463 | 150.571467 |
| pipe_fryum | `bad/054.JPG` | FN | 69.509918 | 150.571467 |
| pipe_fryum | `bad/047.JPG` | FN | 70.640388 | 150.571467 |

Visual comparisons alongside PatchCore-lite and AnomalyDINO are provided in [part1b_patchcore.md](part1b_patchcore.md) and in the CVPR report ([report/main.pdf](../report/main.pdf)).
