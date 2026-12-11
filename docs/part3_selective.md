# Part 3: Selective Review on Frozen AnomalyDINO Scores

Part 3 addresses the concrete failure mode observed in Part 2: although 4-shot AnomalyDINO achieves `96.02%` image AUROC, its normal-only Q95 threshold still passes `17.89%` of defective products as OK. Rather than altering the frozen backbone, scores, pixel maps, or Q95 thresholds, we implement a label-free selective review policy (Direction F) under explicit review budgets and evaluate it against matched-budget random controls and a paired local-heatmap ablation.

## 1. Frozen Protocol ([config/part3_protocol.json](../config/part3_protocol.json))

- **Strict label isolation**: Review selection receives only opaque SHA-256 IDs, raw anomaly scores, normal calibration statistics, and optional local heatmap contrast. All deferred review lists are written and hashed *before* joining ground-truth labels for evaluation.
- **Distance ranking**: With calibration IQR `u` (falling back to population SD if zero), define normalized threshold distance `d(x) = |s(x) - t| / u`. Each original decision side (OK and NG) is sorted by ascending `d(x)` with deterministic hashed-ID tie-breaking.
- **Per-configuration review budgets**: Target budgets `b in {10%, 15%}`, starting at `K = floor(b * N)` per `(category, shot, seed)` batch. Main **9:1 allocation** reserves `K_NG = floor(0.1 * K + 0.5)` slots for original NG and `K_OK = K - K_NG` for original OK; **10:0 control** assigns all `K` slots to original OK. `K` is decreased until every compared method satisfies its quotas with zero cross-side refill.
- **Matched random control**: Uniform within-side permutation (`100` fixed seeds `0..99`) under identical `(K_OK, K_NG)` quotas, cross-checked against the exact analytical expectation `E[FN_A] = FN_0 * (1 - K_OK / N_OK)`.
- **Paired local heatmap ablation**: For each foreground patch with at least 3 foreground neighbors in a `3 x 3` window, compute center minus mean neighbor distance; let `c(x)` be the max contrast, calibrated by normal median `m` and IQR `r` to `g(x) = clip((c(x) - m) / (2r), 0, 1)`, modifying only OK-side distance to `d(x) / (1 + g(x))`.
- **Single-image online rule (demo)**: Defers a single image when `d(x) <= 0.25` (OK) or `d(x) <= 0.05` (NG). Evaluated separately from the 15% batch budget.
- **Metric definitions**: Coverage = `|A| / N`; Total leak = `FN_A / N_+`; Auto rejection = `FP_A / N_-`; Selective risk = `(FN_A + FP_A) / |A|`. Deferred cases are **never** counted as corrected human decisions.

## 2. Four-Shot Matched-Budget Comparison (%)

Mean +/- sample SD across the three reference sets. All review policies use identical actual `K` per configuration.

| Policy | Target Budget | Auto Coverage | Total Leak | Auto Reject | Selective Risk |
| --- | ---: | ---: | ---: | ---: | ---: |
| No review | 0% | 100.00 +/- 0.00 | 17.89 +/- 2.18 | 10.59 +/- 2.85 | 15.23 +/- 1.75 |
| Random 9:1 | 10% | 90.00 +/- 0.00 | 14.90 +/- 1.98 | 10.39 +/- 2.79 | 14.73 +/- 1.71 |
| **Random 9:1** | **15%** | **85.22 +/- 0.00** | **13.32 +/- 1.91** | **10.36 +/- 2.78** | **14.37 +/- 1.71** |
| Distance 9:1 | 10% | 90.00 +/- 0.00 | 10.67 +/- 2.25 | 8.89 +/- 2.59 | 11.16 +/- 1.67 |
| **Distance 9:1** | **15%** | **85.22 +/- 0.00** | **7.94 +/- 2.06** | **8.83 +/- 2.59** | **9.75 +/- 1.37** |
| Distance 10:0 | 10% | 90.00 +/- 0.00 | 10.06 +/- 2.17 | 10.59 +/- 2.85 | 11.43 +/- 1.74 |
| Distance 10:0 | 15% | 85.22 +/- 0.00 | 7.44 +/- 2.34 | 10.59 +/- 2.85 | 10.13 +/- 1.65 |
| Heat 9:1 | 10% | 90.00 +/- 0.00 | 10.72 +/- 2.10 | 8.89 +/- 2.59 | 11.18 +/- 1.55 |
| Heat 9:1 | 15% | 85.22 +/- 0.00 | 8.50 +/- 2.13 | 8.83 +/- 2.59 | 10.12 +/- 1.47 |
| Heat 10:0 | 10% | 90.00 +/- 0.00 | 10.06 +/- 1.93 | 10.59 +/- 2.85 | 11.40 +/- 1.55 |
| Heat 10:0 | 15% | 85.22 +/- 0.00 | 7.67 +/- 2.13 | 10.59 +/- 2.85 | 10.26 +/- 1.62 |

- Exact analytical random expectation at 4-shot / 15%: `13.29 +/- 1.89%` (matching the 100-draw Monte Carlo estimate `13.32 +/- 1.91%`).
- Conditional automatic-subset FNR / FPR for Distance 9:1 (15%): `9.82% / 12.92%` (using retained automatic defects/normals as denominators; distinct from total-population rates above).

![4-shot comparison](figures/part3/4shot_comparison.png)

## 3. All-Shot Leak & Per-Category Breakdown (15% Target, 9:1)

| Shot | Original Leak | Distance 9:1 | Random 9:1 | Heat 9:1 | Image AUROC (Unchanged) | Pixel AUROC (Unchanged) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 24.06 +/- 2.87 | 12.89 +/- 2.28 | 18.42 +/- 2.34 | 13.28 +/- 2.24 | 94.26 +/- 0.95 | 98.23 +/- 0.11 |
| 2 | 18.56 +/- 2.41 | 8.56 +/- 1.99 | 13.73 +/- 2.03 | 8.83 +/- 1.80 | 95.09 +/- 0.48 | 98.39 +/- 0.09 |
| 4 | 17.89 +/- 2.18 | 7.94 +/- 2.06 | 13.32 +/- 1.91 | 8.50 +/- 2.13 | 96.02 +/- 0.22 | 98.56 +/- 0.05 |
| 8 | 14.89 +/- 2.53 | 6.28 +/- 0.54 | 10.96 +/- 1.80 | 6.39 +/- 0.51 | 96.41 +/- 0.62 | 98.67 +/- 0.04 |

Four-shot per-category total leak (%, target 15%):

| Category | Original | Distance 9:1 | Random 9:1 | Heat 9:1 |
| --- | ---: | ---: | ---: | ---: |
| candle | 11.67 +/- 5.13 | 3.67 +/- 2.31 | 8.47 +/- 3.98 | 5.67 +/- 3.21 |
| capsules | 36.00 +/- 5.20 | 16.67 +/- 3.79 | 27.95 +/- 4.62 | 17.00 +/- 4.36 |
| cashew | 42.00 +/- 9.64 | 23.33 +/- 9.87 | 32.88 +/- 8.48 | 24.67 +/- 9.45 |
| chewinggum | 4.33 +/- 1.53 | 1.00 +/- 1.00 | 2.59 +/- 1.05 | 1.00 +/- 1.00 |
| fryum | 9.33 +/- 2.52 | 3.00 +/- 1.00 | 6.00 +/- 1.95 | 2.67 +/- 1.15 |
| pipe_fryum | 4.00 +/- 3.46 | 0.00 +/- 0.00 | 2.03 +/- 1.76 | 0.00 +/- 0.00 |

Full CSV tables: [macro_summary.csv](tables/part3/macro_summary.csv) · [per_class_4shot.csv](tables/part3/per_class_4shot.csv) · [per_class_allshots.csv](tables/part3/per_class_allshots.csv) · [risk_area_summary.csv](tables/part3/risk_area_summary.csv) · [heat_swaps_summary.csv](tables/part3/heat_swaps_summary.csv).

## 4. Risk-Coverage & FNR@FPR <= 5% Diagnostics

Integrated over the common achievable coverage interval `[85.33%, 100%]` per configuration via linear trapezoids, then macro-averaged:

| 4-Shot Policy | Normalized Local Risk Area (lower is better) | Full-Test FNR@FPR <= 5% | Auto-Subset FNR@FPR <= 5% (15%) |
| --- | ---: | ---: | ---: |
| Distance 9:1 | 12.30 +/- 1.61% | 17.17 +/- 2.91% | 16.95 +/- 3.00% |
| Distance 10:0 | 12.39 +/- 1.62% | 17.17 +/- 2.91% | 17.42 +/- 2.21% |
| Random 9:1 | 14.83 +/- 1.72% | 17.17 +/- 2.91% | 19.75 +/- 2.04% |
| Heat 9:1 | 12.32 +/- 1.58% | 17.17 +/- 2.91% | 17.05 +/- 2.47% |
| Heat 10:0 | 12.43 +/- 1.60% | 17.17 +/- 2.91% | 17.44 +/- 2.24% |

![Risk-coverage curves](figures/part3/risk_coverage_4shot.png)

## 5. Negative Heatmap Ablation & Single-Image Online Mode

- **Heatmap ablation (negative result retained)**: Adding local patch contrast raises 4-shot 9:1 leak from `7.94%` to `8.50%`. Across 4-shot configurations, `11` defective evaluation instances enter 9:1 review sets while `21` are displaced (net `-10` defects reviewed, with identical quotas and NG lists). Strong normal-texture or boundary contrast can displace genuinely threshold-adjacent defects; parameters were retained frozen without retuning.
- **Single-image online rule (4-shot)**: `Online distance` defers `3.36%` of inputs with `15.44 +/- 1.64%` leak and `9.67 +/- 2.35%` rejection; `Online heat` defers `4.63%` with `14.22 +/- 1.54%` leak and `9.67 +/- 2.35%` rejection.

![Heatmap ablation](figures/part3/heat_ablation_4shot.png)

![Representative reviewed examples](figures/part3/review_examples.png)

## 6. Incremental Overhead & Provenance

- Incremental CPU overhead (excluding image I/O and backbone extraction): local peak `0.144 ms/image`; batch distance ranking `1.43 us/image`; single-image rule `5.36 us` (distance) / `91.34 us` (heat).
- Frozen protocol SHA-256: `8de17b619cdbb360c2659e3cbf6da103aee933b39f85532d9c49e0b74fb0120a`.
- Max score replay difference from saved Part 2 patch maps: `1.192e-07` (`< 2e-7` tolerance).
- Audited across all 72 configurations, 11,520 source records, 14,400 random-draw rows, and 792 independent count/ROC replay rows.
