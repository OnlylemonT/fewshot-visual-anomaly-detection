# Few-Shot Industrial Visual Anomaly Detection

**AIAA 3201 · Project 2 · Yin Ming and Liu Jingyao**

Given only a handful of defect-free reference images, how accurately can a detector identify and localize industrial defects, and which borderline decisions should an inspector review? On six official Amazon VisA categories, we compare a classical template-difference baseline against a common-protocol adaptation of AnomalyDINO (frozen DINOv2 ViT-S/14 features), then evaluate label-free selective review under fixed inspection budgets.

**[Read the final report (PDF)](report/main.pdf)** · **[Download the course demo](https://github.com/OnlylemonT/fewshot-visual-anomaly-detection/releases/download/v1.0.1-submission/anomaly_demo.zip)** · **[Download the complete submission (ZIP)](https://github.com/OnlylemonT/fewshot-visual-anomaly-detection/releases/download/v1.0.1-submission/AIAA3201_Project2_Yin_Ming_Liu_Jingyao.zip)** · [Canvas files and checksums](submission/README.md)

## Interactive Demo

- Extract the [course demo ZIP](https://github.com/OnlylemonT/fewshot-visual-anomaly-detection/releases/download/v1.0.1-submission/anomaly_demo.zip) and open `index.html` to watch the recording and explore 14 examples across all six VisA categories. At 00:16 the uploaded candle has a small defect. Its score falls below the threshold, and the system passes it as OK without review.
- **Run live on Windows x64 (no Python install required)**: Download and extract [`VisA-Live-Windows-x64.zip`](https://github.com/OnlylemonT/fewshot-visual-anomaly-detection/releases/download/v1.0-submission/VisA-Live-Windows-x64.zip), double-click `Start-VisA.cmd`, select a product category, and upload any JPEG/PNG image (or test a bundled sample). The web UI displays the image anomaly score, normal calibration threshold, OK/NG decision, 448 × 448 pixel heatmap + overlay, and single-image review flag.
- **Run from source**: See [anomaly_demo/README.txt](anomaly_demo/README.txt).

## Key Results

Four-shot AUROC (%) across the six required VisA categories (`candle`, `capsules`, `cashew`, `chewinggum`, `fryum`, `pipe_fryum`). Each reference index averages the six categories equally; values show mean ± sample standard deviation (`ddof = 1`) across the three reference sets.

| Detector | Image AUROC (%) | Pixel AUROC (%) |
| --- | ---: | ---: |
| Template difference (Part 1) | 56.11 ± 4.20 | 79.14 ± 0.34 |
| PatchCore-lite (Optional Part 1b) | 65.69 ± 1.17 | 87.32 ± 0.03 |
| Adapted AnomalyDINO (Part 2) | **96.02 ± 0.22** | **98.56 ± 0.05** |

All detectors share the same 448 × 448 square input geometry, deterministic reference manifest ([config/references.json](config/references.json)), and 20-image normal calibration split per category. Historical test feedback influenced the template baseline's aggregation and alignment defaults, so the template rows represent an exploratory comparison. A controlled paired check comparing square resizing with upstream short-edge resizing is documented in [docs/part2_geometry_check.md](docs/part2_geometry_check.md).

**Selective review (Part 3).** Although four-shot AnomalyDINO achieves 96.02% image AUROC, its normal-only Q95 threshold passes 17.89% of defects as OK. At a target 15% batch review budget (85.22% automatic coverage, 9:1 OK/NG quota), random review leaves 13.32% of defects in automatic OK, whereas ranking by normalized distance to threshold reduces residual leak to **7.94%** (and lowers automatic rejection from 10.59% to 8.83%) without modifying scores, thresholds, or pixel maps. Adding local heatmap contrast raises leak to 8.50% (retained as a negative ablation). The standalone single-image demo uses a separate fixed-width rule (3.36% review rate, 15.44% leak) and does not assume human review corrects every deferred case. See [docs/part3_selective.md](docs/part3_selective.md).

![Three four-shot false negatives with input, ground-truth mask, template response, DINO overlay, and zoomed crops](report/figures/difficult_1.jpg)

Representative four-shot false negatives (`candle/bad/058.JPG`, `capsules/bad/071.JPG`, `cashew/bad/058.JPG`). The first row contains a five-pixel defect on the evaluation grid where DINO responds locally yet the aggregated image score remains below its Q95 threshold. Full values for all six difficult cases: [report/tables/difficult_cases.csv](report/tables/difficult_cases.csv).

## Reproduce the Experiments

No VisA backbone fine-tuning is performed. Set up the pinned Python 3.11 CPU or CUDA environment, download the pinned DINOv2 ViT-S/14 weights, and prepare the six official VisA `1cls` categories ([environment & weights](docs/reproduction_setup.md) · [dataset preparation](data/README.md)), then run a smoke check from the repository root:

```bash
python scripts/generate_references.py
python scripts/validate_part2_protocol.py
python -m part2_anomalydino --device cpu --categories candle --shots 1 --seeds 0 --results-dir results_part2/smoke
```

For full 72-configuration evaluation commands (1/2/4/8-shot × 3 reference sets × 6 categories), unit tests, and audit scripts, see [docs/reproduce.md](docs/reproduce.md) and [docs/contracts.md](docs/contracts.md).

## Repository Guide

| Contents | Location |
| --- | --- |
| Final CVPR report PDF, LaTeX source, figures & tables | [report/](report/) · [build guide](report/README.md) |
| Canvas submission instructions & SHA-256 verification | [submission/](submission/) |
| Interactive web inspection desk & inference engine | [anomaly_demo/](anomaly_demo/) |
| Part 1 (template), Optional Part 1b (PatchCore-lite), Part 2 (DINO), Part 3 (selective review) | [part1_baseline/](part1_baseline/) · [part1b_patchcore/](part1b_patchcore/) · [part2_anomalydino/](part2_anomalydino/) · [part3_selective/](part3_selective/) |
| Frozen reference manifest, Part 3 protocol & pinned requirements | [config/](config/) |
| Technical documentation, audits & benchmarks | [docs/README.md](docs/README.md) |
| Offline unit & protocol tests | [tests/](tests/) |
