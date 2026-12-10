# Few-Shot Industrial Visual Anomaly Detection

**AIAA 3201 · Project 2 · Yin Ming and Liu Jingyao**

Given a few defect-free reference images, how accurately can a detector identify and locate defects, and which decisions should an inspector review? We compare template differences with frozen DINOv2 patch features on six VisA categories, then evaluate selective review at a fixed workload.

**[Download the complete submission (ZIP)](submission/AIAA3201_Project2_Yin_Ming_Liu_Jingyao.zip?raw=true)** · [Read the final report (PDF)](report/main.pdf) · [Files and checksums](submission/README.md)

## Try the demo

Open `anomaly_demo.zip` in the submission and extract `inspection_demo.mp4` to watch the recording. To inspect your own JPEG or PNG on Windows x64, extract the runtime ZIP, launch `Start-VisA.cmd`, choose a product category and upload the image. The demo shows the image score, OK/NG decision, pixel heatmap and a separate review recommendation. [Demo ZIP only](https://github.com/OnlylemonT/fewshot-visual-anomaly-detection/releases/download/demo-win-2026.11.28.2/anomaly_demo.zip) · [Windows runtime ZIP](https://github.com/OnlylemonT/fewshot-visual-anomaly-detection/releases/download/demo-win-2026.11.28.2/VisA-Live-Windows-x64.zip) · [Run from source](anomaly_demo/README.txt)

## Results

Four-shot AUROC, in percent. Each reference set gives equal weight to the six categories. The table reports the mean and sample standard deviation across three reference sets.

| Detector | Image AUROC | Pixel AUROC |
| --- | ---: | ---: |
| Template difference | 56.11 ± 4.20 | 79.14 ± 0.34 |
| AnomalyDINO with project preprocessing | 96.02 ± 0.22 | 98.56 ± 0.05 |

Historical test feedback influenced the template's aggregation and alignment settings. For DINO we use a shared 448 × 448 input for comparison with the template. The report includes a paired check against upstream short-edge resizing. [Geometry experiment](docs/part2_geometry_check.md)

**Selective review.** At 85.22% automatic coverage, random review leaves 13.32% of all defects in automatic OK decisions. Reviewing cases closest to the threshold reduces that share to **7.94%** at the same workload. This batch result uses the original scores and heatmaps. The single-image demo uses a separate rule that sent 3.36% of inputs to review and left 15.44% of defects in automatic OK decisions. Human decisions were not measured. [Review experiment and ablations](docs/part3_report.md)

![Three four-shot false negatives with input, ground-truth mask, template response, DINO heatmap and local crops](report/figures/difficult_1.jpg)

The first row shows a candle defect that occupies five pixels on the evaluation grid. DINO responds locally, but the image score stays below its calibrated threshold. [Scores and thresholds for all six cases](report/tables/difficult_cases.csv)

## Reproduce the experiments

The detectors require no VisA training. Set up the Python 3.11 CPU or CUDA environment, obtain the pinned ViT-S/14 weights, and prepare the six official VisA `1cls` categories. Then run a one-configuration check from the repository root. [Dependencies and weights](docs/reproduction_setup.md) · [Dataset preparation](data/README.md)

```bash
python scripts/generate_references.py
python scripts/validate_part2_protocol.py
python -m part2_anomalydino --device cpu --categories candle --shots 1 --seeds 0 --results-dir results_part2/smoke
```

The full protocol uses 1/2/4/8-shot × three reference sets × six categories. [Full evaluation commands](docs/reproduce.md) · [Reference filenames](config/references.json) · [Evaluation protocol](docs/contracts.md)

## Repository guide

| Contents | Location |
| --- | --- |
| Submission package layout and builder | [submission/](submission/) |
| Signed PDF, LaTeX, figures and result tables | [report/](report/) |
| Upload interface and inference code | [anomaly_demo/](anomaly_demo/) |
| Required template, adapted AnomalyDINO and selective review | [Part 1](part1_baseline/) · [Part 2](part2_anomalydino/) · [Part 3](part3_selective/) |
| Experimental evidence, reproducibility and development history | [Documentation index · 中文](docs/README.md) |
