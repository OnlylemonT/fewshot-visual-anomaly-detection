VisA Industrial Anomaly Detection — Course Demo Package
AIAA 3201 · Project 2 · Yin Ming and Liu Jingyao

Contents
--------
- index.html            Offline browser gallery embedding the video and all 14 screenshots.
- inspection_demo.mp4   Multi-category live browser recording (5 VisA categories, upload + example flows).
- screenshots/          14 full-resolution inspection screenshots covering all 6 VisA categories (good + bad).
- acceptance-local.json Machine-readable verification log from the English-locale browser run.
- runtime-receipt.json  Pinned standalone Windows x64 runtime identity.

How to View
-----------
1. Extract anomaly_demo.zip and open index.html in any modern browser (or play inspection_demo.mp4 directly).
2. To inspect your own image on Windows x64, download the standalone runtime:
   https://github.com/OnlylemonT/fewshot-visual-anomaly-detection/releases/download/v1.0-submission/VisA-Live-Windows-x64.zip
   Extract the ZIP and double-click Start-VisA.cmd.

At approximately 0:16, the uploaded candle bad/058.JPG has a real defect. Its score
(0.176853) falls below the threshold (0.182643). The model returns OK and the
review rule returns Automatic, so the defect passes without human review.
The file picker and status line show the uploaded image. The Examples menu shows
a preset that runs only when you click Inspect example.

Model & Decision Protocol
-------------------------
- Detector: Adapted AnomalyDINO (frozen DINOv2 ViT-S/14, 4-shot, seed 0, 8 reference rotations, exact CPU FAISS).
- Threshold: Linear 95th percentile (Q95) on 20 held-out normal training images per category (strict score > threshold => NG).
- Single-image review: Fixed distance rule (OK <= 0.25 IQR, NG <= 0.05 IQR). 'Review' recommends human inspection
  and is not counted as a corrected label; 'Automatic' means not deferred and is not guaranteed correct.
  The report's 7.94% leak rate applies to the separate 15% batch-ranking experiment, not this single-image rule.
- Heatmap colors scale independently within each image for display only.

Representative Samples (4-shot / seed 0 / CPU)
----------------------------------------------
| Category | Sample | Score | Q95 Threshold | Decision | Single-Image Review |
| --- | --- | ---: | ---: | :---: | :---: |
| candle | good/0011.JPG | 0.153917 | 0.182643 | OK | Automatic |
| candle | bad/001.JPG | 0.374351 | 0.182643 | NG | Automatic |
| candle | good/0674.JPG | 0.182096 | 0.182643 | OK | Review |
| candle | bad/058.JPG | 0.176853 | 0.182643 | OK | Automatic |
| capsules | good/011.JPG | 0.174255 | 0.174130 | NG | Review |
| capsules | bad/000.JPG | 0.166283 | 0.174130 | OK | Automatic |
| cashew | good/006.JPG | 0.135324 | 0.169632 | OK | Automatic |
| cashew | bad/000.JPG | 0.161330 | 0.169632 | OK | Automatic |
| chewinggum | good/006.JPG | 0.156506 | 0.171735 | OK | Automatic |
| chewinggum | bad/000.JPG | 0.631101 | 0.171735 | NG | Automatic |
| fryum | good/006.JPG | 0.112646 | 0.137765 | OK | Automatic |
| fryum | bad/000.JPG | 0.445036 | 0.137765 | NG | Automatic |
| pipe_fryum | good/006.JPG | 0.214151 | 0.206904 | NG | Automatic |
| pipe_fryum | bad/000.JPG | 0.452719 | 0.206904 | NG | Automatic |

Key Highlighted Cases
---------------------
- candle/bad/001.JPG & chewinggum/bad/000.JPG: Clear defect localization and NG decision.
- candle/good/0674.JPG: Normal image just below threshold -> OK, flagged for human Review.
- capsules/good/011.JPG: Borderline normal false positive -> NG, flagged for human Review.
- candle/bad/058.JPG: Subtle defect scored below threshold -> OK / Automatic (honest missed defect).

Attribution
-----------
Sample images originate from Amazon VisA (Zou et al., SPot-the-Difference, ECCV 2022), CC BY 4.0
(https://creativecommons.org/licenses/by/4.0/), resized and overlaid with model heatmaps.
