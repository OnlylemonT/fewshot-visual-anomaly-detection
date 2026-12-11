VisA Industrial Visual Anomaly Detection — Interactive Demo

Overview
--------
This local web application runs AnomalyDINO (DINOv2 ViT-S/14, 4-shot, seed 0, CPU) with single-image selective review on the six VisA categories: candle, capsules, cashew, chewinggum, fryum, and pipe_fryum.

Given an uploaded JPEG/PNG image (or a built-in example), the interface displays:
  1. Image-level anomaly score
  2. Category-specific normal calibration threshold (Q95 over 20 held-out normal images)
  3. Binary OK/NG decision (strict score > threshold => NG)
  4. Single-image review recommendation (Review vs Automatic)
  5. Resized 448x448 input, pixel-level anomaly heatmap, and overlay

Quick Start
-----------
Option A — Standalone Windows x64 package (no Python setup required):
  1. Download the standalone runtime:
     https://github.com/OnlylemonT/fewshot-visual-anomaly-detection/releases/download/v1.0-submission/VisA-Live-Windows-x64.zip
  2. Extract the archive to a writable directory and double-click Start-VisA.cmd.
  3. Wait for the browser to open the local address selected by the launcher.

Option B — Run from source:
  1. Prepare the Python 3.11 environment, pinned third_party clones (AnomalyDINO and dinov2), ViT-S/14 weights, and six-category VisA 1cls data (see docs/reproduction_setup.md and data/README.md).
  2. Launch the server from the repository root:

     python -m anomaly_demo.app \
       --weights "PATH/TO/dinov2_vits14_pretrain.pth" \
       --references config/references.json \
       --data "PATH/TO/VisA_pytorch/1cls" \
       --open

  3. Open http://127.0.0.1:8765/ in a browser. Press Ctrl+C to stop the server.

Important Notes
---------------
- At approximately 0:16 in the course recording, the uploaded candle bad/058.JPG has a real defect. Its score of 0.176853 falls below the 0.182643 threshold, so the model predicts OK. Automatic means the defect passed without human review. The file picker and status line identify the upload. The Examples menu shows a preset that runs only when you click Inspect example.
- First-time inspection for a category builds its 4-shot memory bank (8 rotations per reference) and computes the 20-image normal calibration threshold, which takes tens of seconds on CPU. Subsequent images in the same category complete in under a second.
- Heatmap colors are scaled independently within each displayed image and should not be compared directly across different images.
- Single-image review uses fixed distance widths (OK <= 0.25 IQR, NG <= 0.05 IQR). "Review" recommends human inspection (not a corrected label); "Automatic" means not deferred (not guaranteed correct). The 7.94% leak rate in the report applies to the separate 15% batch-ranking experiment, not this single-image rule.

Rebuilding the Standalone Package (Maintainers)
-----------------------------------------------
The course gallery uses course_gallery/index.html and course_gallery/README.txt at the root of anomaly_demo.zip, alongside the recording, screenshots, and acceptance records. The gallery update reuses the Windows archive identified by runtime-receipt.json.

Use CPython 3.12.14 (Windows x64) with packages pinned in anomaly_demo/windows.lock, pinned third_party clones, VISA_REFERENCES pointing to config/references.json, and VISA_WEIGHTS pointing to dinov2_vits14_pretrain.pth:

  python -m anomaly_demo.build_share PROJECT_ROOT OUT_DIR live

Attribution
-----------
Sample images come from Amazon VisA (Zou et al., SPot-the-Difference, ECCV 2022), licensed under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Displayed images are resized and overlaid with model heatmaps.
