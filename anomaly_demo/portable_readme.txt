VisA Inspection Desk — Standalone Windows x64 CPU Runtime

Usage
-----
1. Extract the full archive to a short, writable directory on Windows 10/11 x64 (for example, C:\VisADemo).
2. Double-click Start-VisA.cmd. A local HTTP server starts on http://127.0.0.1:8765/ and opens your browser automatically.
3. Keep the console window open while using the app; close it to stop the server.
4. Select one of the six VisA product categories, then either upload a JPEG/PNG image ("Inspect upload") or pick a bundled sample ("Inspect example").

Configuration & Scope
---------------------
- Model: AnomalyDINO (DINOv2 ViT-S/14, 4-shot, seed 0, CPU exact FAISS).
- Threshold: 95th percentile (Q95) computed on 20 held-out normal training images per category. Strict score > threshold produces NG.
- Single-image review: fixed distance rule (OK <= 0.25 IQR, NG <= 0.05 IQR). "Review" requests human inspection and is not a corrected decision; "Automatic" means not deferred and is not guaranteed correct. The report's 7.94% leak rate belongs to the separate 15% batch-review study, not this single-image demo.
- Heatmap colors are scaled per image for display only; do not compare colors across images.
- Representative edge cases: candle/good/0674.JPG is a normal sample flagged for Review; candle/bad/058.JPG is a true defect scored as OK/Automatic (missed defect).

Self-Contained Runtime
----------------------
This archive bundles CPython, CPU PyTorch, pinned DINOv2 ViT-S/14 weights, project source code, frozen reference manifests, and the minimal VisA reference/calibration/example images needed for offline inspection. No external Python, Git, CUDA, or internet access is required. First inspection of a category builds local feature caches under results_demo/demo_cache (which can be cleared after closing the app). Not supported on macOS, ARM, or mobile devices.

Attribution
-----------
Images: Amazon VisA (Zou et al., SPot-the-Difference, ECCV 2022), CC BY 4.0 (see LICENSE-VisA.txt). Upstream code and licenses for AnomalyDINO and DINOv2 are included under third_party/; pretrained weights originate from Meta; bundled Python package versions and licenses are listed in runtime-packages.json and runtime/Lib/site-packages/*.dist-info.
