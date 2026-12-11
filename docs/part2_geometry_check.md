# AnomalyDINO Input Geometry Paired Check

This controlled check fixes `candle / 4-shot / seed 0` to isolate the difference between the shared `448 x 448` square resize used across Parts 1–3 and upstream AnomalyDINO's aspect-preserving short-edge resize + patch-multiple crop. Main six-category tables retain the shared square geometry.

## Paired Results (`candle / 4-shot / seed 0`, 200 Test Images)

| Input Geometry | Image AUROC | Pixel AUROC | Calibrated Q95 | Normal FPs | Defect FNs | Memory Patches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Project square (`448 x 448`, `32 x 32` grid) | 93.52% | 98.3431% | 0.182643 | 13/100 | 13/100 | 32,768 |
| Upstream short-edge (`490 x 448`, `35 x 32` grid) | 91.64% | 98.7263% | 0.176559 | 16/100 | 14/100 | 35,840 |

On identical reference images (`0023.JPG`, `0025.JPG`, `0028.JPG`, `0029.JPG`) and 200 test images (`1284 x 1168` original size), upstream short-edge resizing lowered image AUROC by `1.88` percentage points while raising pixel AUROC by `0.3831` percentage points, and changed `14/200` OK/NG decisions under each geometry's own normal Q95 threshold. Machine-readable summary: [tables/part2/candle_geometry.json](tables/part2/candle_geometry.json).

![Square vs short-edge comparison on candle bad/058.JPG](figures/part2/geometry_candle_058.jpg)

Both heatmaps share a single raw pixel-score color scale on `candle/bad/058.JPG` (5 marked pixels on the `448 x 448` evaluation grid). Both geometries respond broadly near the small defect yet remain below their respective Q95 thresholds (both are false negatives).

## Verification & Reproduction

Verified independently on CPU (`PyTorch 2.7.1+cpu`, `FAISS 1.7.4`, 4 threads) by recomputing image AUROC via `scikit-learn` and exact tie-aware pixel AUROC across all `54,221` positive and `40,086,579` negative pixels (`max |diff| < 1e-12`).

```bash
python scripts/compare_part2_geometry.py \
  --data-root data/VisA_pytorch/1cls \
  --split data/split_csv/1cls.csv \
  --weights weights/dinov2_vits14_pretrain.pth \
  --out runs/candle_geometry \
  --device cpu --threads 4

python scripts/plot_part2_geometry.py \
  --data-root data/VisA_pytorch/1cls \
  --run runs/candle_geometry \
  --out runs/candle_geometry/geometry_candle_058.jpg
```
