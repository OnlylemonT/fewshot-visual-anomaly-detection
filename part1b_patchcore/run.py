"""PatchCore-lite baseline.

A classical normality-modeling baseline: frozen ImageNet CNN patch features from
the few reference images form a memory bank, and each test patch is scored by
its nearest normal neighbor (PatchCore, Roth et al. CVPR 2022, simplified).
Reuses the shared reference selection, calibration, metrics and CSV protocol.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import time

import cv2
import numpy as np
from PIL import Image
import torch
import torchvision
from torchvision import transforms

from part1_baseline.config import (
    N_CALIBRATION,
    PIXEL_EVAL_SIZE,
    PROJECT_ROOT,
    SEEDS,
    SHOTS,
    THRESHOLD_PERCENTILE,
)
from part1_baseline.dataset import category_paths, list_sorted_files, select_reference_files
from part1_baseline.metrics import aggregate_score, average_precision_score, roc_auc_score
from part1_baseline.preprocess import gaussian_smooth

WEIGHTS = {
    "resnet18": torchvision.models.ResNet18_Weights.IMAGENET1K_V1,
    "resnet34": torchvision.models.ResNet34_Weights.IMAGENET1K_V1,
    "resnet50": torchvision.models.ResNet50_Weights.IMAGENET1K_V1,
}


class Extractor:
    """Frozen ImageNet CNN that returns L2-normalized patch features."""

    def __init__(self, backbone: str, layer: str, cache_dir: str, device: str = "cpu",
                 resolution: int = 224):
        weights = WEIGHTS[backbone]
        model = getattr(torchvision.models, backbone)(weights=weights)
        model.eval().requires_grad_(False).to(device)
        self.resolution = resolution
        self._out = None

        def hook(_m, _i, out):
            self._out = out

        getattr(model, layer).register_forward_hook(hook)
        self.model = model
        self.device = device
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)
        self.transform = transforms.Compose([
            transforms.Resize(
                (resolution, resolution),
                interpolation=transforms.InterpolationMode.BICUBIC,
                antialias=True,
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def extract(self, path: str) -> tuple[np.ndarray, int, int]:
        key = hashlib.md5(os.path.abspath(path).encode("utf-8")).hexdigest()
        cache_path = os.path.join(self.cache_dir, key + ".npz")
        if os.path.exists(cache_path):
            data = np.load(cache_path)
            return data["feats"], int(data["H"]), int(data["W"])

        img = Image.open(path).convert("RGB")
        tensor = self.transform(img).unsqueeze(0).to(self.device)
        self._out = None
        with torch.no_grad():
            self.model(tensor)
        feats = self._out.squeeze(0).permute(1, 2, 0).cpu().numpy().astype(np.float32)
        H, W, C = feats.shape
        flat = feats.reshape(-1, C)
        flat = flat / (np.linalg.norm(flat, axis=1, keepdims=True) + 1e-12)
        np.savez_compressed(cache_path, feats=flat.astype(np.float32), H=np.int64(H), W=np.int64(W))
        return flat, H, W


class PatchCoreBaseline:
    def __init__(self, extractor: Extractor, reference_paths: list[str], sigma: float = 4.0,
                 upsample: str = "bilinear", dim: int = 0):
        self.extractor = extractor
        self.sigma = sigma
        self.upsample = upsample
        self.dim = dim
        feats = [extractor.extract(p)[0] for p in reference_paths]
        self.bank = np.concatenate(feats, axis=0)
        if dim > 0:
            self.bank = self.bank[:, :dim]
        self.bank = self.bank / (np.linalg.norm(self.bank, axis=1, keepdims=True) + 1e-12)
        self.bank = self.bank.astype(np.float32)

    def score(self, path: str) -> tuple[float, np.ndarray]:
        feats, H, W = self.extractor.extract(path)
        if self.dim > 0:
            feats = feats[:, :self.dim]
        feats = feats / (np.linalg.norm(feats, axis=1, keepdims=True) + 1e-12)
        sim = feats @ self.bank.T
        dist = (1.0 - sim.max(axis=1)).reshape(H, W).astype(np.float32)
        interp = cv2.INTER_NEAREST if self.upsample == "nearest" else cv2.INTER_LINEAR
        dist448 = cv2.resize(dist, (PIXEL_EVAL_SIZE, PIXEL_EVAL_SIZE),
                             interpolation=interp)
        smooth = gaussian_smooth(dist448, sigma=self.sigma)
        score = aggregate_score(smooth, "max")
        return score, smooth


def evaluate_config(extractor, data_root, category, shot, seed, ref_files,
                    calibration_files, results_dir, tag, sigma, upsample, dim):
    paths = category_paths(data_root, category)
    baseline = PatchCoreBaseline(
        extractor, [os.path.join(paths["train_good"], f) for f in ref_files],
        sigma=sigma, upsample=upsample, dim=dim,
    )

    cal_scores = [baseline.score(os.path.join(paths["train_good"], f))[0] for f in calibration_files]
    threshold = float(np.percentile(cal_scores, THRESHOLD_PERCENTILE))

    records = []
    pixel_scores = []
    pixel_labels = []

    def process(folder, label, mask_folder=None):
        for f in list_sorted_files(folder):
            img_path = os.path.join(folder, f)
            score, smooth = baseline.score(img_path)
            records.append((f, label, score))
            pixel_scores.append(smooth.ravel())
            if mask_folder is not None:
                mask_name = os.path.splitext(f)[0] + ".png"
                mask = np.asarray(Image.open(os.path.join(mask_folder, mask_name)).convert("L"))
                mask448 = cv2.resize(mask, (PIXEL_EVAL_SIZE, PIXEL_EVAL_SIZE),
                                     interpolation=cv2.INTER_NEAREST) > 0
                pixel_labels.append(mask448.astype(np.uint8).ravel())
            else:
                pixel_labels.append(np.zeros((PIXEL_EVAL_SIZE, PIXEL_EVAL_SIZE), dtype=np.uint8).ravel())

    process(paths["test_good"], 0)
    process(paths["test_bad"], 1, mask_folder=paths["mask_bad"])

    labels = np.array([r[1] for r in records], dtype=np.uint8)
    scores = np.array([r[2] for r in records], dtype=np.float64)
    preds = (scores > threshold).astype(np.uint8)

    if results_dir is not None:
        os.makedirs(results_dir, exist_ok=True)
        csv_path = os.path.join(results_dir, f"{category}_shot{shot}_seed{seed}_scores_{tag}.csv")
        with open(csv_path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["file", "label", "score", "threshold", "pred", "error"])
            for r, s, p in zip(records, scores, preds):
                err = "FP" if (r[1] == 0 and p == 1) else ("FN" if (r[1] == 1 and p == 0) else "")
                writer.writerow([r[0], r[1], f"{s:.6f}", f"{threshold:.6f}", p, err])

    image_auroc = roc_auc_score(labels, scores)
    image_ap = average_precision_score(labels, scores)
    pixel_auroc = roc_auc_score(np.concatenate(pixel_labels), np.concatenate(pixel_scores))
    good_scores = scores[labels == 0]
    fpr = float(np.mean(good_scores > threshold)) if good_scores.size else float("nan")
    return {
        "threshold": threshold,
        "image_auroc": image_auroc,
        "image_ap": image_ap,
        "pixel_auroc": pixel_auroc,
        "ok_ng_fpr_on_good": fpr,
        "n_test_images": int(len(records)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Part 1b PatchCore-lite baseline")
    parser.add_argument("--backbone", default="resnet18", choices=list(WEIGHTS))
    parser.add_argument("--layer", default="layer2", choices=["layer1", "layer2", "layer3"])
    parser.add_argument("--resolution", type=int, default=224)
    parser.add_argument("--sigma", type=float, default=4.0)
    parser.add_argument("--upsample", default="bilinear", choices=["bilinear", "nearest"])
    parser.add_argument("--dim", type=int, default=20, help="Truncate feature channels (0 = full)")
    parser.add_argument("--data-root", default=os.path.join(PROJECT_ROOT, "data", "VisA_pytorch", "1cls"))
    parser.add_argument("--categories", nargs="+", default=None)
    parser.add_argument("--shots", nargs="+", type=int, default=SHOTS)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--results-dir", default=os.path.join(PROJECT_ROOT, "results_part1b"))
    parser.add_argument("--tag", default="v1")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    categories = args.categories or sorted(
        {d for d in os.listdir(args.data_root)
         if os.path.isdir(os.path.join(args.data_root, d)) and d in [
             "candle", "capsules", "cashew", "chewinggum", "fryum", "pipe_fryum"]}
    )
    cache_dir = os.path.join(args.results_dir, "features",
                             f"{args.backbone}_{args.layer}_{args.resolution}")
    extractor = Extractor(args.backbone, args.layer, cache_dir, args.device,
                          resolution=args.resolution)

    os.makedirs(args.results_dir, exist_ok=True)
    summary = []
    for category in categories:
        paths = category_paths(args.data_root, category)
        train_files = list_sorted_files(paths["train_good"])
        calibration_files = train_files[:N_CALIBRATION]
        print(f"[run] {category}  train_good={len(train_files)}")
        for shot in args.shots:
            for seed in args.seeds:
                ref_files = select_reference_files(train_files, shot, seed)
                t0 = time.time()
                metrics = evaluate_config(
                    extractor, args.data_root, category, shot, seed, ref_files,
                    calibration_files, args.results_dir, args.tag, args.sigma, args.upsample, args.dim,
                )
                dt = time.time() - t0
                metrics.update(category=category, shot=shot, seed=seed,
                               wall_seconds=round(dt, 2), backbone=args.backbone,
                               layer=args.layer, resolution=args.resolution,
                               sigma=args.sigma, upsample=args.upsample, dim=args.dim,
                               reference_files=ref_files)
                summary.append(metrics)
                print(f"  shot={shot} seed={seed}  imgAUROC={metrics['image_auroc']:.4f}  "
                      f"pxAUROC={metrics['pixel_auroc']:.4f}  AP={metrics['image_ap']:.4f}  "
                      f"thr={metrics['threshold']:.3f}  ({dt:.1f}s)")
                with open(os.path.join(args.results_dir, f"{category}_shot{shot}_seed{seed}_{args.tag}.json"),
                          "w", encoding="utf-8") as fh:
                    json.dump(metrics, fh, indent=2, ensure_ascii=False)
    with open(os.path.join(args.results_dir, f"summary_{args.tag}.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)
    print(f"Done. Wrote {len(summary)} config results to {args.results_dir}")


if __name__ == "__main__":
    main()
