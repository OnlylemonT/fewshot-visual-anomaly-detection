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
from pathlib import Path

import cv2
import faiss
import numpy as np
from PIL import Image
import torch
import torchvision
from torchvision import transforms

from part1_baseline.config import (
    CATEGORIES,
    N_CALIBRATION,
    PIXEL_EVAL_SIZE,
    PROJECT_ROOT,
    RESOLUTION,
    SEEDS,
    SHOTS,
    THRESHOLD_PERCENTILE,
)
from part1_baseline.dataset import category_paths, list_sorted_files
from part1_baseline.metrics import aggregate_score, average_precision_score, roc_auc_score
from part1_baseline.preprocess import gaussian_smooth
from part2_anomalydino.protocol import load_references


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def map_from_patch(patch, sigma=4.0, upsample='bilinear'):
    interp = cv2.INTER_NEAREST if upsample == 'nearest' else cv2.INTER_LINEAR
    return gaussian_smooth(cv2.resize(patch, (PIXEL_EVAL_SIZE, PIXEL_EVAL_SIZE),
                                     interpolation=interp), sigma=sigma)

WEIGHTS = {
    "resnet18": torchvision.models.ResNet18_Weights.IMAGENET1K_V1,
    "resnet34": torchvision.models.ResNet34_Weights.IMAGENET1K_V1,
    "resnet50": torchvision.models.ResNet50_Weights.IMAGENET1K_V1,
}


class Extractor:
    """Frozen ImageNet CNN that returns L2-normalized patch features."""

    def __init__(self, backbone: str, layer: str, cache_dir: str, device: str = "cpu",
                 resolution: int = RESOLUTION):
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
        checkpoint = Path(torch.hub.get_dir()) / 'checkpoints' / Path(weights.url).name
        self.identity = dict(backbone=backbone, layer=layer, resolution=resolution,
                             weights_sha256=sha256(checkpoint), torch=torch.__version__,
                             torchvision=torchvision.__version__, device=str(device),
                             preprocessing='PIL-RGB-square-bicubic-imagenet-v1',
                             extractor_sha256=sha256(__file__))
        self.ram = {}
        self.feature_seconds = {}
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
        if path in self.ram:
            return self.ram[path]
        key = hashlib.sha256(json.dumps(dict(self.identity, image_sha256=sha256(path)),
                                        sort_keys=True).encode()).hexdigest()
        cache_path = os.path.join(self.cache_dir, key + ".npz")
        if os.path.exists(cache_path):
            with np.load(cache_path, allow_pickle=False) as data:
                output = data['feats'], int(data['H']), int(data['W'])
                self.feature_seconds[path] = float(data['feature_seconds'])
            if not np.isfinite(output[0]).all() or len(output[0]) != output[1] * output[2]:
                raise ValueError(f'Invalid feature cache: {cache_path}')
            self.ram[path] = output
            return output

        if self.device.startswith('cuda'):
            torch.cuda.synchronize()
        started = time.perf_counter()
        img = Image.open(path).convert("RGB")
        tensor = self.transform(img).unsqueeze(0).to(self.device)
        self._out = None
        with torch.no_grad():
            self.model(tensor)
        feats = self._out.squeeze(0).permute(1, 2, 0).cpu().numpy().astype(np.float32)
        H, W, C = feats.shape
        flat = feats.reshape(-1, C)
        flat = flat / (np.linalg.norm(flat, axis=1, keepdims=True) + 1e-12)
        if self.device.startswith('cuda'):
            torch.cuda.synchronize()
        self.feature_seconds[path] = time.perf_counter() - started
        np.savez_compressed(cache_path, feats=flat, H=np.int64(H), W=np.int64(W),
                            feature_seconds=self.feature_seconds[path])
        self.ram[path] = flat, H, W
        return self.ram[path]


class PatchCoreBaseline:
    def __init__(self, extractor: Extractor, reference_paths: list[str], sigma: float = 4.0,
                 upsample: str = "bilinear", dim: int = 0):
        self.extractor = extractor
        self.sigma = sigma
        self.upsample = upsample
        self.dim = dim
        feats = [extractor.extract(p)[0] for p in reference_paths]
        self.bank = np.concatenate(feats, axis=0)
        if dim > self.bank.shape[1]:
            raise ValueError('Requested dim exceeds the extracted channel count')
        if dim > 0:
            self.bank = self.bank[:, :dim]
        self.bank = self.bank / (np.linalg.norm(self.bank, axis=1, keepdims=True) + 1e-12)
        self.bank = self.bank.astype(np.float32)
        self.index = faiss.IndexFlatIP(self.bank.shape[1])
        self.index.add(self.bank)
        self.last_patch = None
        self.last_scoring_seconds = 0.0

    def score(self, path: str) -> tuple[float, np.ndarray]:
        feats, H, W = self.extractor.extract(path)
        started = time.perf_counter()
        if self.dim > 0:
            feats = feats[:, :self.dim]
        feats = feats / (np.linalg.norm(feats, axis=1, keepdims=True) + 1e-12)
        sim, _ = self.index.search(np.ascontiguousarray(feats, dtype=np.float32), 1)
        dist = (1.0 - sim[:, 0]).reshape(H, W).astype(np.float32)
        self.last_patch = dist
        smooth = map_from_patch(dist, self.sigma, self.upsample)
        score = aggregate_score(smooth, "max")
        self.last_scoring_seconds = time.perf_counter() - started
        return score, smooth


def evaluate_config(extractor, data_root, category, shot, seed, ref_files,
                    calibration_files, results_dir, tag, sigma, upsample, dim):
    paths = category_paths(data_root, category)
    baseline = PatchCoreBaseline(
        extractor, [os.path.join(paths["train_good"], f) for f in ref_files],
        sigma=sigma, upsample=upsample, dim=dim,
    )
    if extractor.device.startswith('cuda'):
        torch.cuda.reset_peak_memory_stats()

    cal_scores = [baseline.score(os.path.join(paths["train_good"], f))[0] for f in calibration_files]
    threshold = float(np.percentile(cal_scores, THRESHOLD_PERCENTILE))

    records = []
    pixel_scores = []
    pixel_labels = []
    scoring_seconds = []
    feature_seconds = []

    def process(folder, label, mask_folder=None):
        for f in list_sorted_files(folder):
            img_path = os.path.join(folder, f)
            score, smooth = baseline.score(img_path)
            scoring_seconds.append(baseline.last_scoring_seconds)
            feature_seconds.append(extractor.feature_seconds[img_path])
            if results_dir is not None:
                kind = 'bad' if label else 'good'
                target = Path(results_dir) / 'anomaly_maps' / category / f'shot{shot}_seed{seed}' / kind
                target.mkdir(parents=True, exist_ok=True)
                np.save(target / (Path(f).stem + '.npy'), baseline.last_patch)
            records.append((f, label, score))
            pixel_scores.append(smooth.ravel())
            if mask_folder is not None:
                mask_name = os.path.splitext(f)[0] + ".png"
                with Image.open(os.path.join(mask_folder, mask_name)) as mask_image:
                    mask448 = np.asarray(mask_image.convert('L').resize(
                        (PIXEL_EVAL_SIZE, PIXEL_EVAL_SIZE), Image.Resampling.NEAREST)) > 0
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
                writer.writerow([r[0], r[1], repr(float(s)), repr(threshold), p, err])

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
        "ok_ng_fnr_on_bad": float(np.mean(scores[labels == 1] <= threshold)),
        "n_test_images": int(len(records)),
        "n_pixels": int(sum(x.size for x in pixel_labels)),
        "calibration_files": calibration_files,
        "calibration_scores": cal_scores,
        "mean_feature_seconds": float(np.mean(feature_seconds)),
        "mean_scoring_seconds": float(np.mean(scoring_seconds)),
        "mean_inference_seconds": float(np.mean(feature_seconds) + np.mean(scoring_seconds)),
        "memory_bank_bytes": int(baseline.bank.nbytes),
        "peak_gpu_memory_bytes": (int(torch.cuda.max_memory_allocated())
                                  if extractor.device.startswith('cuda') else None),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Part 1b PatchCore-lite baseline")
    parser.add_argument("--backbone", default="resnet18", choices=list(WEIGHTS))
    parser.add_argument("--layer", default="layer2", choices=["layer1", "layer2", "layer3"])
    parser.add_argument("--resolution", type=int, default=RESOLUTION, choices=[RESOLUTION])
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
    parser.add_argument('--references', default=os.path.join(PROJECT_ROOT, 'results_part1', 'references.json'))
    parser.add_argument('--cache-dir', default=r'D:\SteamLibrary\fewshot-envs\part1b_feature_cache')
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()

    categories = args.categories or CATEGORIES
    for values, allowed, label in ((categories, CATEGORIES, 'categories'),
                                    (args.shots, SHOTS, 'shots'), (args.seeds, SEEDS, 'seeds')):
        if len(set(values)) != len(values) or not set(values).issubset(allowed):
            raise ValueError(f'Invalid or duplicate {label}: {values}')
    if args.dim < 0 or args.threads < 1 or args.sigma <= 0:
        raise ValueError('Require dim >= 0, threads >= 1, sigma > 0')
    references = load_references(args.references, args.data_root)
    torch.set_num_threads(args.threads)
    faiss.omp_set_num_threads(args.threads)
    extractor = Extractor(args.backbone, args.layer, args.cache_dir, args.device,
                          resolution=args.resolution)

    os.makedirs(args.results_dir, exist_ok=True)
    inputs = []
    for category in CATEGORIES:
        paths = category_paths(args.data_root, category)
        for group, folder in paths.items():
            for name in list_sorted_files(folder):
                path = Path(folder) / name
                inputs.append((path.relative_to(args.data_root).as_posix(), sha256(path)))
    identity = dict(extractor.identity, sigma=args.sigma, upsample=args.upsample,
                    dim=args.dim, tag=args.tag, threads=args.threads,
                    manifest_sha256=sha256(args.references),
                    dataset_sha256=hashlib.sha256(json.dumps(inputs).encode()).hexdigest(),
                    metrics_sha256=sha256(Path(PROJECT_ROOT) / 'part1_baseline/metrics.py'),
                    preprocess_sha256=sha256(Path(PROJECT_ROOT) / 'part1_baseline/preprocess.py'),
                    method='PatchCore-lite: first N channels, cosine exact NN, smoothed max')
    identity['faiss'] = faiss.__version__
    identity['run_id'] = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    manifest = Path(args.results_dir) / 'run_manifest.json'
    if manifest.exists() and json.loads(manifest.read_text(encoding='utf-8')) != identity:
        raise ValueError('Output identity changed; use a new results directory, do not mix runs')
    manifest.write_text(json.dumps(identity, indent=2), encoding='utf-8')
    (Path(args.results_dir) / 'references.json').write_text(json.dumps(references, indent=2), encoding='utf-8')
    summary = []
    for category in categories:
        extractor.ram.clear()
        paths = category_paths(args.data_root, category)
        train_files = list_sorted_files(paths["train_good"])
        calibration_files = train_files[:N_CALIBRATION]
        print(f"[run] {category}  train_good={len(train_files)}")
        for shot in args.shots:
            for seed in args.seeds:
                ref_files = references[category][f'shot{shot}_seed{seed}']
                result_path = Path(args.results_dir) / f'{category}_shot{shot}_seed{seed}_{args.tag}.json'
                if result_path.exists():
                    previous = json.loads(result_path.read_text(encoding='utf-8'))
                    if previous.get('run_id') != identity['run_id']:
                        raise ValueError(f'Incompatible existing result: {result_path}')
                    summary.append(previous)
                    print(f'[resume] {category} shot={shot} seed={seed}', flush=True)
                    continue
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
                               reference_files=ref_files, run_id=identity['run_id'], device=args.device)
                summary.append(metrics)
                print(f"  shot={shot} seed={seed}  imgAUROC={metrics['image_auroc']:.4f}  "
                      f"pxAUROC={metrics['pixel_auroc']:.4f}  AP={metrics['image_ap']:.4f}  "
                      f"thr={metrics['threshold']:.3f}  ({dt:.1f}s)", flush=True)
                with open(os.path.join(args.results_dir, f"{category}_shot{shot}_seed{seed}_{args.tag}.json"),
                          "w", encoding="utf-8") as fh:
                    json.dump(metrics, fh, indent=2, ensure_ascii=False)
    with open(os.path.join(args.results_dir, f"summary_{args.tag}.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)
    print(f"Done. Wrote {len(summary)} config results to {args.results_dir}")


if __name__ == "__main__":
    main()
