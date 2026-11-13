"""Run AnomalyDINO with the repository's frozen reference/calibration protocol."""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import time

import cv2
import faiss
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from sklearn.metrics import average_precision_score, roc_auc_score
import torch
from torchvision import transforms

from part1_baseline.config import CATEGORIES, N_CALIBRATION, SEEDS, SHOTS, THRESHOLD_PERCENTILE
from part1_baseline.dataset import category_paths, list_sorted_files
from part2_anomalydino.protocol import load_references


def _load_model(device: str, resolution: int):
    import sys
    repo = Path(__file__).resolve().parents[1] / "third_party" / "AnomalyDINO"
    sys.path.insert(0, str(repo))
    from src.backbones import get_model

    model = get_model("dinov2_vits14", device, smaller_edge_size=resolution)
    # The project contract says agnostic square resizing, rather than preserving aspect ratio.
    model.transform = transforms.Compose([
        transforms.Resize((resolution, resolution), interpolation=transforms.InterpolationMode.BICUBIC, antialias=True),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])
    return model


def _features(model, image_path: str, device: str):
    image = cv2.cvtColor(cv2.imread(image_path, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    tensor, grid = model.prepare_image(image)
    with torch.inference_mode():
        features = model.extract_features(tensor)
    return image, features.astype("float32"), grid


def _score_image(model, image_path: str, index, device: str, resolution: int):
    image, features, grid = _features(model, image_path, device)
    # Official AnomalyDINO's VisA agnostic setting applies its PCA foreground mask
    # to test images, while reference patches remain unmasked by default.
    valid = model.compute_background_mask(features, grid, threshold=10, masking_type=True)
    features = features[valid]
    faiss.normalize_L2(features)
    distances, _ = index.search(features, 1)
    distances = distances[:, 0] / 2.0
    patch_map = np.zeros(valid.size, dtype=np.float32)
    patch_map[valid] = distances
    patch_map = patch_map.reshape(grid)
    anomaly_map = cv2.resize(patch_map, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LINEAR)
    anomaly_map = gaussian_filter(anomaly_map, sigma=4)
    score = float(np.mean(np.partition(anomaly_map.ravel(), -max(1, round(anomaly_map.size * 0.01)))[-max(1, round(anomaly_map.size * 0.01)):]))
    return score, anomaly_map


def _mask_for(image_path: str, mask_dir: str | None, shape: tuple[int, int]) -> np.ndarray:
    if mask_dir is None:
        return np.zeros(shape, dtype=np.uint8)
    stem = Path(image_path).stem + ".png"
    mask_path = Path(mask_dir) / stem
    mask = np.asarray(Image.open(mask_path).convert("L"))
    return (cv2.resize(mask, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST) > 0).astype(np.uint8)


def run_config(model, category: str, shot: int, seed: int, refs: list[str], data_root: str, out_dir: Path, device: str, resolution: int) -> dict:
    paths = category_paths(data_root, category)
    ref_dir = Path(paths["train_good"])
    start = time.perf_counter()
    memory = []
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "third_party" / "AnomalyDINO"))
    from src.utils import augment_image
    for name in refs:
        image = cv2.cvtColor(cv2.imread(str(ref_dir / name), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        for augmented in augment_image(image):
            tensor, _ = model.prepare_image(augmented)
            with torch.inference_mode():
                memory.append(model.extract_features(tensor).astype("float32"))
    memory_bank = np.concatenate(memory).astype("float32")
    faiss.normalize_L2(memory_bank)
    index = faiss.IndexFlatL2(memory_bank.shape[1])
    index.add(memory_bank)
    memory_seconds = time.perf_counter() - start

    calibration = []
    for name in list_sorted_files(paths["train_good"])[:N_CALIBRATION]:
        calibration.append(_score_image(model, str(Path(paths["train_good"]) / name), index, device, resolution)[0])
    threshold = float(np.percentile(calibration, THRESHOLD_PERCENTILE))
    records, pixel_scores, pixel_labels, infer_times = [], [], [], []
    map_dir = out_dir / "anomaly_maps" / category / f"shot{shot}_seed{seed}"
    map_dir.mkdir(parents=True, exist_ok=True)
    for folder, label, mask_dir in [(paths["test_good"], 0, None), (paths["test_bad"], 1, paths["mask_bad"])]:
        for name in list_sorted_files(folder):
            image_path = str(Path(folder) / name)
            t0 = time.perf_counter()
            score, anomaly_map = _score_image(model, image_path, index, device, resolution)
            infer_times.append(time.perf_counter() - t0)
            records.append((name, label, score))
            np.save(map_dir / f"{Path(name).stem}.npy", anomaly_map.astype(np.float32))
            pixel_scores.append(anomaly_map.ravel())
            pixel_labels.append(_mask_for(image_path, mask_dir, anomaly_map.shape).ravel())
    scores = np.asarray([row[2] for row in records], dtype=np.float64)
    labels = np.asarray([row[1] for row in records], dtype=np.uint8)
    preds = (scores > threshold).astype(np.uint8)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{category}_shot{shot}_seed{seed}_scores.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["file", "label", "score", "threshold", "pred", "error"])
        for (name, label, score), pred in zip(records, preds):
            writer.writerow([name, label, f"{score:.8f}", f"{threshold:.8f}", pred, "FP" if label == 0 and pred else "FN" if label == 1 and not pred else ""])
    metrics = {
        "category": category, "shot": shot, "seed": seed, "references": refs,
        "threshold": threshold,
        "image_auroc": float(roc_auc_score(labels, scores)),
        "image_ap": float(average_precision_score(labels, scores)),
        "pixel_auroc": float(roc_auc_score(np.concatenate(pixel_labels), np.concatenate(pixel_scores))),
        "memory_bank_patches": int(memory_bank.shape[0]), "memory_seconds": memory_seconds,
        "mean_inference_seconds": float(np.mean(infer_times)), "peak_gpu_memory_bytes": int(torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0),
        "resolution": resolution, "device": device, "faiss": "cpu",
    }
    (out_dir / f"{category}_shot{shot}_seed{seed}.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="data/VisA_pytorch/1cls")
    parser.add_argument("--references", default="results_part1/references.json")
    parser.add_argument("--results-dir", default="results_part2")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--categories", nargs="+", default=CATEGORIES)
    parser.add_argument("--shots", nargs="+", type=int, default=SHOTS)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--resolution", type=int, default=448)
    args = parser.parse_args()
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; do not claim the official Part 2 run completed. Use --device cpu only for a smoke test.")
    refs = load_references(args.references, args.data_root)
    model = _load_model(args.device, args.resolution)
    summary = []
    for category in args.categories:
        for shot in args.shots:
            for seed in args.seeds:
                summary.append(run_config(model, category, shot, seed, refs[category][f"shot{shot}_seed{seed}"], args.data_root, Path(args.results_dir), args.device, args.resolution))
    Path(args.results_dir).mkdir(parents=True, exist_ok=True)
    (Path(args.results_dir) / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
