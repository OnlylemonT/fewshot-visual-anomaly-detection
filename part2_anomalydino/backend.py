"""Official DINOv2 features and AnomalyDINO scoring with project geometry."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import faiss
import numpy as np
from PIL import Image
import torch
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
OFFICIAL_COMMIT = "b9d1c2648e3a5247437d4d953d907a8f3d994457"
DINO_COMMIT = "7764ea0f912e53c92e82eb78a2a1631e92725fc8"
ANGLES = (0, 45, 90, 135, 180, 225, 270, 315)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def commit(path: Path, expected: str) -> str:
    actual = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    if actual != expected:
        raise RuntimeError(f"Unexpected official commit at {path}: {actual}; expected {expected}")
    dirty = subprocess.check_output(["git", "-C", str(path), "diff", "--name-only", "HEAD", "--", "*.py"], text=True)
    if dirty.strip():
        raise RuntimeError(f"Official Python sources modified at {path}: {dirty}")
    return actual


class DinoBackend:
    def __init__(self, weights: Path, cache_dir: Path, device: str, threads: int = 4):
        self.device = device
        torch.set_num_threads(threads)
        faiss.omp_set_num_threads(threads)
        torch.manual_seed(0)
        np.random.seed(0)
        official = ROOT / "third_party" / "AnomalyDINO"
        dinov2 = ROOT / "third_party" / "dinov2"
        self.identity = {
            "official_commit": commit(official, OFFICIAL_COMMIT),
            "dinov2_commit": commit(dinov2, DINO_COMMIT),
            "weights_sha256": sha256(weights),
            "model": "dinov2_vits14", "resolution": 448,
            "resize": "PIL BICUBIC square448, project contracts.md",
            "torch": torch.__version__, "dtype": "float32", "device": device,
            "normalization": "imagenet", "feature_layer": "last normalized patch tokens",
            "pca_seed": "sha256(image bytes and angle) first 32 bits",
        }
        sys.path[:0] = [str(official), str(dinov2)]
        from dinov2.hub.backbones import dinov2_vits14
        from src.backbones import DINOv2Wrapper
        from src.utils import dists2map, rotate_image
        from src.post_eval import mean_top1p
        self.native_map = dists2map
        self.native_score = mean_top1p
        self.rotate_image = rotate_image

        class LocalWrapper(DINOv2Wrapper):
            def load_model(wrapper):
                backbone = dinov2_vits14(pretrained=False)
                backbone.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
                return backbone.eval().requires_grad_(False).to(device)

        self.wrapper = LocalWrapper("dinov2_vits14", device, smaller_edge_size=448)
        self.wrapper.transform = transforms.Compose([
            transforms.Resize((448, 448), interpolation=transforms.InterpolationMode.BICUBIC, antialias=True),
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])
        fingerprint = hashlib.sha256(json.dumps(self.identity, sort_keys=True).encode()).hexdigest()[:24]
        self.cache = cache_dir / fingerprint
        self.cache.mkdir(parents=True, exist_ok=True)
        (self.cache / "identity.json").write_text(json.dumps(self.identity, indent=2), encoding="utf-8")
        self.extracted = 0
        self.hits = 0

    def sync(self):
        if self.device.startswith("cuda"):
            torch.cuda.synchronize(self.device)

    def get(self, path: Path, angle: int | None = None) -> dict:
        key = hashlib.sha256(f"{sha256(path)}|{angle}".encode()).hexdigest()
        target = self.cache / f"{key}.npz"
        if target.exists():
            with np.load(target, allow_pickle=False) as cached:
                result = {k: cached[k] for k in cached.files}
            result["cache_hit"] = True
            self.hits += 1
            return result
        image = np.asarray(Image.open(path).convert("RGB"))
        if angle is not None:
            image = self.rotate_image(image, angle)
        self.sync()
        start = time.perf_counter()
        tensor, grid = self.wrapper.prepare_image(image)
        features = np.ascontiguousarray(self.wrapper.extract_features(tensor), dtype=np.float32)
        self.sync()
        extraction_seconds = time.perf_counter() - start
        state = np.random.get_state()
        np.random.seed(int(key[:8], 16))
        start = time.perf_counter()
        try:
            mask = self.wrapper.compute_background_mask(features, grid, threshold=10, masking_type=True) if angle is None else np.ones(features.shape[0], dtype=bool)
        finally:
            np.random.set_state(state)
        result = {"features": features, "mask": mask.astype(bool), "grid": np.array(grid),
                  "extraction_seconds": np.array(extraction_seconds),
                  "masking_seconds": np.array(time.perf_counter() - start)}
        temp = target.with_suffix(".partial.npz")
        np.savez(temp, **result)
        temp.replace(target)
        self.extracted += 1
        result["cache_hit"] = False
        if self.extracted % 20 == 0:
            print(f"[features] new={self.extracted} hits={self.hits} last={path.name} angle={angle}", flush=True)
        return result

    def index(self, paths: list[Path]):
        start = time.perf_counter()
        feature_time = 0.0
        banks = []
        for path in paths:
            for angle in ANGLES:
                item = self.get(path, angle)
                feature_time += float(item["extraction_seconds"])
                banks.append(item["features"])
        vectors = np.ascontiguousarray(np.concatenate(banks), dtype=np.float32)
        faiss.normalize_L2(vectors)
        build_start = time.perf_counter()
        index = faiss.IndexFlatL2(vectors.shape[1])
        index.add(vectors)
        return index, {"memory_bank_patches": int(vectors.shape[0]), "memory_bank_bytes": int(vectors.nbytes),
                       "reference_feature_seconds_uncached": feature_time,
                       "index_build_seconds": time.perf_counter() - build_start,
                       "memory_bank_wall_seconds_with_cache": time.perf_counter() - start}

    def score(self, item: dict, index):
        start = time.perf_counter()
        mask = item["mask"]
        output = np.zeros(mask.size, dtype=np.float32)
        if mask.any():
            query = np.ascontiguousarray(item["features"][mask], dtype=np.float32)
            faiss.normalize_L2(query)
            distances, _ = index.search(query, 1)
            output[mask] = distances[:, 0] / 2
        patch_map = output.reshape(tuple(item["grid"]))
        score = float(self.native_score(output))
        anomaly_map = self.native_map(patch_map, (448, 448))
        return score, patch_map, anomaly_map, time.perf_counter() - start
