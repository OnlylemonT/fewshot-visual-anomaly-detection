from __future__ import annotations

import hashlib
import json
from pathlib import Path

from part1_baseline.config import CATEGORIES, N_CALIBRATION, SEEDS, SHOTS
from part1_baseline.dataset import category_paths, list_sorted_files, select_reference_files


def feature_cache_from_manifest(manifest: dict) -> Path:
    """Find the cache named by the recorded DinoBackend identity and command."""
    cache_root = manifest.get("command", {}).get("cache_dir")
    if not cache_root:
        raise ValueError("No cache_dir in the Part 2 command; pass --feature-cache with the exact cache directory")
    # These are the identity fields hashed by the frozen backend before it adds
    # run-specific data such as the reference manifest and evaluation settings.
    fields = ("official_commit", "dinov2_commit", "weights_sha256", "model", "resolution",
              "resize", "torch", "dtype", "device", "normalization", "feature_layer", "pca_seed")
    identity = {key: manifest[key] for key in fields}
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:24]
    directory = Path(cache_root) / fingerprint
    if not (directory / "identity.json").is_file():
        raise FileNotFoundError(
            f"Missing Part 2 cache at {directory}. If it was moved, pass --feature-cache "
            "with the exact fingerprint directory containing identity.json."
        )
    return directory


def load_references(path: str | Path, data_root: str | Path) -> dict[str, dict[str, list[str]]]:
    """Load and validate the Part 1 reference manifest used by every method."""
    manifest_path = Path(path)
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Missing {manifest_path}. Run Part 1 first or obtain the teammate's manifest; "
            "Part 2 never silently resamples references."
        )
    references = json.loads(manifest_path.read_text(encoding="utf-8"))
    root = Path(data_root)
    for category in CATEGORIES:
        if category not in references:
            raise ValueError(f"references.json has no required category: {category}")
        train = list_sorted_files(str(category_paths(str(root), category)["train_good"]))
        calibration = set(train[:N_CALIBRATION])
        for shot in SHOTS:
            for seed in SEEDS:
                key = f"shot{shot}_seed{seed}"
                files = references[category].get(key)
                expected = select_reference_files(train, shot, seed)
                if files != expected:
                    raise ValueError(
                        f"{category}/{key} does not match docs/contracts.md selection. "
                        "Do not run Part 2 with a different manifest."
                    )
                if calibration.intersection(files):
                    raise ValueError(f"Calibration file leaked into {category}/{key}")
                missing = [name for name in files if not (root / category / "train" / "good" / name).is_file()]
                if missing:
                    raise FileNotFoundError(f"Missing reference images for {category}/{key}: {missing[:3]}")
    return references


def expected_references(data_root: str | Path) -> dict[str, dict[str, list[str]]]:
    """Return the deterministic manifest, useful when generating Part 1 locally."""
    root = Path(data_root)
    result: dict[str, dict[str, list[str]]] = {}
    for category in CATEGORIES:
        train = list_sorted_files(str(category_paths(str(root), category)["train_good"]))
        result[category] = {
            f"shot{shot}_seed{seed}": select_reference_files(train, shot, seed)
            for shot in SHOTS for seed in SEEDS
        }
    return result
