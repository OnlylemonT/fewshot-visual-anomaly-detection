"""Measure only CPU postprocessing latency; no feature extraction or GPU allocation."""
from __future__ import annotations
import argparse
import csv
from pathlib import Path
import sys
import time
import tracemalloc

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from part3_selective.core import local_peak, heat_strength, online_review
from part3_selective.prepare import CacheReader, dump, read_json, write_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results_part3"))
    args = parser.parse_args()
    folder = args.results_dir
    inputs = read_json(folder / "input_manifest.json")
    paths = inputs["input_paths"]
    parent = read_json(Path(paths["part2_results"]) / "run_manifest.json")
    cache = CacheReader(paths["feature_cache"], parent)
    with (folder / "evaluation_truth.csv").open(encoding="utf-8", newline="") as stream:
        # File location only; labels never determine the benchmark sample.
        locations = {(r["config"], r["id"]): r["relative_path"] for r in csv.DictReader(stream)}
    rows = []
    tracked_peak = 0
    for path in sorted((folder / "blind").glob("*.json")):
        blind = read_json(path)
        sample = blind["records"][0]  # First immutable ID, not best/worst test case.
        relative = locations[(blind["config"], sample["id"])]
        image_path = Path(paths["data_root"]) / relative
        mask = cache.get(image_path)["mask"].reshape(32, 32)
        map_path = Path(paths["part2_results"]) / "anomaly_maps" / blind["category"] / f"shot{blind['shot']}_seed{blind['seed']}" / image_path.parent.name / (image_path.stem + ".npy")
        patch = np.load(map_path, allow_pickle=False)
        for method in ("online_distance", "online_heat"):
            seconds = []
            for _ in range(100):
                start = time.perf_counter()
                strength = heat_strength([local_peak(patch, mask)], blind["heat_calibration"]) if method == "online_heat" else None
                online_review([sample["score"]], blind["calibration"], strength)
                seconds.append(time.perf_counter()-start)
            tracemalloc.start()
            strength = heat_strength([local_peak(patch, mask)], blind["heat_calibration"]) if method == "online_heat" else None
            online_review([sample["score"]], blind["calibration"], strength)
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            tracked_peak = max(tracked_peak, peak)
            rows.append({"config": blind["config"], "method": method, "repeats": 100,
                         "median_seconds": float(np.median(seconds)), "p95_seconds": float(np.percentile(seconds, 95)),
                         "traced_allocation_peak_bytes": peak})
    write_csv(folder / "online_timing.csv", rows)
    dump(folder / "efficiency.json", {"device": "CPU", "gpu_peak_memory_bytes": None,
         "traced_allocation_peak_bytes": tracked_peak,
         "memory_note": "tracemalloc tracked allocation peak for one incremental call; not total RSS or model memory",
         "timing_note": "100 repeats per config on first stable ID; excludes IO, backbone, memory-bank retrieval; no GPU executed",
         "median_us_by_method": {method: float(np.mean([r["median_seconds"] for r in rows if r["method"] == method])*1e6)
                                 for method in ("online_distance", "online_heat")}})
    print("[benchmark] measured incremental single-image CPU rules on 72 configs")


if __name__ == "__main__":
    main()
