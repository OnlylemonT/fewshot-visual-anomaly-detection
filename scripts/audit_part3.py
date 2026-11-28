"""Independent audit using frozen decisions, integer counts and sklearn ROC."""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from part3_selective.prepare import read_json, sha256, dump


def rows(path):
    with Path(path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results_part3"))
    args = parser.parse_args()
    folder = args.results_dir
    manifest = read_json(folder / "input_manifest.json")
    frozen = read_json(folder / "selection_manifest.json")
    original = Path(manifest["input_paths"]["part2_results"])
    for name, digest in read_json(folder / "source_checksums.json").items():
        if sha256(original / name) != digest:
            raise ValueError(f"Original Part 2 file changed: {name}")
    truth = {(r["config"], r["id"]): int(r["label"]) for r in rows(folder / "evaluation_truth.csv")}
    result_rows = rows(folder / "per_config.csv")
    result_map = {(r["config"], r["method"], float(r["budget"])): r for r in result_rows}
    trial_map = {(r["config"], float(r["budget"]), int(r["draw_seed"])): r for r in rows(folder / "random_trials.csv")}
    checked = 0
    random_checked = 0
    for name, entry in frozen["files"].items():
        stem = name.removesuffix(".npz")
        if sha256(folder / "selections" / name) != entry["sha256"]:
            raise ValueError("Frozen selections changed")
        blind = read_json(folder / "blind" / (stem + ".json"))
        with np.load(folder / "selections" / name, allow_pickle=False) as arrays:
            ids, scores = arrays["ids"], arrays["scores"]
            y = np.array([truth[(stem, id_)] for id_ in ids])
            threshold = blind["calibration"]["threshold"]
            pred = scores > threshold
            np.testing.assert_allclose(roc_auc_score(y, scores), blind["image_auroc"], rtol=0, atol=1e-12)
            decisions = [("baseline", 0., np.zeros(len(y), bool))]
            for bi, budget in enumerate((.1, .15)):
                masks = arrays["budget_reviews"][bi]
                k = int(arrays["budget_counts"][bi])
                if not np.all(masks.sum(axis=1) == k):
                    raise ValueError("Unequal budgets")
                expected_ng = (k + 5) // 10
                for mi, method in enumerate(("distance_9_1", "distance_10_0", "heat_9_1", "heat_10_0")):
                    if int((masks[mi] & pred).sum()) != (0 if mi in (1, 3) else expected_ng):
                        raise ValueError("Incorrect side quota")
                    decisions.append((method, budget, masks[mi]))
                if not np.all(np.sum(masks[4:] & pred, axis=1) == expected_ng):
                    raise ValueError("Incorrect random side quota")
                trial_leaks, trial_fp, trial_risk = [], [], []
                for draw in range(100):
                    auto = ~masks[4+draw]
                    fn = int(np.count_nonzero(auto & (y == 1) & ~pred))
                    fp = int(np.count_nonzero(auto & (y == 0) & pred))
                    leak, reject, risk = fn/sum(y), fp/sum(1-y), (fn+fp)/sum(auto)
                    trial_leaks.append(leak)
                    trial_fp.append(reject)
                    trial_risk.append(risk)
                    trial = trial_map[(stem, budget, draw)]
                    for key, value in (("total_leak_rate", leak), ("auto_false_reject_rate", reject), ("selective_risk", risk)):
                        np.testing.assert_allclose(float(trial[key]), value, rtol=0, atol=1e-12)
                    random_checked += 1
                row = result_map[(stem, "random_9_1", budget)]
                for key, values in (("total_leak_rate", trial_leaks), ("auto_false_reject_rate", trial_fp), ("selective_risk", trial_risk)):
                    np.testing.assert_allclose(float(row[key]), np.mean(values), rtol=0, atol=1e-12)
                if not np.array_equal(masks[0] & pred, masks[2] & pred) or not np.array_equal(masks[1] & pred, masks[3] & pred):
                    raise ValueError("Heat changed NG selections")
            decisions.extend((method, -1., arrays["online_reviews"][i]) for i, method in enumerate(("online_distance", "online_heat")))
            for method, budget, review in decisions:
                row = result_map[(stem, method, budget)]
                auto = ~review
                fn = sum(bool(y[i]) and not pred[i] and auto[i] for i in range(len(y)))
                fp = sum(not bool(y[i]) and pred[i] and auto[i] for i in range(len(y)))
                expected = {"total_leak_rate": fn / sum(y), "auto_false_reject_rate": fp / sum(1-y),
                            "selective_risk": (fn+fp) / sum(auto), "coverage": sum(auto)/len(y),
                            "auto_fn": fn, "auto_fp": fp}
                for key, value in expected.items():
                    if abs(float(row[key])-value) > 1e-12:
                        raise ValueError(f"Independent count mismatch: {stem}/{method}/{key}")
                if len(np.unique(y[auto])) == 2:
                    fpr, tpr, _ = roc_curve(y[auto], scores[auto], drop_intermediate=False)
                    fnr = 1 - max(tpr[fpr <= .05])
                    if abs(float(row["auto_subset_fnr_at_fpr05"])-fnr) > 1e-12:
                        raise ValueError("sklearn subset ROC mismatch")
                checked += 1
    summaries = read_json(folder / "summary.json")
    for summary in summaries:
        members = [r for r in result_rows if int(r["shot"]) == summary["shot"] and r["method"] == summary["method"] and float(r["budget"]) == summary["budget"]]
        for key in ("total_leak_rate", "auto_false_reject_rate", "coverage", "selective_risk", "image_auroc", "pixel_auroc"):
            means = [np.mean([float(r[key]) for r in members if int(r["seed"]) == seed]) for seed in (0, 1, 2)]
            np.testing.assert_allclose(summary[key+"_mean"], np.mean(means), rtol=0, atol=1e-12)
            np.testing.assert_allclose(summary[key+"_std"], np.std(means, ddof=1), rtol=0, atol=1e-12)
    report = {"status": "PASS", "independent_count_and_roc_rows": checked, "random_trial_rows": random_checked, "macro_groups": len(summaries),
              "source_files_unchanged": True, "checks": ["frozen hashes", "source checksums", "equal actual K", "side quotas", "NG invariance", "sklearn AUROC/ROC", "integer counts", "seed macro ddof=1"]}
    dump(folder / "independent_audit.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
