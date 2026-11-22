"""Freeze blind review lists, then join truth and evaluate all controlled comparisons."""
from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path
import subprocess
import time

import numpy as np

from part1_baseline.config import CATEGORIES, SHOTS, SEEDS
from part1_baseline.metrics import roc_auc_score
from .core import common_count, online_review, rankings, select
from .metrics import evaluate, fnr_at_fpr, partial_risk_area
from .prepare import ROOT, dump, read_json, sha256, write_csv

METHODS = ("distance_9_1", "distance_10_0", "heat_9_1", "heat_10_0")


def freeze_lists(folder):
    folder = Path(folder)
    manifest = read_json(folder / "input_manifest.json")
    protocol = read_json(ROOT / "config/part3_protocol.json")
    if sha256(ROOT / "config/part3_protocol.json") != manifest["protocol_sha256"]:
        raise ValueError("Protocol changed after input preparation")
    if (folder / "selection_manifest.json").exists():
        raise FileExistsError("Review lists already frozen; use evaluation subcommand to replay")
    files, timing, minimum_coverages = {}, [], []
    for blind_path in sorted((folder / "blind").glob("*.json")):
        blind = read_json(blind_path)
        records, stats = blind["records"], blind["calibration"]
        ids = np.array([r["id"] for r in records])
        scores = np.array([r["score"] for r in records])
        heat = np.array([r["heat_strength"] for r in records])
        n = len(scores)
        plain_order = rankings(ids, scores, stats)
        heat_order = rankings(ids, scores, stats, heat)
        orders = [plain_order, plain_order, heat_order, heat_order]
        orders += [rankings(ids, scores, stats, random_seed=seed) for seed in range(protocol["random_seeds"])]
        pred = scores > stats["threshold"]
        budgets = protocol["budgets"]
        counts = np.array([common_count(pred, budget) for budget in budgets])
        max_k = int(max(counts))
        curve = np.zeros((max_k+1, len(orders), n), dtype=bool)
        for k in range(max_k+1):
            for method_index, order in enumerate(orders):
                ratio = "10:0" if method_index in (1, 3) else "9:1"
                curve[k, method_index] = select(order, n, k, ratio)
        # No labels have been loaded by this stage.
        selected = curve[counts]
        online = np.stack([online_review(scores, stats), online_review(scores, stats, heat)])
        target = folder / "selections" / (blind["config"] + ".npz")
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(target, ids=ids, scores=scores, budget_reviews=selected,
                            budget_counts=counts, curve_reviews=curve, curve_k=np.arange(max_k+1),
                            online_reviews=online)
        minimum_coverages.append(1 - max_k/n)
        files[target.name] = {"sha256": sha256(target), "blind_sha256": sha256(blind_path)}
        for method, strength in (("distance", None), ("heat", heat)):
            seconds = []
            for _ in range(30):
                start = time.perf_counter()
                order = rankings(ids, scores, stats, strength)
                select(order, n, int(counts[-1]))
                seconds.append(time.perf_counter()-start)
            timing.append({"config": blind["config"], "method": method, "batch_size": n,
                           "median_batch_seconds": float(np.median(seconds)),
                           "p95_batch_seconds": float(np.percentile(seconds, 95)),
                           "amortized_seconds_per_image": float(np.median(seconds))/n})
    if len(files) != 72:
        raise ValueError("Incomplete selection matrix")
    write_csv(folder / "selection_timing.csv", timing)
    dump(folder / "selection_manifest.json", {
        "status": "FROZEN_BEFORE_TRUTH_JOIN", "configs": 72,
        "input_manifest_sha256": sha256(folder / "input_manifest.json"),
        "protocol_sha256": manifest["protocol_sha256"], "files": files,
        "common_coverage_lower": max(protocol["curve_minimum_coverage"], max(minimum_coverages)),
        "numpy": np.__version__, "random_seeds": protocol["random_seeds"],
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "code_sha256": {p.relative_to(ROOT).as_posix(): sha256(p) for p in sorted((ROOT / "part3_selective").glob("*.py"))}})
    print("[selection] 72 blind review-list files frozen; truth has not been joined", flush=True)


def _average(rows):
    result = {}
    for key in rows[0]:
        values = [row[key] for row in rows if row[key] is not None]
        if values and isinstance(values[0], (int, float)):
            result[key] = float(np.mean(values))
        else:
            result[key] = None
    return result


def aggregate(rows, keys):
    """Six-class macro first; three reference seeds second; never pool class variance."""
    groups = {}
    for row in rows:
        group = tuple(row[key] for key in keys)
        groups.setdefault(group, []).append(row)
    output = []
    for group, members in sorted(groups.items()):
        if len(members) != 18 or {(r["category"], r["seed"]) for r in members} != {(c, s) for c in CATEGORIES for s in SEEDS}:
            raise ValueError(f"Incomplete macro group: {group}")
        metric_keys = [key for key in members[0] if key not in {*keys, "config", "category", "seed"}
                       and (members[0][key] is None or isinstance(members[0][key], (int, float)))]
        result = dict(zip(keys, group))
        for key in metric_keys:
            means = []
            for seed in SEEDS:
                values = [r[key] for r in members if r["seed"] == seed]
                # Missing metrics must remain visible, not silently omit a category.
                means.append(float(np.mean(values)) if all(v is not None for v in values) else None)
            valid = all(v is not None for v in means)
            result[key + "_mean"] = float(np.mean(means)) if valid else None
            result[key + "_std"] = float(np.std(means, ddof=1)) if valid else None
        output.append(result)
    return output


def evaluate_lists(folder):
    folder = Path(folder)
    started = time.perf_counter()
    frozen = read_json(folder / "selection_manifest.json")
    protocol = read_json(ROOT / "config/part3_protocol.json")
    if sha256(folder / "input_manifest.json") != frozen["input_manifest_sha256"]:
        raise ValueError("Input manifest changed after selection")
    if sha256(ROOT / "config/part3_protocol.json") != frozen["protocol_sha256"]:
        raise ValueError("Protocol changed after selection")
    inputs = read_json(folder / "input_manifest.json")
    if sha256(folder / "evaluation_truth.csv") != inputs["truth_sha256"]:
        raise ValueError("Truth changed after preparation")
    for filename, item in frozen["files"].items():
        if sha256(folder / "selections" / filename) != item["sha256"]:
            raise ValueError("Review list altered after freezing")
        if sha256(folder / "blind" / filename.replace(".npz", ".json")) != item["blind_sha256"]:
            raise ValueError("Blind input altered after freezing")
    with (folder / "evaluation_truth.csv").open(encoding="utf-8", newline="") as stream:
        truth = {(r["config"], r["id"]): r for r in csv.DictReader(stream)}
    results, random_trials, curves, areas, swaps, queue = [], [], [], [], [], []
    audit_checks, benchmark_counter = [], 0
    for filename in sorted(frozen["files"]):
        stem = filename.removesuffix(".npz")
        blind = read_json(folder / "blind" / (stem + ".json"))
        with np.load(folder / "selections" / filename, allow_pickle=False) as item:
            data = {key: item[key] for key in item.files}
        ids, scores = data["ids"], data["scores"]
        y = np.array([int(truth[(stem, id_)]["label"]) for id_ in ids], dtype=bool)
        threshold = blind["calibration"]["threshold"]
        pred = scores > threshold
        context = {"config": stem, "category": blind["category"], "shot": blind["shot"], "seed": blind["seed"]}
        image_auc = roc_auc_score(y, scores)
        if abs(image_auc-blind["image_auroc"]) > 1e-12:
            raise ValueError("Full-data AUROC differs from original Part 2")
        full_roc = fnr_at_fpr(y, scores)
        baseline = evaluate(y, scores, threshold, np.zeros(len(y), bool))
        extra = {"image_auroc": image_auc, "pixel_auroc": blind["pixel_auroc"],
                 "full_fnr_at_fpr05": full_roc["fnr"]}
        results.append({**context, "method": "baseline", "budget": 0., **baseline, **extra})
        for budget_index, budget in enumerate(protocol["budgets"]):
            masks = data["budget_reviews"][budget_index]
            expected_k = int(data["budget_counts"][budget_index])
            if not np.all(masks.sum(axis=1) == expected_k):
                raise ValueError("Unequal actual review budgets")
            for method_index, method in enumerate(METHODS):
                results.append({**context, "method": method, "budget": budget,
                                **evaluate(y, scores, threshold, masks[method_index]), **extra})
            trial_metrics = []
            for seed in range(protocol["random_seeds"]):
                metrics = evaluate(y, scores, threshold, masks[4+seed])
                trial_metrics.append(metrics)
                random_trials.append({**context, "budget": budget, "draw_seed": seed, **metrics})
            average = _average(trial_metrics)
            results.append({**context, "method": "random_9_1", "budget": budget, **average, **extra})
            for plain_index, heat_index, ratio in ((0, 2, "9:1"), (1, 3, "10:0")):
                plain, heat = masks[plain_index], masks[heat_index]
                incoming, outgoing = heat & ~plain, plain & ~heat
                if incoming.sum() != outgoing.sum() or not np.array_equal(plain & pred, heat & pred):
                    raise ValueError("Heat altered count or NG list")
                in_bad, out_bad = int((incoming & y).sum()), int((outgoing & y).sum())
                plain_fn, heat_fn = int((~plain & ~pred & y).sum()), int((~heat & ~pred & y).sum())
                if plain_fn-heat_fn != in_bad-out_bad:
                    raise ValueError("Swap accounting does not match avoided leaks")
                swaps.append({**context, "budget": budget, "ratio": ratio,
                              "incoming_defects": in_bad, "outgoing_defects": out_bad,
                              "incoming_normal": int((incoming & ~y).sum()), "outgoing_normal": int((outgoing & ~y).sum()),
                              "net_avoided_leaks": in_bad-out_bad, "ng_list_unchanged": True})
            if blind["shot"] == 4 and blind["seed"] == 0 and budget == .15:
                for index in np.flatnonzero(masks[0]):
                    queue.append({"config": stem, "id": ids[index], "relative_path": truth[(stem, ids[index])]["relative_path"],
                                  "score": scores[index], "threshold": threshold,
                                  "original_decision": "NG" if pred[index] else "OK", "human_decision": ""})
        for index, method in enumerate(("online_distance", "online_heat")):
            results.append({**context, "method": method, "budget": -1.,
                            **evaluate(y, scores, threshold, data["online_reviews"][index]), **extra})
        masks = data["curve_reviews"]
        auto = ~masks
        fn = np.sum(auto & (y & ~pred)[None, None, :], axis=2)
        fp = np.sum(auto & (~y & pred)[None, None, :], axis=2)
        auto_count = auto.sum(axis=2)
        risks = (fn+fp) / auto_count
        coverage = auto_count[:, 0] / len(y)
        for method_index, method in enumerate((*METHODS, "random_9_1")):
            risk = risks[:, method_index] if method_index < 4 else risks[:, 4:].mean(axis=1)
            for k_index, k in enumerate(data["curve_k"]):
                curves.append({**context, "method": method, "k": int(k), "coverage": float(coverage[k_index]),
                               "risk": float(risk[k_index]),
                               "random_draw_std": float(np.std(risks[k_index, 4:], ddof=1)) if method_index == 4 else 0.})
            area = partial_risk_area(coverage, risk, frozen["common_coverage_lower"])
            areas.append({**context, "method": method, **area})
        audit_checks.append({"config": stem, "n": len(y), "baseline_leak": baseline["total_leak_rate"],
                             "image_auroc_replayed": image_auc, "heat_calibration_enabled": blind["heat_calibration"]["enabled"]})
        benchmark_counter += len(y)
    write_csv(folder / "per_config.csv", results)
    write_csv(folder / "random_trials.csv", random_trials)
    write_csv(folder / "risk_coverage.csv", curves)
    write_csv(folder / "curve_areas.csv", areas)
    write_csv(folder / "heat_swaps.csv", swaps)
    write_csv(folder / "human_review_queue_4shot_seed0_15pct.csv", queue)
    summary = aggregate(results, ("shot", "method", "budget"))
    area_summary = aggregate(areas, ("shot", "method"))
    write_csv(folder / "summary.csv", summary)
    dump(folder / "summary.json", summary)
    dump(folder / "curve_area_summary.json", area_summary)
    primary = next(r for r in summary if r["shot"] == 4 and r["method"] == "distance_9_1" and r["budget"] == .15)
    base = next(r for r in summary if r["shot"] == 4 and r["method"] == "baseline")
    reduction = base["total_leak_rate_mean"] - primary["total_leak_rate_mean"]
    audit = {"status": "PASS", "configs": len(audit_checks), "source_records": benchmark_counter,
             "budget_experiment_rows": len(results), "random_trial_rows": len(random_trials),
             "selection_manifest_sha256": sha256(folder / "selection_manifest.json"),
             "protocol_sha256": frozen["protocol_sha256"], "heat_swap_invariants": "PASS",
             "unchanged_full_auroc": "PASS", "pixel_auroc": "inherited unchanged, maps not modified",
             "equal_actual_budgets": "PASS", "human_reviews_performed": 0,
             "primary_goal": {"method": "distance_9_1", "shot": 4, "budget": .15,
                              "absolute_leak_reduction": reduction,
                              "false_reject_nonincrease": primary["auto_false_reject_rate_mean"] <= base["auto_false_reject_rate_mean"] + 1e-12,
                              "met": reduction >= .05 - 1e-12 and primary["auto_false_reject_rate_mean"] <= base["auto_false_reject_rate_mean"] + 1e-12},
             "evaluation_seconds": time.perf_counter()-started, "configs_audit": audit_checks,
             "evaluation_code_sha256": {p.relative_to(ROOT).as_posix(): sha256(p) for p in sorted((ROOT / "part3_selective").glob("*.py"))}}
    dump(folder / "audit.json", audit)
    print(f"[evaluation] PASS: {len(audit_checks)} configs; primary goal met={audit['primary_goal']['met']}; leak reduction={reduction:.6f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("select", "evaluate", "all"))
    parser.add_argument("--results-dir", type=Path, default=Path("results_part3"))
    args = parser.parse_args()
    if args.stage in ("all", "select"):
        freeze_lists(args.results_dir)
    if args.stage in ("all", "evaluate"):
        evaluate_lists(args.results_dir)


if __name__ == "__main__":
    main()
