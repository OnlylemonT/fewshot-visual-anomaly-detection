"""Run the Part 1 template-difference baseline and evaluate it."""

from __future__ import annotations

import argparse
import csv
import json
import os
import time

import numpy as np
from PIL import Image

from .config import (
    CATEGORIES,
    DATA_ROOT,
    N_CALIBRATION,
    PIXEL_EVAL_SIZE,
    RESULTS_DIR,
    SEEDS,
    SHOTS,
    THRESHOLD_PERCENTILE,
)
from .dataset import category_paths, list_sorted_files, save_references, select_reference_files
from .metrics import average_precision_score, roc_auc_score
from .preprocess import colormap, load_rgb
from .template_diff import TemplateDifferenceBaseline


def _resize_mask(mask: np.ndarray, size: int) -> np.ndarray:
    pil = Image.fromarray(mask)
    pil = pil.resize((size, size), Image.NEAREST)
    return np.asarray(pil, dtype=np.uint8)


def _evaluate_config(data_root, category, shot, seed, ref_files, calibration_files,
                     results_dir=None, tag="v1", align=False, cue="rgb",
                     aggregation="max"):
    """Score every test image and return image/pixel metrics for one config."""
    csv_path = None
    if results_dir is not None:
        csv_path = os.path.join(results_dir, f"{category}_shot{shot}_seed{seed}_scores_{tag}.csv")
        if os.path.exists(csv_path):
            raise FileExistsError(f"Preserve existing score export: {csv_path}")
    paths = category_paths(data_root, category)
    baseline = TemplateDifferenceBaseline(
        [os.path.join(paths["train_good"], f) for f in ref_files],
        align=align, cue=cue, aggregation=aggregation,
    )

    # Calibration scores -> OK/NG threshold.
    cal_scores = []
    for f in calibration_files:
        score, _, _ = baseline.score_image(os.path.join(paths["train_good"], f), full_resolution=False)
        cal_scores.append(score)
    threshold = float(np.percentile(cal_scores, THRESHOLD_PERCENTILE))

    records = []
    pixel_scores = []
    pixel_labels = []

    def _process(folder, label, mask_folder=None):
        for f in list_sorted_files(folder):
            img_path = os.path.join(folder, f)
            score, smooth_map, _ = baseline.score_image(img_path, full_resolution=False)
            records.append({"file": f, "label": label, "score": score})

            # Pixel-level map at the evaluation resolution.
            pixel_scores.append(smooth_map)
            if mask_folder is not None:
                # VisA masks are PNG with the same stem as the JPG image.
                mask_name = os.path.splitext(f)[0] + ".png"
                mask = np.asarray(Image.open(os.path.join(mask_folder, mask_name)).convert("L"))
                pixel_labels.append((_resize_mask(mask, PIXEL_EVAL_SIZE) > 0).astype(np.uint8))
            else:
                pixel_labels.append(np.zeros((PIXEL_EVAL_SIZE, PIXEL_EVAL_SIZE), dtype=np.uint8))

    _process(paths["test_good"], 0)
    _process(paths["test_bad"], 1, mask_folder=paths["mask_bad"])

    labels = np.array([r["label"] for r in records], dtype=np.uint8)
    scores = np.array([r["score"] for r in records], dtype=np.float64)
    image_auroc = roc_auc_score(labels, scores)
    image_ap = average_precision_score(labels, scores)

    # OK/NG predictions for every test image (threshold from calibration only).
    preds = (scores > threshold).astype(np.uint8)
    if results_dir is not None:
        os.makedirs(results_dir, exist_ok=True)
        with open(csv_path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["file", "label", "score", "threshold", "pred", "error"])
            for r, s, p in zip(records, scores, preds):
                if r["label"] == 0 and p == 1:
                    err = "FP"
                elif r["label"] == 1 and p == 0:
                    err = "FN"
                else:
                    err = ""
                writer.writerow([r["file"], r["label"], float(s), threshold, p, err])

    px_scores = np.concatenate([m.ravel() for m in pixel_scores]).astype(np.float32)
    px_labels = np.concatenate([m.ravel() for m in pixel_labels]).astype(np.uint8)
    pixel_auroc = roc_auc_score(px_labels, px_scores)

    # False-positive rate of the OK/NG decision on good test images.
    good_scores = scores[labels == 0]
    fpr = float(np.mean(good_scores > threshold)) if good_scores.size else float("nan")

    return {
        "threshold": threshold,
        "calibration_files": list(calibration_files),
        "calibration_scores": cal_scores,
        "image_auroc": image_auroc,
        "image_ap": image_ap,
        "pixel_auroc": pixel_auroc,
        "ok_ng_fpr_on_good": fpr,
        "baseline": {"align": align, "cue": cue, "aggregation": aggregation},
        "n_test_images": int(len(records)),
        "n_pixels": int(px_scores.size),
    }


def _save_examples(data_root, category, shot, seed, out_dir, n=5, align=False,
                   cue="rgb", aggregation="max"):
    """Render input / heatmap / ground-truth triptychs for a few bad samples."""
    paths = category_paths(data_root, category)
    train_files = list_sorted_files(paths["train_good"])
    ref_files = select_reference_files(train_files, shot, seed)
    baseline = TemplateDifferenceBaseline(
        [os.path.join(paths["train_good"], f) for f in ref_files],
        align=align, cue=cue, aggregation=aggregation,
    )
    bad_files = list_sorted_files(paths["test_bad"])[:n]
    os.makedirs(out_dir, exist_ok=True)
    for f in bad_files:
        img_path = os.path.join(paths["test_bad"], f)
        original = load_rgb(img_path).astype(np.uint8)
        _, smooth_map, full_res = baseline.score_image(img_path)

        norm = full_res - full_res.min()
        span = norm.max() - norm.min()
        heat = colormap(norm / span if span > 0 else np.zeros_like(norm))
        heat = Image.fromarray(heat).resize((original.shape[1], original.shape[0]), Image.BILINEAR)
        heat = np.asarray(heat)

        mask_path = os.path.join(paths["mask_bad"], os.path.splitext(f)[0] + ".png")
        mask = np.asarray(Image.open(mask_path).convert("L"))
        mask_rgb = np.stack([mask, mask, mask], axis=-1)

        row = np.concatenate([original, heat, mask_rgb], axis=1)
        Image.fromarray(row).save(os.path.join(out_dir, f"{os.path.splitext(f)[0]}.png"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Part 1 template-difference baseline")
    parser.add_argument("--data-root", default=DATA_ROOT)
    parser.add_argument("--categories", nargs="+", default=CATEGORIES)
    parser.add_argument("--shots", nargs="+", type=int, default=SHOTS)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--results-dir", default=RESULTS_DIR)
    parser.add_argument("--examples", action="store_true", help="Render qualitative triptychs")
    parser.add_argument("--align", action="store_true", help="Enable ECC translation alignment")
    parser.add_argument("--cue", default="rgb", choices=["rgb", "gray", "gradient", "multi"])
    parser.add_argument("--aggregation", default="max", choices=["top1p", "max", "p999", "p99"])
    parser.add_argument("--tag", default="v1", help="Suffix for result files")
    args = parser.parse_args()

    align = args.align
    references = {}
    summary = []
    os.makedirs(args.results_dir, exist_ok=True)
    summary_path = os.path.join(args.results_dir, f"summary_{args.tag}.json")
    if os.path.exists(summary_path):
        raise FileExistsError(f"Preserve existing results: {summary_path}; select a new tag or results directory")
    manifest_path = os.path.join(args.results_dir, "references.json")
    if os.path.exists(manifest_path):
        with open(manifest_path, encoding="utf-8") as stream:
            references = json.load(stream)
        for category in args.categories:
            train = list_sorted_files(category_paths(args.data_root, category)["train_good"])
            for shot in args.shots:
                for seed in args.seeds:
                    key = f"shot{shot}_seed{seed}"
                    if references.get(category, {}).get(key) != select_reference_files(train, shot, seed):
                        raise ValueError(f"Existing reference selection differs or is missing: {category}/{key}")

    for category in args.categories:
        paths = category_paths(args.data_root, category)
        if not os.path.isdir(paths["train_good"]):
            print(f"[skip] {category}: data not found at {paths['train_good']}")
            continue
        train_files = list_sorted_files(paths["train_good"])
        calibration_files = train_files[:N_CALIBRATION]
        references.setdefault(category, {})

        print(f"[run] {category}  train_good={len(train_files)}")
        for shot in args.shots:
            for seed in args.seeds:
                ref_files = select_reference_files(train_files, shot, seed)
                if len(calibration_files) != N_CALIBRATION or len(ref_files) != shot:
                    raise ValueError(f"Insufficient normal training images: {category}")
                key = f"shot{shot}_seed{seed}"
                if key in references[category] and references[category][key] != ref_files:
                    raise ValueError(f"Existing reference selection differs: {category}/{key}")
                config_path = os.path.join(args.results_dir, f"{category}_shot{shot}_seed{seed}_{args.tag}.json")
                if os.path.exists(config_path):
                    raise FileExistsError(f"Preserve existing configuration: {config_path}")
                references[category][key] = ref_files
                t0 = time.time()
                metrics = _evaluate_config(
                    args.data_root, category, shot, seed, ref_files, calibration_files,
                    results_dir=args.results_dir, tag=args.tag, align=align,
                    cue=args.cue, aggregation=args.aggregation,
                )
                dt = time.time() - t0
                metrics["category"] = category
                metrics["shot"] = shot
                metrics["seed"] = seed
                metrics["wall_seconds"] = round(dt, 2)
                metrics["reference_files"] = ref_files
                summary.append(metrics)
                print(
                    f"  shot={shot} seed={seed}  "
                    f"imgAUROC={metrics['image_auroc']:.4f}  "
                    f"pxAUROC={metrics['pixel_auroc']:.4f}  "
                    f"AP={metrics['image_ap']:.4f}  "
                    f"thr={metrics['threshold']:.3f}  "
                    f"({dt:.1f}s)"
                )
                with open(
                    os.path.join(args.results_dir, f"{category}_shot{shot}_seed{seed}_{args.tag}.json"),
                    "w",
                    encoding="utf-8",
                ) as fh:
                    json.dump(metrics, fh, indent=2, ensure_ascii=False)

            if args.examples:
                _save_examples(
                    args.data_root,
                    category,
                    shot,
                    args.seeds[0],
                    os.path.join(args.results_dir, "examples", args.tag, category, f"shot{shot}"),
                    align=align, cue=args.cue, aggregation=args.aggregation,
                )

    if not os.path.exists(manifest_path):
        save_references(references, manifest_path)
    with open(os.path.join(args.results_dir, f"summary_{args.tag}.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)
    print(f"Done. Wrote {len(summary)} config results to {args.results_dir}")


if __name__ == "__main__":
    main()

