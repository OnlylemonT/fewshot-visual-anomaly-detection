"""Protocol/metric edge cases that would invalidate a Part1/Part2 comparison."""
import copy
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from sklearn.metrics import average_precision_score as sklearn_ap
from sklearn.metrics import roc_auc_score as sklearn_auc

from part1_baseline.metrics import average_precision_score, roc_auc_score
from part2_anomalydino.protocol import load_references


class SharedMetricTests(unittest.TestCase):
    def test_equal_scores_are_order_invariant(self):
        for labels in ([0, 1], [1, 0]):
            self.assertEqual(roc_auc_score(labels, [0.5, 0.5]), 0.5)
            self.assertEqual(average_precision_score(labels, [0.5, 0.5]), 0.5)

    def test_grouped_scores_match_sklearn(self):
        rng = np.random.default_rng(19)
        for _ in range(50):
            labels = rng.integers(0, 2, 100)
            scores = rng.integers(0, 5, 100).astype(np.float32)
            self.assertAlmostEqual(roc_auc_score(labels, scores), sklearn_auc(labels, scores), places=12)
            self.assertAlmostEqual(average_precision_score(labels, scores), sklearn_ap(labels, scores), places=12)


class ReferenceTests(unittest.TestCase):
    def test_missing_manifest_never_resamples(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(FileNotFoundError):
                load_references(Path(folder) / "missing.json", Path(folder))

    def test_calibration_or_wrong_seed_is_rejected(self):
        from part1_baseline.config import CATEGORIES
        from part2_anomalydino.protocol import expected_references
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for category in CATEGORIES:
                train = root / category / "train" / "good"
                train.mkdir(parents=True)
                for i in range(50):
                    (train / f"{i:04}.JPG").touch()
            manifest = expected_references(root)
            target = root / "references.json"
            target.write_text(json.dumps(manifest), encoding="utf-8")
            load_references(target, root)
            for replacement in (["0000.JPG"], ["0021.JPG"], []):
                modified = copy.deepcopy(manifest)
                modified[CATEGORIES[0]]["shot1_seed0"] = replacement
                target.write_text(json.dumps(modified), encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_references(target, root)


class AggregationTests(unittest.TestCase):
    def test_baseline_summary_rejects_duplicate_and_wrong_categories(self):
        from part1_baseline.config import CATEGORIES, SHOTS, SEEDS
        from part1_baseline.summarize import main
        records = [{"category": c, "shot": k, "seed": s,
                    "image_auroc": .7, "pixel_auroc": .8}
                   for c in CATEGORIES for k in SHOTS for s in SEEDS]
        wrong_categories = copy.deepcopy(records)
        for record in wrong_categories:
            if record["category"] == CATEGORIES[0]:
                record["category"] = "unexpected_category"
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "summary_review.json"
            argv = ["summarize", "--results-dir", folder, "--tag", "review"]
            for invalid in (records + [records[0]], wrong_categories):
                target.write_text(json.dumps(invalid), encoding="utf-8")
                with patch("sys.argv", argv), self.assertRaises(ValueError), redirect_stdout(io.StringIO()):
                    main()

    def test_category_variance_is_not_seed_variance(self):
        from part1_baseline.config import CATEGORIES, SHOTS, SEEDS
        from part2_anomalydino.summarize import aggregate
        records = [{"category": c, "shot": k, "seed": s,
                    "image_auroc": i / 10, "image_ap": i / 10, "pixel_auroc": i / 10}
                   for i, c in enumerate(CATEGORIES) for k in SHOTS for s in SEEDS]
        macro = [r for r in aggregate(records) if r["category"] == "MACRO"]
        self.assertTrue(all(r["std"] == 0 for r in macro))
        with self.assertRaises(ValueError):
            aggregate(records[:-1])


if __name__ == "__main__":
    unittest.main()
