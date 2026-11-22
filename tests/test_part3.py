"""Independent small examples for selective evaluation and label-free selection."""
import unittest
import hashlib
import json
from pathlib import Path
import tempfile
import numpy as np
from part3_selective.core import (calibration, common_count, heat_calibration, heat_strength,
                                 local_peak, online_review, quotas, rankings, select)
from part3_selective.metrics import evaluate, fnr_at_fpr, partial_risk_area


class SelectiveTests(unittest.TestCase):
    def test_budget_rounding_and_empty_side(self):
        self.assertEqual(quotas(5), (4, 1))
        self.assertEqual(quotas(15), (13, 2))
        self.assertEqual(common_count(np.zeros(100, bool), .15), 4)
        self.assertEqual(common_count(np.ones(100, bool), .15), 0)
        pred = np.array([False]*14 + [True]*6)
        self.assertEqual(common_count(pred, .15), 3)
        self.assertEqual(common_count(pred, 0), 0)

    def test_ties_and_random_are_input_order_invariant(self):
        ids = np.array(["z", "a", "m", "b", "c", "d"])
        scores = np.array([0, 0, 0, 2, 2, 2.])
        stats = {"threshold": 1, "scale": 1}
        permutation = np.array([4, 0, 5, 3, 2, 1])
        for seed in (None, 0, 99):
            a = rankings(ids, scores, stats, random_seed=seed)
            b = rankings(ids[permutation], scores[permutation], stats, random_seed=seed)
            self.assertEqual(list(ids[a[0]]), list(ids[permutation][b[0]]))
            self.assertEqual(list(ids[a[1]]), list(ids[permutation][b[1]]))
        with self.assertRaises(ValueError):
            rankings(["a", "a"], [0, 1], stats)

    def test_heat_cannot_change_ng_or_review_budget(self):
        ids = [str(i) for i in range(20)]
        scores = np.linspace(0, 2, 20)
        stats = {"threshold": 1, "scale": 1}
        plain = rankings(ids, scores, stats)
        heat = rankings(ids, scores, stats, np.linspace(1, 0, 20))
        np.testing.assert_array_equal(plain[1], heat[1])
        for ratio in ("9:1", "10:0"):
            self.assertEqual(select(plain, 20, 5, ratio).sum(), select(heat, 20, 5, ratio).sum())
        with self.assertRaises(ValueError):
            select(plain, 20, 20, "10:0")

    def test_local_peak_matches_manual_foreground_neighbors(self):
        values = np.ones((3, 3))
        values[1, 1] = 9
        mask = np.ones((3, 3), bool)
        self.assertEqual(local_peak(values, mask), 8)
        mask[:] = False
        self.assertIsNone(local_peak(values, mask))
        mask[1, :] = True
        self.assertIsNone(local_peak(values, mask))
        mask[0, 1] = True
        self.assertAlmostEqual(local_peak(values, mask), 8)
        with self.assertRaises(ValueError):
            local_peak(values, mask.astype(int))

    def test_calibration_and_degenerate_cases(self):
        stats = calibration([1]*20)
        self.assertFalse(stats["online_enabled"])
        self.assertFalse(online_review([1, 1.01], stats).any())
        stats = calibration([0]*19 + [1])
        self.assertEqual(stats["scale_source"], "population_std")
        self.assertFalse(heat_calibration([1]*20)["enabled"])
        self.assertFalse(heat_calibration([None]*20)["enabled"])
        heat = heat_calibration(np.arange(20))
        np.testing.assert_array_equal(heat_strength([None, -100, 100], heat), [0, 0, 1])
        with self.assertRaises(ValueError):
            calibration([1]*19)

    def test_review_is_not_counted_as_a_correct_human_decision(self):
        # All three positive items are original FNs. Deferring one reduces total
        # leak from 1 to 2/3, but every remaining automatic decision is wrong.
        result = evaluate([1, 1, 1, 0], [0, 0, 0, 2], 1, [1, 0, 0, 0])
        self.assertEqual(result["total_leak_rate"], 2/3)
        self.assertEqual(result["selective_risk"], 1)
        self.assertEqual(result["REVIEW_defect"], 1)
        self.assertEqual(result["coverage"], .75)
        all_review = evaluate([0, 1], [0, 2], 1, [1, 1])
        self.assertIsNone(all_review["selective_risk"])
        self.assertIsNone(all_review["auto_subset_fnr_at_fpr05"])

    def test_roc_ties_do_not_split_a_group(self):
        result = fnr_at_fpr([0, 1], [1, 1])
        self.assertEqual(result["fnr"], 1)
        self.assertEqual(result["fpr"], 0)
        self.assertEqual(fnr_at_fpr([1, 0, 1, 0], [4, 3, 2, 1])["fnr"], .5)
        self.assertIsNone(fnr_at_fpr([1, 1], [0, 1]))

    def test_partial_area_constant_risk(self):
        result = partial_risk_area([1, .9, .85], [.2, .2, .2])
        self.assertAlmostEqual(result["area"], .03)
        self.assertAlmostEqual(result["normalized_area"], .2)

    def test_local_peak_against_independent_loop(self):
        rng = np.random.default_rng(17)
        for _ in range(20):
            values, mask = rng.normal(size=(5, 6)), rng.random((5, 6)) > .4
            candidates = []
            for y, x in zip(*np.where(mask)):
                neighbors = [values[yy, xx] for yy in range(max(0, y-1), min(5, y+2))
                             for xx in range(max(0, x-1), min(6, x+2))
                             if mask[yy, xx] and (yy, xx) != (y, x)]
                if len(neighbors) >= 3:
                    candidates.append(values[y, x]-np.mean(neighbors))
            self.assertAlmostEqual(local_peak(values, mask), max(candidates))

    def test_empirical_roc_against_sklearn(self):
        from sklearn.metrics import roc_curve
        rng = np.random.default_rng(23)
        for _ in range(30):
            y = rng.integers(0, 2, 80)
            scores = rng.integers(0, 6, 80)
            fpr, tpr, _ = roc_curve(y, scores, drop_intermediate=False)
            expected = 1 - max(tpr[fpr <= .05])
            self.assertAlmostEqual(fnr_at_fpr(y, scores)["fnr"], expected)

    def test_macro_standard_deviation_is_across_reference_seeds(self):
        from part1_baseline.config import CATEGORIES, SEEDS
        from part3_selective.run import aggregate
        rows = [{"category": c, "seed": s, "shot": 4, "method": "x", "value": i/10}
                for i, c in enumerate(CATEGORIES) for s in SEEDS]
        result = aggregate(rows, ("shot", "method"))[0]
        self.assertEqual(result["value_std"], 0)
        with self.assertRaises(ValueError):
            aggregate(rows[:-1], ("shot", "method"))

    def test_cache_identity_and_missing_cache_fail_closed(self):
        from part3_selective.prepare import CacheReader
        identity = {"device": "cuda:0", "model": "test_frozen_identity"}
        fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:24]
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary) / fingerprint
            folder.mkdir()
            (folder / "identity.json").write_text(json.dumps(identity), encoding="utf-8")
            reader = CacheReader(folder, identity)
            image_path = Path(temporary) / "sample.jpg"
            image_path.write_bytes(b"synthetic cache identity test")
            with self.assertRaises(FileNotFoundError):
                reader.get(image_path)
            with self.assertRaises(ValueError):
                CacheReader(folder, {**identity, "device": "cpu"})

    def test_invalid_foreground_cache_is_not_silently_replaced(self):
        from part3_selective.prepare import CacheReader
        identity = {"device": "cuda:0"}
        fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:24]
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary) / fingerprint
            folder.mkdir()
            (folder / "identity.json").write_text(json.dumps(identity), encoding="utf-8")
            image_path = Path(temporary) / "sample.jpg"
            image_path.write_bytes(b"synthetic foreground test")
            image_hash = hashlib.sha256(image_path.read_bytes()).hexdigest()
            key = hashlib.sha256(f"{image_hash}|None".encode()).hexdigest()
            np.savez(folder / (key+".npz"), mask=np.ones(1024, dtype=int), grid=np.array([32, 32]))
            with self.assertRaises(ValueError):
                CacheReader(folder, identity).get(image_path)

    def test_source_checksum_accepts_only_line_ending_conversion(self):
        from part3_selective.prepare import verify_source_checksum
        lf, crlf = b"unchanged code\nsecond line\n", b"unchanged code\r\nsecond line\r\n"
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "source.py"
            for content in (lf, crlf):
                path.write_bytes(content)
                for expected in (lf, crlf):
                    verify_source_checksum(path, hashlib.sha256(expected).hexdigest())
                with self.assertRaises(ValueError):
                    verify_source_checksum(path, hashlib.sha256(b"altered code\n").hexdigest())


if __name__ == "__main__":
    unittest.main()
