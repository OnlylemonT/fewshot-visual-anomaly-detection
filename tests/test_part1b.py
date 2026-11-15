"""Guard the additional baseline against protocol and score regressions."""
import csv
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from part1b_patchcore.run import PatchCoreBaseline, evaluate_config, main


class FakeExtractor:
    device = 'cpu'

    def __init__(self, features):
        self.features = features
        self.feature_seconds = {str(p): 0.001 for p in features}

    def extract(self, path):
        return self.features[path], 2, 2


class PatchCoreTests(unittest.TestCase):
    def test_low_memory_pixel_auc_matches_sklearn_with_ties(self):
        from scripts.audit_part1b import exact_pixel_auc
        from sklearn.metrics import roc_auc_score
        rng = np.random.default_rng(21)
        for _ in range(20):
            labels = rng.integers(0, 2, 1500)
            scores = rng.normal(size=1500).astype('float32')
            for values in (scores, np.round(scores, 1), np.ones(1500)):
                self.assertAlmostEqual(exact_pixel_auc(labels, values), roc_auc_score(labels, values), places=12)

    def test_exact_search_matches_cosine_with_channel_truncation(self):
        rng = np.random.default_rng(17)
        refs, query = rng.normal(size=(4, 5)).astype('float32'), rng.normal(size=(4, 5)).astype('float32')
        for dim in (0, 3):
            baseline = PatchCoreBaseline(FakeExtractor({'ref': refs, 'query': query}), ['ref'], dim=dim)
            baseline.score('query')
            a, b = (x[:, :dim] if dim else x for x in (refs, query))
            a = a / np.linalg.norm(a, axis=1, keepdims=True)
            b = b / np.linalg.norm(b, axis=1, keepdims=True)
            np.testing.assert_allclose(baseline.last_patch.ravel(), 1 - (b @ a.T).max(axis=1), atol=3e-7)
        with self.assertRaises(ValueError):
            PatchCoreBaseline(FakeExtractor({'ref': refs}), ['ref'], dim=6)

    def test_wrong_resolution_and_missing_manifest_fail_before_model_load(self):
        with patch('sys.argv', ['run', '--resolution', '224']):
            with self.assertRaises(SystemExit):
                main()
        with tempfile.TemporaryDirectory() as folder:
            with patch('sys.argv', ['run', '--references', str(Path(folder) / 'missing.json')]):
                with self.assertRaises(FileNotFoundError):
                    main()

    def test_csv_roundtrip_and_saved_maps_reproduce_scores(self):
        from part1b_patchcore.run import map_from_patch
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            features = {}
            for kind, name, vector in [('train/good', 'ref.jpg', [1., 0.]),
                                       ('train/good', 'cal.jpg', [1., 0.001]),
                                       ('test/good', 'good.jpg', [1., 0.002]),
                                       ('test/bad', 'bad.jpg', [0.9, 0.1])]:
                target = root / 'candle' / kind / name
                target.parent.mkdir(parents=True, exist_ok=True)
                Image.new('RGB', (8, 8)).save(target)
                features[str(target)] = np.tile(np.array(vector, dtype='float32'), (4, 1))
            mask = root / 'candle/ground_truth/bad/bad.png'
            mask.parent.mkdir(parents=True)
            Image.fromarray(np.pad(np.ones((4, 4), dtype='uint8') * 255, 2)).save(mask)
            result = evaluate_config(FakeExtractor(features), str(root), 'candle', 1, 0,
                                     ['ref.jpg'], ['cal.jpg'], str(root / 'results'), 'test', 4, 'bilinear', 0)
            with (root / 'results/candle_shot1_seed0_scores_test.csv').open() as stream:
                reader = csv.DictReader(stream)
                self.assertEqual(reader.fieldnames, ['file', 'label', 'score', 'threshold', 'pred', 'error'])
                rows = list(reader)
            for row, kind in zip(rows, ('good', 'bad')):
                self.assertEqual(float(row['threshold']), result['threshold'])
                self.assertEqual(int(row['pred']), int(float(row['score']) > result['threshold']))
                patch_map = np.load(root / 'results/anomaly_maps/candle/shot1_seed0' / kind / (Path(row['file']).stem + '.npy'))
                self.assertEqual(float(row['score']), float(map_from_patch(patch_map).max()))


if __name__ == '__main__':
    unittest.main()
