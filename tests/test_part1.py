"""Protect exact score exports and optional display work using synthetic images."""
import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from part1_baseline.template_diff import TemplateDifferenceBaseline
from part1_baseline.run import _evaluate_config


class TemplateTests(unittest.TestCase):
    def test_existing_score_export_is_preserved_before_loading_data(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'candle_shot1_seed0_scores_v1.csv'
            path.write_text('frozen result','utf-8')
            with self.assertRaises(FileExistsError):
                _evaluate_config('missing-data','candle',1,0,[],[],folder)
            self.assertEqual(path.read_text('utf-8'),'frozen result')

    def test_skipping_original_size_map_does_not_change_scores(self):
        with tempfile.TemporaryDirectory() as folder:
            rng = np.random.default_rng(13)
            paths = []
            for i in range(3):
                path = Path(folder) / f'{i}.png'
                Image.fromarray(rng.integers(0, 256, (43, 57, 3), dtype=np.uint8)).save(path)
                paths.append(str(path))
            for cue in ('rgb', 'gray', 'gradient', 'multi'):
                model = TemplateDifferenceBaseline(paths[:2], cue=cue)
                score, amap, full = model.score_image(paths[2])
                other, other_map, skipped = model.score_image(paths[2], full_resolution=False)
                # OpenCV float32 SIMD kernels may differ by a few ULPs between
                # repeated calls on Linux. Keep a four-epsilon bound instead
                # of requiring bitwise equality across allocations/platforms.
                tolerance = 4 * np.finfo(np.float32).eps
                np.testing.assert_allclose(score, other, rtol=tolerance, atol=tolerance)
                np.testing.assert_allclose(amap, other_map, rtol=tolerance, atol=tolerance)
                self.assertEqual(full.shape, (43, 57))
                self.assertIsNone(skipped)

    def test_csv_preserves_precision_near_threshold(self):
        score, threshold = 0.123456789123, 0.123456788123
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for kind in ('train/good', 'test/good', 'test/bad', 'ground_truth/bad'):
                (root/'candle'/kind).mkdir(parents=True)
            for kind in ('test/good', 'test/bad'):
                (root/'candle'/kind/'sample.png').touch()
            Image.new('L', (2, 2), 255).save(root/'candle/ground_truth/bad/sample.png')
            result = (score, np.full((448, 448), score, np.float32), None)
            with patch('part1_baseline.run.TemplateDifferenceBaseline') as cls:
                cls.return_value.score_image.side_effect = [(threshold, None, None)]*20+[result, result]
                metrics = _evaluate_config(str(root), 'candle', 1, 0, ['ref'], ['cal']*20, str(root))
            with (root/'candle_shot1_seed0_scores_v1.csv').open(newline='') as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(float(rows[0]['score']), score)
            self.assertEqual(float(rows[0]['threshold']), threshold)
            self.assertEqual(int(rows[0]['pred']), int(score > threshold))
            self.assertEqual(len(metrics['calibration_scores']), 20)


if __name__ == '__main__':
    unittest.main()
