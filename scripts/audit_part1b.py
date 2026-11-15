"""Audit complete PatchCore-lite outputs, including pixel AUROC from saved maps."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score

from part1_baseline.config import CATEGORIES, SHOTS, SEEDS
from part1b_patchcore.run import map_from_patch, sha256
from part2_anomalydino.protocol import load_references
from part2_anomalydino.summarize import aggregate


def exact_pixel_auc(labels, scores):
    """Exact pair-count AUROC with ties; avoid building a huge full ROC curve."""
    labels = np.asarray(labels, dtype=bool)
    scores = np.asarray(scores)
    negatives = np.sort(scores[~labels])
    positives = scores[labels]
    if not len(negatives) or not len(positives):
        return float('nan')
    left = np.searchsorted(negatives, positives, side='left')
    right = np.searchsorted(negatives, positives, side='right')
    return float(np.sum(left.astype(np.float64) + right) / (2.0 * len(negatives) * len(positives)))


def audit(root, data, references, tag, check_pixels=False):
    refs = load_references(references, data)
    identity = json.loads((root / 'run_manifest.json').read_text(encoding='utf-8'))
    assert identity['resolution'] == 448
    assert identity['extractor_sha256'] == sha256(Path(__file__).resolve().parents[1] / 'part1b_patchcore/run.py')
    assert identity['metrics_sha256'] == sha256(Path('part1_baseline/metrics.py'))
    assert identity['preprocess_sha256'] == sha256(Path('part1_baseline/preprocess.py'))
    assert identity['manifest_sha256'] == sha256(references)
    payload = {k: v for k, v in identity.items() if k != 'run_id'}
    assert hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest() == identity['run_id']
    from part1_baseline.dataset import category_paths
    inputs = [(path.relative_to(data).as_posix(), sha256(path))
              for category in CATEGORIES
              for folder in category_paths(str(data), category).values()
              for path in sorted(Path(folder).iterdir())]
    assert hashlib.sha256(json.dumps(inputs).encode()).hexdigest() == identity['dataset_sha256']
    summary = json.loads((root / f'summary_{tag}.json').read_text(encoding='utf-8'))
    rows_by_shot = aggregate(summary)  # Reject missing, duplicate and extra configurations.
    count = 0
    for result in summary:
        c, k, s = result['category'], result['shot'], result['seed']
        assert result['run_id'] == identity['run_id']
        for field in ('backbone', 'layer', 'resolution', 'sigma', 'upsample', 'dim', 'device'):
            assert result[field] == identity[field]
        for field in ('mean_feature_seconds', 'mean_scoring_seconds', 'mean_inference_seconds'):
            assert np.isfinite(result[field]) and result[field] > 0
        assert result['resolution'] == 448
        train = sorted(p.name for p in (data / c / 'train/good').iterdir())
        assert result['calibration_files'] == train[:20]
        assert result['reference_files'] == refs[c][f'shot{k}_seed{s}']
        assert not set(result['reference_files']).intersection(result['calibration_files'])
        assert len(result['calibration_scores']) == 20
        assert float(np.percentile(result['calibration_scores'], 95)) == result['threshold']
        prefix = f'{c}_shot{k}_seed{s}'
        assert json.loads((root / f'{prefix}_{tag}.json').read_text(encoding='utf-8')) == result
        with (root / f'{prefix}_scores_{tag}.csv').open(encoding='utf-8', newline='') as stream:
            reader = csv.DictReader(stream)
            assert reader.fieldnames == ['file', 'label', 'score', 'threshold', 'pred', 'error']
            rows = list(reader)
        expected = [(p.name, label, kind) for label, kind in [(0, 'good'), (1, 'bad')]
                    for p in sorted((data / c / 'test' / kind).iterdir())]
        assert [(r['file'], int(r['label'])) for r in rows] == [(f, l) for f, l, _ in expected]
        assert result['n_test_images'] == len(expected)
        assert result['n_pixels'] == len(expected) * 448 * 448
        scores, labels, pixel_scores, pixel_labels = [], [], [], []
        for row, (filename, label, kind) in zip(rows, expected):
            score, threshold, pred = float(row['score']), float(row['threshold']), int(row['pred'])
            assert np.isfinite(score) and threshold == result['threshold']
            assert pred == int(score > threshold)
            assert row['error'] == ('FP' if pred and not label else 'FN' if label and not pred else '')
            patch = np.load(root / 'anomaly_maps' / c / f'shot{k}_seed{s}' / kind / (Path(filename).stem + '.npy'))
            stride = 2 ** (int(result['layer'][-1]) + 1)
            assert patch.shape == (448 // stride, 448 // stride) and np.isfinite(patch).all()
            amap = map_from_patch(patch, result['sigma'], result['upsample'])
            assert float(amap.max()) == score
            scores.append(score)
            labels.append(label)
            if check_pixels:
                pixel_scores.append(amap.ravel())
                if label:
                    with Image.open(data / c / 'ground_truth/bad' / (Path(filename).stem + '.png')) as image:
                        mask = np.asarray(image.convert('L').resize((448, 448), Image.Resampling.NEAREST)) > 0
                else:
                    mask = np.zeros((448, 448), dtype=bool)
                pixel_labels.append(mask.ravel())
        assert abs(roc_auc_score(labels, scores) - result['image_auroc']) < 1e-12
        assert abs(average_precision_score(labels, scores) - result['image_ap']) < 1e-12
        ls, ss = np.asarray(labels), np.asarray(scores)
        assert float(np.mean(ss[ls == 0] > result['threshold'])) == result['ok_ng_fpr_on_good']
        assert float(np.mean(ss[ls == 1] <= result['threshold'])) == result['ok_ng_fnr_on_bad']
        if check_pixels:
            assert abs(exact_pixel_auc(np.concatenate(pixel_labels), np.concatenate(pixel_scores)) - result['pixel_auroc']) < 1e-12
        assert np.isfinite([result[m] for m in ('image_auroc', 'image_ap', 'pixel_auroc')]).all()
        count += len(rows)
        print(f'PASS {prefix}: {len(rows)} scores/maps' + (' + pixel AUROC' if check_pixels else ''), flush=True)
    with (root / 'summary_by_shot.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows_by_shot[0]))
        writer.writeheader()
        writer.writerows(rows_by_shot)
    output = dict(status='PASS', configs=len(summary), image_records=count, patch_maps=count,
                  pixel_metrics_recomputed=check_pixels, run_id=identity['run_id'],
                  pixel_audit='exact positive/negative pair counts with half credit for ties; validated vs sklearn')
    (root / 'audit.json').write_text(json.dumps(output, indent=2), encoding='utf-8')
    print(output, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results-dir', type=Path, default=Path('results_part1b/reviewed448'))
    p.add_argument('--data-root', type=Path, default=Path('data/VisA_pytorch/1cls'))
    p.add_argument('--references', type=Path, default=Path('results_part1/references.json'))
    p.add_argument('--tag', default='reviewed448')
    p.add_argument('--check-pixels', action='store_true')
    a = p.parse_args()
    audit(a.results_dir, a.data_root, a.references, a.tag, a.check_pixels)
