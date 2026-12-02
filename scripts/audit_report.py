"""Read-only cross-method audit and an exact expectation for random review."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import cv2
from PIL import Image
from scipy.ndimage import gaussian_filter
from sklearn.metrics import roc_auc_score, average_precision_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from part1_baseline.config import CATEGORIES, SHOTS, SEEDS
from part2_anomalydino.protocol import load_references
from part2_anomalydino.summarize import aggregate
from part3_selective.prepare import dump, read_json, sha256, verify_source_checksum, write_csv
from part3_selective.run import aggregate as selective_aggregate


def rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def exact_pixel_auc(labels, scores):
    """P(S+ > S-) + .5 P(S+ = S-), independent of the rank-sum implementation."""
    y, scores = np.asarray(labels, dtype=bool), np.asarray(scores)
    negative, positive = np.sort(scores[~y]), scores[y]
    left = np.searchsorted(negative, positive, side='left')
    right = np.searchsorted(negative, positive, side='right')
    return float(np.sum(left.astype(np.float64)+right)/(2.*len(negative)*len(positive)))


def expected_random_errors(fn, fp, n_ok, n_ng, review_ok, review_ng):
    """Expected remaining errors under uniform sampling without replacement per side."""
    if not (0 <= fn <= n_ok and 0 <= fp <= n_ng and
            0 <= review_ok <= n_ok and 0 <= review_ng <= n_ng):
        raise ValueError('Invalid side counts or review quotas')
    return (fn*(1-review_ok/n_ok) if n_ok else 0.,
            fp*(1-review_ng/n_ng) if n_ng else 0.)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--references', type=Path, required=True)
    p.add_argument('--baseline-results', type=Path, required=True)
    p.add_argument('--baseline-tag', default='audit20261128')
    p.add_argument('--legacy-baseline', type=Path, required=True)
    p.add_argument('--part2-results', type=Path, required=True)
    p.add_argument('--part3-results', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--pixels', action='store_true')
    p.add_argument('--dino-only', action='store_true', help='Audit frozen DINO while an independent baseline replay is running')
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    refs = load_references(args.references, args.data_root)
    baseline = [] if args.dino_only else read_json(args.baseline_results/f'summary_{args.baseline_tag}.json')
    legacy = read_json(args.legacy_baseline/'summary_v1_corrected.json')
    dino = read_json(args.part2_results/'summary.json')
    legacy_map = {(r['category'],r['shot'],r['seed']):r for r in legacy}
    for records in (legacy,dino,*([baseline] if baseline else [])):aggregate(records)
    identity=read_json(args.part2_results/'run_manifest.json')
    for field, path in [('runner_sha256','part2_anomalydino/runner.py'),('backend_sha256','part2_anomalydino/backend.py'),('metrics_sha256','part1_baseline/metrics.py')]:
        verify_source_checksum(ROOT/path,identity[field])
    assert identity['manifest_sha256']==sha256(args.references)
    checks=[];pixel_checks=[];maximum_metric_delta=0.;n_images=0
    dataset_counts=[]
    for cat in CATEGORIES:
        train=sorted(p.name for p in (args.data_root/cat/'train/good').iterdir())
        expected=[(path.name,label,kind) for label,kind in [(0,'good'),(1,'bad')] for path in sorted((args.data_root/cat/'test'/kind).iterdir())]
        dataset_counts.append({'category':cat,'normal_training':len(train),'normal_test':sum(label==0 for _,label,_ in expected),'defect_test':sum(label==1 for _,label,_ in expected)})
        for method,records,folder in [('template',baseline,args.baseline_results),('dino',dino,args.part2_results)]:
            for r in [r for r in records if r['category']==cat]:
                shot,seed=r['shot'],r['seed'];name=f'{cat}_shot{shot}_seed{seed}'
                assert r['reference_files']==refs[cat][f'shot{shot}_seed{seed}']
                assert not set(r['reference_files']).intersection(train[:20])
                assert r['calibration_files']==train[:20] and len(r['calibration_scores'])==20
                assert float(np.percentile(r['calibration_scores'],95))==r['threshold']
                filename=f'{name}_scores_{args.baseline_tag}.csv' if method=='template' else f'{name}_scores.csv'
                table=rows(folder/filename)
                assert [(row['file'],int(row['label'])) for row in table]==[(f,l) for f,l,_ in expected]
                y=np.array([int(row['label']) for row in table]);scores=np.array([float(row['score']) for row in table]);pred=scores>r['threshold']
                for row,decision,label in zip(table,pred,y):
                    assert float(row['threshold'])==r['threshold'] and int(row['pred'])==decision
                    assert row['error']==('FP' if decision and not label else 'FN' if label and not decision else '')
                for metric,value in [('image_auroc',roc_auc_score(y,scores)),('image_ap',average_precision_score(y,scores))]:
                    assert abs(value-r[metric])<1e-12
                if method=='template':
                    old=legacy_map[(cat,shot,seed)]
                    delta=max(abs(r[key]-old[key]) for key in ['image_auroc','image_ap','pixel_auroc','threshold'])
                    maximum_metric_delta=max(maximum_metric_delta,delta)
                n_images+=len(table)
                checks.append({'method':method,'category':cat,'shot':shot,'seed':seed,'records':len(table),'image_auroc':r['image_auroc'],'pixel_auroc':r['pixel_auroc']})
                if args.pixels and method=='dino':
                    parts=[];labels=[]
                    for filename,label,kind in expected:
                        patch=np.load(folder/'anomaly_maps'/cat/f'shot{shot}_seed{seed}'/kind/(Path(filename).stem+'.npy'),allow_pickle=False)
                        assert patch.shape==(32,32) and np.isfinite(patch).all()
                        # Match official src.utils.dists2map exactly; color scaling is display-only.
                        amap=gaussian_filter(cv2.resize(patch,(448,448),interpolation=cv2.INTER_LINEAR),sigma=4)
                        parts.append(amap.ravel())
                        mask=np.asarray(Image.open(args.data_root/cat/'ground_truth/bad'/(Path(filename).stem+'.png')).convert('L').resize((448,448),Image.Resampling.NEAREST))>0 if label else np.zeros((448,448),bool)
                        labels.append(mask.ravel())
                    value=exact_pixel_auc(np.concatenate(labels),np.concatenate(parts))
                    assert abs(value-r['pixel_auroc'])<1e-12,(name,value,r['pixel_auroc'])
                    pixel_checks.append({'config':name,'pixel_auroc':value})
                print(f'PASS {method}/{name}',flush=True)
    analytic=[];conditional=[]
    selective_rows=rows(args.part3_results/'per_config.csv')
    bases={r['config']:r for r in selective_rows if r['method']=='baseline'}
    for row in selective_rows:
        context={k:(int(row[k]) if k in ('shot','seed') else row[k]) for k in ['config','category','shot','seed']}
        if row['method']=='baseline':continue
        if row['method']=='random_9_1':
            # Analytic hypergeometric expectation. It uses truth only in evaluation.
            base=bases[row['config']]
            n_ok=float(base['OK_normal'])+float(base['OK_defect']);n_ng=float(base['NG_normal'])+float(base['NG_defect'])
            k=int(round(float(row['reviewed'])));ng=(k+5)//10;ok=k-ng
            fn,fp=expected_random_errors(float(base['auto_fn']),float(base['auto_fp']),n_ok,n_ng,ok,ng)
            analytic.append({**context,'budget':float(row['budget']),'total_leak_rate':fn/float(base['n_defects']),'auto_false_reject_rate':fp/float(base['n_normal']),'selective_risk':(fn+fp)/(float(base['n'])-k),'mc_leak':float(row['total_leak_rate'])})
        # A ratio of Monte Carlo mean counts is not the mean conditional error rate.
        # Report conditional rates only for deterministic policies here.
        if row['method']=='random_9_1':continue
        automatic_positive=float(row['OK_defect'])+float(row['NG_defect']);automatic_negative=float(row['OK_normal'])+float(row['NG_normal'])
        conditional.append({**context,'method':row['method'],'budget':float(row['budget']),'conditional_fnr':float(row['auto_fn'])/automatic_positive if automatic_positive else None,'conditional_fpr':float(row['auto_fp'])/automatic_negative if automatic_negative else None,'review_fraction':float(row['reviewed'])/float(row['n'])})
    analytic_summary=selective_aggregate(analytic,('shot','budget'))
    conditional_summary=selective_aggregate(conditional,('shot','method','budget'))
    write_csv(args.output/'analytic_random_per_config.csv',analytic)
    write_csv(args.output/'analytic_random_summary.csv',analytic_summary)
    write_csv(args.output/'conditional_rates.csv',conditional_summary)
    write_csv(args.output/'dataset_counts.csv',dataset_counts)
    write_csv(args.output/'metric_checks.csv',checks)
    dump(args.output/'audit.json',{'status':'PASS','methods_checked':['dino'] if args.dino_only else ['template','dino'],'configs_per_method':72,'image_records_checked':n_images,'dino_pixel_configs_recomputed':len(pixel_checks),'maximum_baseline_metric_or_threshold_delta':None if args.dino_only else maximum_metric_delta,'analytic_random_evaluation_rows':len(analytic),'references_sha256':sha256(args.references),'input_hashes':{'legacy_summary':sha256(args.legacy_baseline/'summary_v1_corrected.json'),'new_baseline_summary':None if args.dino_only else sha256(args.baseline_results/f'summary_{args.baseline_tag}.json'),'part2_manifest':sha256(args.part2_results/'run_manifest.json'),'part3_selection':sha256(args.part3_results/'selection_manifest.json')},'code_hashes':{p.relative_to(ROOT).as_posix():sha256(p) for p in sorted((ROOT/'part1_baseline').glob('*.py'))},'python':sys.version,'numpy':np.__version__,'note':'Analytic random and conditional rates are post-freeze evaluation diagnostics, not new selection rules.'})
    print('REPORT AUDIT PASS',flush=True)


if __name__=='__main__':main()
