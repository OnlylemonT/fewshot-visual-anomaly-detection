"""Serial, uncached inference timing on a label-free normal-calibration sample."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys
import tempfile
import time

import cv2
import faiss
import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from part1_baseline.config import CATEGORIES
from part1_baseline.template_diff import TemplateDifferenceBaseline
from part2_anomalydino.backend import DinoBackend, sha256
from part2_anomalydino.protocol import load_references
from part3_selective.core import calibration, online_review
from part3_selective.prepare import CacheReader, dump, read_json, write_csv


def fresh_features(backend,path):
    """Same feature path as DinoBackend.get, with disk cache reads/writes omitted."""
    key=hashlib.sha256(f'{sha256(path)}|None'.encode()).hexdigest()
    image=np.asarray(Image.open(path).convert('RGB'))
    tensor,grid=backend.wrapper.prepare_image(image)
    features=np.ascontiguousarray(backend.wrapper.extract_features(tensor),dtype=np.float32)
    state=np.random.get_state();np.random.seed(int(key[:8],16))
    try:mask=backend.wrapper.compute_background_mask(features,grid,threshold=10,masking_type=True)
    finally:np.random.set_state(state)
    return {'features':features,'mask':mask.astype(bool),'grid':np.array(grid)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',type=Path,required=True)
    p.add_argument('--references',type=Path,required=True)
    p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--official-root',type=Path,required=True)
    p.add_argument('--part2-results',type=Path,required=True)
    p.add_argument('--feature-cache',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--samples',type=int,default=20)
    p.add_argument('--device',default='cpu')
    args=p.parse_args()
    if not 1<=args.samples<=20:raise ValueError('Use only the pre-reserved 20 normal calibration files')
    if (args.output/'benchmark.json').exists():raise FileExistsError('Use a new output directory')
    args.output.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(4);faiss.omp_set_num_threads(4);torch.set_num_threads(4)
    refs=load_references(args.references,args.data_root)
    parent=read_json(args.part2_results/'run_manifest.json')
    cache=CacheReader(args.feature_cache,parent)
    # Only redirect source-root discovery, never edit the official checkout or its cache.
    import part2_anomalydino.backend as backend_module
    backend_module.ROOT=args.official_root
    rows=[]
    with tempfile.TemporaryDirectory(dir=args.output) as temporary:
        backend=DinoBackend(args.weights,Path(temporary),args.device)
        for cat in CATEGORIES:
            train=args.data_root/cat/'train/good'
            sample=sorted(train.iterdir())[:args.samples]
            reference=[train/name for name in refs[cat]['shot4_seed0']]
            model=TemplateDifferenceBaseline([str(p) for p in reference])
            index=cache.index(reference)
            normal_scores=read_json(args.part2_results/f'{cat}_shot4_seed0.json')['calibration_scores']
            stats=calibration(normal_scores)
            model.score_image(str(sample[0]),full_resolution=False)
            backend.score(fresh_features(backend,sample[0]),index);backend.sync()
            for method in ['template','dino','dino_online']:
                if args.device!='cpu' and method=='template':continue
                if args.device.startswith('cuda'):torch.cuda.reset_peak_memory_stats(args.device)
                for position,path in enumerate(sample):
                    backend.sync();start=time.perf_counter()
                    if method=='template':score,amap,_=model.score_image(str(path),full_resolution=False)
                    else:
                        score,_,amap,_=backend.score(fresh_features(backend,path),index)
                        if method=='dino_online':online_review([score],stats)
                    backend.sync();seconds=time.perf_counter()-start
                    if method!='template':
                        expected=normal_scores[position]
                        # Different CPU/GPU feature arithmetic can change low bits; never replace scores.
                        if abs(score-expected)>1e-4:raise ValueError(f'Unexpected score replay deviation: {cat}/{path.name}/{score}/{expected}')
                    rows.append({'category':cat,'file':path.name,'image_sha256':sha256(path),'method':method,'device':args.device,'seconds':seconds,'score':score,'resolution':448})
                peak=int(torch.cuda.max_memory_allocated(args.device)) if args.device.startswith('cuda') else None
                group=[r['seconds'] for r in rows if r['category']==cat and r['method']==method]
                print(f'{cat}/{method}/{args.device}: {1000*np.mean(group):.2f} ms; CUDA peak={peak}',flush=True)
                for row in rows:
                    if row['category']==cat and row['method']==method:row['cuda_peak_bytes']=peak
            del index,model
    write_csv(args.output/'timing_samples.csv',rows)
    summary=[]
    for method in sorted({r['method'] for r in rows}):
        members=[r for r in rows if r['method']==method];times=[r['seconds'] for r in members]
        summary.append({'method':method,'device':args.device,'images':len(times),'mean_ms':1000*float(np.mean(times)),'median_ms':1000*float(np.median(times)),'p95_ms':1000*float(np.percentile(times,95)),'cuda_peak_bytes':max(r['cuda_peak_bytes'] for r in members) if args.device.startswith('cuda') else None})
    dump(args.output/'benchmark.json',{'summary':summary,'measured_at_utc':datetime.now(timezone.utc).isoformat(),'protocol':'Six classes; 4-shot seed0; first 20 reserved normal calibration images; one warmup per class; serial runs.','includes':'image hashing for deterministic PCA in DINO, decoding, square preprocessing, feature extraction, PCA, exact CPU FAISS retrieval, 448 map smoothing; online rule when named','excludes':'model loading, reference-bank construction, calibration, feature-cache IO/writes, rendering, HTTP and metric evaluation','cpu':platform.processor(),'platform':platform.platform(),'threads':4,'torch':torch.__version__,'numpy':np.__version__,'faiss':faiss.__version__,'gpu':torch.cuda.get_device_name(args.device) if args.device.startswith('cuda') else None,'reference_bank':'frozen GPU-run features, also for CPU query timing; score replay tolerance 1e-4','reference_sha256':sha256(args.references),'weights_sha256':sha256(args.weights),'parent_manifest_sha256':sha256(args.part2_results/'run_manifest.json'),'code_hashes':{name:sha256(ROOT/name) for name in ['scripts/benchmark_report.py','part1_baseline/template_diff.py','part2_anomalydino/backend.py']}})


if __name__=='__main__':main()
