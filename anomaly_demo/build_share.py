"""Build the offline case viewer and standalone Windows CPU demo outside Git."""
import argparse
import base64
import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
import urllib.request
import zipfile
from importlib import metadata
from pathlib import Path
from packaging.requirements import Requirement
from PIL import Image

CODE = Path(__file__).resolve().parents[1]
CASES = [('candle','good/0011.JPG','Candle · Normal','Ground truth: normal. Accepted automatically by the detector.'),
         ('candle','bad/001.JPG','Candle · Detected defect','Ground truth: defective. The lower-right surface defect produces a bright heatmap peak above threshold.'),
         ('candle','bad/058.JPG','Candle · Missed defect','Ground truth: defective, yet the image score stays below threshold and does not trigger single-image review.'),
         ('capsules','good/011.JPG','Capsules · Borderline false positive with review','Ground truth: normal. Slightly above threshold (NG), flagged for human review by the single-image rule.')]


CATALOG=json.loads((CODE/'anomaly_demo/examples.json').read_text('utf-8'))

def viewer(project, out):
    rows = []
    for cat, name in [(c,n) for c,names in CATALOG.items() for n in names]:
        title=f'{cat} · {name}'
        data = (project / 'data/VisA_pytorch/1cls' / cat / 'test' / name).read_bytes()
        url = 'http://127.0.0.1:8765/inspect?category=' + cat
        row = json.load(urllib.request.urlopen(urllib.request.Request(url, data=data),timeout=120))
        assert row['decision'] == ('NG' if row['score'] > row['threshold'] else 'OK')
        for k in ['image','heatmap','overlay']:
            im = Image.open(io.BytesIO(base64.b64decode(row[k].split(',')[1]))).convert('RGB')
            buffer=io.BytesIO(); im.save(buffer,'JPEG',quality=94)
            row[k]='data:image/jpeg;base64,' + base64.b64encode(buffer.getvalue()).decode()
        note=('Ground truth: normal. ' if name.startswith('good/') else 'Ground truth: defective. ')+('Flagged for human review (not counted as corrected).' if row['review'] else 'Automatic decision (not guaranteed correct).')
        rows.append(dict(row,title=title,note=note))
    assert rows[2]['review'] and rows[3]['decision']=='OK' and not rows[3]['review']
    target=out/'VisA-Offline.html'
    target.write_text((CODE/'anomaly_demo/offline_page.html').read_text('utf-8').replace('__DATA__',json.dumps(rows,ensure_ascii=False)),encoding='utf-8')
    print(target, target.stat().st_size,flush=True)


def live(project,out):
    from part2_anomalydino.protocol import load_references
    from part2_anomalydino.backend import OFFICIAL_COMMIT, DINO_COMMIT
    from anomaly_demo.engine import REFERENCE_HASH,WEIGHTS_HASH
    rt=Path(sys.base_prefix); lib=rt/'Lib'; canon=lambda s:s.lower().replace('_','-')
    if sys.version_info[:3]!=(3,12,14) or sys.platform!='win32' or sys.maxsize<2**32: raise ValueError('Build with CPython 3.12.14 Windows x64 from the runtime lock.')
    target=out/'VisA-Live-Windows-x64.zip'
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        seen=set()
        def add(p,n):
            n=str(n).replace('\\','/');
            if n not in seen: z.write(p,n); seen.add(n)
        for n in ['python.exe','python3.dll','python312.dll','vcruntime140.dll','vcruntime140_1.dll','LICENSE.txt']:
            add(rt/n,'runtime/'+n)
        for folder in [rt/'DLLs',lib]:
            for directory,subs,files in os.walk(folder):
                subs[:]=[s for s in subs if s not in ('site-packages','__pycache__','test','tests','idlelib','ensurepip','venv','tkinter')]
                for f in files:
                    p=Path(directory)/f
                    if p.suffix.lower() not in ('.pyc','.pyo','.pdb'): add(p,'runtime/'+p.relative_to(rt).as_posix())
        z.writestr('runtime/python312._pth','python312.zip\n.\nDLLs\nLib\nLib/site-packages\n..\nimport site\n')
        todo=['torch','torchvision','numpy','faiss-cpu','scikit-learn','scipy','opencv-python-headless','Pillow','matplotlib','tifffile','tqdm','PyYAML','packaging']; done={}
        while todo:
            name=todo.pop(); key=canon(name)
            if key in done: continue
            dist=metadata.distribution(name);done[key]=dist.version
            for req in map(Requirement,dist.requires or []):
                if not req.marker or req.marker.evaluate({'extra':''}): todo.append(req.name)
            for f in dist.files or []:
                if '..' in f.parts or '__pycache__' in f.parts or f.suffix in ('.pyc','.pdb') or f.name in ('direct_url.json',): continue
                p=dist.locate_file(f)
                if p.is_file(): add(p,'runtime/Lib/site-packages/'+f.as_posix())
        print('Bundled distributions:',done,flush=True)
        lock=dict(line.strip().split('==') for line in (CODE/'anomaly_demo/windows.lock').read_text().splitlines() if line.strip())
        if done!=lock: raise ValueError(f'Runtime differs from lock: {done.items() ^ lock.items()}')
        z.writestr('runtime-packages.json',json.dumps(done,indent=2))
        z.writestr('version.json',json.dumps(dict(version='2026.11.28.2',source=subprocess.check_output(['git','-C',str(CODE),'rev-parse','HEAD'],text=True).strip(),python=sys.version.split()[0],manifest=REFERENCE_HASH,weights=WEIGHTS_HASH),indent=2))
        refs=Path(os.environ.get('VISA_REFERENCES',project/'results_part1/references.json')); weights=Path(os.environ['VISA_WEIGHTS']); data=project/'data/VisA_pytorch/1cls'
        assert hashlib.sha256(refs.read_bytes()).hexdigest()==REFERENCE_HASH and hashlib.sha256(weights.read_bytes()).hexdigest()==WEIGHTS_HASH
        manifest=load_references(refs,data);add(refs,'results_part1/references.json');add(weights,'weights/dinov2_vits14_pretrain.pth')
        for cat,refs_by_config in manifest.items():
            train=data/cat/'train/good'; names=sorted(p.name for p in train.iterdir())[:20]; names=set(names).union(*refs_by_config.values())
            for n in names: add(train/n,'data/VisA_pytorch/1cls/'+cat+'/train/good/'+n)
        for cat,names in CATALOG.items():
            for name in names: add(data/cat/'test'/name,'data/VisA_pytorch/1cls/'+cat+'/test/'+name)
        add(project/'data/LICENSE-DATASET','LICENSE-VisA.txt')
        add(CODE/'anomaly_demo/examples.json','anomaly_demo/examples.json')
        for p in ('anomaly_demo/app.py','anomaly_demo/engine.py','anomaly_demo/index.html','anomaly_demo/share_launcher.py','part2_anomalydino/backend.py','part2_anomalydino/protocol.py','part1_baseline/config.py','part1_baseline/dataset.py','part3_selective/core.py'):
            add(CODE/p,p)
        sources={}
        for name,rev in [('AnomalyDINO',OFFICIAL_COMMIT),('dinov2',DINO_COMMIT)]:
            raw=subprocess.check_output(['git','-C',str(CODE/'third_party'/name),'archive',rev]); hashes={}
            with tarfile.open(fileobj=io.BytesIO(raw)) as tar:
                for member in tar:
                    if not member.isfile():continue
                    n=member.name
                    if not (n.endswith('.py') or Path(n).name.lower().startswith(('license','notice','readme','copying'))):continue
                    content=tar.extractfile(member).read(); z.writestr('third_party/'+name+'/'+n,content)
                    if n.endswith('.py'):hashes[n]=hashlib.sha256(content).hexdigest()
            sources[name]={'commit':rev,'hashes':hashes}
        z.writestr('upstream.json',json.dumps(sources));add(CODE/'anomaly_demo/Start-VisA.cmd','Start-VisA.cmd');add(CODE/'anomaly_demo/portable_readme.txt','README.txt')
    print(target,target.stat().st_size,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('project',type=Path);ap.add_argument('out',type=Path);ap.add_argument('mode',choices=['viewer','live']);a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True);globals()[a.mode](a.project.resolve(),a.out.resolve())
