"""Generate report tables and scientific figures from frozen, identified results."""
from __future__ import annotations
import argparse,csv,json,shutil,sys
from pathlib import Path
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from part1_baseline.config import CATEGORIES,SHOTS,SEEDS
from part1_baseline.template_diff import TemplateDifferenceBaseline
from part2_anomalydino.summarize import aggregate
from part3_selective.prepare import CacheReader,dump,read_json,sha256,write_csv
from scripts.report_checksums import HASH_CONVENTION, report_sha256


def rows(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as stream:return list(csv.DictReader(stream))


def pm(mean,std):return rf'{100*mean:.2f}$\pm${100*std:.2f}'


def write_review_table(path, select):
    methods = [('baseline', 'No review'), ('random_9_1', 'Random 9:1'),
               ('distance_9_1', 'Distance 9:1'), ('distance_10_0', 'Distance 10:0'),
               ('heat_9_1', 'Heat 9:1'), ('heat_10_0', 'Heat 10:0')]
    lines = [r'\begin{tabular}{lcccc}', r'\toprule',
             r'Method & Coverage & Leak & Reject & Risk\\', r'\midrule']
    for method, label in methods:
        row = select[(4, method, 0 if method == 'baseline' else .15)]
        cells = [pm(row[k+'_mean'], row[k+'_std']) for k in
                 ('coverage', 'total_leak_rate', 'auto_false_reject_rate', 'selective_risk')]
        if method in ('random_9_1', 'distance_9_1'):
            label = r'\textbf{' + label + '}'
            mean, rest = cells[1].split('$', 1)
            cells[1] = r'\textbf{' + mean + '}$' + rest
        lines.append(' & '.join([label, *cells]) + r'\\')
    path.write_text('\n'.join([*lines, r'\bottomrule', r'\end{tabular}']), 'utf-8')


def write_pipeline(path):
    # Two separate output lanes: a review queue exists only on the DINO lane.
    with plt.rc_context({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42}):
        fig, ax = plt.subplots(figsize=(10.8, 2.36))
        fig.subplots_adjust(left=.006, right=.994, bottom=.01, top=.99)
        ax.set(xlim=(0, 10.8), ylim=(0, 2.36)); ax.axis('off')
        ink, line = '#183543', '#4d6571'
        def box(x, y, w, title, subtitle, fill):
            ax.add_patch(FancyBboxPatch((x, y-.34), w, .68, boxstyle='round,pad=.015,rounding_size=.06',
                                        facecolor=fill, edgecolor=line, linewidth=.8))
            ax.text(x+w/2, y+.11, title, ha='center', va='center', fontsize=10, weight='bold', color=ink)
            ax.text(x+w/2, y-.13, subtitle, ha='center', va='center', fontsize=9.4, color=ink)
        def arrow(a, b):
            ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=11, color=line, linewidth=1))
        box(.07, 1.28, 1.83, 'Normal references', '1 / 2 / 4 / 8 images', '#edf1f4')
        box(2.46, 1.81, 2.30, 'Template difference', 'RGB residual map + score', '#edf1f4')
        box(2.46, .78, 2.30, 'AnomalyDINO', 'Patch distance map + score', '#deeeeb')
        box(5.31, 1.81, 2.00, 'Template OK / NG', 'Normal-only threshold', '#edf1f4')
        box(5.31, .78, 2.00, 'DINO OK / NG', 'Normal-only threshold', '#deeeeb')
        box(7.88, .78, 2.81, 'Optional review (DINO only)', 'Keep decision or refer to a reviewer', '#fff0d9')
        for y in (1.81, .78):
            arrow((1.94, 1.28), (2.42, y)); arrow((4.79, y), (5.27, y))
        arrow((7.35, .78), (7.84, .78))
        ax.text(.07, .12, 'Thresholds: 95th percentile on 20 held-out normal images per category, separate from the reference bank.',
                ha='left', va='center', fontsize=9.2, color=ink)
        fig.savefig(path, metadata={'CreationDate': None, 'ModDate': None}); plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',type=Path,required=True);p.add_argument('--references',type=Path,required=True)
    p.add_argument('--baseline-summary',type=Path,required=True);p.add_argument('--part2-results',type=Path,required=True)
    p.add_argument('--part3-results',type=Path,required=True);p.add_argument('--feature-cache',type=Path,required=True)
    p.add_argument('--diagnostics',type=Path,required=True);p.add_argument('--benchmark-cpu',type=Path)
    p.add_argument('--benchmark-gpu',type=Path);p.add_argument('--output',type=Path,default=ROOT/'report')
    args=p.parse_args();out=args.output
    (out/'tables').mkdir(exist_ok=True,parents=True);(out/'figures').mkdir(exist_ok=True)
    b=read_json(args.baseline_summary);d=read_json(args.part2_results/'summary.json');summary=read_json(args.part3_results/'summary.json')
    tables={'template':aggregate(b),'dino':aggregate(d)}
    lookup={m:{(r['category'],r['shot'],r['metric']):r for r in table} for m,table in tables.items()}
    for metric,name in [('image_auroc','image_auc'),('pixel_auroc','pixel_auc')]:
        text=[r'\begin{tabular}{llcccc}',r'\toprule',r'Category & Method & 1-shot & 2-shot & 4-shot & 8-shot\\',r'\midrule']
        for cat in [*CATEGORIES,'MACRO']:
            for method,label in [('template','Template'),('dino','DINO')]:
                cells=[pm(lookup[method][(cat,k,metric)]['mean'],lookup[method][(cat,k,metric)]['std']) for k in SHOTS]
                text.append(cat.replace('_',r'\_')+' & '+label+' & '+' & '.join(cells)+r'\\')
            if cat!='MACRO':text.append(r'\addlinespace[1pt]')
        text += [r'\bottomrule',r'\end{tabular}']
        (out/'tables'/f'{name}.tex').write_text('\n'.join(text)+'\n','utf-8')
    sel={(r['shot'],r['method'],r['budget']):r for r in summary}
    methods=[('baseline','No review'),('random_9_1','Random 9:1'),('distance_9_1','Distance 9:1'),('distance_10_0','Distance 10:0'),('heat_9_1','Heat 9:1'),('heat_10_0','Heat 10:0')]
    write_review_table(out/'tables/selective.tex', sel)
    text=[r'\begin{tabular}{lcccc}',r'\toprule',r'Shot & Original & Distance & Random & Heat\\',r'\midrule']
    for k in SHOTS:
        text.append(str(k)+' & '+' & '.join(pm(sel[(k,m,0 if m=='baseline' else .15)]['total_leak_rate_mean'],sel[(k,m,0 if m=='baseline' else .15)]['total_leak_rate_std']) for m in ['baseline','distance_9_1','random_9_1','heat_9_1'])+r'\\')
    text += [r'\bottomrule',r'\end{tabular}'];(out/'tables/allshot_leak.tex').write_text('\n'.join(text),'utf-8')
    per=rows(args.part3_results/'per_config.csv')
    text=[r'\begin{tabular}{lccc}',r'\toprule',r'Category & Original & Distance 9:1 & Heat 9:1\\',r'\midrule']
    for cat in CATEGORIES:
        cells=[]
        for method in ['baseline','distance_9_1','heat_9_1']:
            values=[float(r['total_leak_rate']) for r in per if r['category']==cat and int(r['shot'])==4 and r['method']==method and float(r['budget'])==(0 if method=='baseline' else .15)]
            cells.append(pm(np.mean(values),np.std(values,ddof=1)))
        text.append(cat.replace('_',r'\_')+' & '+' & '.join(cells)+r'\\')
    text += [r'\bottomrule',r'\end{tabular}'];(out/'tables/class_leak.tex').write_text('\n'.join(text),'utf-8')
    analytic=rows(args.diagnostics/'analytic_random_summary.csv')
    conditional=rows(args.diagnostics/'conditional_rates.csv')
    ar=next(r for r in analytic if int(r['shot'])==4 and float(r['budget'])==.15)
    cr=next(r for r in conditional if int(r['shot'])==4 and r['method']=='distance_9_1' and float(r['budget'])==.15)
    (out/'tables/diagnostics.tex').write_text(
        rf"Exact matched-random expectation gives four-shot leak ${100*float(ar['total_leak_rate_mean']):.2f}\pm{100*float(ar['total_leak_rate_std']):.2f}\%$, close to the 100-draw estimate. On the automatic subset, the main policy's conditional FNR/FPR are ${100*float(cr['conditional_fnr_mean']):.2f}\%$/${100*float(cr['conditional_fpr_mean']):.2f}\%$. These use retained defects/normals as denominators and must not be substituted for the total-population rates in Table~\ref{{tab:selective}}."+'\n','utf-8')
    counts=[]
    for cat in CATEGORIES:
        root=args.data_root/cat
        counts.append({'category':cat,'train':len(list((root/'train/good').iterdir())),'normal':len(list((root/'test/good').iterdir())),'defect':len(list((root/'test/bad').iterdir()))})
    text=[r'\begin{tabular}{lrrr}',r'\toprule',r'Category & Normal train & Normal test & Defect test\\',r'\midrule']
    text += [r['category'].replace('_',r'\_')+f" & {r['train']} & {r['normal']} & {r['defect']}"+r'\\' for r in counts]
    text += [r'\bottomrule',r'\end{tabular}'];(out/'tables/data.tex').write_text('\n'.join(text),'utf-8')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.right':False,'axes.spines.top':False,'pdf.fonttype':42})
    write_pipeline(out/'figures/pipeline.pdf')
    curves=rows(args.part3_results/'risk_coverage.csv');lower=read_json(args.part3_results/'selection_manifest.json')['common_coverage_lower'];grid=np.linspace(lower,1,100)
    fig,axes=plt.subplots(1,2,figsize=(10,3.1),layout='constrained')
    colors={'distance_9_1':'#1769aa','distance_10_0':'#278978','heat_9_1':'#c58120','random_9_1':'#777777'}
    for method,color in colors.items():
        seeds=[]
        for seed in SEEDS:
            cat_curves=[]
            for cat in CATEGORIES:
                rr=sorted([r for r in curves if r['category']==cat and int(r['seed'])==seed and int(r['shot'])==4 and r['method']==method],key=lambda r:float(r['coverage']))
                cat_curves.append(np.interp(grid,[float(r['coverage']) for r in rr],[float(r['risk']) for r in rr]))
            seeds.append(np.mean(cat_curves,axis=0))
        mean,std=np.mean(seeds,axis=0),np.std(seeds,axis=0,ddof=1)
        axes[0].plot(grid*100,mean*100,color=color,label=dict(methods)[method]);axes[0].fill_between(grid*100,(mean-std)*100,(mean+std)*100,color=color,alpha=.12)
    axes[0].set(xlabel='Automatic coverage (%)',ylabel='Automatic decision risk (%)');axes[0].legend(fontsize=8);axes[0].grid(alpha=.2)
    for method,color,label in [('baseline','#aaaaaa','No review'),('distance_9_1','#1769aa','Distance'),('random_9_1','#777777','Random'),('heat_9_1','#c58120','Heat')]:
        axes[1].errorbar(SHOTS,[100*sel[(k,method,0 if method=='baseline' else .15)]['total_leak_rate_mean'] for k in SHOTS],yerr=[100*sel[(k,method,0 if method=='baseline' else .15)]['total_leak_rate_std'] for k in SHOTS],marker='o',capsize=3,color=color,label=label)
    axes[1].set(xlabel='Normal reference images',ylabel='Total leak rate (%)',xticks=SHOTS);axes[1].grid(alpha=.2);axes[1].legend(fontsize=8)
    fig.savefig(out/'figures/selective_curves.pdf');plt.close(fig)
    refs=read_json(args.references);cache=CacheReader(args.feature_cache,read_json(args.part2_results/'run_manifest.json'))
    examples=[];names=['058.JPG','071.JPG','058.JPG','031.JPG','096.JPG','064.JPG']
    for block in range(2):
        fig,axes=plt.subplots(3,6,figsize=(10,5.8));fig.subplots_adjust(left=.015,right=.995,bottom=.065,top=.94,wspace=.025,hspace=.38)
        for row_index,cat_index in enumerate(range(3*block,3*block+3)):
            cat=CATEGORIES[cat_index];name=names[cat_index];path=args.data_root/cat/'test/bad'/name
            image=np.asarray(Image.open(path).convert('RGB').resize((448,448),Image.Resampling.BICUBIC))
            mask=np.asarray(Image.open(args.data_root/cat/'ground_truth/bad'/(Path(name).stem+'.png')).convert('L').resize((448,448),Image.Resampling.NEAREST))>0
            patch=np.load(args.part2_results/'anomaly_maps'/cat/'shot4_seed0/bad'/(Path(name).stem+'.npy'))
            heat=gaussian_filter(cv2.resize(patch,(448,448),interpolation=cv2.INTER_LINEAR),sigma=4)
            baseline=TemplateDifferenceBaseline([str(args.data_root/cat/'train/good'/f) for f in refs[cat]['shot4_seed0']])
            bs,bmap,_=baseline.score_image(str(path),full_resolution=False)
            ds=next(r for r in rows(args.part2_results/f'{cat}_shot4_seed0_scores.csv') if r['file']==name and int(r['label'])==1)
            ys,xs=np.where(mask);extent=min(448,max(70,int(max(np.ptp(xs),np.ptp(ys))*1.5)+24));x0=int(np.clip((xs.min()+xs.max())//2-extent//2,0,448-extent));y0=int(np.clip((ys.min()+ys.max())//2-extent//2,0,448-extent));sl=np.s_[y0:y0+extent,x0:x0+extent]
            norm=lambda a:(a-a.min())/max(float(np.ptp(a)),1e-12)
            colored=(plt.get_cmap('inferno')(norm(heat))[...,:3]*255).astype(np.uint8);overlay=(.6*image+.4*colored).astype(np.uint8)
            panels=[image,mask,bmap,overlay,image[sl],overlay[sl]]
            for j,(ax,panel) in enumerate(zip(axes[row_index],panels)):
                ax.imshow(panel,cmap='gray' if j==1 else 'inferno' if j==2 else None);ax.axis('off')
                if j in (4,5):ax.contour(mask[sl],levels=[.5],colors=['#39d8ff'],linewidths=.6)
                if row_index==0:ax.set_title(['Input','Ground truth','Template map','DINO overlay','Input zoom','DINO zoom'][j],fontsize=10)
            axes[row_index,0].text(0,-.08,f'{cat}\n{name}',transform=axes[row_index,0].transAxes,fontsize=9,va='top')
            axes[row_index,3].text(0,-.08,f"FN: s={float(ds['score']):.7f}\nt={float(ds['threshold']):.7f}",transform=axes[row_index,3].transAxes,fontsize=9,va='top')
            fg=cache.get(path)['mask'].reshape(32,32).repeat(14,0).repeat(14,1)
            examples.append({'category':cat,'file':'bad/'+name,'score':float(ds['score']),'threshold':float(ds['threshold']),'template_score':bs,'foreground_retains_gt_fraction':float((mask&fg).sum()/mask.sum()),'gt_fraction':float(mask.mean())})
        fig.savefig(out/f'figures/difficult_{block+1}.jpg',dpi=170);plt.close(fig)
    write_csv(out/'tables/difficult_cases.csv',examples)
    if args.benchmark_cpu and args.benchmark_gpu:
        all_bench=read_json(args.benchmark_cpu)['summary']+read_json(args.benchmark_gpu)['summary']
        all_bench.sort(key=lambda r:(r['device']!='cpu',{'template':0,'dino':1,'dino_online':2}[r['method']]))
        text=[r'\begin{tabular}{llrr}',r'\toprule',r'Method & Device & Mean ms & GPU MiB\\',r'\midrule']
        for r in all_bench:
            text.append({'template':'Template','dino':'DINO','dino_online':'DINO + online'}[r['method']]+' & '+r['device'].replace('cuda:0','RTX 4060')+f" & {r['mean_ms']:.1f} & "+(f"{r['cuda_peak_bytes']/2**20:.1f}" if r['cuda_peak_bytes'] is not None else '--')+r'\\')
        text += [r'\bottomrule',r'\end{tabular}'];(out/'tables/efficiency.tex').write_text('\n'.join(text),'utf-8')
    screenshot = ROOT / "report/figures/demo_review.png"
    if (out / "figures/demo_review.png").resolve() != screenshot:
        shutil.copyfile(screenshot, out / "figures/demo_review.png")
    manifest = {
        "hash_convention": HASH_CONVENTION,
        "baseline_summary_sha256": sha256(args.baseline_summary),
        "part2_run_manifest_sha256": sha256(args.part2_results / "run_manifest.json"),
        "part3_selection_sha256": sha256(args.part3_results / "selection_manifest.json"),
        "reference_sha256": sha256(args.references),
        "figures_and_tables": {
            path.relative_to(out).as_posix(): report_sha256(path)
            for folder in ("tables", "figures")
            for path in sorted((out / folder).rglob("*")) if path.is_file()
        },
        "code_sha256": report_sha256(Path(__file__)),
    }
    dump(out/'results_manifest.json',manifest)
    print('Report assets generated from identified frozen inputs',flush=True)


if __name__=='__main__':main()
