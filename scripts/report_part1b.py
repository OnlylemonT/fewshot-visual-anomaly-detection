"""Generate a three-method report from complete, audited fixed-protocol outputs."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter

from part1_baseline.config import CATEGORIES, SHOTS
from part1_baseline.template_diff import TemplateDifferenceBaseline
from part1b_patchcore.run import map_from_patch
from part2_anomalydino.summarize import aggregate


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def read_csv(path):
    with Path(path).open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def colorize(array):
    scaled = (array - array.min()) / max(float(np.ptp(array)), 1e-12)
    return cv2.cvtColor(cv2.applyColorMap((scaled * 255).astype('uint8'), cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results-dir', type=Path, default=Path('results_part1b/reviewed448'))
    p.add_argument('--dino-dir', type=Path, default=Path('results_part2/gpu'))
    p.add_argument('--tag', default='reviewed448')
    a = p.parse_args()
    audit = read_json(a.results_dir / 'audit.json')
    if audit['status'] != 'PASS' or audit['configs'] != 72 or not audit['pixel_metrics_recomputed']:
        raise ValueError('Require full audited PatchCore outputs, including recomputed pixel metrics')
    if read_json(a.dino_dir / 'audit.json')['status'] != 'PASS':
        raise ValueError('DINO outputs must pass their audit')
    summaries = {
        'Template difference': read_json('results_part1/summary_v1_corrected.json'),
        'PatchCore-lite': read_json(a.results_dir / f'summary_{a.tag}.json'),
        'AnomalyDINO': read_json(a.dino_dir / 'summary.json'),
    }
    refs = read_json('results_part1/references.json')
    for method, records in summaries.items():
        aggregate(records)  # Fail on a subset, duplicates or incorrect categories.
        for r in records:
            if r['reference_files'] != refs[r['category']][f"shot{r['shot']}_seed{r['seed']}"]:
                raise ValueError(f'{method} reference mismatch')
            if method == 'Template difference' and r['baseline'] != dict(align=False, cue='rgb', aggregation='max'):
                raise ValueError('Require the original mandatory RGB/max template baseline')
    tables = {method: {(r['category'], r['shot'], r['metric']): r for r in aggregate(records)}
              for method, records in summaries.items()}

    def cell(method, category, shot, metric):
        r = tables[method][category, shot, metric]
        return f"{r['mean']:.4f} ± {r['std']:.4f}"

    identity = read_json(a.results_dir / 'run_manifest.json')
    docs = Path('docs')
    figures = docs / 'figures/part1b'
    figures.mkdir(parents=True, exist_ok=True)
    font = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 17) if Path('C:/Windows/Fonts/arial.ttf').exists() else ImageFont.load_default()
    cases = []
    root = Path('data/VisA_pytorch/1cls')
    for category in CATEGORIES:
        prefix = f'{category}_shot4_seed0'
        drows = read_csv(a.dino_dir / f'{prefix}_scores.csv')
        prows = read_csv(a.results_dir / f'{prefix}_scores_{a.tag}.csv')
        lookup = {(r['file'], r['label']): r for r in prows}
        errors = [r for r in drows if r['error']]
        chosen = sorted(errors or drows, key=lambda r: (r['error'] != 'FN', abs(float(r['score']) - float(r['threshold'])), r['file']))[0]
        pc = lookup[chosen['file'], chosen['label']]
        kind = 'bad' if int(chosen['label']) else 'good'
        source = root / category / 'test' / kind / chosen['file']
        image = np.asarray(Image.open(source).convert('RGB').resize((448, 448), Image.Resampling.BICUBIC))
        mask_file = root / category / 'ground_truth/bad' / (Path(chosen['file']).stem + '.png')
        mask = (np.asarray(Image.open(mask_file).convert('L').resize((448, 448), Image.Resampling.NEAREST))
                if kind == 'bad' else np.zeros((448, 448), dtype='uint8'))
        map_name = Path('anomaly_maps') / category / 'shot4_seed0' / kind / (Path(chosen['file']).stem + '.npy')
        patch = np.load(a.results_dir / map_name)
        pc_map = map_from_patch(patch, identity['sigma'], identity['upsample'])
        dino_map = gaussian_filter(cv2.resize(np.load(a.dino_dir / map_name), (448, 448), interpolation=cv2.INTER_LINEAR), sigma=4)
        baseline = TemplateDifferenceBaseline([str(root / category / 'train/good' / f) for f in refs[category]['shot4_seed0']],
                                              align=False, cue='rgb', aggregation='max')
        template_score, template_map, _ = baseline.score_image(str(source))
        template_row = next(r for r in read_csv(Path('results_part1') / f'{prefix}_scores_v1_corrected.csv')
                            if r['file'] == chosen['file'] and r['label'] == chosen['label'])
        if abs(template_score - float(template_row['score'])) > 1e-6:
            raise ValueError(f'Template figure/CSV mismatch: {category}/{chosen["file"]}')
        panels = [image, np.repeat(mask[..., None], 3, axis=2), colorize(template_map), colorize(pc_map), colorize(dino_map)]
        titles = ['Input', 'Ground truth', 'Template difference', 'PatchCore-lite', 'AnomalyDINO']
        canvas = Image.new('RGB', (1500, 590), 'white')
        draw = ImageDraw.Draw(canvas)
        ys, xs = np.where(mask > 0)
        extent = min(448, max(80, int(max(np.ptp(xs), np.ptp(ys)) * 1.5) + 24)) if len(xs) else 448
        x0 = int(np.clip((xs.min() + xs.max()) // 2 - extent // 2, 0, 448 - extent)) if len(xs) else 0
        y0 = int(np.clip((ys.min() + ys.max()) // 2 - extent // 2, 0, 448 - extent)) if len(xs) else 0
        for i, (panel, title) in enumerate(zip(panels, titles)):
            photo = Image.fromarray(panel)
            interp = Image.Resampling.NEAREST if i == 1 else Image.Resampling.BILINEAR
            draw.text((i * 300 + 8, 5), title, fill='black', font=font)
            canvas.paste(photo.resize((300, 300), interp), (i * 300, 30))
            canvas.paste(photo.crop((x0, y0, x0 + extent, y0 + extent)).resize((175, 175), interp), (i * 300 + 62, 361))
        draw.rectangle((x0 * 300 / 448, 30 + y0 * 300 / 448,
                        (x0 + extent) * 300 / 448, 30 + (y0 + extent) * 300 / 448), outline='red', width=2)
        draw.text((8, 337), 'GT-region detail; heatmap color scaling is for display only', fill='black', font=font)
        draw.text((8, 546), f"{category}/{kind}/{chosen['file']} | 4-shot seed0 | PatchCore {pc['error'] or 'correct'}: {float(pc['score']):.6f} / {float(pc['threshold']):.6f}", fill='black', font=font)
        draw.text((8, 568), f"Template score {template_score:.3f} | DINO {chosen['error'] or 'correct'}: {float(chosen['score']):.6f} / {float(chosen['threshold']):.6f} | score / calibration threshold", fill='black', font=font)
        canvas.save(figures / f'{category}.jpg', quality=90)
        cases.append(f"| {category} | `{kind}/{chosen['file']}` | {pc['error'] or 'correct'} | {chosen['error'] or 'correct'} |")

    lines = ['# 三方法实验比较：模板差分、PatchCore-lite 与 AnomalyDINO', '',
             '本报告由完整 72 配置生成。PatchCore-lite 是附加基线，不能替代课程必做的模板差分；',
             '它也不是 Part 3 的改进 AnomalyDINO。方法边界、原 PR 问题与运行命令见[设计与审查](part1b_design.md)。', '',
             '本次新运行固定 448 输入，未使用旧 PR 的 224 结果。ResNet18 layer2 的前 20 个通道、',
             '余弦精确检索、σ=4 平滑和 max 聚合均在查看本次测试结果前固定；没有搜索到分数更高才选参数。',
             '既有模板差分与 DINO 算法未改变，保留其有效原始评价，新图增加 PatchCore-lite 一列。', '',
             f"本次 PatchCore-lite 的 8-shot 图像 AUROC 为 **{cell('PatchCore-lite', 'MACRO', 8, 'image_auroc')}**。",
             '这没有重现原 PR 描述的约 0.88；原配置分辨率等口径不同，本次保留统一协议后的实际结果，',
             '不把旧数字沿用为新结果，也不为达到某个目标分数再挑参数。', '',
             '## 协议与统计', '',
             '- 六类 VisA 官方 1cls；相同 448×448 BICUBIC、PIL 最近邻 mask、同一份参考清单。',
             '- 每类前 20 张正常训练图只做对应配置的 95 分位阈值校准，排除在记忆库之外。',
             '- 全部正常/异常测试图参与评价；图像 AUROC/AP 用原分数，像素 AUROC 含正常图全零 mask。',
             '- 每个 shot 先按 seed 计算六类等权平均，再对三个 seed 报均值±样本标准差（ddof=1）。',
             '- 标准差仅代表这三组冻结参考的变化；不应解释为任意参考选择的统计保证。', '',
             '## 图像与像素 AUROC', '']
    for metric, label in [('image_auroc', '图像 AUROC'), ('pixel_auroc', '像素 AUROC')]:
        lines += [f'### {label}', '', '| shot | 模板差分（必做） | PatchCore-lite（附加） | AnomalyDINO（必做） |', '| --- | --- | --- | --- |']
        for shot in SHOTS:
            lines.append('| ' + str(shot) + ' | ' + ' | '.join(cell(m, 'MACRO', shot, metric) for m in summaries) + ' |')
        lines.append('')
    for metric, label in [('image_auroc', '图像 AUROC'), ('pixel_auroc', '像素 AUROC')]:
        lines += [f'### 8-shot 逐类 {label}', '', '| 类别 | 模板差分 | PatchCore-lite | DINO |', '| --- | --- | --- | --- |']
        for category in CATEGORIES:
            lines.append('| ' + category + ' | ' + ' | '.join(cell(m, category, 8, metric) for m in summaries) + ' |')
        lines.append('')
    lines += ['## PatchCore-lite 固定校准阈值下的决策与效率', '',
              '| shot | 测试正常 FPR | 测试异常 FNR | 特征 ms/图 | 检索+平滑 ms/图 | 两项合计 ms/图 | GPU 峰值 MiB | CPU 记忆库 MiB |',
              '| --- | --- | --- | --- | --- | --- | --- | --- |']
    for shot in SHOTS:
        group = [r for r in summaries['PatchCore-lite'] if r['shot'] == shot]
        avg = lambda key: float(np.mean([r[key] for r in group]))
        peaks = [r['peak_gpu_memory_bytes'] for r in group if r['peak_gpu_memory_bytes'] is not None]
        peak = f'{max(peaks)/2**20:.1f}' if peaks else '不适用'
        lines.append(f"| {shot} | {avg('ok_ng_fpr_on_good'):.4f} | {avg('ok_ng_fnr_on_bad'):.4f} | {avg('mean_feature_seconds')*1000:.1f} | {avg('mean_scoring_seconds')*1000:.1f} | {avg('mean_inference_seconds')*1000:.1f} | {peak} | {avg('memory_bank_bytes')/2**20:.2f} |")
    lines += ['', f"实际设备 `{identity['device']}`；特征在 GPU，FAISS 精确检索在 CPU；线程 {identity['threads']}。",
              '特征时间含解码、预处理、前向和回传，复用缓存中的首次测量；评分为当前配置检索/平滑，',
              '排除写盘和指标计算。显存为 PyTorch 已分配张量峰值，不含 CPU 索引与驱动；',
              '计时边界与历史 DINO 测量不同，不能直接算严格加速比。FPR/FNR 是固定阈值下的实际表现，不承诺为 5%。', '',
              '运行期间曾并行核对既有对照结果，因此时间反映当时工作负载；严格效率对比仍需同一设备、同一计时边界的独占复测。', '',
              '记忆库列只计特征载荷字节，不是整个进程 RSS；FAISS 索引副本、缓存和临时数组还需额外 CPU 内存。', '',
              '## 六张相同输入的对照图', '',
              '统一 4-shot/seed0，沿用 DINO 每类实际困难样例的选择规则（优先阈值附近 FN）。',
              '这组图偏向 DINO 的困难样例，不代表随机样本成功率；没有用它们调整阈值或新模型。',
              '图像依次为输入、真值、模板差分、PatchCore-lite、DINO；下排同一区域放大。',
              '热力图各自色阶仅供显示，不参与指标；不同方法原分数尺度不同，不能横向比较分数大小。', '',
              '| 类别 | 测试图 | PatchCore 决策错误 | DINO 决策错误 |', '| --- | --- | --- | --- |', *cases]
    for category in CATEGORIES:
        lines += ['', f'![{category} three-method comparison](figures/part1b/{category}.jpg)']
    lines += ['', '## 解释与限制', '',
              '附加基线引入 ImageNet CNN 特征和非位置约束的 patch 检索，因此与像素模板差分属于不同表示。',
              '这里没有单独消融骨干、通道截断、检索或平滑，不能把增益或下降归因于单个模块。',
              '它也不是原版 PatchCore 全算法复现：未实现多层融合、coreset 和原版图像重加权。',
              '没有达到某个任意 AUROC 数值不意味着课程基线不合格；必须如实报告并分析。',
              'Part 3 仍需选择一个失败模式、实现一个改进并与原版 DINO 对照；本次附加基线不能抵充。', '',
              '## 运行证据', '', f"- 参考文件 SHA-256：`{identity['manifest_sha256']}`。",
              f"- ResNet18 权重 SHA-256：`{identity['weights_sha256']}`。",
              f"- 运行身份：`{identity['run_id']}`。", f"- 执行源码 SHA-256：`{identity['extractor_sha256']}`。",
              f"- 审计：{audit['configs']} 配置，{audit['image_records']} 逐图记录和 patch 图，全部像素指标由保存图重算核对。",
              f"- 原始产物：本地 `{a.results_dir.as_posix()}/`，缓存位于 D 盘；数据/原始结果不进入 Git。",
              '- 引用：Roth et al. PatchCore, CVPR 2022；He et al. ResNet, CVPR 2016；torchvision ImageNet-1K 权重；',
              '  Damm et al. AnomalyDINO, WACV 2025；Oquab et al. DINOv2；Zou et al. VisA / SPot-the-Difference, ECCV 2022。', '']
    (docs / 'part1b_report.md').write_text('\n'.join(lines), encoding='utf-8')
    latex = ['% Generated from complete 72-config summaries; mean +/- sample SD across seeds.',
             '\\begin{tabular}{llcc}', '\\hline', 'Method & Shot & Image AUROC & Pixel AUROC \\\\', '\\hline']
    for method in summaries:
        for shot in SHOTS:
            vals = []
            for metric in ('image_auroc', 'pixel_auroc'):
                r = tables[method]['MACRO', shot, metric]
                vals.append(f"${r['mean']:.4f} \\pm {r['std']:.4f}$")
            latex.append(f'{method} & {shot} & ' + ' & '.join(vals) + ' \\\\')
    latex += ['\\hline', '\\end{tabular}', '']
    (docs / 'part1b_comparison_table.tex').write_text('\n'.join(latex), encoding='utf-8')
    draft = ['# Part 1 模板差分报告草稿（已更新正式统计）', '',
             '本页使用 `results_part1/summary_v1_corrected.json` 的完整 72 配置；旧表中把类别差异混入',
             'seed 标准差的统计已经替换。新增附加基线与三方法图片见[三方法比较](part1b_report.md)。', '',
             '## 方法与协议', '',
             '用同一份冻结清单的 1/2/4/8 张正常图做模板；每张测试图选平均 RGB 绝对差最小的模板，',
             '对 RGB 差异均值做 σ=4 平滑，最大值为图像分数。默认不做 ECC 对齐、不开梯度特征。',
             '统一 448×448 BICUBIC；mask 为 PIL 最近邻。每类排序前 20 张正常训练图仅做',
             '95 分位阈值校准，不进入模板；测试标签不参与参考、参数或阈值选择。', '',
             '## 完整结果', '',
             '每类三个 seed 的均值±样本标准差；MACRO 先逐 seed 等权平均六类，再对三个 seed 求标准差。']
    for metric, label in [('image_auroc', '图像 AUROC'), ('pixel_auroc', '像素 AUROC')]:
        draft += ['', f'### {label}', '', '| 类别 | 1-shot | 2-shot | 4-shot | 8-shot |', '| --- | --- | --- | --- | --- |']
        for category in [*CATEGORIES, 'MACRO']:
            draft.append('| ' + category + ' | ' + ' | '.join(cell('Template difference', category, k, metric) for k in SHOTS) + ' |')
    draft += ['', '## 结果解释与局限', '',
              '模板差分对位姿、背景和光照变化敏感，少量正常参考未覆盖的外观也可能产生较大差异。',
              '像素 AUROC 与图像 AUROC 衡量不同任务，不能仅凭局部定位图判断 OK/NG 决策正确。',
              '低分应如实报告；课程要求实现和分析此基线，没有 70% AUROC 门槛。附加 PatchCore-lite',
              '不替代它。历史 ECC/梯度消融未在本轮重跑，旧数字不混入本页正式表。', '',
              '当前失败案例已按原始 CSV 重新核对，见[失败分析](part1_failure_analysis.md)。',
              '六张输入、真值与三方法图采用相同输入，见[三方法比较](part1b_report.md)。', '']
    (docs / 'part1_report_draft.md').write_text('\n'.join(draft), encoding='utf-8')
    failures = ['# Part 1 当前失败案例（已重新核对）', '',
                '使用 `v1_corrected` 的 RGB/max/无对齐基线，统一 4-shot/seed0；阈值仍来自正常校准图。',
                '每类选分数最高的两张 FP 与最低的两张 FN，展示极端错误而非随机抽样。',
                '这是最终评价后的错误分析，不用于重新调参。原历史草稿中版本不明确的阈值和结果已被本表替换。', '',
                '| 类别 | 文件 | 错误 | 原分数 | 校准阈值 | 可核实的现象 |', '| --- | --- | --- | --- | --- | --- |']
    n_failures = 0
    for category in CATEGORIES:
        source_rows = read_csv(Path('results_part1') / f'{category}_shot4_seed0_scores_v1_corrected.csv')
        for error, reverse in [('FP', True), ('FN', False)]:
            chosen_rows = sorted([r for r in source_rows if r['error'] == error], key=lambda r: float(r['score']), reverse=reverse)[:2]
            for row in chosen_rows:
                kind = 'bad' if int(row['label']) else 'good'
                observation = '正常图分数越过阈值' if error == 'FP' else '异常图分数未越过阈值'
                failures.append(f"| {category} | `{kind}/{row['file']}` | {error} | {float(row['score']):.6f} | {float(row['threshold']):.6f} | {observation} |")
                n_failures += 1
    failures += ['', f'实际选出 {n_failures} 个案例。具体成因（位姿、背景、微小缺陷或低对比度）需结合原图和热力图人工复核，',
                 '不能只由 FP/FN 标签推断；也不为满足案例数量制造错误。', '',
                 '本轮三方法同图可视化见[三方法比较](part1b_report.md)；旧的、来源版本不清的示例目录不作为新证据。', '']
    (docs / 'part1_failure_analysis.md').write_text('\n'.join(failures), encoding='utf-8')
    print('Generated three-method report, LaTeX table, six refreshed figures and current Part 1 tables/cases.')


if __name__ == '__main__':
    main()
