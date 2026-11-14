"""Build reviewed tables and representative figures from a complete experiment."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter

from part1_baseline.config import CATEGORIES
from part1_baseline.template_diff import TemplateDifferenceBaseline
from part2_anomalydino.summarize import aggregate


def heatmap(array):
    # Display scaling only; evaluation always uses original unscaled values.
    scaled = (array - array.min()) / max(float(np.ptp(array)), 1e-12)
    return cv2.cvtColor(cv2.applyColorMap((scaled * 255).astype(np.uint8), cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=Path("results_part2"))
    parser.add_argument("--baseline-summary", type=Path, default=Path("results_part1/summary_v1_corrected.json"))
    args = parser.parse_args()
    baseline = json.loads(args.baseline_summary.read_text(encoding="utf-8"))
    dino = json.loads((args.results_dir / "summary.json").read_text(encoding="utf-8"))
    btable, dtable = aggregate(baseline), aggregate(dino)
    audit = json.loads((args.results_dir / "audit.json").read_text(encoding="utf-8"))
    assert audit["status"] == "PASS"
    identity = json.loads((args.results_dir / "run_manifest.json").read_text(encoding="utf-8"))
    refs = json.loads((args.results_dir / "references.json").read_text(encoding="utf-8"))
    for record in baseline:
        key = f"shot{record['shot']}_seed{record['seed']}"
        assert record["reference_files"] == refs[record["category"]][key]
        assert record["baseline"] == {"align": False, "cue": "rgb", "aggregation": "max"}
    docs = Path("docs")
    figures = docs / "figures/part2"
    figures.mkdir(parents=True, exist_ok=True)
    # One difficult, actual error per class, consistently at 4-shot/seed0.
    case_rows = []
    root = Path("data/VisA_pytorch/1cls")
    for category in CATEGORIES:
        name = f"{category}_shot4_seed0"
        with (args.results_dir / f"{name}_scores.csv").open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        errors = [r for r in rows if r["error"]]
        chosen = sorted(errors or rows, key=lambda r: (r["error"] != "FN", abs(float(r["score"]) - float(r["threshold"])), r["file"]))[0]
        kind = "bad" if int(chosen["label"]) else "good"
        image_path = root / category / "test" / kind / chosen["file"]
        image = np.asarray(Image.open(image_path).convert("RGB").resize((448, 448), Image.Resampling.BICUBIC))
        mask_path = root / category / "ground_truth/bad" / (Path(chosen["file"]).stem + ".png")
        mask = np.asarray(Image.open(mask_path).convert("L").resize((448, 448), Image.Resampling.NEAREST)) if kind == "bad" else np.zeros((448, 448), dtype=np.uint8)
        patch = np.load(args.results_dir / "anomaly_maps" / category / "shot4_seed0" / kind / (Path(chosen["file"]).stem + ".npy"))
        amap = gaussian_filter(cv2.resize(patch, (448, 448), interpolation=cv2.INTER_LINEAR), sigma=4)
        reference_paths = [str(root / category / "train/good" / f) for f in refs[category]["shot4_seed0"]]
        template = TemplateDifferenceBaseline(reference_paths, align=False, cue="rgb", aggregation="max")
        baseline_score, baseline_map, _ = template.score_image(str(image_path))
        panels = [image, np.repeat(mask[..., None], 3, axis=2), heatmap(baseline_map), heatmap(amap)]
        width = 300
        canvas = Image.new("RGB", (width * 4, 554), "white")
        draw = ImageDraw.Draw(canvas)
        ys, xs = np.where(mask > 0)
        if len(xs):
            extent = min(448, max(80, int(max(np.ptp(xs), np.ptp(ys)) * 1.5) + 24))
            x0 = int(np.clip((xs.min() + xs.max()) // 2 - extent // 2, 0, 448 - extent))
            y0 = int(np.clip((ys.min() + ys.max()) // 2 - extent // 2, 0, 448 - extent))
        else:
            x0 = y0 = 0
            extent = 448
        box = (x0, y0, x0 + extent, y0 + extent)
        for i, (panel, title) in enumerate(zip(panels, ["Input", "Ground truth", "Template difference", "AnomalyDINO"])):
            source = Image.fromarray(panel)
            resample = Image.Resampling.NEAREST if i == 1 else Image.Resampling.BILINEAR
            canvas.paste(source.resize((width, width), resample), (i * width, 24))
            draw.text((i * width + 8, 6), title, fill="black")
            canvas.paste(source.crop(box).resize((160, 160), resample), (i * width + 70, 349))
        draw.rectangle((x0 * width / 448, 24 + y0 * width / 448,
                        (x0 + extent) * width / 448, 24 + (y0 + extent) * width / 448), outline="red", width=2)
        draw.text((8, 331), "GT-region detail (display only; red box on input)", fill="black")
        draw.text((8, 524), f"{category}/{kind}/{chosen['file']}  DINO {chosen['error'] or 'correct'} score={float(chosen['score']):.5f} threshold={float(chosen['threshold']):.5f}  shot4 seed0", fill="black")
        canvas.save(figures / f"{category}.jpg", quality=90)
        case_rows.append(f"| {category} | `{kind}/{chosen['file']}` | {chosen['error'] or 'correct'} | {float(chosen['score']):.5f} | {float(chosen['threshold']):.5f} |")
    lookup = {(r["category"], r["shot"], r["metric"]): r for r in dtable}
    macro_b = {(r["shot"], r["metric"]): r for r in btable if r["category"] == "MACRO"}
    macro_d = {(r["shot"], r["metric"]): r for r in dtable if r["category"] == "MACRO"}
    def cell(row):
        return f"{row['mean']:.4f}±{row['std']:.4f}"
    lines = ["# Part 2 AnomalyDINO 实验报告", "", "返回[项目进度与交接](project_status_20261113.md)。", "",
             "本表由完整的 72 配置、逐图 CSV 和审计结果生成。参考/校准/测试划分与队友 Part 1 一致，",
             "共享指标修复了同分处理；表中标准差先按 seed 计算六类宏平均，再对三个 seed 取样本标准差。", "",
             "## 方法与公平比较", "",
             "DINOv2 ViT-S/14 的冻结 patch 特征提供预训练视觉表征，不在 VisA 缺陷标签上训练。每张正常参考图做 8 个旋转，",
             "归一化 patch 放入 FAISS 精确检索库；测试/校准图按官方 PCA 方法屏蔽背景，最近正常 patch 的余弦距离构成异常图。",
             "图像分数使用官方最高 floor(1%) patch 距离均值，像素分数由 patch 图插值、平滑得到。",
             "448 输入只有 32×32 patch 网格，细小划痕可能被粗网格平滑；PCA 也可能屏蔽低对比度缺陷，需结合下方实际样例判断。", "",
             "参考图严格复用 Part 1 的文件清单；每类排序前 20 张正常训练图只校准阈值，不进入记忆库。",
             "每个配置的 OK/NG 阈值都是对应校准分数的 95 分位。测试标签和 mask 只用于最终评价；各测试图不单独缩放评价分数。",
             "三个 seed 是契约规定的确定性参考切片，标准差反映这三个固定参考集合的差异，不能泛化为任意随机抽样的置信区间。", "",
             "## 1. 与 Part 1 对比", "", "| shot | Part 1 图像 AUROC | DINO 图像 AUROC | Part 1 像素 AUROC | DINO 像素 AUROC |", "| --- | --- | --- | --- | --- |"]
    for shot in [1, 2, 4, 8]:
        lines.append(f"| {shot} | {cell(macro_b[(shot,'image_auroc')])} | {cell(macro_d[(shot,'image_auroc')])} | {cell(macro_b[(shot,'pixel_auroc')])} | {cell(macro_d[(shot,'pixel_auroc')])} |")
    lines += ["", "### 校准阈值下的实际决策", "",
              "AUROC 衡量排序，不能替代阈值下的误报/漏报。以下对六类×三 seed 等权平均；不利用测试标签重新选择阈值。", "",
              "| shot | DINO 正常图误报率 FPR | DINO 异常图漏报率 FNR |", "| --- | --- | --- |"]
    for shot in [1, 2, 4, 8]:
        group = [r for r in dino if r["shot"] == shot]
        lines.append(f"| {shot} | {np.mean([r['ok_ng_fpr_on_good'] for r in group]):.4f} | {np.mean([r['ok_ng_fnr_on_bad'] for r in group]):.4f} |")
    lines += ["", "### 结果解释", "",
              "冻结特征提供了对外观与局部结构的预训练表征，最近正常 patch 比较避免了模板差分对像素位置严格对应的依赖；",
              "这与后面图中模板边缘大面积响应、DINO 背景响应较低的现象一致。但本实验没有单独消融表征、旋转增强和前景处理，不能把增益归因于其中某一个组件。",
              "总体随 shot 增加改善，不保证每类单调；例如应结合逐类表检查参考内容和三个 seed 的变化。",
              "校准集上的 95 分位不保证正常测试图仅有 5% 误报：校准只有 20 张，训练/测试外观也存在差异。应同时报告 AUROC 与固定阈值 FPR/FNR。"]
    for metric, label in [("image_auroc", "图像 AUROC"), ("pixel_auroc", "像素 AUROC"), ("image_ap", "图像 AP")]:
        lines += ["", f"## {label}（逐类，三个 seed 均值±样本标准差）", "", "| 类别 | 1-shot | 2-shot | 4-shot | 8-shot |", "| --- | --- | --- | --- | --- |"]
        for category in [*CATEGORIES, "MACRO"]:
            lines.append("| " + category + " | " + " | ".join(cell(lookup[(category, shot, metric)]) for shot in [1, 2, 4, 8]) + " |")
    lines += ["", "## 2. 设备、效率和限制", "", f"- 实际设备：`{identity['device']}`；CPU：`{identity['cpu']}`；线程：{identity['threads']}。",
              "- 输入为项目协议的方形 448×448；使用官方 ViT-S/14、8角度参考增强、PCA前景屏蔽、CPU FAISS。",
              "- 这是官方算法在项目公平协议下的适配复现；上游默认短边几何与本项目不同，不能直接拿论文全数据集数字比较。",
              "- 骨干冻结，缓存键含上游版本/权重/内容/设备/精度/几何；测试标签不用于特征、阈值或方案选择。",
              "- 下表特征时间在首次提取时记录，检索/评分是当前配置实测；总时间是二者之和，排除图像解码、磁盘缓存读取与评价。",
              "- 初始受限进程及用户普通终端无法访问显卡；提升权限后确认 RTX 4060 正常，并实际通过 CUDA 张量运算。CPU 与 GPU 运行分目录保存。",
              "- 特征计时含预处理、GPU/CPU前向、传回CPU和PCA，CUDA前后同步；FAISS检索固定在CPU。测试以外的参考库构建时间另存配置JSON。",
              "- GPU峰值为 PyTorch 已分配张量显存的配置最大值，不包含驱动/运行库；参考库为 8192×shot 个 384维 float32 patch，CPU索引内存另列。",
              "- 同机 CPU 基线和 CPU DINO 在部分时间段并行，以下为实际工作负载计时，不能当作独占设备的速度上限或 GPU/CPU 加速比。", "",
              "- 2026-11-14 复查：配置会复用缓存，某些配置统计显存期间没有实际前向；这些峰值属于本次运行过程，不保证每配置都覆盖一次完整无缓存前向。",
              "  正式效率比较仍需固定设备、预热和计时边界，独立测量未缓存推理的时间与显存，并补 Part 1/Part 3 对照；本表保留为已记录的运行数据。", "",
              "| shot | 特征+PCA ms/图 | 检索+评分 ms/图 | 两项合计 ms/图 | 峰值GPU MiB（配置最大） | 记忆库 MiB |", "| --- | --- | --- | --- | --- | --- |"]
    for shot in [1, 2, 4, 8]:
        group = [r for r in dino if r["shot"] == shot]
        mean = lambda key: float(np.mean([r[key] for r in group]))
        peaks = [r['peak_gpu_memory_bytes'] for r in group if r['peak_gpu_memory_bytes'] is not None]
        peak = f"{max(peaks)/2**20:.1f}" if peaks else "未使用GPU"
        lines.append(f"| {shot} | {mean('mean_feature_seconds')*1000:.1f} | {mean('mean_scoring_seconds')*1000:.1f} | {mean('mean_inference_seconds')*1000:.1f} | {peak} | {group[0]['memory_bank_bytes']/2**20:.1f} |")
    lines += ["", "## 3. 真实困难样例", "", "统一采用 4-shot/seed0，每类取一张实际错误（优先阈值附近 FN）；若该类无错误则取阈值附近样本。",
              "展示缩放只影响热力图颜色，不进入 AUROC。下排是 GT 区域局部放大，红框只用于标明观察位置。错误是最终评价的观察，不用于重新调阈值。", "",
              "| 类别 | 文件 | 错误 | DINO 分数 | 校准阈值 |", "| --- | --- | --- | --- | --- |", *case_rows]
    for category in CATEGORIES:
        lines += ["", f"![{category} input mask baseline DINO](figures/part2/{category}.jpg)"]
    lines += ["", "### 困难样例能说明什么", "",
              "这些样例都是阈值下的实际漏报，定位质量与 OK/NG 决策需要分开判断。pipe_fryum 的例子中局部响应可接近小缺陷，",
              "但图像分数仍低于正常校准阈值；capsules 的分数也非常接近阈值。candle、cashew 和 fryum 的小区域在缩放后占比很小，",
              "热力图还可能响应主体的其他部分。chewinggum 的差分图突出整体边缘，DINO 图较少响应背景，但仍有非缺陷热点。",
              "上述现象提示粗 patch、前景处理和阈值稳定性值得进一步做受控实验；当前未实现对应消融，不把可视化观察写成已经证明的因果结论。"]
    lines += ["", "## 4. 复现、证据与引用", "", f"- 参考清单 SHA-256：`{identity['manifest_sha256']}`。",
              f"- 官方 AnomalyDINO 提交：`{identity['official_commit']}`；DINOv2：`{identity['dinov2_commit']}`。",
              f"- 预训练权重 SHA-256：`{identity['weights_sha256']}`。",
              f"- 审计：{audit['configs']} 配置、{audit['image_records']} 逐图记录、{audit['patch_maps']} 原始 patch 图。",
              "- 审计覆盖全部图像 AUROC/AP、patch 评分与输出一致性；不会重算全部 72 配置的像素 AUROC。此前另有 candle 单配置全像素对 sklearn 交叉核对，不能表述为全部像素指标都独立交叉验证。",
              f"- 运行标识：`{identity['run_id']}`；数据内容 SHA-256：`{identity['dataset_sha256']}`。",
              "- 运行启动时处于任务分支的未提交开发状态；运行清单保存实际执行的 runner/backend/共享指标源码哈希，审计核对其与提交内容一致。",
              f"- 本报告原始 JSON/CSV/32×32图、完整命令和代码哈希：本地 `{args.results_dir.as_posix()}/`；新版基线：`results_part1/summary_v1_corrected.json`。",
              "- 引用 [AnomalyDINO, WACV 2025](https://github.com/dammsi/AnomalyDINO)、[DINOv2](https://github.com/facebookresearch/dinov2)、[VisA / SPot-the-Difference](https://github.com/amazon-science/spot-diff)。", ""]
    comparison_path = (args.results_dir.parent if args.results_dir.name == "gpu" else args.results_dir) / "device_comparison.json"
    if comparison_path.exists():
        comparison = json.loads(comparison_path.read_text(encoding="utf-8"))
        assert identity["run_id"] in (comparison["cpu_run_id"], comparison["gpu_run_id"])
        delta = comparison["max_absolute_metric_difference"]
        lines += ["## 5. CPU / GPU 交叉核对", "",
                  "两套独立 72 配置及各 11,520 条记录，均通过相同审计；共享数据、权重、参考和算法源码。", "",
                  f"- 逐图 OK/NG 分歧：{comparison['prediction_disagreements']}；最大图像分数绝对差：{comparison['max_absolute_image_score_difference']:.9g}。",
                  f"- 单配置指标最大绝对差：图像 AUROC {delta['image_auroc']:.9g}、像素 AUROC {delta['pixel_auroc']:.9g}、图像 AP {delta['image_ap']:.9g}。",
                  "- 浮点微小差异可能改变极接近分数的排序，因此保留设备各自的指标；本报告表格统一取上方运行标识对应的设备。", ""]
    (docs / "part2_report.md").write_text("\n".join(lines), encoding="utf-8")
    tex = [r"\begin{tabular}{rcccc}", r"\toprule", r"Shot & Baseline I-AUROC & DINO I-AUROC & Baseline P-AUROC & DINO P-AUROC \\", r"\midrule"]
    for shot in [1, 2, 4, 8]:
        values = [macro_b[(shot,"image_auroc")], macro_d[(shot,"image_auroc")], macro_b[(shot,"pixel_auroc")], macro_d[(shot,"pixel_auroc")]]
        tex.append(str(shot) + " & " + " & ".join(f"${r['mean']:.4f} \\pm {r['std']:.4f}$" for r in values) + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}", ""]
    (docs / "part2_comparison_table.tex").write_text("\n".join(tex), encoding="utf-8")
    print("Wrote docs/part2_report.md, figures and LaTeX comparison table")


if __name__ == "__main__":
    main()
