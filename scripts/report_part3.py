"""Build publishable aggregate tables and figures from audited Part 3 results."""
from __future__ import annotations
import argparse
import csv
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, zoom

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from part1_baseline.config import CATEGORIES, SHOTS
from part3_selective.prepare import read_json, write_csv, dump, sha256

NAMES = {"baseline": "No review", "distance_9_1": "Distance 9:1", "distance_10_0": "Distance 10:0",
         "heat_9_1": "Heat 9:1", "heat_10_0": "Heat 10:0", "random_9_1": "Random 9:1",
         "online_distance": "Online distance", "online_heat": "Online heat"}
COLORS = {"distance_9_1": "#1769aa", "distance_10_0": "#3b9b8b", "heat_9_1": "#d08328", "heat_10_0": "#9370aa", "random_9_1": "#777777"}


def rows(path):
    with Path(path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def p(value):
    return f"{100*value:.2f}"


def pm(row, metric):
    return f"{p(row[metric+'_mean'])} ± {p(row[metric+'_std'])}"


def report(folder):
    audit = read_json(folder / "audit.json")
    independent = read_json(folder / "independent_audit.json")
    if audit["status"] != "PASS" or independent["status"] != "PASS":
        raise ValueError("Both audits must pass before publishing")
    inputs = read_json(folder / "input_manifest.json")
    frozen = read_json(folder / "selection_manifest.json")
    summary = read_json(folder / "summary.json")
    area_summary = read_json(folder / "curve_area_summary.json")
    records = rows(folder / "per_config.csv")
    swaps = rows(folder / "heat_swaps.csv")
    curve_rows = rows(folder / "risk_coverage.csv")
    lookup = {(r["shot"], r["method"], r["budget"]): r for r in summary}
    images = ROOT / "docs/figures/part3"
    images.mkdir(parents=True, exist_ok=True)
    base, primary = lookup[(4, "baseline", 0)], lookup[(4, "distance_9_1", .15)]
    methods = ["baseline", "random_9_1", "distance_9_1", "distance_10_0", "heat_9_1", "heat_10_0"]
    compare = [lookup[(4, m, 0 if m == "baseline" else .15)] for m in methods]
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for ax, metric, title in zip(axes, ("total_leak_rate", "auto_false_reject_rate"), ("Defects remaining in automatic OK", "Normals remaining in automatic NG")):
        ax.bar(np.arange(6), [100*r[metric+"_mean"] for r in compare],
               yerr=[100*r[metric+"_std"] for r in compare], capsize=3,
               color=["#b5bdc6"]+[COLORS[m] for m in methods[1:]])
        ax.set_xticks(np.arange(6), [NAMES[m] for m in methods], rotation=30, ha="right")
        ax.set_ylabel("Rate (%)")
        ax.set_title(title, fontsize=11)
        ax.grid(axis="y", alpha=.2)
    fig.suptitle("4-shot | target review budget 15% | error bars: 3 reference-set seeds")
    fig.savefig(images / "4shot_comparison.png", dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7.5, 4.3), layout="constrained")
    grid = np.linspace(frozen["common_coverage_lower"], 1, 100)
    for method, color in COLORS.items():
        per_seed = []
        for seed in (0, 1, 2):
            per_category = []
            for category in CATEGORIES:
                group = [r for r in curve_rows if int(r["shot"]) == 4 and int(r["seed"]) == seed and r["category"] == category and r["method"] == method]
                group.sort(key=lambda r: float(r["coverage"]))
                per_category.append(np.interp(grid, [float(r["coverage"]) for r in group], [float(r["risk"]) for r in group]))
            per_seed.append(np.mean(per_category, axis=0))
        mean, std = np.mean(per_seed, axis=0), np.std(per_seed, axis=0, ddof=1)
        ax.plot(100*grid, 100*mean, label=NAMES[method], color=color)
        ax.fill_between(100*grid, 100*(mean-std), 100*(mean+std), color=color, alpha=.1)
    ax.set_xlabel("Automatic coverage (%)")
    ax.set_ylabel("Error risk among automatic decisions (%)")
    ax.set_title("4-shot risk-coverage | common feasible domain")
    ax.legend(ncol=2, fontsize=8)
    ax.grid(alpha=.2)
    fig.savefig(images / "risk_coverage_4shot.png", dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 3.7), layout="constrained")
    for offset, ratio, color in ((-.18, "9:1", COLORS["heat_9_1"]), (.18, "10:0", COLORS["heat_10_0"])):
        values = [sum(int(r["net_avoided_leaks"]) for r in swaps if r["category"] == category and int(r["shot"]) == 4 and float(r["budget"]) == .15 and r["ratio"] == ratio) for category in CATEGORIES]
        ax.bar(np.arange(6)+offset, values, width=.35, label=ratio, color=color)
    ax.axhline(0, color="#555", linewidth=.8)
    ax.set_xticks(np.arange(6), CATEGORIES, rotation=20)
    ax.set_ylabel("Net extra defects deferred (3 seeds)")
    ax.set_title("Heat signal ablation | 4-shot, 15% budget | negative is worse")
    ax.legend()
    fig.savefig(images / "heat_ablation_4shot.png", dpi=160)
    plt.close(fig)
    # One fixed-ID example per category; selected after evaluation for illustration only.
    truth = {(r["config"], r["id"]): r for r in rows(folder / "evaluation_truth.csv")}
    fig, axes = plt.subplots(2, 3, figsize=(12, 5.5), layout="constrained")
    example_records = []
    for ax, category in zip(axes.flat, CATEGORIES):
        stem = f"{category}_shot4_seed0"
        blind = read_json(folder / "blind" / (stem + ".json"))
        with np.load(folder / "selections" / (stem + ".npz"), allow_pickle=False) as data:
            ids, scores = data["ids"], data["scores"]
            review = data["budget_reviews"][1, 0]
        threshold = blind["calibration"]["threshold"]
        labels = np.array([int(truth[(stem, id_)]["label"]) for id_ in ids])
        candidates = np.flatnonzero((labels == 1) & (scores <= threshold) & review)
        if not len(candidates):
            candidates = np.flatnonzero((labels == 1) & (scores <= threshold))
        if not len(candidates):
            candidates = np.flatnonzero(review)
        index = int(candidates[0])
        relative = truth[(stem, ids[index])]["relative_path"]
        path = Path(inputs["input_paths"]["data_root"]) / relative
        image = np.asarray(Image.open(path).convert("RGB").resize((448, 448), Image.Resampling.BICUBIC))
        kind = Path(relative).parent.name
        map_path = Path(inputs["input_paths"]["part2_results"]) / "anomaly_maps" / category / "shot4_seed0" / kind / (path.stem + ".npy")
        patch = np.load(map_path, allow_pickle=False)
        amap = gaussian_filter(zoom(patch, 14, order=1), sigma=4)
        display = np.concatenate([image, image], axis=1)
        ax.imshow(display)
        ax.imshow(amap, cmap="inferno", alpha=.5, extent=(448, 896, 448, 0), vmin=0, vmax=max(float(amap.max()), 1e-6))
        ax.set_xlim(0, 896)
        ax.set_ylim(448, 0)
        state = ("Deferred" if review[index] else "Automatic") + (" FN" if labels[index] and scores[index] <= threshold else " sample")
        ax.set_title(f"{category} {path.name} | {state}\ns={scores[index]:.4f}, t={threshold:.4f}", fontsize=9)
        ax.axis("off")
        example_records.append({"config": stem, "relative_path": relative, "score": float(scores[index]), "threshold": threshold, "reviewed": bool(review[index]), "label": int(labels[index])})
    fig.suptitle("4-shot seed 0 | Distance 9:1, 15% budget | original + heatmap\nDeferred does not imply a correct human verdict", fontsize=12)
    fig.savefig(images / "review_examples.png", dpi=100, pil_kwargs={"optimize": True})
    plt.close(fig)
    # Only aggregate, publishable tables go under docs; raw queues stay ignored.
    tables = ROOT / "docs/tables/part3"
    tables.mkdir(parents=True, exist_ok=True)
    write_csv(tables / "macro_summary.csv", summary)
    write_csv(tables / "risk_area_summary.csv", area_summary)
    category_rows = []
    for category in CATEGORIES:
        for method in methods:
            members = [r for r in records if r["category"] == category and int(r["shot"]) == 4 and r["method"] == method and float(r["budget"]) == (0 if method == "baseline" else .15)]
            row = {"category": category, "shot": 4, "method": method}
            for metric in ("total_leak_rate", "auto_false_reject_rate", "selective_risk", "coverage"):
                values = [float(r[metric]) for r in members]
                row[metric+"_mean"], row[metric+"_std"] = float(np.mean(values)), float(np.std(values, ddof=1))
            category_rows.append(row)
    write_csv(tables / "per_class_4shot.csv", category_rows)
    all_class_rows = []
    for category in CATEGORIES:
        for (shot, method, budget) in sorted(lookup):
            members = [r for r in records if r["category"] == category and int(r["shot"]) == shot and r["method"] == method and float(r["budget"]) == budget]
            row = {"category": category, "shot": shot, "method": method, "budget": budget}
            for metric in ("total_leak_rate", "auto_false_reject_rate", "selective_risk", "coverage", "image_auroc", "pixel_auroc", "full_fnr_at_fpr05", "auto_subset_fnr_at_fpr05"):
                values = [float(r[metric]) for r in members if r[metric] != ""]
                row[metric+"_mean"] = float(np.mean(values)) if len(values) == 3 else None
                row[metric+"_std"] = float(np.std(values, ddof=1)) if len(values) == 3 else None
            all_class_rows.append(row)
    write_csv(tables / "per_class_allshots.csv", all_class_rows)
    swap_summary = [{"shot": shot, "budget": budget, "ratio": ratio,
                     **{key: sum(int(r[key]) for r in swaps if int(r["shot"]) == shot and float(r["budget"]) == budget and r["ratio"] == ratio)
                        for key in ("incoming_defects", "outgoing_defects", "incoming_normal", "outgoing_normal", "net_avoided_leaks")}}
                    for shot in SHOTS for budget in (.1, .15) for ratio in ("9:1", "10:0")]
    write_csv(tables / "heat_swaps_summary.csv", swap_summary)
    prep_times, select_times = rows(folder / "preparation_timing.csv"), rows(folder / "selection_timing.csv")
    peak_ms = np.mean([float(r["local_peak_mean_seconds"]) for r in prep_times])*1000
    batch_us = np.mean([float(r["amortized_seconds_per_image"]) for r in select_times if r["method"] == "distance"])*1e6
    replay_time = inputs["preparation_seconds"]
    efficiency = read_json(folder / "efficiency.json")
    # Extract mean MC dispersion separately; never conflate it with reference-set std.
    trials = rows(folder / "random_trials.csv")
    mc_stds = []
    for category in CATEGORIES:
        for seed in (0, 1, 2):
            values = [float(r["total_leak_rate"]) for r in trials if r["category"] == category and int(r["seed"]) == seed and int(r["shot"]) == 4 and float(r["budget"]) == .15]
            mc_stds.append(float(np.std(values, ddof=1)))
    text = ["# Part 3 实验报告：冻结 DINO 分数上的选择性复检", "",
            "日期：2026-11-22。结果来自原 RTX 4060 笔记本的冻结 GPU Part 2 输出；本轮在 CPU 上重放缓存、做复检和评价。没有重训骨干，没有重新拍摄 Wild，也没有人工复检实测。", "",
            f"**结论：主方案达到预设组内目标。** 4-shot、目标 15% 复检下，距离 9:1 总漏放率由 {p(base['total_leak_rate_mean'])}% 降至 {p(primary['total_leak_rate_mean'])}%，绝对下降 {p(audit['primary_goal']['absolute_leak_reduction'])} 个百分点；自动误拦率由 {p(base['auto_false_reject_rate_mean'])}% 降至 {p(primary['auto_false_reject_rate_mean'])}%。加热图未优于分数主方案，不据此改换主结果。", "",
            "## 1 方法与公平性", "",
            "冻结规则见[复检协议](part3_protocol.md)，原始研究问题见[方案草稿](part3-score-draft/main.tex)。核心改进是预算约束下的决策分流，不修改 DINO 网络、分数、阈值或异常图。", "",
            "全量：六类 × 1/2/4/8-shot × seed 0/1/2，共 72 配置、11,520 个图像评价件次；跨参考 seed 重复使用测试图，不是 11,520 张不同图像。20 张正常校准图排除在参考库外。各方法先冻结匿名复检名单再连真值。", "",
            "每种预算比较距离 9:1、距离 10:0、同名额随机 9:1（100 次抽签），并各做加/不加热图对照。9:1 指原判 OK 与 NG 的名额比例，经整数取整后不一定恰为 90%/10%。随机结果先配置内平均；表格 ± 为六类宏平均后跨三个参考 seed 的样本标准差。", "",
            "送审不算人工判对。本文的漏放是仍被自动 OK 的缺陷；无法据此声称最终人工系统达到这些错误率。", "",
            "## 2 4-shot 主结果", "",
            "以下均为百分数（均值 ± 跨参考 seed 标准差）。所有复检方法在同一预算使用相同实际件数。", "",
            "| 方法 | 目标预算 | 自动覆盖率 | 总漏放率 | 自动误拦率 | 自动决策风险 |",
            "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for method in methods:
        for budget in ((0.,) if method == "baseline" else (.1, .15)):
            r = lookup[(4, method, budget)]
            text.append(f"| {NAMES[method]} | {p(budget)}% | {pm(r,'coverage')} | {pm(r,'total_leak_rate')} | {pm(r,'auto_false_reject_rate')} | {pm(r,'selective_risk')} |")
    text += ["", "![4-shot 对照](figures/part3/4shot_comparison.png)", "",
             "距离 10:0 更集中减少漏放，但不给原 NG 留复检名额，自动误拦率保持不变。9:1 在两者间做预先规定的取舍。原模型阈值未变，所以不复检基线的图像/像素 AUROC 同样适用于改进前后的完整测试集。", "",
             f"随机对照在每个配置的 100 次抽签中，4-shot/15% 总漏放率的抽签标准差平均为 {p(float(np.mean(mc_stds)))} 个百分点；它与表中跨参考 seed 标准差含义不同。仅三个参考集合，不作统计显著性或跨数据集泛化结论。", "",
             "## 3 全 shot 的主方案与随机对照", "",
             "| Shot | 原版漏放率 | 距离 9:1 / 10% | 随机 / 10% | 距离 9:1 / 15% | 随机 / 15% | 原图像 AUROC | 原像素 AUROC |",
             "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for shot in SHOTS:
        b = lookup[(shot, "baseline", 0)]
        text.append(f"| {shot} | {pm(b,'total_leak_rate')} | {pm(lookup[(shot,'distance_9_1',.1)],'total_leak_rate')} | {pm(lookup[(shot,'random_9_1',.1)],'total_leak_rate')} | {pm(lookup[(shot,'distance_9_1',.15)],'total_leak_rate')} | {pm(lookup[(shot,'random_9_1',.15)],'total_leak_rate')} | {pm(b,'image_auroc')} | {pm(b,'pixel_auroc')} |")
    text += ["", "全部 52 个宏平均行（含热图、单图规则、固定误报率诊断）见 [CSV](tables/part3/macro_summary.csv)。完整像素 AUROC 直接继承未修改的 Part 2 评价记录，本轮未重算全部像素。", "",
             "## 4 逐类检查：4-shot、15% 预算", "",
             "| 类别 | 原版漏放率 | 距离 9:1 | 随机 9:1 | 热图 9:1 |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for category in CATEGORIES:
        values = [next(r for r in category_rows if r["category"] == category and r["method"] == method) for method in ("baseline", "distance_9_1", "random_9_1", "heat_9_1")]
        text.append(f"| {category} | " + " | ".join(pm(r, "total_leak_rate") for r in values) + " |")
    text += ["", "逐类表含三个参考 seed 的标准差；4-shot 主比较见[逐类 CSV](tables/part3/per_class_4shot.csv)，全部 shot/预算/方法见[全逐类 CSV](tables/part3/per_class_allshots.csv)。", "",
             "## 5 风险—覆盖率与固定误报率诊断", "",
             f"跨全部配置共同可行的自动覆盖区间为 [{p(frozen['common_coverage_lower'])}%, 100%]。150 张图的类别在 15% 预算下取 floor(22.5)=22 件，因此下界不是恰好 85%。逐配置线性梯形积分，再六类宏平均、三 seed 聚合。归一化局部面积越小越好。", "",
             "![风险覆盖曲线](figures/part3/risk_coverage_4shot.png)", "",
             "| 4-shot 方法 | 归一化局部风险面积 | 全集 FNR@FPR≤5% | 自动子集 FNR@FPR≤5%（15%预算） |",
             "| --- | ---: | ---: | ---: |"]
    for method in ("distance_9_1", "distance_10_0", "random_9_1", "heat_9_1", "heat_10_0"):
        ar = next(r for r in area_summary if r["shot"] == 4 and r["method"] == method)
        r = lookup[(4, method, .15)]
        text.append(f"| {NAMES[method]} | {pm(ar,'normalized_area')}% | {pm(r,'full_fnr_at_fpr05')}% | {pm(r,'auto_subset_fnr_at_fpr05')}% |")
    text += ["", "诊断 ROC 使用完整同分组、不插值，阈值来自测试分数扫描，只用于汇报性能；没有用它替换 Q95 部署阈值。自动子集的类别组成已改变，不能把该诊断直接当作全集改进或总漏放率。", "",
             "## 6 热图配对消融与负结果", "",
             "局部峰值只改变原 OK 侧排序。所有配置校准峰值有效；每对加/不加热图的送审数相同，NG 侧名单完全相同。", "",
             "| Shot | 预算 | 比例 | 换入缺陷 | 挤出缺陷 | 净额外避免漏放件次 |",
             "| ---: | ---: | --- | ---: | ---: | ---: |"]
    for row in swap_summary:
        text.append(f"| {row['shot']} | {p(row['budget'])}% | {row['ratio']} | {row['incoming_defects']} | {row['outgoing_defects']} | {row['net_avoided_leaks']} |")
    heat_main = lookup[(4, "heat_9_1", .15)]
    text += ["", f"4-shot/15%/9:1 加热图后漏放率为 {p(heat_main['total_leak_rate_mean'])}%，比纯距离 {p(primary['total_leak_rate_mean'])}% 更高。局部峰值可能同时抬高正常纹理/边缘的送审优先级，挤出真正接近阈值的缺陷；本轮不据测试反馈调整窗口或权重，保留为失败分析。", "",
             "![热图消融](figures/part3/heat_ablation_4shot.png)", "",
             "## 7 固定单图规则（单独实验）", "",
             "冻结宽度 OK≤0.25、NG≤0.05；退化校准禁用。它不需要整批分数，但不保证指定预算；以下不能与 15% 批量规则直接宣称同预算优劣。", "",
             "| 4-shot 方法 | 复检率 | 总漏放率 | 自动误拦率 |",
             "| --- | ---: | ---: | ---: |"]
    for method in ("online_distance", "online_heat"):
        row = lookup[(4, method, -1)]
        text.append(f"| {NAMES[method]} | {p(1-row['coverage_mean'])}% | {pm(row,'total_leak_rate')}% | {pm(row,'auto_false_reject_rate')}% |")
    text += ["", "## 8 可视化与人工队列", "",
             "![复检案例](figures/part3/review_examples.png)", "",
             "图中每类一个 4-shot/seed0 案例，按冻结 ID 选取被送审的原 FN；若该类没有则展示剩余 FN 或其他送审样本。选择仅用于结果展示，不反馈方法。热图为展示用插值与平滑，峰值算法用原始 32×32 图。", "",
             "本地 human_review_queue_4shot_seed0_15pct.csv 为六类共 142 张图的示例复检队列，human_decision 留空。VisA 已有真值足以完成本轮对照，当前不需要你重新判断；如果后续验证真实人工工作流，再实际填写并单独统计。", "",
             "## 9 开销与可复现证据", "",
             f"本轮缓存重放/准备总计 {replay_time:.2f}s，包含 IO、参考库重建、校准距离和输入摘要；已有骨干特征未重提取。CPU 上每图局部峰值均值约 {peak_ms:.3f}ms；距离排序在小批次上的每图摊销约 {batch_us:.2f}μs（每配置 30 次，IO/骨干不计）。这些是增量操作，不是完整推理延迟。", "",
             "本轮没有 GPU 运算，新增峰值显存为 null/未测；不能把它写成 GPU 显存为零或声称整模型加速。保留原 Part 2 GPU 效率表，新增 CPU 校准和排序耗时单列。", "",
             f"单图增量规则另测：每配置取第一个固定 ID、重复 100 次，纯距离平均中位延迟 {efficiency['median_us_by_method']['online_distance']:.2f}μs，加热图 {efficiency['median_us_by_method']['online_heat']:.2f}μs。均不含 IO、骨干或参考库检索。单次附加操作 tracemalloc 跟踪分配峰值 {efficiency['traced_allocation_peak_bytes']} bytes，不等于进程总内存或模型显存。", "",
             f"- 冻结协议提交：`{inputs['source_commit']}`；选择/评价代码提交：`{frozen['source_commit']}`。",
             f"- 原 GPU run_id：`{inputs['parent_run_id']}`。",
             f"- 协议 SHA256：`{inputs['protocol_sha256']}`。",
             f"- 数据 SHA256：`{inputs['dataset_sha256']}`。",
             f"- 校准与测试 map 评分重放最大差：`{inputs['maximum_score_replay_error']:.10g}`，低于预设 2e-7；原分数未替换。",
             f"- 两层审计 PASS：72 配置、{audit['source_records']} 条源记录、{audit['random_trial_rows']} 行随机抽签；独立计数/ROC 核对 {independent['independent_count_and_roc_rows']} 行。",
             "- 既有源码 CRLF/LF 差异通过明确记录的换行归一化核验；Part 1 原始参考文件做字节校验，Part 2 美化后的 JSON 副本做语义校验。",
             "- 原始数据、完整逐图分数、缓存、复检名单留本地 results_part3，不入 Git；Git 仅含源码、协议、汇总表、报告和派生图。", "",
             "## 10 复现命令", "",
             "使用现有 D 盘 anomalydino 环境，不新建环境。先准备与 Part 2 相同的数据、参考、GPU 输出和精确缓存目录。", "",
             "```powershell",
             "conda activate D:\\SteamLibrary\\fewshot-envs\\anomalydino",
             "python -m unittest discover -s tests -v",
             "python -m part3_selective.prepare --data-root data/VisA_pytorch/1cls --part2-results results_part2/gpu --references results_part1/references.json --feature-cache D:/SteamLibrary/fewshot-envs/part2_feature_cache/c602455bcd35adeb33fb9356 --output results_part3",
             "python -m part3_selective.run all --results-dir results_part3",
             "python scripts/audit_part3.py --results-dir results_part3",
             "python scripts/benchmark_part3.py --results-dir results_part3",
             "python scripts/report_part3.py --results-dir results_part3",
             "```", "",
             "已有冻结名单可只运行 run evaluate 重算指标；prepare/select 拒绝覆盖已完成的输入/名单。不同原运行必须使用新的输出目录。", "",
             "Part 3 的实现、对照和消融现已完成一轮并可审查；最终 CVPR 报告、demo 集成和课程提交仍需继续整理。"]
    (ROOT / "docs/part3_report.md").write_text("\n".join(text)+"\n", encoding="utf-8")
    latex = ["% Generated by scripts/report_part3.py; values are percentages.",
             r"\begin{tabular}{lrrr}\toprule", r"4-shot / 15\% & Leak (\%) & False reject (\%) & Coverage (\%)\\\midrule"]
    for row in compare:
        latex.append(NAMES[row["method"]] + " & " + " & ".join(pm(row, metric).replace("±", r"$\pm$") for metric in ("total_leak_rate", "auto_false_reject_rate", "coverage")) + r"\\")
    latex += [r"\bottomrule\end{tabular}", "% Across-reference sample SD; reviewed cases are not assumed correct."]
    (ROOT / "docs/part3_comparison_table.tex").write_text("\n".join(latex)+"\n", encoding="utf-8")
    dump(folder / "report_manifest.json", {"examples": example_records, "figures": {path.name: sha256(path) for path in images.glob("*.png")}, "report_sha256": sha256(ROOT / "docs/part3_report.md")})
    print("[report] generated Chinese report, macro/class/swap tables, 4 figures and LaTeX table")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results_part3"))
    args = parser.parse_args()
    report(args.results_dir)


if __name__ == "__main__":
    main()
