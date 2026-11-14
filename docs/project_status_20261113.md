# 两人项目进度与 Part 1 / Part 2 交接报告

更新日期：2026-11-13。本报告解释成员贡献、实验状态、接口交接和剩余交付。

2026-11-14 复查补充：PR #18 已合入 `main@f7b1f5b`；队友已在 Issue #3 留下协议复核
说明并关闭该项，#6/#7 也已关闭。最新缺口和修正见[项目复查](project_review_20261114.md)。

## 1. 当前结论

**Part 2 已完整执行并通过本机验收。** 队友 Part 1 已同步至 `main@1920600`，
修正指标后的 max 基线、CPU DINO、GPU DINO 各完成独立 72 配置。两套 DINO 各
11,520 条逐图记录和 11,520 张 patch 图通过审计，OK/NG 判断全部一致。
详细逐类表、固定阈值误报/漏报、效率和六张困难样例见 [Part 2 实验报告](part2_report.md)。
代码及报告通过 [PR #18](https://github.com/OnlylemonT/fewshot-visual-anomaly-detection/pull/18) 交付，已由队友合并。

Part 3、完整 CVPR 报告、demo 和课程提交仍需推进。当前完成的是 Part 1/2 的技术链路
和本次交接材料，整体项目尚未达到最终交付状态。

显卡问题已重新核实：普通进程访问失败后，提升权限的 `nvidia-smi` 能识别
RTX 4060 Laptop（8188 MiB），设备状态正常，PyTorch CUDA 实际运算也通过。
初始“当前不可用 GPU”只适用于当时受限进程，不能据此判断独显被禁用。
CPU 与 GPU 实验独立保存，效率按实际设备说明。

## 2. 你们各自做了什么

| 工作 | 队友原有交付 | 本次用户侧完成/推进 | 交付位置 |
| --- | --- | --- | --- |
| 数据与协议 | 六类整理脚本、参考选择、校准与六列 CSV 契约 | 本机完整下载并校验官方数据；生成并验证共享清单 | `scripts/prepare_data_6cls.py`、`docs/contracts.md` |
| Part 1 | 模板差分；ECC/梯度/聚合配置；消融后选 RGB、无对齐、max；72 配置 | 同步最新版；修复共享同分指标和宏平均标准差；重跑 max 正式对照 | `part1_baseline/` |
| 失败分析 | 已整理 24 个案例及分类、报告草稿 | 保留队友贡献，新增 DINO 困难样例对照 | `docs/part1_failure_analysis.md` |
| 模型环境 | main 已有两个模型配置（此前 PR #17） | 复用 D 盘环境；加载官方骨干；验证 CUDA | `docs/reproduction_setup.md` |
| Part 2 | 原计划由 DINO 岗位执行 #6/#7 | 按本次请求由用户侧接手完整复现、审计、表图与交接 | `part2_anomalydino/`、PR #18 |
| Wild | 已有采集清单 | 补齐图片/mask 路径、命名、元数据与批次隔离规范；实拍未完成 | `docs/wild_采集清单.md` |
| 报告 | Part 1 方法、表和失败案例草稿 | 准备 Part 2 结果、对比表和可视化；完整 CVPR 合稿仍待 Part 3 | `scripts/report_part2.py` |

“本次用户侧”指你授权本会话执行的工作，AI 范围另见 [AI 使用记录](ai-usage.md)。
环境工作是此前已合入的贡献。历史 A/B 岗位与聊天中的“你/他”不完全一致，
后续人员分配以双方在 Issue 的实际认领为准。

## 3. 最重要的协议交接

两种方法共享 `results_part1/references.json`，SHA-256：

```text
5918de6acb0f0d4849512ce2ce4e0ab46abf72e89804cdbf75321ab377563d53
```

- VisA 官方 `1cls` 六类，1/2/4/8-shot × seed 0/1/2，共 72 配置。
- 每类正常训练图排序前 20 张只校准，参考选择排除它们；阈值为各配置正常校准分数的 95 分位。
- 剩余图按 `files[seed*shot:(seed+1)*shot]` 取参考，DINO 不使用上游默认采样。
- 两种方法均为 448×448 BICUBIC 方形输入；mask 最近邻缩放，正常图以全零 mask 参与像素评价。
- CSV 固定 `file,label,score,threshold,pred,error`；分数大于阈值才判 NG。
- 六类共 960 张测试图，每种完整方法产生 11,520 条逐图记录。

队友若没有本地数据/结果，先下载 VisA 并运行准备脚本，再执行：

```powershell
python scripts/generate_references.py
python scripts/validate_part2_protocol.py
Get-FileHash results_part1/references.json -Algorithm SHA256
```

清单生成是确定性的；已有不同清单会停止而非覆盖。若与队友既有清单不同，先核对
文件名、划分和准备方式，再处理受影响结果。数据与原始结果不进 Git，拉代码后需自行准备。

### 本次修正与历史结果的关系

1. 队友最新默认聚合为 `max`；早期 `top1p` 是另一配置，不用作本次主对照。
2. 原 AUROC/AP 对同分分数的处理依赖排序顺序；DINO 背景零分很多，必须按平均秩/共同阈值修复。
3. 原宏平均标准差混入类别差异。现在先对每个 seed 的六类取宏平均，再对三个 seed 求样本标准差（`ddof=1`）。
4. 队友草稿保留历史出处，正式合稿使用修正后的重跑表，不能直接混用。

修正已写入契约并同步 Issue #3。参考集合、校准排除和 CSV 接口一致。
Issue #3 已由队友在 2026-11-13 复核后关闭，确认参考哈希、max 默认值、同分指标、
448 像素评价、正常图参与、校准排除和 CSV 六列。

## 4. Part 2 实现范围及结果证据

使用官方 AnomalyDINO、官方 DINOv2 ViT-S/14 权重及冻结特征。8 角度参考增强、
PCA 测试/校准前景处理、CPU FAISS 精确最近邻、官方最高 floor(1%) patch 均值评分，
以及官方插值和平滑均有记录。448 输入生成 32×32 patch 图。

项目要求与基线统一方形几何，上游默认采用短边缩放，因此表述为
**官方算法在项目公平协议下的适配复现**，不能与论文不同划分/分辨率的数字直接比较。

环境位于 `D:\SteamLibrary\fewshot-envs\anomalydino`，共享 `general` 未改。
权重和缓存也在 D 盘；数据、第三方克隆及原始结果被 Git 忽略。

| 证据 | 本地位置 / 生成方式 |
| --- | --- |
| CPU 完整输出 | `results_part2/` |
| GPU 独立输出 | `results_part2/gpu/` |
| 新版 Part 1 max 对照 | `results_part1/summary_v1_corrected.json` |
| 逐类/shot 均值与标准差 | `python -m part2_anomalydino.summarize` |
| 参考、阈值、CSV、patch 分数及 sklearn 图像指标核对 | `python scripts/audit_part2.py` |
| CPU/GPU 数值交叉核对 | `python scripts/compare_part2_devices.py` |
| 报告、6 张实际困难图、LaTeX 比较表 | `python scripts/report_part2.py` |

运行清单记录权重、数据内容、上游提交、runner/backend/共享指标源码哈希和命令。
启动时任务分支仍有未提交变更，审计额外核对实际源码哈希与提交内容一致。
CPU/GPU 浮点可能有小差异，分别评价，不能拼接两个设备的配置来凑 72 个。

效率包括特征/PCA、检索和评分，排除解码、缓存读取与指标计算。特征时间在缓存首次
建立时记录，检索按配置实测；CPU 峰值 GPU 显存为 `null`。部分实验同机并行，时间
不能用于宣称独占硬件速度或 GPU/CPU 加速比。

### 核心结果（六类宏平均，三个 seed 均值±样本标准差）

以下统一取 GPU DINO 与修正后的 Part 1 max 基线，指标范围为 0–1：

| shot | Part 1 图像 AUROC | DINO 图像 AUROC | DINO 像素 AUROC |
| --- | --- | --- | --- |
| 1 | 0.5240±0.0166 | 0.9426±0.0095 | 0.9823±0.0011 |
| 2 | 0.5380±0.0338 | 0.9509±0.0048 | 0.9839±0.0009 |
| 4 | 0.5611±0.0420 | 0.9602±0.0022 | 0.9856±0.0005 |
| 8 | 0.6045±0.0220 | 0.9641±0.0062 | 0.9867±0.0004 |

DINO 明显优于像素模板差分；但 AUROC 高不等于没有漏报。8-shot 固定校准阈值下，
六类/三 seed 等权平均 FPR 为 0.1206、FNR 为 0.1489；没有用测试标签重调阈值。
8-shot 实测特征+PCA、检索+评分合计约 161.0 ms/图，PyTorch 分配显存峰值约 111.6 MiB，
CPU 参考库 96 MiB；计时边界和并行负载限制见实验报告。

CPU/GPU 独立全矩阵最大图像 AUROC 差为 0.0001，最大像素 AUROC 差约 5.68×10⁻⁸，
11,520 个 OK/NG 判断分歧为 0。原生 Python 退出码及 72 配置断点续跑也核对通过；
PowerShell 将 xFormers 缺失提示标成 stderr，不代表模型失败，实际使用 PyTorch 原生注意力。

### 直接给队友的本地交接包

`results_part2/handoff_part1_part2.zip`（730,762 字节）包含参考清单、Part 1 修正结果、
两套 DINO 的完整配置 JSON/逐图 CSV/汇总/审计/运行清单，以及设备比较，共 447 个结果文件。
不含数据、权重、环境或完整异常图。SHA-256：

```text
3c769f565140106a4de665c8377f7a38859d65a1c5c43608984c4d96a3db1ece
```

可通过你们约定的私有文件渠道直接发给队友。解压前保留已有不同版本结果，按包内说明
放到项目根目录；原始结果仍不提交 Git。报告用的比较表在
[part2_comparison_table.tex](part2_comparison_table.tex)，使用 `booktabs` 可并入 CVPR 模板。

## 5. 对接后的下一步分工

| 事项 | 下一步动作 | 负责/复核建议 |
| --- | --- | --- |
| #3 协议 | 已留下复核记录并关闭 | 队友已复核 |
| #6/#7 Part 2 | 已随 PR #18 合并关闭 | 准确性结果验收完成；效率完善见最新复查 |
| #8/#9 Part 3 | 一个改进、冻结验证规则、保留未改动 DINO 对照、消融与效率 | 改进岗位主责，双方确认 |
| #10 Wild | 人工拍图，可分批交给另一位标 mask，检查命名/尺寸/批次 | 按转述由 Wild/报告侧承接，实际认领待确认 |
| #12 报告 | 合并 Part 1 方法和 24 案例，使用新版对照表，补 Part 3 表与引用 | 报告侧主笔，实验侧供表并校对 |
| #13 demo | 接入分数、固定阈值、热力图，制作 `anomaly_demo.zip` | demo 岗位 |
| #14 提交 | 截止日、公开仓库、最终文件与 Canvas 入口 | 两人共同 |

Part 3 不能只写计划：课程要求实现一个改进并受控比较。Part 2 测试错误用于最终失败
分析；后续方案选择/超参校准仍使用训练/校准数据，避免反复对同一测试集挑最高分。

## 6. Wild mask 和报告合稿交接

异常图：`data/Wild/<物体>/test/bad/<物体>_<缺陷>_<序号>.jpg`；mask：
`data/Wild/<物体>/ground_truth/bad/<同主名>.png`。mask 为 0/255 单通道、与原图同尺寸。
`data/Wild/metadata.csv` 至少记录 split、标签、缺陷、光照、视角、背景、设备和 batch。
同一物体/连拍批次不跨参考、校准和测试重复。Wild 采集规模是组内计划，不能复用 VisA 清单。
原始照片和 mask 不提交 Git，成员间通过约定的私有文件渠道交换。

Part 1 草稿的方法描述和失败分析可并入 CVPR 模板；历史表换为本次修正表。
Part 2 报告和 LaTeX 对照表是合稿材料，完整 6–8 页 CVPR 最终稿还需要 Part 3
方法/消融、全篇引用、贡献说明和两人审阅。

## 7. 课程口径与未完成事项

当前 PDF 第 5.1–5.2、6.1–6.2 节明确：AnomalyCLIP 可选，前 20 张只校准，
VisA 六类唯一必做，GPU 推荐但未强制。实际截止日及课堂补充要求需两人向老师确认，
写回 [Issue #1](https://github.com/OnlylemonT/fewshot-visual-anomaly-detection/issues/1)。本次未代发消息给老师。

技术部分：Part 1 已实现并重跑，Part 2 已完整验收，Part 3 未实施。课程最终交付：完整报告、
demo、公开仓库和最终提交均未完成。Wild 为扩展计划，AnomalyCLIP 已准备环境和官方提示
检查点，尚未评价。不能用“2/3 技术部分”换算整个项目的精确完成百分比。

GitHub 交付采用 [PR #18](https://github.com/OnlylemonT/fewshot-visual-anomaly-detection/pull/18)，
已由同伴合并，Issue #3 保留关闭前的协议复核记录。数据、权重、完整 CSV 和缓存均不上传。
