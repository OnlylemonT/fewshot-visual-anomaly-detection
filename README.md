# 少样本工业视觉异常检测（AIAA 3201 Project 2）

**Yin Ming · Liu Jingyao**　[课程报告 PDF](report/main.pdf) · [课程演示包（视频、截图）](https://github.com/OnlylemonT/fewshot-visual-anomaly-detection/releases/download/demo-win-2026.11.28.2/anomaly_demo.zip) · [Windows x64 离线运行包](https://github.com/OnlylemonT/fewshot-visual-anomaly-detection/releases/download/demo-win-2026.11.28.2/VisA-Live-Windows-x64.zip)

用少量正常参考图检测 VisA 工业缺陷，并将不确定的判决送审。模板差分与 AnomalyDINO 共享六类、四档 shot、三组参考。4-shot 下，DINO 的图像和像素 AUROC 分别为 **96.02%** 和 **98.56%**。模板基线的对齐与聚合设置参考过历史测试表现，[报告第 3 节](report/sections/03_protocol_detectors.tex) 说明了这项限制。

批量复检时，两种策略都自动处理 **85.22%** 的图像。随机分配复检名额后，仍被自动放行的缺陷占全部缺陷的 **13.32%**；按阈值距离分配，降至 **7.94%**。单图 demo 使用独立规则，其 4-shot 离线评估送审率为 **3.36%**，缺陷自动漏放率为 **15.44%**。人工复检准确率尚未测量。

![三个困难样例的原图、真值掩码、模板响应、DINO 热图与缺陷局部放大](report/figures/difficult_1.jpg)

上图每行是一个 4-shot 真实漏检。第一行蜡烛缺陷在评价分辨率下仅占五个像素；局部虽有响应，整图分数仍低于阈值。各图颜色分别缩放用于显示。[六个样例与分数](report/tables/difficult_cases.csv)

## 先看最终交付

单图交互演示可上传六类 VisA 产品图，显示异常分数、OK/NG、热图及复检建议。运行方式见[演示说明](anomaly_demo/README.txt)。

| 内容 | 阅读入口 |
| --- | --- |
| 当前交付物、校验值与提交前人工事项 | [交付清单](docs/delivery.md) |
| 英文 CVPR 报告、编译与图表重建 | [报告工程](report/README.md) |
| 历史版本与运行包来源 | [2026-12-02 版本清单](docs/delivery_version_20261202.md) |
| 2026-11-28 实验审计、修正、重跑与提交边界 | [最终审计与交接](docs/experiment_audit_20261128.md) |
| AI 辅助开发披露 | [AI 使用记录](docs/ai-usage.md) |

## 复现与共同协议

| 内容 | 阅读入口 |
| --- | --- |
| 数据、评价协议与协作接口 | [接口契约](docs/contracts.md) |
| 两个官方模型的本地环境、版本与检查 | [复现环境配置](docs/reproduction_setup.md) |
| Part 1 方法与原始报告草稿 | [Part 1 报告草稿](docs/part1_report_draft.md) |
| Part 2 正式对照表、效率与困难样例 | [Part 2 实验报告](docs/part2_report.md) |
| 同一批蜡烛图上的方形缩放与官方短边缩放对照 | [几何对照结果与热图](docs/part2_geometry_check.md) |
| Part 3 实现、对照、消融与复现命令 | [实验报告](docs/part3_report.md) / [冻结协议](docs/part3_protocol.md) |
| 项目范围、评分要求与验收 | [项目章程](docs/charter.md) |
| 方法路线、模块边界与数据流 | [系统架构](docs/architecture.md) |
| 尚待人工确认的课程事项 | [待确认事项](docs/open-questions.md) |

<details>
<summary>协作计划、历史报告与可选扩展</summary>

以下是原始过程记录；当前提交范围和最新结论以上面的报告与审计为准。

| 内容 | 阅读入口 |
| --- | --- |
| 三周路线、里程碑与验收标准 | [实施路线](docs/roadmap.md) |
| 可直接认领的 GitHub 工作项 | [首批任务](docs/project-board.md) |
| 两人分工与同步节奏 | [团队分工](docs/team.md) |
| 周级详细分工与时间安排 | [详细分工计划](docs/分工计划.md) |
| 分支、PR 与审查流程 | [协作指南](CONTRIBUTING.md) |
| Part 1 逐图失败分析 | [失败分析](docs/part1_failure_analysis.md) |
| Part 2 初次运行与交接记录 | [2026-11-13 项目进度](docs/project_status_20261113.md) |
| Part 3 原始方案草稿（保留历史状态） | [中文 LaTeX：复检名额分配与热图优化交接](docs/part3-score-draft/main.tex)（XeLaTeX） |
| Part 3 完成时的历史交接 | [2026-11-22 项目进度](docs/project_status_20261122.md) |
| 可并入 CVPR 的 Part 1/2 比较表 | [LaTeX 表](docs/part2_comparison_table.tex) |
| 附加 PatchCore-lite 的范围、修正与运行 | [Part 1b 设计与审查](docs/part1b_design.md) |
| 模板差分 / PatchCore-lite / DINO 的新表与图 | [三方法比较](docs/part1b_report.md) |
| Wild 可选扩展（非必做） | [采集清单](docs/wild_采集清单.md) |

</details>

GitHub 的 [Issues](https://github.com/OnlylemonT/fewshot-visual-anomaly-detection/issues)
用于认领和同步任务，[Milestones](https://github.com/OnlylemonT/fewshot-visual-anomaly-detection/milestones)
用于跟踪阶段进度，[Pull requests](https://github.com/OnlylemonT/fewshot-visual-anomaly-detection/pulls)
用于审查和合并变更。计划 5 个里程碑与 14 个首批任务。

## 核心设计

Part 1/2 共用数据、参考清单、预处理几何和评价代码。Part 3 只在 DINO 原输出上增加
复检建议，完整图像/像素 AUROC 保持不变；改进通过剩余自动错误、覆盖率及同预算对照评价。

```mermaid
flowchart LR
    A[VisA 六类 1cls 数据] --> B[参考图选择与校准]
    B --> C[Part 1 模板差分基线]
    B --> D[Part 2 AnomalyDINO 复现]
    D --> E[Part 3 批量选择性复检]
    C --> F[统一评价: 图像/像素 AUROC]
    D --> F
    E --> H[覆盖率与剩余自动错误]
    F --> G[实验分析与 CVPR 报告]
    H --> G
    D --> I[单图复检规则与离线 demo]
```

## 组员开始协作

1. 接受仓库邀请，在 [团队分工](docs/team.md) 认领岗位与对应 Issue。
2. 克隆仓库，阅读章程、架构与本人负责的接口。
3. 从最新 `main` 创建短期分支，关联 Issue 提交 PR。
4. 由另一位组员审查后合并；改动评价协议前先同步 [接口契约](docs/contracts.md)。

```bash
git clone https://github.com/OnlylemonT/fewshot-visual-anomaly-detection.git
cd fewshot-visual-anomaly-detection
python scripts/check_repository.py
```

检查只使用 Python 标准库，建议 Python 3.12；不会读取本地 Key、下载数据或训练模型。
GitHub Actions 运行同一检查。检查通过表示仓库文档结构符合约定，不表示实验已完成。

## 复现 Part 1 结果

```powershell
# 1) 在当前 Python 环境安装基线依赖，并准备六类 VisA
python -m pip install -r requirements.txt
curl.exe -L --ssl-no-revoke -o data/VisA_20220922.tar `
  "https://modelscope.cn/datasets/zxgtwy/VisA_20220922.tar/resolve/master/VisA_20220922.tar"
tar -xf data/VisA_20220922.tar -C data
python scripts/prepare_data_6cls.py

# 2) 跑全网格（CPU 即可，约 15 分钟；--examples 生成三连图）
python -m part1_baseline.run --tag v1_corrected --aggregation max --examples

# 3) 聚合均值±标准差
python -m part1_baseline.summarize --tag v1_corrected
```

数据下载与准备的完整说明见 [data/README.md](data/README.md)，结果含义见
[results_part1/README.md](results_part1/README.md)。

## 复现 Part 2（AnomalyDINO）

另有可选的 ResNet18 PatchCore-lite 附加基线：它不能替代必做模板差分，也不代表 Part 3
已经完成。正式配置为 448 输入、layer2、固定前 20 通道、相同参考清单，命令与限制见
[Part 1b 设计](docs/part1b_design.md)。

先完成上面的 VisA 数据准备。下列命令从仓库根目录执行，使用 Git、Conda 和 PowerShell。环境与权重默认保存在仓库的 `third_party/fewshot-runtime`。其他可写目录及 Python 虚拟环境安装步骤见[版本与环境说明](docs/reproduction_setup.md)。

```powershell
# 首次准备环境、官方代码和 ViT-S/14 骨干权重
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/setup_reproduction_envs.ps1 -Device cpu
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/prepare_part2_backbone.ps1
conda activate ./third_party/fewshot-runtime/anomalydino-cpu

# 按数据划分验证固定参考文件名，并准备运行目录下的副本
python scripts/generate_references.py
python scripts/validate_part2_protocol.py

# 默认六类 × 1/2/4/8-shot × seed 0/1/2，共 72 配置
python -m part2_anomalydino --device cpu
python -m part2_anomalydino.summarize
python scripts/audit_part2.py

# 复用上节已生成的 Part 1 结果
# 可选：以下报告生成命令会更新 docs 下的派生表和图，建议在独立检出中运行
python scripts/report_part2.py
```

完整结果与特征缓存仅保留本地。`--device auto` 自动选择设备；可用 CUDA 时可显式指定
`--device cuda:0 --results-dir results_part2/gpu`。不同设备/版本不能覆盖已有运行目录；
同一运行标识支持断点续跑。首次验证可运行 `python -m part2_anomalydino --device cpu --categories candle --shots 1 --seeds 0 --results-dir results_part2/smoke`。完整汇总和审计需要全部 72 个配置。

准确性评价包含全部正常和异常测试图及 mask。CPU 测量与 GPU 效率不能混报，GPU 未测时
显存记录为 `null`。输入采用与基线共同的 448×448 方形协议，属于项目协议适配复现，
与上游默认短边缩放不同。AnomalyCLIP 已配环境但未评测，它是课程可选扩展。

本次还单独完成 GPU 运行，完整复现/核对命令为：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/setup_reproduction_envs.ps1 -Device cuda
conda activate ./third_party/fewshot-runtime/anomalydino-cuda
python -m part2_anomalydino --device cuda:0 --results-dir results_part2/gpu
python -m part2_anomalydino.summarize --results-dir results_part2/gpu
python scripts/audit_part2.py --results-dir results_part2/gpu
python scripts/compare_part2_devices.py
python scripts/report_part2.py --results-dir results_part2/gpu
```

设备比较要求 CPU 和 GPU 两套完整结果均已通过审计，不会混用配置。若普通终端无法
访问 GPU，先在有权限的终端核查 `nvidia-smi` 与 PyTorch CUDA 实际运算。

## 复现 Part 3（选择性复检）

在 DINO 环境中指定完整的 Part 2 结果目录。以下示例复现报告所用的 GPU 路线；CPU 路线将 `--part2-results` 改为 `results_part2`。Part 3 根据所选运行定位并验证缓存。先冻结复检名单，再连接真值评价。

```powershell
python -m part3_selective.prepare --data-root data/VisA_pytorch/1cls --part2-results results_part2/gpu --references results_part1/references.json --output results_part3
python -m part3_selective.run all --results-dir results_part3
python scripts/audit_part3.py
python scripts/benchmark_part3.py
# 可选：重建 docs 下的 Part 3 图表
python scripts/report_part3.py
```

完整实验、逐类表、风险—覆盖率、随机对照、热图负结果与开销边界见
[Part 3 实验报告](docs/part3_report.md)。新队列保存在 `results_part3/`，不覆盖原分数；
报告中的剩余自动错误使用 VisA 真值做离线评价。交互演示和视频见本页顶部。

## 目录规划

```text
.github/               Issue、PR 模板和离线仓库检查
config/                实验协议设计样例
docs/                  章程、架构、分工和交付文档
part1_baseline/        Part 1 模板差分基线与评价实现
part2_anomalydino/     Part 2 官方特征、协议适配、完整矩阵与聚合
part3_selective/       Part 3 冻结分数复检、同预算对照与热图消融
scripts/               数据下载、准备与仓库维护工具
data/                  本地数据，不提交到 Git
results_part1/         本地运行结果，不提交到 Git
results_part2/         本地 DINO 分数、patch 图与审计，不提交到 Git
results_part3/         本地复检名单、对照和审计，不提交到 Git
third_party/           AnomalyDINO / spot-diff 参考克隆，不提交到 Git
```

## 课程依据

[项目章程](docs/charter.md) 是课程约束的整理依据；原始题目 PDF 与两人执行计划
docx 保留在本机，不在仓库内分发。区分“课程明确要求”“解释/推断”与“执行建议”，
执行建议不作为额外课程要求。

