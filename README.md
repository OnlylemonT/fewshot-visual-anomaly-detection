# 少样本工业视觉异常检测（AIAA 3201 Project 2）

两人小组的课程项目协作仓库。目标：完成 Part 1 模板差分基线、Part 2 复现
AnomalyDINO、Part 3 一个可控改进，并交付 CVPR 格式报告、可复现的公开代码与
交互 demo。

**当前阶段：Part 1 基线已实现并跑完 72 个配置（6 类 × 4 shot × 3 seed）；Part 2/3
待推进。** 数据、权重与原始结果不提交到 Git，按下方说明本地生成。

## 项目入口

| 内容 | 阅读入口 |
| --- | --- |
| 项目范围、评分要求与验收 | [项目章程](docs/charter.md) |
| 方法路线、模块边界与数据流 | [系统架构](docs/architecture.md) |
| 数据、评价协议与协作接口 | [接口契约](docs/contracts.md) |
| 三周路线、里程碑与验收标准 | [实施路线](docs/roadmap.md) |
| 可直接认领的 GitHub 工作项 | [首批任务](docs/project-board.md) |
| 两人分工与同步节奏 | [团队分工](docs/team.md) |
| 周级详细分工与时间安排 | [详细分工计划](docs/分工计划.md) |
| 分支、PR 与审查流程 | [协作指南](CONTRIBUTING.md) |
| 最终交付与复现清单 | [交付清单](docs/delivery.md) |
| AI 辅助开发披露 | [AI 使用记录](docs/ai-usage.md) |
| 尚待确认的课程口径 | [待确认事项](docs/open-questions.md) |
| Part 1 逐图失败分析 | [失败分析](docs/part1_failure_analysis.md) |
| Part 1 报告草稿（可贴 CVPR 模板） | [报告草稿](docs/part1_report_draft.md) |
| 两个官方模型的本地环境、版本与检查 | [复现环境配置](docs/reproduction_setup.md) |
| Part 2 协议驱动运行器与当前进度 | [Part 2 / 项目进度](docs/project_status_20261113.md) |
| Wild 自采集清单 | [采集清单](docs/wild_采集清单.md) |

GitHub 的 [Issues](https://github.com/OnlylemonT/fewshot-visual-anomaly-detection/issues)
用于认领和同步任务，[Milestones](https://github.com/OnlylemonT/fewshot-visual-anomaly-detection/milestones)
用于跟踪阶段进度，[Pull requests](https://github.com/OnlylemonT/fewshot-visual-anomaly-detection/pulls)
用于审查和合并变更。计划 5 个里程碑与 14 个首批任务。

## 核心设计

Part 1 到 Part 3 共用同一份数据划分、参考图选择与评价代码，保证传统基线、
官方 AnomalyDINO 与改进方法可以直接比较。

```mermaid
flowchart LR
    A[VisA 六类 1cls 数据] --> B[参考图选择与校准]
    B --> C[Part 1 模板差分基线]
    B --> D[Part 2 AnomalyDINO 复现]
    D --> E[Part 3 一个可控改进]
    C --> F[统一评价: 图像/像素 AUROC]
    D --> F
    E --> F
    F --> G[失败分析与 CVPR 报告]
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
# 1) 下载 VisA（约 1.84 GB），ModelScope 国内较快；hf-mirror 备用
curl.exe -L --ssl-no-revoke -o data/VisA_20220922.tar `
  "https://modelscope.cn/datasets/zxgtwy/VisA_20220922.tar/resolve/master/VisA_20220922.tar"
tar -xf data/VisA_20220922.tar -C data
python scripts/prepare_data_6cls.py

# 2) 跑全网格（CPU 即可，约 15 分钟；--examples 生成三连图）
python -m part1_baseline.run --examples

# 3) 聚合均值±标准差
python -m part1_baseline.summarize
```

数据下载与准备的完整说明见 [data/README.md](data/README.md)，结果含义见
[results_part1/README.md](results_part1/README.md)。

## 目录规划

```text
.github/               Issue、PR 模板和离线仓库检查
config/                实验协议设计样例
docs/                  章程、架构、分工和交付文档
part1_baseline/        Part 1 模板差分基线与评价实现
scripts/               数据下载、准备与仓库维护工具
data/                  本地数据，不提交到 Git
results_part1/         本地运行结果，不提交到 Git
third_party/           AnomalyDINO / spot-diff 参考克隆，不提交到 Git
```

## 课程依据

[项目章程](docs/charter.md) 是课程约束的整理依据；原始题目 PDF 与两人执行计划
docx 保留在本机，不在仓库内分发。区分“课程明确要求”“解释/推断”与“执行建议”，
执行建议不作为额外课程要求。

