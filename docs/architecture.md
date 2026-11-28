# 系统架构

返回[项目说明](../README.md)。本文件描述方法路线与模块边界；实现状态以各 Issue 与
`part1_baseline/`、`part2_anomalydino/` 的代码及[项目进度](project_status_20261113.md)为准。

## 1. 方法路线

三个部分共用同一数据划分、参考选择与评价代码：

1. **Part 1 模板差分**（已实现）：448×448 方形 BICUBIC 缩放 → 选最近参考模板 → 逐像素
   RGB 绝对差 → σ=4 高斯平滑 → 平滑图最大值作为图像分数。ECC 平移对齐与梯度线索
   已实现但默认关闭（历史探索性比较参考过测试结果，须披露选择偏差）。
2. **Part 2 AnomalyDINO**：DINOv2 冻结特征 → 参考 patch 记忆库 → 最近邻
   距离图 → 官方 patch 分数与统一评价；参考/校准/测试几何与 Part 1 共用。
3. **Part 3 选择性复检**（已实现并完成一轮评价）：保留原分数、阈值和异常图，
   用固定预算分配复检名额，比较距离、随机与热图消融；见
   [冻结协议](part3_protocol.md)和[实验报告](part3_report.md)。

另有 **Part 1b PatchCore-lite 附加基线**：冻结 ImageNet ResNet18 layer2 → 固定前 20
通道 → 余弦最近邻记忆库 → 平滑异常图最大值。它遵守相同 448 输入、参考和评价协议，
不替换 Part 1/2，也不计作 Part 3；设计与审查见 [Part 1b 设计](part1b_design.md)。

## 2. 数据流

```text
VisA tar → scripts/prepare_data_6cls.py → data/VisA_pytorch/1cls/{类别}/{train,test,ground_truth}
   ↓
part1_baseline/run.py（参考选择 + 模板差分 + 评价）
   ↓
results_part1/{summary, references, *_scores.csv, examples/}
```

## 3. 模块边界

| 目录 | 职责 | 是否提交 |
| --- | --- | --- |
| `part1_baseline/` | 基线、评价与聚合（NumPy、Pillow、OpenCV） | 是 |
| `part2_anomalydino/` | AnomalyDINO 运行器、参考清单校验、统一 CSV 与指标 | 是 |
| `part3_selective/` | 冻结缓存重放、无标签选择、名单锁定与评价 | 是 |
| `scripts/` | 下载、准备、仓库检查 | 是 |
| `docs/` | 章程、架构、契约、路线图、分工、交付 | 是 |
| `config/` | 实验协议设计样例 | 是 |
| `data/` | VisA 原始数据与 `1cls` 整理 | 否 |
| `results_part1/` | 运行结果与可视化 | 否 |
| `results_part2/` | DINO 逐图分数、patch 图、运行清单、审计 | 否 |
| `results_part3/` | 输入、复检名单、逐配置/随机结果与审计 | 否 |
| `third_party/` | AnomalyDINO / spot-diff 参考克隆 | 否 |

Part 2/3 放入独立包，不修改 `part1_baseline/` 中已锁定的评价口径。Part 2 运行器
在启动时校验 `results_part1/references.json`，若缺少清单或清单与契约选择不一致则
停止；不会回退到官方 AnomalyDINO 的默认采样。

