# GitHub 任务入口

仓库创建为私有仓库，后续提交时可转公开。首批工作拆为 5 个里程碑和 14 个 Issue；
表中的岗位不是实际 GitHub 指派。当前成员贡献、已完成实验和剩余交付见
[项目进度与交接](project_status_20261113.md)。分工见[团队协作](team.md)，阶段验收见
[路线图](roadmap.md)。

## 首批任务

| 里程碑 | 任务 | 建议主责 |
| --- | --- | --- |
| [M0 数据与协议](https://github.com/OnlylemonT/fewshot-visual-anomaly-detection/milestone/1) | [#1 确认课程口径（截止日/类别/CLIP/校准是否计入 shot）](https://github.com/OnlylemonT/fewshot-visual-anomaly-detection/issues/1) | 共同 |
| M0 | [#2 下载并准备 VisA 六类 1cls 数据](https://github.com/OnlylemonT/fewshot-visual-anomaly-detection/issues/2) | A |
| M0 | [#3 锁定评价协议与输出接口](https://github.com/OnlylemonT/fewshot-visual-anomaly-detection/issues/3) | 共同 |
| [M1 Part 1 基线](https://github.com/OnlylemonT/fewshot-visual-anomaly-detection/milestone/2) | [#4 实现模板差分基线](https://github.com/OnlylemonT/fewshot-visual-anomaly-detection/issues/4) | A |
| M1 | [#5 跑全网格并做失败分析](https://github.com/OnlylemonT/fewshot-visual-anomaly-detection/issues/5) | A |
| [M2 Part 2 复现](https://github.com/OnlylemonT/fewshot-visual-anomaly-detection/milestone/3) | [#6 搭建 PyTorch/faiss 环境并跑通 DINO 单类](https://github.com/OnlylemonT/fewshot-visual-anomaly-detection/issues/6) | B |
| M2 | [#7 DINO 全量 72 配置复现（复用 references.json）](https://github.com/OnlylemonT/fewshot-visual-anomaly-detection/issues/7) | B |
| [M3 Part 3 改进](https://github.com/OnlylemonT/fewshot-visual-anomaly-detection/milestone/4) | [#8 选定并实现一个改进](https://github.com/OnlylemonT/fewshot-visual-anomaly-detection/issues/8) | B |
| M3 | [#9 改进消融与效率测量](https://github.com/OnlylemonT/fewshot-visual-anomaly-detection/issues/9) | B |
| [M4 报告与提交](https://github.com/OnlylemonT/fewshot-visual-anomaly-detection/milestone/5) | [#10 Wild 自采集与标注](https://github.com/OnlylemonT/fewshot-visual-anomaly-detection/issues/10) | A |
| M4 | [#11 失败案例分类（≥20）](https://github.com/OnlylemonT/fewshot-visual-anomaly-detection/issues/11) | A |
| M4 | [#12 撰写 CVPR 报告](https://github.com/OnlylemonT/fewshot-visual-anomaly-detection/issues/12) | 共同 |
| M4 | [#13 demo 与 anomaly_demo.zip](https://github.com/OnlylemonT/fewshot-visual-anomaly-detection/issues/13) | B |
| M4 | [#14 公开仓库、README 与 Canvas/arXiv 提交](https://github.com/OnlylemonT/fewshot-visual-anomaly-detection/issues/14) | 共同 |

各 Issue 已包含验收清单、前置任务与设计链接。开始工作时指派负责人，创建关联分支与
PR，按[协作指南](../CONTRIBUTING.md)更新进度。以 GitHub Issue 状态为实时依据，本页
保留任务索引。

## 当前仓库设置

- 可见性：私有，所属账号 `OnlylemonT`；最终提交前转公开。
- 默认分支：`main`；启用 Issues 与 PR。
- 已提供开发任务、实验、设计讨论的 Issue 模板与 PR 模板。
- GitHub Actions 执行离线仓库检查，不读取 Key、不消耗算力。
- 原始数据、权重、结果与日志不进入 Git。

