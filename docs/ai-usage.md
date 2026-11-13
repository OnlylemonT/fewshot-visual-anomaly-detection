# AI 使用记录

本文件记录 AI 辅助的范围，课程最终声明由两人共同确认。工具：Codex（桌面版，DeepSeek
模型后端）。用途：阅读课程 PDF 与两人计划 docx、设计并实现 Part 1 模板差分基线、下载
并准备 VisA、跑 72 配置、写失败分析与分工/章程/路线图等协作文档、按参考仓库格式重构
本仓库；随后按队友要求完善基线：实现 ECC 平移对齐、梯度/多线索差分与 max/p999 聚合，
做受控消融后把默认配置定为“不对齐 + RGB 强度差 + max 聚合”。影响范围：`part1_baseline/`、
`scripts/`、`docs/`、`README.md` 及本地结果。
随后又基于逐图分数整理了 ≥20 个失败案例分类（`docs/part1_failure_analysis.md`），
并同步 main、关闭已完成的 Issue。
人工核验方式：复现命令见 [README](../README.md)，指标口径见 [contracts.md](contracts.md)；
结果需由组员从干净环境重跑代表配置核对。

注意：AI 生成的内容未经两人确认前不视为最终结论；实验数字以本地重跑为准。

## 2026-11-12：两个官方模型的环境准备

工具：Codex（GPT-6），PDF 阅读技能。用途：阅读当前课程 PDF 全文、仓库契约与
官方安装文档；克隆 AnomalyDINO / AnomalyCLIP，固定提交，检查 `general` 的 CUDA
可用性与依赖冲突，在 D 盘独立配置两个环境，编写固定依赖、配置与环境检查脚本，
通过任务分支、Issue 和 PR 同步工作。详情及实际验证结果见
[复现环境配置](reproduction_setup.md)。

核验方式：官方模块导入、合成 CUDA 张量与 torchvision NMS、CPU FAISS 合成检索、
`pip check`、固定提交/提示检查点哈希、`python scripts/check_repository.py`。
影响范围：`.gitignore`、`README.md`、`config/`、`scripts/`、本配置说明及 AI 记录，
以及本地被忽略的第三方克隆与 D 盘环境。未加载模型或运行训练、推理、评价；未下载
骨干权重、改动算法、参考选择、数据划分或评价口径。环境检查不代表复现完成。

需求更正：当前 PDF 明确 VisA 六类为唯一必做数据集，AnomalyCLIP、AP/AUPRO 为可选。
此前 2026-11-09 核查中的 MVTec/Wild 与像素 AP/AUPRO 必做描述不适用于当前 PDF；
本次以当前源文件为准，保留历史记录但不将其当作现行要求。

环境核验：两个环境的官方模块导入、CUDA、torchvision 和 `pip check` 均通过；
AnomalyDINO 额外通过 CPU FAISS 合成检索。FAISS 1.8 的 Windows OpenMP 冲突通过
固定为 1.7.4 解决，未启用重复 OpenMP 运行库绕过选项。`general` 保持不变。

