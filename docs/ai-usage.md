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

## 2026-11-09：现有进度与数据集核查

工具：Codex（GPT-6）。用途：核对项目文档、Part 1 代码、数据准备脚本及本地目录，
确认模板差分基线的实现范围和 VisA 官方 `1cls` 六类数据协议。影响范围：本次答复与
本条使用记录；未修改算法或评价协议。核验方式：交叉阅读配置、参考选择、评分与评价
代码，并检查本地文件是否存在；当前 `data/` 与 `results_part1/` 均仅有说明文件，
未运行 ML 实验，文档记载的 72 配置及指标未在本次会话复现。

### 同日补充：对照原始题目纠正数据集范围

工具：Codex（GPT-6）。用途：根据用户提供的条款，读取本地课程 PDF 第 6.1 节、
公平比较要求及仓库 Wild 计划。核验结果：原始题目要求 MVTec AD（教师指定子集，
至少五个物体类和五个纹理类）与 Wild Inspection Set；VisA 为可选但推荐的跨数据集
测试。仓库章程中“只用 VisA 六类”的课程要求表述与该 PDF 冲突，尚未统一修订；
现有 VisA 实现不能视为已覆盖全部必做数据集。比较方法时需固定数据划分、参考图与
校准集，训练只用正常图，测试标签不得用于阈值选择。影响范围：本次答复与本条记录；
未下载数据、修改实验协议或重跑实验，教师指定的 MVTec 类别清单仍需补充。

### 同日补充：文献梳理与官方复现可行性核查

工具：Codex（GPT-6）。用途：核对原始 PDF、仓库实现、显卡与 PyTorch 环境，以及
AnomalyDINO 官方公开代码；形成仅保存在本地的 `docs/reproduction_feasibility.md`。
该历史核查未上传，且课程口径已在 2026-11-12 记录中更正。核验方式：
只读获取官方提交 `b9d1c2648e3a5247437d4d953d907a8f3d994457` 的相关实现，查询
显卡及 CUDA 可用性，用合成同分样本与 scikit-learn 交叉验证 AUROC/AP。确认当前
PyTorch 为 CPU 版、缺少 FAISS，现有指标同分处理与整体标准差存在问题，尚未修复。
影响范围：新增核查文档与本记录；未安装环境、下载数据/权重、运行模型、改算法或冻结
新的评价协议。本次未完成各论文全文审读，相关工作部分是阅读计划而非完整文献综述。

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

## 2026-11-13：Part 2 接入与交接

工具：Codex（GPT-6）。用途：核对当前仓库、队友交接要求和 GitHub Issue 状态，
实现协议驱动的 AnomalyDINO 运行器与参考清单校验，开始下载 VisA 官方归档，并新增
项目进度/交接说明。核验方式：Python 编译检查、契约校验逻辑审阅、官方代码版本核对；
正式数据与 72 配置尚未完成。影响范围：`part2_anomalydino/`、`scripts/`、
`docs/architecture.md`、`README.md`、项目进度文档与本记录。未修改 Part 1 算法、
评价口径或默认参考清单；没有使用 DINO 默认采样，没有运行正式模型推理或用测试标签选阈值。

同日继续：已合入队友 `main@1920600` 的 Part 1 max 聚合默认配置，下载官方 DINOv2
代码与 ViT-S/14 权重，实际运行 candle 单配置并启动完整 72 配置 CPU 矩阵。因用户
终端也无法访问 GPU，CPU 设备与 GPU 显存未测量状态均显式记录。修复共享指标同分
缺陷、宏平均的跨 seed 标准差，并启动修正指标后的 v1 基线重跑。协议已同步 Issue #3，
清单/校准/输出六列不变。最终结果以配置 JSON、CSV、审计和报告为准。

同日 GPU 排查更正：受限进程和用户普通 PowerShell 最初访问失败；提升权限后
`nvidia-smi` 显示 RTX 4060 设备状态正常，既有 DINO 环境实际 CUDA 运算通过。
另启动 GPU 全矩阵，保存至 `results_part2/gpu/`，不与 CPU 配置混合。新增设备比较
工具、实际阈值 FPR/FNR 表、困难图和 LaTeX 表生成，补齐队友交接及 Wild mask 规范。
核对 PDF 第 5.1–5.2 节并更正文档：CLIP 可选、20 张正常图只校准。
共享指标的 50 组离散分数与 sklearn 交叉验证、5 项边界测试已通过；完整实验验收记录随后补充。

最终核验：Part 1 max/修正指标、CPU DINO、GPU DINO 各完整 72 配置。两套 DINO 各
11,520 条逐图记录与 11,520 张 patch 图均通过全量审计；图像 AUROC/AP 对 sklearn、
官方 patch 评分、阈值和清单逐项通过。真实 candle 全像素 AUROC 与 sklearn 差小于
1e-14。CPU/GPU 全记录 OK/NG 分歧为 0，最大图像 AUROC 差 0.0001；GPU 原生退出码为 0，
断点续跑复用 72 配置。生成并逐张查看六张带局部放大的困难图；输出中文报告、LaTeX 表
与仅保留本地的交接包，更新 PR #18 和协作 Issue。没有运行 Part 3 或 AnomalyCLIP 评价，
没有拍摄 Wild 实物、联系老师或提交课程最终作业。后续正式课程交付仍需两人复核。

