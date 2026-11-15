# PatchCore-lite 附加基线：设计与 PR #21 审查

## 课程范围

最新课程 PDF 第 5.1 节明确要求 Template Difference；第 5.2 节要求官方 AnomalyDINO；
第 5.3 节要求在一个具体失败模式上改进 AnomalyDINO，与未改动方法比较。
因此 PatchCore-lite 只作为附加基线，不能替代模板差分或算作 Part 3 已完成。
课程没有“基线 8-shot AUROC 必须超过 70%”的验收线；不能因基线分数低而删除必做方法。

## 原 PR 的问题与修正

审查对象：[PR #21](https://github.com/OnlylemonT/fewshot-visual-anomaly-detection/pull/21)，
原提交 `5e5c04d341eecde3274cb95c61daf9050c482e31`。该提交新增 ResNet18 检索基线，
没有修改 DINO 骨干，也没有删除模板差分实现。

| 原实现 | 对比较的影响 | 修正 |
| --- | --- | --- |
| 默认 224 输入 | 与其他方法 448 的共同协议不同 | 正式入口固定 448，重新评价 |
| 自己切片，不读取清单 | 没有验证实际使用的冻结清单 | 复用 `load_references`，缺失或不匹配即停止 |
| OpenCV 最近邻缩放 mask | 与现有方法的 PIL 最近邻在边界采样上可不同 | 与 Part 1/2 共用 PIL 几何 |
| CSV 分数只留六位小数 | 精度损失可产生新同分或影响阈值回放 | 原始浮点数可往返保存 |
| 缓存只识别绝对路径 | 图像内容变化后仍可能命中旧特征 | 内容、权重、代码、库版本、几何与设备进入身份 |
| 不保存异常图、校准分数或完整运行身份 | 结果难以独立核对或重画 | 保存 patch 图、校准清单/分数、身份与断点结果 |
| 部分类别也能写 summary | 小子集可能误当完整表 | 报告/审计用共享聚合器要求恰好 72 配置 |
| 未补 README、设计与 AI 记录 | 运行口径和附加方法范围不清楚 | 随本次修订补齐 |

原 PR 描述中的约 0.88 等数字是队友对旧配置的报告，不是本机新 448 协议结果；
未经新运行验证，不直接复制进正式实验表，也不据此调参数。

## 固定方法与实现边界

- 冻结 ImageNet-1K ResNet18 V1，取 `layer2`（448 输入时 56×56，128 通道）。
- 保留队友提交的 `dim=20`：取固定的前 20 个通道后重新 L2 归一化；这不是 PCA、
  不是学习到的通道选择，也不是 PatchCore 官方实现。没有根据本次测试结果搜索维度。
- 正常参考特征全部进入记忆库，无 coreset；对测试 patch 做精确余弦最近邻检索。
  FAISS `IndexFlatIP` 避免显式构造巨大相似矩阵，数学上与单位特征的最大点积一致。
- patch 距离 `1-max(similarity)`，双线性上采样，再使用模板基线同一 σ=4 平滑，取最大图像分数。
- 不使用 DINO 的旋转增强/PCA 前景处理，也没有原版 PatchCore 的多层融合与重加权；
  必须称“PatchCore-lite 附加基线”，不能声称复现原论文的全部算法。
- 数据、参考、校准、输入几何、mask 几何、共享指标、六列 CSV 均遵守[契约](contracts.md)。
  校准为每类前 20 张正常训练图的分数 95 分位，不进记忆库；测试标签只用于最终评价。
- 每个 shot 先按 seed 计算六类等权平均，再报告三 seed 均值和样本标准差。

## 运行与验收

复用 D 盘 `anomalydino` 环境和现有 ResNet18 权重，不改 `general`。依赖使用现有
Python 3.11 固定环境及 `config/requirements-anomalydino.txt`（NumPy 1.26.0、FAISS 1.7.4，
CUDA PyTorch 的安装见[环境说明](reproduction_setup.md)）；不把 torch/FAISS 强塞进必做模板
基线的最小依赖，也不让 FAISS 1.7.4 与未约束的 NumPy 2 混装：

```powershell
conda activate D:\SteamLibrary\fewshot-envs\anomalydino
python -m unittest discover -s tests -v
python -m part1b_patchcore.run --device cuda:0 --resolution 448 --dim 20 --threads 4 --results-dir results_part1b/reviewed448 --tag reviewed448
python scripts/audit_part1b.py --check-pixels
python scripts/report_part1b.py
python scripts/check_repository.py
```

CPU 可显式使用 `--device cpu` 并指定另一结果目录。默认特征缓存位于 D 盘；跨设备/版本
不混结果。单配置冒烟可加 `--categories candle --shots 1 --seeds 0`，随后用同一身份补全
全矩阵，审计未通过前不把子集当完整结果。

完整验收核对 72 配置、全部测试图、参考与校准、原分数/阈值/决策回放、有限 patch 图，
并可从保存的 patch 图重算像素 AUROC。图像指标直接与 sklearn 核对；像素使用低内存的
精确正负样本成对计数（同分计半分），先用随机/同分/常数输入与 sklearn 对照测试，
再验证所有像素，不做抽样。实际结果见运行后生成的
[附加基线与三方法比较](part1b_report.md)。

效率记录包含首次特征提取（解码、缩放、归一化、前向、传回 CPU）与当前 CPU 检索/平滑，
排除写盘和指标计算；重复配置复用特征时，报告保存的首次特征时间而非假装重新测了前向。
GPU 峰值是 PyTorch 已分配张量峰值，CPU 记忆库单列特征载荷，不代表进程 RSS，索引副本和
临时数组还占额外内存。与既有 DINO 的计时边界并不完全相同，
只作有边界说明的测量，不能据此宣称严格加速比。

原始数据、缓存、CSV、JSON 与全量 patch 图都只放本地；GitHub 仅提交代码、报告表和代表性图片。
新增方法没有改变既有模板差分/DINO，保留两者有效结果；仅清理经核验确已被替代的历史产物。

引用：Roth et al., *Towards Total Recall in Industrial Anomaly Detection*, CVPR 2022；
He et al., *Deep Residual Learning for Image Recognition*, CVPR 2016；
torchvision ImageNet-1K 预训练权重；VisA / SPot-the-Difference（Zou et al., ECCV 2022）。

## 2026-11-15 本机完成证据

9 项本地协议/检索/回放/精确像素计数测试通过；新方法完整 72 配置、11,520 条分数和
11,520 张 patch 图通过审计，所有像素指标从保存图重新核对。8-shot 图像 AUROC
`0.6646±0.0101`，像素 AUROC `0.8739±0.0008`；没有重现原 PR 描述的约 0.88 图像成绩。
这不构成任意 70% 门槛，也不能抵充 Part 3；正式表使用共同协议下的实际结果。

六张三方法对照图、正式表与 21 个当前模板差分案例已更新。清理了 147 项旧无版本产物
与旧交接包，保留数据、参考与有效的必做方法结果。私下交接包为本地
`results_part1b/current_three_method_outputs.zip`，含表、逐图分数、身份、审计和代表图，
不含数据集、权重或全量 patch 图；已核对 ZIP CRC 与逐文件 SHA-256。
