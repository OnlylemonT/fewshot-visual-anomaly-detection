# 接口契约（评价协议）

返回[项目说明](../README.md)。本文件是两人协作与跨方法比较的共同口径；改动前须在
[首批任务](project-board.md) 的对应 Issue 中同步，并由另一位复核。

Part 3 在保留本契约原始分数、阈值和 AUROC 的基础上增加独立复检输出，
具体参数、真值隔离、预算和指标分母见[冻结复检协议](part3_protocol.md)。
新代码不覆盖本文件第 4 节的六列 CSV。

## 1. 数据

- 数据集：VisA，官方 `1cls` 划分，六类 `candle, capsules, cashew, chewinggum, fryum,
  pipe_fryum`。
- 目录：`data/VisA_pytorch/1cls/{类别}/{train,test,ground_truth}`；测试正常图在
  `test/good`，异常图在 `test/bad`，二值 mask 在 `ground_truth/bad`（PNG，主名同 JPG）。

## 2. 参考图与校准

- 每类 `train/good` 按文件名排序，前 20 张预留做 OK/NG 校准，排除在所有参考选择之外。
- 其余正常图按 `sorted(files)[seed*shot:(seed+1)*shot]` 做确定性切片，得到
  `1/2/4/8-shot × seed 0/1/2` 的参考集。
- 六类共 72 组参考文件名见[固定清单](../config/references.json)，SHA-256 为
  `5918de6acb0f0d4849512ce2ce4e0ab46abf72e89804cdbf75321ab377563d53`。
  数据准备后运行 `python scripts/generate_references.py`，按本机训练文件核对清单，
  再生成 Part 1/2/3 共用的 `results_part1/references.json`。旧清单的文件名相同但
  JSON 格式不同也可用于实验；打包固定版本 demo 时使用仓库内的固定清单。

## 3. 预处理与评分

- 项目预处理：BICUBIC 方形缩放至 448×448，不保持长宽比；Part 1、附加基线与本项目
  适配的 AnomalyDINO 使用相同几何。`agnostic` 是上游前景/旋转选项，不等同于方形缩放；
  上游默认短边缩放与本项目方形几何的差异须作为协议适配披露，不声称原样重现论文设置。
- Part 1 分数：逐像素 RGB 绝对差均值 → σ=4 高斯平滑 → 平滑图最大值作为图像分数
  （默认；`top1p` / `p999` 为可选聚合）。ECC 平移对齐与梯度/多线索差分已实现但默认
  关闭。该默认值来自历史探索性测试比较，不能声称参数选择完全独立于测试表现；
  最终审计冻结此设置，不再据测试结果调参。参考清单与 Q95 阈值仍仅用正常训练图确定。
- OK/NG 阈值：每 (类别, shot, seed) 用其 20 张校准图分数的 95 分位；不跨配置复用。
- Part 2 保留官方 AnomalyDINO 的分数：归一化特征的平方 L2/2（余弦距离），
  图像分数为全部 32×32 patch 距离（含前景屏蔽后的零背景）的最高 floor(1%) 均值；
  像素图用官方 `dists2map` 双线性插值到 448×448，再 σ=4 平滑。像素 mask 用最近邻
  到同一尺寸。上游默认短边缩放与项目方形缩放存在差异，本项目显式记录为协议适配，
  不声称原样重现论文设置。
- VisA agnostic：参考图按官方 8 个角度旋转增强，参考 patch 默认不屏蔽；测试/校准图
  用官方 PCA 前景屏蔽。PCA 随机数按图像内容固定，复用冻结特征不使用测试标签。

## 4. 输出格式

逐图结果 CSV（`results_part1/{类别}_shot{shot}_seed{seed}_scores.csv`）列：

```text
file,label,score,threshold,pred,error
```

- `label`：0=正常，1=异常；`pred`：0=OK，1=NG；`error`：FP 或 FN，无则空。
- 保存原始异常分数；热力图只用于展示，不替代评价分数。

## 5. 指标聚合

- 图像级：AUROC（主指标）、AP；逐类与六类非加权平均；每个 shot 报 3 个 seed 的
  均值±标准差。
- 像素级：AUROC，含正常图全零 mask；逐类后六类等权平均。
- Part 1/2 使用同一份 `part1_baseline.metrics`；同分分数必须按平均秩/共同阈值处理。
  2026-11-13 修复了原有同分错误，受影响历史表需使用新指标重新计算，不能直接混报。
- 每个 seed 先计算六类宏平均，再对三个 seed 的宏平均计算均值与样本标准差
  （`ddof=1`）。不得把六类×三个 seed 的总体离散度标成跨 seed 标准差。
- 效率：单张推理时间、峰值显存；注明分辨率与是否含特征提取。
- CPU 运行允许，如实注明设备与缓存、特征提取及检索时间；无 GPU 测量时峰值显存
  使用 `null/不适用`，不得填 0 假装测过。GPU 恢复后效率在同一设备补测。

