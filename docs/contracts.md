# 接口契约（评价协议）

返回[项目说明](../README.md)。本文件是两人协作与跨方法比较的共同口径；改动前须在
[首批任务](project-board.md) 的对应 Issue 中同步，并由另一位复核。

## 1. 数据

- 数据集：VisA，官方 `1cls` 划分，六类 `candle, capsules, cashew, chewinggum, fryum,
  pipe_fryum`。
- 目录：`data/VisA_pytorch/1cls/{类别}/{train,test,ground_truth}`；测试正常图在
  `test/good`，异常图在 `test/bad`，二值 mask 在 `ground_truth/bad`（PNG，主名同 JPG）。

## 2. 参考图与校准

- 每类 `train/good` 按文件名排序，前 20 张预留做 OK/NG 校准，排除在所有参考选择之外。
- 其余正常图按 `sorted(files)[seed*shot:(seed+1)*shot]` 做确定性切片，得到
  `1/2/4/8-shot × seed 0/1/2` 的参考集。
- 参考文件名全量存档于 `results_part1/references.json`，Part 2/3 必须复用，不得改用
  别的采样。

## 3. 预处理与评分

- 预处理：BICUBIC 缩放至 448，不保持长宽比（agnostic），与 AnomalyDINO 一致。
- Part 1 分数：逐像素 RGB 绝对差均值 → σ=4 高斯平滑 → 平滑图最大值作为图像分数
  （默认；`top1p` / `p999` 为可选聚合）。ECC 平移对齐与梯度/多线索差分已实现但默认
  关闭——消融显示它们在 VisA 位姿变化类上降低指标。
- OK/NG 阈值：每 (类别, shot, seed) 用其 20 张校准图分数的 95 分位；不跨配置复用。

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
- 效率：单张推理时间、峰值显存；注明分辨率与是否含特征提取。

