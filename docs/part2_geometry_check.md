# AnomalyDINO 输入几何配对实验

本实验在运行前固定 `candle / 4-shot / seed 0`，量化项目统一方形缩放与上游短边缩放之间的差异。结果针对这一个配置；报告中的六类、四档 shot、三个参考集合主表继续使用共同的方形几何。

## 配对结果

| 输入几何 | 图像 AUROC | 像素 AUROC | 校准 Q95 | 正常图误报 | 缺陷图漏报 | 参考库 patch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 项目方形 | 93.52% | 98.3431% | 0.182643 | 13/100 | 13/100 | 32,768 |
| 上游短边 | 91.64% | 98.7263% | 0.176559 | 16/100 | 14/100 | 35,840 |

在相同参考图和测试图上，短边几何的图像 AUROC 低 1.88 个百分点，像素 AUROC 高 0.3831 个百分点。换用各自正常校准集的 Q95 后，有 14/200 张图的 OK/NG 决策改变。这个单类、单参考集的结果说明预处理足以影响结论，判定哪种几何在六类上更好仍需要完整配对实验。[机器可读实测摘要](tables/part2/candle_geometry.json)

![Candle 缺陷样例的输入、真值、方形与短边热图及同一区域的放大图](figures/part2/geometry_candle_058.jpg)

上图复用报告中预先选定的 `bad/058.JPG`。真值在评价网格中占 5 个像素。右侧两张热图使用共同的原始像素分数色标，局部放大保持同一色标。两种几何均在缺陷附近产生较宽响应，图像分数也均低于相应 Q95，因此仍为漏检。

2026-12-08 在 CPU 上以四线程、PyTorch 2.7.1+cpu、torchvision 0.22.1+cpu、FAISS 1.7.4 运行。用 scikit-learn 从逐图 CSV 独立复算两个图像 AUROC，再从保存的 patch 图和正式预处理的二值 mask 对全部 54,221 个正像素、40,086,579 个负像素进行含同分的正负配对计数；两组的图像和像素 AUROC 都与脚本输出一致（绝对差 < 1e-12）。

## 输入与对照

- 两组读取相同的原始图像。参考为 `0023.JPG`、`0025.JPG`、`0028.JPG`、`0029.JPG`，另有按训练文件名排序的前 20 张正常图用于各组自己的 Q95 阈值。测试使用官方 1cls 的全部 100 张正常图、100 张异常图及其掩码。
- 这 224 张图均为 1284×1168（宽×高）。方形组生成 448×448 输入及 32×32 patch；短边组保留宽高比，缩放到 492×448，再按上游 `prepare_image` 从右边裁掉 2 列，得到 490×448 输入及 35×32 patch。两组分别建立参考库、提取特征、计算校准和测试分数。
- 两组共享 ViT-S/14 权重、八个参考旋转、PCA 前景、精确 CPU FAISS 检索与最高 1% patch 聚合，使用同一个评价函数。网格变大也会增加参考库 patch 数，并使每张图参与最高 1% 均值的 patch 从 10 个变成 11 个。像素图都在 448×448 网格上进行双线性插值及 σ=4 平滑，真值掩码用最近邻缩放。该设计隔离输入几何；上游完整评价还涉及原图大小的像素图，本对照未更换评价网格。[上游固定版本变换](https://github.com/dammsi/AnomalyDINO/blob/b9d1c2648e3a5247437d4d953d907a8f3d994457/src/backbones.py)
- 按文件核对，实验使用的 224 张 JPG 和 100 张原始 PNG 均与 SHA-256 为 `2eb8690c803ab37de0324772964100169ec8ba1fa3f7e94291c9ca673f40f362` 的 VisA 归档相应条目逐字节一致。所有缺陷掩码均有非零像素；读取时将所有非零标签合并为缺陷。正常测试图以全零掩码参与像素 AUROC。

## 复现

在仓库根目录使用[项目的 DINO 环境](reproduction_setup.md)。准备 VisA 的 `1cls` 目录、官方 `split_csv/1cls.csv`、`third_party/AnomalyDINO`、`third_party/dinov2` 和固定权重后，运行以下命令并根据本机目录替换路径。

```powershell
python scripts/compare_part2_geometry.py --data-root data/VisA_pytorch/1cls --split data/split_csv/1cls.csv --weights weights/dinov2_vits14_pretrain.pth --out runs/candle_geometry --device cpu --threads 4
python scripts/plot_part2_geometry.py --data-root data/VisA_pytorch/1cls --run runs/candle_geometry --out runs/candle_geometry/geometry_candle_058.jpg
```

脚本校验权重、上游提交、参考清单和完整测试名单。每组写出六列逐图 CSV、原始 patch 图、分数及实验身份文件，两个缓存按实验身份隔离；`paired.json` 汇总两组指标和短边组减方形组的百分点差值。用公开数据准备程序生成的 0/255 二值 PNG 与原始多标签 PNG 编码不同，二值化后的真值相同，其文件 SHA 可能不同。
