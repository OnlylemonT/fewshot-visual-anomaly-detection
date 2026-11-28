# 三方法实验比较：模板差分、PatchCore-lite 与 AnomalyDINO

本报告由完整 72 配置生成。PatchCore-lite 是附加基线，不能替代课程必做的模板差分；
它也不是 Part 3 的改进 AnomalyDINO。方法边界、原 PR 问题与运行命令见[设计与审查](part1b_design.md)。

本次新运行固定 448 输入，未使用旧 PR 的 224 结果。ResNet18 layer2 的前 20 个通道、
余弦精确检索、σ=4 平滑和 max 聚合在本次统一协议重跑前固定；但历史 PR 与选型过程
参考过测试表现，因此不能将整个开发过程称为独立于测试反馈。此次重跑没有继续搜索参数。
既有模板差分与 DINO 算法未改变，保留其有效原始评价，新图增加 PatchCore-lite 一列。

本次 PatchCore-lite 的 8-shot 图像 AUROC 为 **0.6646 ± 0.0101**。
这没有重现原 PR 描述的约 0.88；原配置分辨率等口径不同，本次保留统一协议后的实际结果，
不把旧数字沿用为新结果，也不为达到某个目标分数再挑参数。

## 协议与统计

- 六类 VisA 官方 1cls；相同 448×448 BICUBIC、PIL 最近邻 mask、同一份参考清单。
- 每类前 20 张正常训练图只做对应配置的 95 分位阈值校准，排除在记忆库之外。
- 全部正常/异常测试图参与评价；图像 AUROC/AP 用原分数，像素 AUROC 含正常图全零 mask。
- 每个 shot 先按 seed 计算六类等权平均，再对三个 seed 报均值±样本标准差（ddof=1）。
- 标准差仅代表这三组冻结参考的变化；不应解释为任意参考选择的统计保证。

## 图像与像素 AUROC

### 图像 AUROC

| shot | 模板差分（必做） | PatchCore-lite（附加） | AnomalyDINO（必做） |
| --- | --- | --- | --- |
| 1 | 0.5240 ± 0.0166 | 0.6512 ± 0.0044 | 0.9426 ± 0.0095 |
| 2 | 0.5380 ± 0.0338 | 0.6553 ± 0.0077 | 0.9509 ± 0.0048 |
| 4 | 0.5611 ± 0.0420 | 0.6569 ± 0.0117 | 0.9602 ± 0.0022 |
| 8 | 0.6045 ± 0.0220 | 0.6646 ± 0.0101 | 0.9641 ± 0.0062 |

### 像素 AUROC

| shot | 模板差分（必做） | PatchCore-lite（附加） | AnomalyDINO（必做） |
| --- | --- | --- | --- |
| 1 | 0.7884 ± 0.0093 | 0.8675 ± 0.0037 | 0.9823 ± 0.0011 |
| 2 | 0.7931 ± 0.0058 | 0.8702 ± 0.0011 | 0.9839 ± 0.0009 |
| 4 | 0.7914 ± 0.0034 | 0.8732 ± 0.0003 | 0.9856 ± 0.0005 |
| 8 | 0.7919 ± 0.0046 | 0.8739 ± 0.0008 | 0.9867 ± 0.0004 |

### 8-shot 逐类 图像 AUROC

| 类别 | 模板差分 | PatchCore-lite | DINO |
| --- | --- | --- | --- |
| candle | 0.6987 ± 0.0561 | 0.7542 ± 0.0054 | 0.9472 ± 0.0028 |
| capsules | 0.5874 ± 0.0314 | 0.5681 ± 0.0098 | 0.9721 ± 0.0086 |
| cashew | 0.5440 ± 0.0589 | 0.7376 ± 0.0184 | 0.9498 ± 0.0071 |
| chewinggum | 0.5786 ± 0.0490 | 0.4949 ± 0.0760 | 0.9867 ± 0.0040 |
| fryum | 0.6984 ± 0.0578 | 0.6453 ± 0.0121 | 0.9703 ± 0.0040 |
| pipe_fryum | 0.5201 ± 0.0540 | 0.7876 ± 0.0143 | 0.9582 ± 0.0281 |

### 8-shot 逐类 像素 AUROC

| 类别 | 模板差分 | PatchCore-lite | DINO |
| --- | --- | --- | --- |
| candle | 0.8075 ± 0.0047 | 0.9116 ± 0.0009 | 0.9848 ± 0.0002 |
| capsules | 0.7679 ± 0.0049 | 0.7927 ± 0.0033 | 0.9819 ± 0.0018 |
| cashew | 0.7663 ± 0.0150 | 0.8270 ± 0.0010 | 0.9946 ± 0.0002 |
| chewinggum | 0.5855 ± 0.0092 | 0.8971 ± 0.0010 | 0.9955 ± 0.0002 |
| fryum | 0.8631 ± 0.0105 | 0.8848 ± 0.0009 | 0.9708 ± 0.0006 |
| pipe_fryum | 0.9613 ± 0.0039 | 0.9300 ± 0.0013 | 0.9927 ± 0.0002 |

## PatchCore-lite 固定校准阈值下的决策与效率

| shot | 测试正常 FPR | 测试异常 FNR | 特征 ms/图 | 检索+平滑 ms/图 | 两项合计 ms/图 | GPU 峰值 MiB | CPU 记忆库 MiB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.0843 | 0.7911 | 53.4 | 30.2 | 83.5 | 80.2 | 0.24 |
| 2 | 0.0861 | 0.7589 | 53.4 | 36.4 | 89.7 | 54.3 | 0.48 |
| 4 | 0.1280 | 0.7183 | 53.4 | 49.9 | 103.2 | 54.3 | 0.96 |
| 8 | 0.0878 | 0.7461 | 53.4 | 75.6 | 129.0 | 54.3 | 1.91 |

实际设备 `cuda:0`；特征在 GPU，FAISS 精确检索在 CPU；线程 4。
特征时间含解码、预处理、前向和回传，复用缓存中的首次测量；评分为当前配置检索/平滑，
排除写盘和指标计算。显存为 PyTorch 已分配张量峰值，不含 CPU 索引与驱动；
计时边界与历史 DINO 测量不同，不能直接算严格加速比。FPR/FNR 是固定阈值下的实际表现，不承诺为 5%。

运行期间曾并行核对既有对照结果，因此时间反映当时工作负载；严格效率对比仍需同一设备、同一计时边界的独占复测。

记忆库列只计特征载荷字节，不是整个进程 RSS；FAISS 索引副本、缓存和临时数组还需额外 CPU 内存。

## 六张相同输入的对照图

统一 4-shot/seed0，沿用 DINO 每类实际困难样例的选择规则（优先阈值附近 FN）。
这组图偏向 DINO 的困难样例，不代表随机样本成功率；没有用它们调整阈值或新模型。
图像依次为输入、真值、模板差分、PatchCore-lite、DINO；下排同一区域放大。
热力图各自色阶仅供显示，不参与指标；不同方法原分数尺度不同，不能横向比较分数大小。

| 类别 | 测试图 | PatchCore 决策错误 | DINO 决策错误 |
| --- | --- | --- | --- |
| candle | `bad/058.JPG` | FN | FN |
| capsules | `bad/071.JPG` | FN | FN |
| cashew | `bad/058.JPG` | FN | FN |
| chewinggum | `bad/031.JPG` | FN | FN |
| fryum | `bad/096.JPG` | FN | FN |
| pipe_fryum | `bad/064.JPG` | FN | FN |

![candle three-method comparison](figures/part1b/candle.jpg)

![capsules three-method comparison](figures/part1b/capsules.jpg)

![cashew three-method comparison](figures/part1b/cashew.jpg)

![chewinggum three-method comparison](figures/part1b/chewinggum.jpg)

![fryum three-method comparison](figures/part1b/fryum.jpg)

![pipe_fryum three-method comparison](figures/part1b/pipe_fryum.jpg)

## 解释与限制

附加基线引入 ImageNet CNN 特征和非位置约束的 patch 检索，因此与像素模板差分属于不同表示。
这里没有单独消融骨干、通道截断、检索或平滑，不能把增益或下降归因于单个模块。
它也不是原版 PatchCore 全算法复现：未实现多层融合、coreset 和原版图像重加权。
没有达到某个任意 AUROC 数值不意味着课程基线不合格；必须如实报告并分析。
Part 3 仍需选择一个失败模式、实现一个改进并与原版 DINO 对照；本次附加基线不能抵充。

## 运行证据

- 参考文件 SHA-256：`5918de6acb0f0d4849512ce2ce4e0ab46abf72e89804cdbf75321ab377563d53`。
- ResNet18 权重 SHA-256：`f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec`。
- 运行身份：`1426b9f1d5af6b8f014c28ea13c60faae461dbf3cfe60f4e3f72dbf20f40b107`。
- 执行源码 SHA-256：`76986fc36c0e6ac6f2495926b3e1609211dd524ab62cba57371520e1f94360d0`。
- 审计：72 配置，11520 逐图记录和 patch 图，全部像素指标由保存图重算核对。
- 原始产物：本地 `results_part1b/reviewed448/`，缓存位于 D 盘；数据/原始结果不进入 Git。
- 引用：Roth et al. PatchCore, CVPR 2022；He et al. ResNet, CVPR 2016；torchvision ImageNet-1K 权重；
  Damm et al. AnomalyDINO, WACV 2025；Oquab et al. DINOv2；Zou et al. VisA / SPot-the-Difference, ECCV 2022。
