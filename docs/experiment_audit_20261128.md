# 实验审计、必要修正与最终合稿

日期：2026-11-28。课程依据：最新五页 `Project_2__Few_Shot_Industrial_Visual_Anomaly_Detection.pdf`
第 5–6 节；旧提醒、旧组内目标不作为必做要求。Wild、AnomalyCLIP 可选；正文应为
CVPR 6–8 页，参考文献另计，至少五个真实困难案例。作者栏按用户要求留空。

本分支从包含完整 Part 3 的 `de30cedea1022c75ec30b56e1cbb38bec9efb1ad` 开始。
最终刷新确认 PR #24 已于 2026-11-28 03:50:40 UTC 合并，main 为 `85319446df41df3daee47a3477db12341525ee27`；
本分支已快进接上该 main。洛杉矶当地时间对应 2026-11-27 19:50:40。
本轮仅修改基线的结果精度、可追溯信息、无用计算和合稿入口；未改队友维护的 demo。
原始 Part 1/2/3 输出、Part 2 热图和 D 盘特征缓存保留。全部新结果写入
`results_report/audit_20261128/`，该目录不提交 Git。

## 1. 先分清问题性质

| 类别 | 发现 | 处理 |
| --- | --- | --- |
| 真实可复现性缺陷 | Part 1 CSV 只存六位小数，阈值附近的分数无法精确重放 | 保存 Python float 完整精度，保留六列接口，新增校准文件/分数；新目录完整重跑 |
| 真实文档错误 | 历史草稿说参数选择不看测试表现，但 max、对齐开关及可选基线开发参考过测试反馈 | 更正开发历史，披露探索性偏差；不把重跑说成独立验证 |
| 确实无用计算 | 默认 RGB 基线生成不用的灰度/梯度和原图尺寸展示图 | 按需计算；评价只生成 448 图，展示默认 API 保留；验证分数和图逐项一致 |
| 聚合防护不足 | 汇总可能接受不完整/重复配置矩阵 | 汇总拒绝不完整、重复和额外配置；删除未使用且硬写 std=0 的局部对象 |
| 证据不足 | 历史效率混用缓存提取与当前检索；纯规则微秒耗时易被当成完整推理 | 增加同机、同输入样本、明确边界的 CPU/GPU 串行计时 |
| 必要加强 | 随机对照有 100 次抽签，但没有精确期望独立核验 | 增加无放回侧内抽样的解析期望，与蒙特卡洛核对；不改选择规则 |
| 易误读 | 漏放/误拦率、自动子集 FNR/FPR 分母不同 | 另外生成条件率，明确送审不等于人工已判对 |
| 可选改进 | 多尺度、换前景或重新训练 | 本轮不做，不在现有测试集反复调参；保留冻结主方案和热图负结果 |

## 2. 共享协议与标签边界

六类官方 1cls，全部测试图 960 张；每个模型 72 配置、11,520 个评价件次。
前 20 张正常训练图仅校准，排除参考库；三个 reference seed 是固定切片，不是独立随机抽样。
Part 1/2/3 共用参考文件名清单及 448×448 方形几何。方形几何与上游短边缩放不同，
报告明确称为共同项目协议下的 AnomalyDINO 适配复现，未冒称完全相同论文设置。

Part 3 不修改原分数、阈值和异常图；先冻结匿名复检名单，再连接真值计数。
标签仅用于本轮评价及事后案例解释，没有据本轮热图负结果修改参数。但 Part 3 的问题
来自对既有 Part 2 失败的观察，整个项目也存在历史测试反馈。这限制了严格独立确认的结论。
当前数据的再次运行不能“修好”开发历史；若要确认泛化，须另外取得从未参与开发的数据。

全部 AUROC 使用原始分数；像素包含正常图零 mask。先按每个 seed 六类等权平均，
再报告三个宏平均的均值与样本标准差（ddof=1）。不把六类差异、随机抽签标准差或置信区间混入。

## 3. 复检对照的解释

- 主实验：4-shot、目标 15% 批量预算，实际覆盖率 85.22%；距离 9:1 总漏放 17.89%→7.94%，
  同预算随机 13.32%。总误拦 10.59%→8.83%。分母分别是全部原始缺陷/正常图。
- 解析随机期望：4-shot/15% 漏放 **13.29±1.89%**，与 100 次抽签的 **13.32±1.91%** 接近。
  它是评价阶段对固定随机策略的理论核验，不参与选图或调参。
- 主方案自动子集条件 FNR/FPR：**9.82% / 12.92%**，分母是仍自动处理的缺陷/正常图。
  不能把自动误拦总占比下降误写成条件 FPR 也下降。
- 10:0 对照漏放 7.44%，但不复检原 NG，误拦保持 10.59%；不事后用该方案替换主方案。
- 热图 9:1 主设置漏放 **8.50%**，比纯距离差；四 shot/15%/9:1 换入 11 个、挤出 21 个
  缺陷评价件次，净少复检 10 件，送审件数与 NG 名单保持不变。
- 单图 distance 复检率仅 3.36%，漏放 15.44%，误拦 9.67%；不保证批量 15% 预算或 9:1。
- 全集图像/像素 AUROC 不变。FNR@FPR≤5% 是完整同分组的 ROC 诊断，测试扫描阈值
  不安装到 demo。自动子集 ROC 变换了人群，不能当成全集 AUROC 改善。
- 没有真实人工复检评价；`human_decision` 仍留空。主成绩只说明剩余自动错误与覆盖率。

## 4. 本轮验证与数值变化

独立 Part 3 重算已通过：72 配置，独立计数/ROC 792 行、随机对照 14,400 行、宏平均 52 组；
原 Part 2 文件校验通过。全部 72 配置 DINO 像素 AUROC 从原 patch 图重新生成官方 448 图后，
按正负像素对计数（同分半分）独立复算，与既有指标一致。该审计读取原图，不覆盖热图。

Part 1 已完整重跑全部 72 配置；图像 AUROC/AP、像素 AUROC、阈值相对冻结旧结果的最大差
为 **0.0**。CSV 的精度和校准证据得到修复，主表成绩没有变化。两方法共 23,040 条记录
的清单、校准、逐图阈值、判决、错误类型和图像指标检查通过。DINO 的 72 组全像素复算
是另一次独立检查，不能把未重新提取骨干特征说成完整 DINO 重跑。

28 项合成/协议测试全部通过，覆盖 CSV 阈值边界精度、已有 CSV 保护、展示图可跳过、解析随机对照穷举及已有
模型/复检边界。最终证据见 `docs/tables/final_audit/`；不将检查脚本通过当作新模型实验。

GitHub 的 Linux 检查暴露展示图跳过测试的逐位相等断言过严：重复 OpenCV float32 运算的
最大绝对差为 7.63e-6、相对差为 2.13e-7。该测试改为四倍 float32 epsilon 的相对/绝对容差，
保留分数、评价图及跳过展示图的检查；没有改动模型或实验结果。

## 5. 复现入口

先按 [环境文档](reproduction_setup.md)、[契约](contracts.md)、[Part 2 报告](part2_report.md)
准备原数据、权重、官方代码与参考清单。使用现有 D 盘 anomalydino 环境即可，无须新环境。
不要删除原输出后运行。新输出先复制同一份 `references.json`：

```powershell
New-Item -ItemType Directory -Force results_report/audit_20261128/part1
Copy-Item results_part1/references.json results_report/audit_20261128/part1/references.json
python -m part1_baseline.run --data-root $dataRoot --results-dir results_report/audit_20261128/part1 --tag audit20261128 --aggregation max
python -m part1_baseline.summarize --results-dir results_report/audit_20261128/part1 --tag audit20261128
python scripts/audit_report.py --data-root $dataRoot --references results_part1/references.json --baseline-results results_report/audit_20261128/part1 --legacy-baseline results_part1 --part2-results $part2Root --part3-results $part3Root --output results_report/audit_20261128/combined_audit --pixels
```

Part 3 只重评价已冻结输入时，先复制 `input_manifest.json`、`source_checksums.json`、
`evaluation_truth.csv`、`selection_manifest.json`、`blind/`、`selections/` 到独立目录，然后
`python -m part3_selective.run evaluate --results-dir 新目录` 和
`python scripts/audit_part3.py --results-dir 新目录`。不要重新选择名单后冒充旧名单。

效率命令在其他模型任务完成后串行执行，CPU 一轮后再 GPU 一轮；样本为每类预留的 20 张正常
校准图，不用标签挑简单测试图。`$cacheRoot` 必须匹配 `$part2Root` 的冻结身份。

```powershell
python scripts/benchmark_report.py --data-root $dataRoot --references results_part1/references.json --weights $weightsPath --official-root $officialProjectRoot --part2-results $part2Root --feature-cache $cacheRoot --output results_report/audit_20261128/benchmark_cpu --device cpu
python scripts/benchmark_report.py --data-root $dataRoot --references results_part1/references.json --weights $weightsPath --official-root $officialProjectRoot --part2-results $part2Root --feature-cache $cacheRoot --output results_report/audit_20261128/benchmark_gpu --device cuda:0
```

`officialProjectRoot` 是包含固定 `third_party/AnomalyDINO`、`third_party/dinov2` 的项目根目录，
可为当前克隆。计时包括读取/解码/预处理、模型特征/PCA/CPU FAISS/448 图；不包括模型加载、
参考库建立、校准、特征缓存读写、网页渲染或评价。每类一次预热，四线程，4-shot/seed0。
CPU reference bank 也复用冻结 GPU 特征，分数回放容差 1e-4，不以低位浮点差替换旧分数。
GPU 显存只计 PyTorch 分配峰值，不是驱动总量或 CPU 参考库内存。

本次实测：AMD Ryzen 9 8945HS / RTX 4060 Laptop，四线程、float32；PyTorch 2.7.1+cu118、
NumPy 1.26.0、FAISS CPU 1.7.4。每方法 120 张，CPU/GPU 分别串行测量：

| 方法 | 设备 | 平均完整推理 ms/图 | PyTorch GPU 峰值 MiB |
| --- | --- | ---: | ---: |
| 模板差分 | CPU | 96.1 | 不适用 |
| DINO | CPU | 710.0 | 不适用 |
| DINO + 单图复检 | CPU | 686.3 | 不适用 |
| DINO | RTX 4060 | 218.6 | 111.6 |
| DINO + 单图复检 | RTX 4060 | 223.9 | 111.6 |

顺序测量有系统负载、频率和预热波动；CPU 加规则的均值较低不是规则让模型加速的证据。
GPU 仍使用 CPU 检索，时延不是纯骨干速度；正常校准样本的均值也不是全部测试图的均值。
每图时间/输入 SHA256 原始记录留在本地，新摘要含测量边界与代码身份，不覆盖历史效率表。

合稿与图表生成入口见 [report/README](../report/README.md)。
最终英文稿已成功编译并逐页检查：**8 页正文 + 1 页参考文献**，12 篇课程文献均已引用，
六类各一个真实困难例子，另含同伴提供的实际 Review 截图。没有未解析引用、缺字或超出栏宽的警告。
作者信息由 `report/authors.tex` 留空控制。填写作者或修改正文后须重新确认页数与排版。

## 6. 交接与需人工完成的内容

同伴已完成 PR #24 合并，新 demo 源码 PR #25 待审；本分支不编辑其 demo 文件，不自行合并或公开仓库。
本轮的报告源码、12 篇文献、六个真实困难案例和科学图可独立编译。抽样 demo 检查来自此前
10 次请求/六类的兼容性核对，不伪装成全量评测。

同伴最新 PR #25 记录了六类 14 张样例、Review/漏检样例、两套独立 Windows x64 浏览器
验收及 `demo-win-2026.11.28.2` 运行包与 `anomaly_demo.zip`。第二套是 GitHub 托管虚拟机，
不能写成另一台物理笔记本。该证据属于同伴验收，本轮没有重新操作其新版 UI。

本轮已下载并核对课程包 SHA256 `165c277df854a427e2f3035d2a6c773d78e16b816fdb42e674324608d844d948`，
确有 `inspection_demo.mp4`、14 张截图、两份验收 JSON、运行包身份记录和 HTML 展示页。
报告使用的正常 candle Review 截图来自该包原文件，未伪造或改写页面内容；截图中未执行的
Examples 下拉选择不代表当前输入，当前输入以文件选择框和状态行为准。

最终作者英文信息由用户后补。两人仍需确认截止日/Canvas 提交细则、demo PR #25 审查、
最终视频内容与课程要求的符合性、仓库公开及最后阅读签字。
这些是实际提交动作，不能从离线实验通过推断已经完成。
