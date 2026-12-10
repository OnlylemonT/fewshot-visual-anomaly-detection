# 课程提交清单

署名顺序为 **Yin Ming、Liu Jingyao**。[下载完整课程提交包](../submission/AIAA3201_Project2_Yin_Ming_Liu_Jingyao.zip?raw=true)。如 Canvas 分设提交栏，解压后分别上传署名报告和 `anomaly_demo.zip`。Windows 包供现场运行。[打包说明及校验值](../submission/README.md)

| 文件 | 用途 | SHA-256 |
| --- | --- | --- |
| [报告 PDF](../report/main.pdf) | 8 页正文、1 页参考文献，含作者、贡献和 AI 使用说明 | `388eb5395b7429925b3deb459d093080668c22f6f3766d6ba937798f1280dec4` |
| [anomaly_demo.zip](https://github.com/OnlylemonT/fewshot-visual-anomaly-detection/releases/download/demo-win-2026.11.28.2/anomaly_demo.zip) | 已检查视频、14 张截图与 ZIP 完整性 | `165c277df854a427e2f3035d2a6c773d78e16b816fdb42e674324608d844d948` |
| [Windows x64 离线运行包](https://github.com/OnlylemonT/fewshot-visual-anomaly-detection/releases/download/demo-win-2026.11.28.2/VisA-Live-Windows-x64.zip) | 解压后双击 Start-VisA.cmd | `d5a0f8be09f04161c8bbb0466c925f738d3c3e3a9f1c40e875065a0da90232fe` |

## 实验与复现验收

- **正式主表**覆盖六类、四档 shot、三个参考集。两种 AUROC 的统计、效率、同预算复检、消融和六个真实困难案例见[报告](../report/main.pdf)。原先的 72 配置成绩及其验证记录见[实验审计](experiment_audit_20261128.md)。
- **基线选参历史**可追溯到首个提交 [25181e5](https://github.com/OnlylemonT/fewshot-visual-anomaly-detection/blob/25181e5/docs/part1_report_draft.md)，其中已有 top-1% 聚合的配置和测试成绩。之后的 [dcfc788](https://github.com/OnlylemonT/fewshot-visual-anomaly-detection/commit/dcfc788) 增加对齐和聚合消融。现存 Git 记录不足以证明查看测试结果前冻结了主表的 max 配置。论文方法和表 2 图注均说明该比较具有探索性。Q95 阈值始终来自每类留出的 20 张正常图。
- **新环境实跑**使用通过原包 SHA-256 校验的 VisA，六类官方划分生成的[参考清单](../config/references.json)与已发布 demo 的固定字节一致。Windows Python 3.11 CPU 环境通过依赖检查和 31 项测试。在 candle、1-shot、seed 0 的全部 200 张测试图上，模板的图像/像素 AUROC 为 51.90%/76.91%，DINO 为 91.40%/98.16%。DINO 图像分数与 40,140,800 个像素的排序指标均经独立复算，并已验证从此次运行定位特征缓存。
- **新增几何对照**使用相同的 4 张参考与 200 张 candle 测试图。项目方形→上游短边缩放的图像 AUROC 为 93.52%→91.64%，像素 AUROC 为 98.3431%→98.7263%。[对照图、复现命令和适用范围](part2_geometry_check.md)
- **源码 demo 实测**向本地 HTTP 接口实际上传 3 张原始 JPEG，均返回有效的 448×448 热图和叠加图。`candle/bad/001.JPG` 判为 NG，`good/0674.JPG` 判为 OK 并送审，`bad/058.JPG` 判为 OK 并自动放行。后两例分别展示正常图送审和实际漏检。运行包的双环境验收见[既有记录](../anomaly_demo/qa/handoff-20261128.md)。

## 提交人操作

1. 两位作者核对报告中的分工、AI 声明及课程最新通知。另一位组员审阅本次修订并确认提交版本。
2. 用未登录窗口从最终 PDF 摘要进入项目，打开最新版报告并下载课程 ZIP。核对上表哈希，确认老师可以获得同一版。
3. 由一人向课程指定的 Canvas 入口上传报告 PDF 和原名 `anomaly_demo.zip`，另一人核对上传件并保存提交回执。课程说明中的 arXiv 为可选项。

如团队另有早于首次测试的带时间记录，可以补充作为选参依据；已有测试集的重跑无法重建这项历史证据。
