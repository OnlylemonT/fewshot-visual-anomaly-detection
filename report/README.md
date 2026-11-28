# CVPR 英文最终报告工程

主文件为 `main.tex`，作者信息独立保留在 `authors.tex`，按用户要求暂时留空。正文使用官方
CVPR 2027 author kit 的 camera-ready 双栏版式；课程是 Spring 2027，本文不是会议投稿。
官方样式与参考文献样式的来源、固定提交见 `template_source.json`，未修改官方样式。

## 直接编译与编辑

在本目录执行 `tectonic main.tex`。Tectonic 自动处理 BibTeX；首次可能需要下载字体和宏包。
也可将本目录完整上传 Overleaf，选择 `main.tex` 为主文件，用 pdfLaTeX + BibTeX 编译。
图表与参考文献已经包含，编译不需要数据集、模型权重或特征缓存。不要只复制一个 TeX 文件。

`references.bib` 收录课程全部 12 项文献。提交前由两名成员确认署名、贡献和是否公开仓库，
在 `authors.tex` 填入确认后的署名并重新编译，再用未登录窗口检查摘要链接。PR 状态只在
GitHub 跟踪；正文引用固定版本的演示记录，不把抽样兼容性检查写成完整评价。

## 从原始结果重建表格与图

在仓库根目录使用已有 AnomalyDINO 环境。`$dataRoot`、`$part2Root`、`$cacheRoot` 指向同一
冻结实验的 VisA、GPU 输出和精确缓存身份；不能把其他运行的文件拼接进来。示例：

```powershell
python scripts/build_cvpr_report.py --data-root $dataRoot --references results_part1/references.json --baseline-summary results_report/audit_20261128/part1/summary_audit20261128.json --part2-results $part2Root --part3-results results_report/audit_20261128/part3_replay --feature-cache $cacheRoot --diagnostics results_report/audit_20261128/combined_audit --benchmark-cpu results_report/audit_20261128/benchmark_cpu/benchmark.json --benchmark-gpu results_report/audit_20261128/benchmark_gpu/benchmark.json --output report
```

表中 AUROC 使用百分数、三个参考集合的样本标准差。每个 seed 先六类等权平均。
困难图仅展示真实漏报，不用于估计性能。显示颜色按单图缩放，指标仍使用原始分数。
`results_manifest.json` 保存数据源摘要和每个派生产物的 SHA256（生成时的原始字节；
Windows 与 Git 对文本换行的转换会改变哈希）。图表的排版修订不会改动冻结实验或原始审计记录。审计与效率详情见
[实验审计](../docs/experiment_audit_20261128.md)。原始逐图结果不入 Git。

## 文件组织

- `main.tex`：英文正文；`authors.tex`：待填作者栏。
- `references.bib`：可编辑文献；`cvpr.sty`、`ieeenat_fullname.bst`：官方格式。
- `tables/`：结果表与六例说明数据；`figures/`：流程、曲线、输入/真值/热图/放大图。
- `results_manifest.json`：已生成表图与输入的身份记录。
- `main.pdf`：本分支的编译快照，可在 PR 中预览。旧交接包不会随源码更新。
