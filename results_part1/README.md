# Part 1 运行结果

此目录存放运行结果，**不提交到 Git**；可由代码重新生成。

```powershell
python -m part1_baseline.run --tag v1_corrected --aggregation max --examples
python -m part1_baseline.summarize --tag v1_corrected
```

文件含义：

- `summary_v1_corrected.json` / `summary_v1_corrected.txt`：当前正式 72 配置结果。
- `references.json`：每个 (类别, shot, seed) 的参考文件名，Part 2/3 必须复用。
- `{类别}_shot{shot}_seed{seed}_v1_corrected.json`：当前单配置指标。
- `{类别}_shot{shot}_seed{seed}_scores_v1_corrected.csv`：当前逐图分数与 FP/FN 标注。
- `examples/`：输入 / 热力图 / 真值 mask 三连图。

旧无版本产物和旧交接包可在新报告验收后清理；保留 `references.json`，不能因新增
PatchCore-lite 而删除必做模板差分。当前代表图见仓库 `docs/figures/part1b/`，包含同图的
模板差分、PatchCore-lite 和 DINO；三 seed 宏平均统计由共享聚合器生成。

