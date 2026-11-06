# Part 1 运行结果

此目录存放运行结果，**不提交到 Git**；可由代码重新生成。

```powershell
python -m part1_baseline.run --examples
python -m part1_baseline.summarize
```

文件含义：

- `summary.json` / `summary.txt`：72 配置聚合结果。
- `references.json`：每个 (类别, shot, seed) 的参考文件名，Part 2/3 必须复用。
- `{类别}_shot{shot}_seed{seed}.json`：单配置指标。
- `{类别}_shot{shot}_seed{seed}_scores.csv`：逐图分数与 FP/FN 标注。
- `examples/`：输入 / 热力图 / 真值 mask 三连图。

