# Part 1 Runtime Outputs

This directory stores generated outputs from the template difference baseline and is **not committed to Git**.

## Regenerate Outputs

```bash
python scripts/generate_references.py
python -m part1_baseline.run --tag v1_corrected --aggregation max --examples
python -m part1_baseline.summarize --tag v1_corrected
```

## Output Layout

- `references.json`: Deterministic 1/2/4/8-shot reference filenames across seeds 0, 1, and 2 (reused by Parts 1, 2, and 3; verified against `config/references.json`).
- `summary_v1_corrected.json` / `summary_v1_corrected.txt`: Full 72-configuration evaluation summary.
- `<category>_shot<k>_seed<s>_v1_corrected.json`: Per-configuration metrics and calibration records.
- `<category>_shot<k>_seed<s>_scores_v1_corrected.csv`: Per-image scores, thresholds, OK/NG predictions, and error labels.
- `examples/`: Representative input, heatmap, and ground-truth comparisons.
