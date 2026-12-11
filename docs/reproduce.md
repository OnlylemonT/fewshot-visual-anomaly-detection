# Reproduce the Experiments

Run commands from the repository root. First complete [environment and model weights setup](reproduction_setup.md) and [VisA dataset preparation](../data/README.md). All three parts use the six official VisA `1cls` categories, reserve the first 20 sorted normal training images per category for Q95 threshold calibration, and share [config/references.json](../config/references.json).

## Part 1 — Template Difference Baseline

```bash
python scripts/generate_references.py
python scripts/validate_part2_protocol.py
python -m part1_baseline.run --tag v1_corrected --aggregation max --examples
python -m part1_baseline.summarize --tag v1_corrected
```

See [part1_baseline.md](part1_baseline.md) for full results and failure cases.

## Optional Part 1b — PatchCore-lite Exploratory Baseline

```bash
python -m part1b_patchcore.run --device cuda:0 --resolution 448 --dim 20 --threads 4 --results-dir results_part1b/reviewed448 --tag reviewed448
python scripts/audit_part1b.py --check-pixels
```

See [part1b_patchcore.md](part1b_patchcore.md) for design boundaries and results.

## Part 2 — Adapted AnomalyDINO

Use `--device cpu --results-dir results_part2/cpu` for CPU or `--device cuda:0 --results-dir results_part2/gpu` for CUDA. Feature extraction runs on the chosen device; exact nearest-neighbor search runs on CPU FAISS.

```bash
python -m part2_anomalydino --device cpu --results-dir results_part2/cpu
python -m part2_anomalydino.summarize --results-dir results_part2/cpu
python scripts/audit_part2.py --results-dir results_part2/cpu
```

Optional cross-device comparison after running both CPU and GPU:

```bash
python scripts/compare_part2_devices.py --cpu results_part2/cpu --gpu results_part2/gpu
```

See [part2_anomalydino.md](part2_anomalydino.md) and [part2_geometry_check.md](part2_geometry_check.md).

## Part 3 — Selective Review

Point `part3_selective.prepare` at a completed and audited Part 2 run (`results_part2/cpu` or `results_part2/gpu`):

```bash
python -m part3_selective.prepare \
  --data-root data/VisA_pytorch/1cls \
  --part2-results results_part2/cpu \
  --references results_part1/references.json \
  --output results_part3
python -m part3_selective.run all --results-dir results_part3
python scripts/audit_part3.py --results-dir results_part3
python scripts/benchmark_part3.py --results-dir results_part3
```

See [part3_selective.md](part3_selective.md) for protocol details, matched-budget comparisons, and ablations.

## Offline Checks & Unit Tests

```bash
python scripts/check_repository.py
python -m unittest discover -s tests -v
```

To compile the final CVPR PDF from the frozen tables and figures in `report/`, see [report/README.md](../report/README.md).
