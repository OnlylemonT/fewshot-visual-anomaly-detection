# Reproduce the course experiments

Run commands from the repository root. Start with the [environment and model weights](reproduction_setup.md) and [VisA preparation](../data/README.md). All three parts use the same six official categories. The first 20 sorted normal training files per category are reserved for calibration. The [published reference manifest](../config/references.json) selects the reference images from the remaining files.

## Part 1 · Template difference

The template baseline alone needs the packages listed in the root requirements file. The pinned DINO environment also contains the packages for this baseline. Run the following commands in the prepared environment.

```bash
python scripts/generate_references.py
python scripts/validate_part2_protocol.py
python -m part1_baseline.run --tag v1_corrected --aggregation max --examples
python -m part1_baseline.summarize --tag v1_corrected
```

Keep the resulting summary for the Part 2 comparison. The runner protects existing results with the same tag. [Baseline and limitations](part1_report_draft.md)

## Part 2 · AnomalyDINO

The commands below use CPU and save a complete 72-configuration run to `results_part2/cpu`. For a GPU run, use a CUDA environment and use `--device cuda:0` and a separate `--results-dir results_part2/gpu`. Feature extraction uses the selected device. Nearest-neighbor search uses CPU FAISS.

```bash
python -m part2_anomalydino --device cpu --results-dir results_part2/cpu
python -m part2_anomalydino.summarize --results-dir results_part2/cpu
python scripts/audit_part2.py --results-dir results_part2/cpu
```

After both device runs are complete and audited, `python scripts/compare_part2_devices.py --cpu results_part2/cpu --gpu results_part2/gpu` compares the two runs. In a separate checkout, `python scripts/report_part2.py --results-dir results_part2/cpu` regenerates the tracked report tables and figures using the Part 1 summary and the audited DINO run. [Part 2 results](part2_report.md) · [Square versus short-edge experiment](part2_geometry_check.md)

## Part 3 · Selective review

Point the preparation step at a complete Part 2 run. It checks the reference manifest and finds the feature cache from that run. The example uses the CPU directory above. To replay the paper's GPU protocol, substitute the corresponding GPU result directory.

```bash
python -m part3_selective.prepare --data-root data/VisA_pytorch/1cls --part2-results results_part2/cpu --references results_part1/references.json --output results_part3
python -m part3_selective.run all --results-dir results_part3
python scripts/audit_part3.py --results-dir results_part3
python scripts/benchmark_part3.py --results-dir results_part3
```

To regenerate the tracked Part 3 tables and figures in a separate checkout, run `python scripts/report_part3.py --results-dir results_part3` after the audit and benchmark. [Review protocol](part3_protocol.md) · [Results and ablations](part3_report.md)

## Checks and report

```bash
python scripts/check_repository.py
python -m unittest discover -s tests -v
```

The first command checks tracked files and documentation links. The tests cover reference selection, metrics, review allocation and related behavior. Full dataset runs produce the measured scores. The [report build instructions](../report/README.md) use the frozen tables and figures already in Git.
