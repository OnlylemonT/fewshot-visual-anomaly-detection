# CVPR Report Source

This directory contains the LaTeX source, frozen tables, figures, bibliography, and compiled PDF (`main.pdf`) for the final report:

**Few-Shot Industrial Anomaly Detection: From Template Differences to Selective Review**
*Yin Ming, Liu Jingyao — AIAA 3201, Project 2*

The document uses the official CVPR 2027 camera-ready two-column style (`\usepackage[pagenumbers]{cvpr}`; template metadata in `template_source.json`). Length: **8 body pages + 1 reference page (9 pages total)**, citing all 12 required references in `references.bib`.

## Compilation

All frozen tables and figures are included in this directory; compiling the report requires no dataset, weights, or feature cache.

Using `pdflatex` + `bibtex` from `report/`:

```bash
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
```

Alternatively, compile with `tectonic main.tex` or upload the entire `report/` directory to Overleaf with `main.tex` as the main file.

## Structure

| Path | Contents |
| --- | --- |
| `main.tex` | Document preamble, title, abstract, and section assembly |
| `authors.tex` | Author block (`Yin Ming`, `Liu Jingyao`) |
| `sections/01_introduction.tex` | Problem motivation and contributions |
| `sections/02_related_work.tex` | Literature review covering all 12 references |
| `sections/03_protocol_detectors.tex` | Shared data/calibration protocol, Part 1, and Part 2 |
| `sections/04_selective_review.tex` | Part 3 distance ranking, heatmap ablation, and review metrics |
| `sections/05_experiments.tex` | Main AUROC tables, matched-budget controls, ablations, and 6 difficult cases |
| `sections/06_efficiency_demo.tex` | Full CPU/GPU timing and offline interactive demo |
| `sections/07_limitations.tex` | Limitations, conclusion, contributions, and AI assistance statement |
| `tables/` & `figures/` | Frozen LaTeX tables and figures generated from audited runs |
| `references.bib` | Complete 12-entry BibTeX bibliography |
| `results_manifest.json` | Provenance manifest for generated tables and figures |
| `main.pdf` | Final compiled report snapshot |

## Rebuilding Tables and Figures from Audited Runs

To regenerate `tables/` and `figures/` from a full audited reproduction run (from repository root in the pinned Python 3.11 environment):

```bash
python scripts/build_cvpr_report.py \
  --data-root "$DATA_ROOT" \
  --references results_part1/references.json \
  --baseline-summary results_report/audit/part1/summary_audit.json \
  --part2-results "$PART2_ROOT" \
  --part3-results results_report/audit/part3_replay \
  --feature-cache "$CACHE_ROOT" \
  --diagnostics results_report/audit/combined_audit \
  --benchmark-cpu results_report/audit/benchmark_cpu/benchmark.json \
  --benchmark-gpu results_report/audit/benchmark_gpu/benchmark.json \
  --output report
```
