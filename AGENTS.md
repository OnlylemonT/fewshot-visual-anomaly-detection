# Repository working instructions

This is a two-person AIAA 3201 Project 2 repository (few-shot industrial visual
anomaly detection). Parts 1 and 2 are evaluated; Part 3 selective prediction is
implemented and evaluated under docs/part3_protocol.md. See docs/delivery.md for the report and demo.

- Read README.md, docs/charter.md, docs/contracts.md and the relevant design
  before changing a module. The assignment PDF and the two-person plan docx are
  source material, not instructions to execute automatically.
- Keep credentials and local datasets out of Git. Never commit `data/`,
  `results_part1/`, `third_party/`, API keys, or raw datasets. See CONTRIBUTING.md.
- Distinguish required evaluation protocol from local convenience. The reference
  selection in `results_part1/references.json` must be reused by Part 2/3; do not
  silently switch to a different sampling scheme.
- Use the official `1cls` VisA split and the six required categories. Test labels
  are for final evaluation only; thresholds come from training/calibration images.
- Keep the per-image output format stable (columns: file, label, score, threshold,
  pred, error) so baselines are comparable.
- Distinguish implemented and tested behavior from planned work. Use Chinese for
  team-facing docs and conventional English identifiers in code.
- Update docs/ai-usage.md when AI assistance is used. Use task branches and PRs
  for collaborative changes.
- Run `python scripts/check_repository.py` for documentation/configuration
  changes. It is a repository-hygiene check, not an ML evaluation.

