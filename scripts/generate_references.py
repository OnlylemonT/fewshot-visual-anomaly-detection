"""Create the deterministic Part 1 manifest after VisA preparation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from part1_baseline.dataset import save_references
from part2_anomalydino.protocol import expected_references

parser = argparse.ArgumentParser()
parser.add_argument("--data-root", default="data/VisA_pytorch/1cls")
parser.add_argument("--output", default="results_part1/references.json")
args = parser.parse_args()
manifest = expected_references(args.data_root)
canonical = Path(__file__).resolve().parents[1] / "config" / "references.json"
if manifest != json.loads(canonical.read_text(encoding="utf-8")):
    raise SystemExit("Local train/good filenames differ from config/references.json. Check the official VisA 1cls split.")
output = Path(args.output)
if output.exists():
    existing = json.loads(output.read_text(encoding="utf-8"))
    if existing != manifest:
        raise SystemExit("Existing manifest differs. Preserve the teammate's file and resolve the protocol; refusing to overwrite.")
    if output.read_bytes() != canonical.read_bytes():
        print(f"Existing {output} selects the published references but has different JSON formatting. "
              "The original is preserved. Use config/references.json for demo packaging.")
    else:
        print(f"Existing {output} matches the published manifest; preserved unchanged.")
    raise SystemExit(0)
save_references(manifest, output)
print(f"Wrote {output} for {len(manifest)} categories; this is the shared Part 1/2/3 manifest.")
