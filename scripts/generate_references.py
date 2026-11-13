"""Create the deterministic Part 1 manifest after VisA preparation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from part2_anomalydino.protocol import expected_references

parser = argparse.ArgumentParser()
parser.add_argument("--data-root", default="data/VisA_pytorch/1cls")
parser.add_argument("--output", default="results_part1/references.json")
args = parser.parse_args()
manifest = expected_references(args.data_root)
output = Path(args.output)
output.parent.mkdir(parents=True, exist_ok=True)
if output.exists():
    existing = json.loads(output.read_text(encoding="utf-8"))
    if existing != manifest:
        raise SystemExit("Existing manifest differs. Preserve the teammate's file and resolve the protocol; refusing to overwrite.")
    print(f"Existing {output} matches the deterministic protocol; preserved unchanged.")
    raise SystemExit(0)
output.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print(f"Wrote {output} for {len(manifest)} categories; this is the shared Part 1/2/3 manifest.")
