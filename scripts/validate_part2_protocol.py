"""Validate that a Part 2 run consumes the exact Part 1 manifest."""
from __future__ import annotations
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from part2_anomalydino.protocol import load_references

parser = argparse.ArgumentParser()
parser.add_argument("--data-root", default="data/VisA_pytorch/1cls")
parser.add_argument("--references", default="results_part1/references.json")
args = parser.parse_args()
load_references(args.references, args.data_root)
print("PASS: references.json matches docs/contracts.md for all six categories, shots, and seeds.")
