"""Verify and export the two Canvas deliverables for AIAA 3201 Project 2."""

from __future__ import annotations

import argparse
import hashlib
import io
from pathlib import Path
import zipfile


REPORT_NAME = "Few-Shot-Anomaly-Detection_Yin-Ming_Liu-Jingyao.pdf"
DEMO_NAME = "anomaly_demo.zip"
COMBINED_NAME = "AIAA3201_Project2_Yin_Ming_Liu_Jingyao.zip"

REPORT_SHA256 = "73e2ef9803332c2c47328057325c07feb2fd15a2ae7ef8209741a1145b457dac"
DEMO_SHA256 = "0189cc9abf29d95eb9aa96b79e8f6109cce5194843820fa1d84d9004f72b87a9"


def verified_bytes(path: Path, expected: str) -> bytes:
    data = path.read_bytes()
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {path}: got {actual}, expected {expected}")
    return data


def export_deliverables(demo_path: Path, output_dir: Path, combined: bool = False) -> list[Path]:
    repo_root = Path(__file__).resolve().parents[1]
    report_bytes = verified_bytes(repo_root / "report/main.pdf", REPORT_SHA256)
    demo_bytes = verified_bytes(demo_path, DEMO_SHA256)

    with zipfile.ZipFile(io.BytesIO(demo_bytes)) as inner:
        damaged = inner.testzip()
        if damaged is not None:
            raise ValueError(f"Corrupted member inside {demo_path}: {damaged}")

    output_dir.mkdir(parents=True, exist_ok=True)
    report_out = output_dir / REPORT_NAME
    demo_out = output_dir / DEMO_NAME
    report_out.write_bytes(report_bytes)
    demo_out.write_bytes(demo_bytes)
    written = [report_out, demo_out]

    if combined:
        combined_out = output_dir / COMBINED_NAME
        with zipfile.ZipFile(combined_out, "w") as archive:
            for name, content in ((REPORT_NAME, report_bytes), (DEMO_NAME, demo_bytes)):
                # Fixed ZIP metadata makes a local rebuild match the release download.
                member = zipfile.ZipInfo(name)
                member.create_system = 3
                member.external_attr = 0o100644 << 16
                archive.writestr(member, content)
        with zipfile.ZipFile(combined_out, "r") as archive:
            if archive.namelist() != [REPORT_NAME, DEMO_NAME] or archive.testzip() is not None:
                raise ValueError("Combined archive failed integrity check")
        written.append(combined_out)

    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", required=True, type=Path, help="Path to anomaly_demo.zip")
    parser.add_argument("--output-dir", required=True, type=Path, help="Destination directory for Canvas files")
    parser.add_argument("--combined", action="store_true", help="Also write a single combined ZIP")
    args = parser.parse_args()
    try:
        paths = export_deliverables(args.demo, args.output_dir, combined=args.combined)
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        parser.exit(1, f"Export failed: {exc}\n")
    for p in paths:
        digest = hashlib.sha256(p.read_bytes()).hexdigest()
        print(f"{digest}  {p.stat().st_size:>10d}  {p}")


if __name__ == "__main__":
    main()
