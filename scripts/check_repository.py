"""Offline hygiene checks for the project repository; never reads untracked secrets."""

from __future__ import annotations

import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
from urllib.parse import unquote, urlsplit


ROOT = Path(__file__).resolve().parents[1]
REQUIRED = (
    "README.md",
    "requirements.txt",
    "config/experiment.example.json",
    "config/part3_protocol.json",
    "config/references.json",
    "config/requirements-anomalydino.txt",
    "data/README.md",
    "results_part1/README.md",
    "docs/README.md",
    "docs/architecture.md",
    "docs/contracts.md",
    "docs/reproduction_setup.md",
    "docs/reproduce.md",
    "docs/part1_baseline.md",
    "docs/part1b_patchcore.md",
    "docs/part2_anomalydino.md",
    "docs/part2_geometry_check.md",
    "docs/part3_selective.md",
    "docs/experiment_audit.md",
    "anomaly_demo/README.txt",
    "report/main.pdf",
    "report/README.md",
    "submission/README.md",
    "submission/build.py",
)
TEXT_SUFFIXES = {".md", ".json", ".yml", ".yaml", ".py", ".txt", ".html", ".tex"}
ENGLISH_ONLY_SUFFIXES = {".md", ".txt", ".html", ".tex", ".yml", ".yaml", ".json"}
CJK_PATTERN = re.compile(r"[\u4e00-\u9fff]")
SECRET_NAME = re.compile(r"^(?:api_key.*\.txt|credentials.*\.json|.*\.(?:pem|key))$", re.I)
SECRET_VALUE = re.compile(
    r"(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}|sk-[A-Za-z0-9_-]{24,})"
)
MARKDOWN_LINK = re.compile(r"!?\[[^\]\n]*\]\((<[^>]+>|[^\s)]+)(?:\s+\"[^\"]*\")?\)")
NON_COMMITTED_DIRS = {
    "data",
    "runs",
    "artifacts",
    "output",
    "results_part1",
    "results_part1b",
    "results_part2",
    "results_part3",
    "results_report",
    "results_demo",
    "third_party",
}


def main() -> int:
    result = subprocess.run(
        ["git", "ls-files", "-z"], cwd=ROOT, check=True, capture_output=True
    )
    tracked = [name for name in result.stdout.decode("utf-8").split("\0") if name]
    failures: list[str] = []
    if not tracked:
        failures.append("No indexed files; stage the intended repository files first.")
    for name in REQUIRED:
        if name not in tracked or not (ROOT / name).is_file():
            failures.append(f"Required file missing from index or working tree: {name}")

    for name in tracked:
        path = ROOT / name
        parts = PurePosixPath(name).parts
        basename = path.name
        forbidden = (
            SECRET_NAME.fullmatch(basename)
            or (basename.startswith(".env") and basename != ".env.example")
            or "secrets" in parts
            or (parts[0] in NON_COMMITTED_DIRS and name != f"{parts[0]}/README.md")
        )
        if forbidden:
            failures.append(f"Forbidden tracked file: {name}")
            continue
        if not path.is_file():
            failures.append(f"Tracked file missing: {name}")
            continue
        if path.stat().st_size > 1_000_000:
            failures.append(f"File exceeds repository 1 MB limit: {name}")
            continue
        suffix = path.suffix.lower()
        if suffix not in TEXT_SUFFIXES:
            continue
        try:
            content = path.read_text(encoding="utf-8-sig")
        except UnicodeError:
            failures.append(f"Text is not UTF-8: {name}")
            continue
        if SECRET_VALUE.search(content):
            failures.append(f"Credential-like value detected (content withheld): {name}")
        if suffix in ENGLISH_ONLY_SUFFIXES and CJK_PATTERN.search(content):
            failures.append(f"Unexpected CJK characters in English-only file: {name}")
        if suffix == ".json":
            try:
                json.loads(content)
            except json.JSONDecodeError:
                failures.append(f"Invalid JSON: {name}")
        if suffix != ".md":
            continue
        prose = re.sub(r"```[^\n]*\n.*?```", "", content, flags=re.S)
        for match in MARKDOWN_LINK.finditer(prose):
            target = match.group(1).strip("<>")
            parsed = urlsplit(target)
            if parsed.scheme or parsed.netloc or not parsed.path:
                continue
            resolved = (path.parent / unquote(parsed.path)).resolve()
            if not resolved.is_relative_to(ROOT):
                failures.append(f"Local link leaves repository: {name} -> {target}")
            elif not resolved.exists():
                failures.append(f"Broken local link: {name} -> {target}")

    if failures:
        for failure in failures:
            print(f"ERROR: {failure}")
        return 1
    print(
        f"PASS: {len(tracked)} tracked files; required docs, English-only text, JSON, local links, size limits, and file hygiene checked."
    )
    print("No API requests, downloads, training, or untracked-file reads were performed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
