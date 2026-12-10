"""Offline checks for the project repository; never reads untracked secrets."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
import zipfile
from urllib.parse import unquote, urlsplit


ROOT = Path(__file__).resolve().parents[1]
SUBMISSION = "submission/AIAA3201_Project2_Yin_Ming_Liu_Jingyao.zip"
SUBMISSION_SHA256 = "a5b122f6a4e36a76631278f736da5c18379c7ccbb5ff4b6786ba2e8685ee5e0b"
REQUIRED = (
    "README.md", "CONTRIBUTING.md", "AGENTS.md",
    "docs/charter.md", "docs/architecture.md", "docs/contracts.md",
    "docs/roadmap.md", "docs/team.md", "docs/ai-usage.md",
    "docs/delivery.md", "docs/open-questions.md", "docs/project-board.md",
    "config/experiment.example.json",
    SUBMISSION, "submission/README.md", "submission/build.py", "report/main.pdf",
    "docs/README.md", "docs/reproduce.md", "docs/archive/README.md",
)
TEXT_SUFFIXES = {".md", ".json", ".yml", ".yaml", ".py", ".txt"}
SECRET_NAME = re.compile(r"^(?:api_key.*\.txt|credentials.*\.json|.*\.(?:pem|key))$", re.I)
SECRET_VALUE = re.compile(
    r"(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}|sk-[A-Za-z0-9_-]{24,})"
)
MARKDOWN_LINK = re.compile(r"!?\[[^\]\n]*\]\((<[^>]+>|[^\s)]+)(?:\s+\"[^\"]*\")?\)")
NON_COMMITTED_DIRS = {"data", "runs", "artifacts", "results_part1", "results_part1b", "results_part2", "results_part3", "third_party"}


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
            continue  # Do not read a credential file even if accidentally staged.
        if not path.is_file():
            failures.append(f"Tracked file missing: {name}")
            continue
        if name == SUBMISSION:
            if hashlib.sha256(path.read_bytes()).hexdigest() != SUBMISSION_SHA256:
                failures.append(f"Submission ZIP differs from the verified course package: {name}")
            else:
                with zipfile.ZipFile(path) as package:
                    report_file = "Few-Shot-Anomaly-Detection_Yin-Ming_Liu-Jingyao.pdf"
                    if package.read(report_file) != (ROOT / "report/main.pdf").read_bytes():
                        failures.append("Packaged report differs from report/main.pdf")
            continue
        if path.stat().st_size > 1_000_000:
            failures.append(f"File exceeds repository size limit: {name}")
            continue
        if path.suffix.lower() not in TEXT_SUFFIXES:
            continue
        try:
            content = path.read_text(encoding="utf-8-sig")
        except UnicodeError:
            failures.append(f"Text is not UTF-8: {name}")
            continue
        if SECRET_VALUE.search(content):
            failures.append(f"Credential-like value detected (content withheld): {name}")
        if path.suffix == ".json":
            try:
                json.loads(content)
            except json.JSONDecodeError:
                failures.append(f"Invalid JSON: {name}")
        if path.suffix != ".md":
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
    print(f"PASS: {len(tracked)} tracked files; required docs, JSON, local links and file hygiene checked.")
    print("No API requests, downloads, training, or untracked-file reads were performed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

