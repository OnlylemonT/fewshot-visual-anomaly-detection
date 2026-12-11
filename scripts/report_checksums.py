"""Hash report artifacts consistently across Git checkouts."""
import hashlib
from pathlib import Path


HASH_CONVENTION = "SHA-256 over LF-normalized .tex/.csv/.py files and raw binary files. Frozen input hashes use original bytes."


def report_sha256(path: Path) -> str:
    data = path.read_bytes()
    if path.suffix.lower() in {".tex", ".csv", ".py"}:
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()
