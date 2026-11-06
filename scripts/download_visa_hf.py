"""Download the six required VisA categories from the hf-mirror mirror.

The official S3 endpoint is very slow from some networks, so this mirrors the
raw dataset through hf-mirror.com (a Hugging Face mirror). Only the six
categories required by the assignment plus the split CSV are downloaded.

Usage:
    python scripts/download_visa_hf.py
"""

from __future__ import annotations

import os

from huggingface_hub import snapshot_download

REPO_ID = "imaadd05/visa-anomaly-detection"
REQUIRED_CATEGORIES = ["candle", "capsules", "cashew", "chewinggum", "fryum", "pipe_fryum"]


def main() -> None:
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    proj = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    local_dir = os.path.join(proj, "data", "VisA")

    allow_patterns = []
    for cat in REQUIRED_CATEGORIES:
        allow_patterns.append(f"{cat}/**")
    allow_patterns += ["split_csv/**", "README.md", "LICENSE-DATASET"]

    snapshot_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        local_dir=local_dir,
        allow_patterns=allow_patterns,
        max_workers=12,
    )
    print(f"Downloaded to {local_dir}")


if __name__ == "__main__":
    main()

