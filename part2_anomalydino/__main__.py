"""Portable CLI for the frozen, source-hashed Part 2 runner."""
import os
from pathlib import Path
import sys

from .runner import main


if __name__ == "__main__":
    project = Path(__file__).resolve().parents[1]
    runtime = Path(os.environ.get("FEWSHOT_RUNTIME_ROOT") or project / "third_party/fewshot-runtime").resolve()
    # argparse honors the last value, so explicit user paths take precedence.
    sys.argv[1:1] = [
        "--weights", str(runtime / "wheels/dinov2_vits14_pretrain.pth"),
        "--cache-dir", str(runtime / "part2_feature_cache"),
    ]
    main()
