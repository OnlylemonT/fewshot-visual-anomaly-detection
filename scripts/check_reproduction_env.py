"""Check upstream imports and synthetic operations on the selected device."""

from __future__ import annotations

import argparse
import importlib
from importlib.metadata import version
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("anomalydino", "anomalyclip"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    name = {"anomalydino": "AnomalyDINO", "anomalyclip": "AnomalyCLIP"}[args.model]
    repo = ROOT / "third_party" / name
    sys.path.insert(0, str(repo))

    import numpy as np
    import torch
    import torchvision

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this interpreter")
    value = (torch.ones(2, device=args.device) + 1).cpu().tolist()
    assert value == [2.0, 2.0], value
    torchvision.ops.nms(
        torch.tensor([[0., 0., 1., 1.]], device=args.device),
        torch.tensor([1.], device=args.device), 0.5,
    )

    if args.model == "anomalydino":
        modules = ["src.backbones", "src.detection", "src.post_eval", "src.visualize", "yaml", "pandas"]
        import faiss

        vectors = np.array([[0., 0.], [1., 1.]], dtype=np.float32)
        index = faiss.IndexFlatL2(2)
        index.add(vectors)
        distances, neighbors = index.search(vectors[:1], 1)
        assert distances[0, 0] == 0 and neighbors[0, 0] == 0
    else:
        modules = ["AnomalyCLIP_lib", "prompt_ensemble", "dataset", "loss", "metrics", "visualization",
                   "timm", "torchsummary", "dash.dash_table", "seaborn", "tabulate"]
    for module in modules:
        importlib.import_module(module)
    subprocess.run([sys.executable, "-m", "pip", "check"], check=True)
    commit = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    print(json.dumps({
        "model": name, "python": sys.version.split()[0], "executable": sys.executable,
        "torch": torch.__version__, "torchvision": torchvision.__version__,
        "numpy": np.__version__, "scipy": version("scipy"),
        "faiss_cpu": version("faiss-cpu") if args.model == "anomalydino" else None,
        "device": args.device, "cuda_runtime": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if args.device == "cuda" else None,
        "commit": commit, "imports": modules, "status": "PASS",
        "scope": "imports, synthetic tensor/torchvision operations, pip check; no model inference",
    }, indent=2))


if __name__ == "__main__":
    main()
