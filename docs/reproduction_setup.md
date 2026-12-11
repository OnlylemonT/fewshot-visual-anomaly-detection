# Environment Setup & Pinned Weights

Run all commands from the repository root. The required experiments use **Python 3.11**, **PyTorch 2.7.1**, **torchvision 0.22.1**, and **CPU FAISS 1.7.4**. Both CPU and CUDA modes run exact nearest-neighbor retrieval on CPU FAISS; CUDA accelerates DINOv2 feature extraction. Exact package versions are pinned in [config/requirements-anomalydino.txt](../config/requirements-anomalydino.txt).

## Pinned Upstream Versions & Model Weights

| Component | Version / SHA-256 |
| --- | --- |
| [AnomalyDINO](https://github.com/dammsi/AnomalyDINO) | `b9d1c2648e3a5247437d4d953d907a8f3d994457` |
| [DINOv2](https://github.com/facebookresearch/dinov2) | `7764ea0f912e53c92e82eb78a2a1631e92725fc8` |
| DINOv2 ViT-S/14 weights (`dinov2_vits14_pretrain.pth`) | `b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9` |
| Optional [AnomalyCLIP](https://github.com/zqhang/AnomalyCLIP) (not evaluated in final tables) | `3911738c0867544f545a076ad78f3f11d9ecbfdf` |

No VisA backbone fine-tuning is performed.

## Option 1: Windows Setup with Conda (CPU or CUDA 11.8)

By default, environments, weights, and feature caches are stored under the ignored directory `third_party/fewshot-runtime`. Set `$env:FEWSHOT_RUNTIME_ROOT` beforehand to use another writable absolute path.

```powershell
# Use 'cpu' for CPU-only or 'cuda' for NVIDIA CUDA 11.8 wheels
$device = 'cpu'
.\scripts\setup_reproduction_envs.ps1 -Device $device
.\scripts\prepare_part2_backbone.ps1

$runtime = if ($env:FEWSHOT_RUNTIME_ROOT) { $env:FEWSHOT_RUNTIME_ROOT } else { (Resolve-Path 'third_party/fewshot-runtime').Path }
conda activate (Join-Path $runtime "anomalydino-$device")
python scripts/check_reproduction_env.py anomalydino --device $device
```

## Option 2: Windows CPU Setup with Standard `venv` (CPython 3.11 x64)

```powershell
if (-not $env:FEWSHOT_RUNTIME_ROOT) { $env:FEWSHOT_RUNTIME_ROOT = Join-Path $PWD 'third_party/fewshot-runtime' }
$venv = Join-Path $env:FEWSHOT_RUNTIME_ROOT 'anomalydino-venv'
py -3.11 -m venv $venv
& (Join-Path $venv 'Scripts/Activate.ps1')
$env:MPLCONFIGDIR = Join-Path $env:FEWSHOT_RUNTIME_ROOT 'matplotlib'
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu -c config/requirements-anomalydino.txt
python -m pip install -r config/requirements-anomalydino.txt
git clone https://github.com/dammsi/AnomalyDINO.git third_party/AnomalyDINO
git -C third_party/AnomalyDINO checkout --detach b9d1c2648e3a5247437d4d953d907a8f3d994457
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/prepare_part2_backbone.ps1
python scripts/check_reproduction_env.py anomalydino --device cpu
```

## Option 3: Linux CPU Setup

```bash
export FEWSHOT_RUNTIME_ROOT="${FEWSHOT_RUNTIME_ROOT:-$PWD/third_party/fewshot-runtime}"
python3.11 -m venv "$FEWSHOT_RUNTIME_ROOT/anomalydino-cpu"
source "$FEWSHOT_RUNTIME_ROOT/anomalydino-cpu/bin/activate"
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu -c config/requirements-anomalydino.txt
python -m pip install -r config/requirements-anomalydino.txt

git clone https://github.com/dammsi/AnomalyDINO.git third_party/AnomalyDINO
git -C third_party/AnomalyDINO checkout --detach b9d1c2648e3a5247437d4d953d907a8f3d994457
git clone https://github.com/facebookresearch/dinov2.git third_party/dinov2
git -C third_party/dinov2 checkout --detach 7764ea0f912e53c92e82eb78a2a1631e92725fc8
mkdir -p "$FEWSHOT_RUNTIME_ROOT/wheels"
weights="$FEWSHOT_RUNTIME_ROOT/wheels/dinov2_vits14_pretrain.pth"
curl -fL --retry 3 https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth -o "$weights"
printf '%s  %s\n' b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9 "$weights" | sha256sum -c
python scripts/check_reproduction_env.py anomalydino --device cpu
```

## Smoke Check After Dataset Preparation

After preparing VisA (`data/README.md`), verify the reference manifest and run a single-configuration check:

```bash
python scripts/generate_references.py
python scripts/validate_part2_protocol.py
python -m part2_anomalydino --device cpu --categories candle --shots 1 --seeds 0 --results-dir results_part2/smoke
```

Expected single-configuration reference check on `candle / 1-shot / seed 0` (reference `0023.JPG`, 200 test images): image AUROC `0.9140`, pixel AUROC `0.981627`. See [reproduce.md](reproduce.md) for the full 72-configuration evaluation commands.
