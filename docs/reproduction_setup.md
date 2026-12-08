# AnomalyDINO 复现环境

从仓库根目录运行以下命令。必做实验使用 Python 3.11、PyTorch 2.7.1、torchvision 0.22.1 和 CPU FAISS 1.7.4。CPU 模式可以完成推理和复检。CUDA 模式在兼容的 NVIDIA GPU 上运行骨干特征提取；两种模式均使用 CPU 检索。固定的 NumPy、SciPy、scikit-learn 和其他依赖见 [DINO 依赖](../config/requirements-anomalydino.txt)。

## Windows 安装

准备 64 位 Windows、Git、Conda、PowerShell，以及可访问 GitHub、PyTorch、PyPI 和权重服务器的网络。默认在本仓库忽略的 `third_party/fewshot-runtime` 下保存环境、权重和特征缓存。若需要更换目录，请先在同一终端设置 `$env:FEWSHOT_RUNTIME_ROOT` 为有写权限的绝对路径，例如 `$env:FEWSHOT_RUNTIME_ROOT = 'C:\ml\fewshot'`。数据与输出位置可通过对应命令的参数设置。

```powershell
# CPU；如使用 NVIDIA CUDA 11.8 轮子，将 cpu 改成 cuda
$device = 'cpu'
.\scripts\setup_reproduction_envs.ps1 -Device $device
.\scripts\prepare_part2_backbone.ps1

$runtime = if ($env:FEWSHOT_RUNTIME_ROOT) { $env:FEWSHOT_RUNTIME_ROOT } else { (Resolve-Path 'third_party/fewshot-runtime').Path }
conda activate (Join-Path $runtime "anomalydino-$device")
python scripts/check_reproduction_env.py anomalydino --device $device
```

脚本分别安装 CPU 或 cu118 轮子，使用不同的环境目录。检查包括合成张量运算、torchvision NMS、CPU FAISS 简单检索、上游模块导入和 `pip check`。GPU 模式还检查 CUDA 可用性。模型及数据的验收使用下方推理命令。

如需可选的 AnomalyCLIP 环境，可向配置脚本添加 `-IncludeAnomalyCLIP`。该环境独立使用 Python 3.10、PyTorch 2.0.0 与 torchvision 0.15.1，其他版本见 [CLIP 依赖](../config/requirements-anomalyclip.txt)。本项目的正式对照仅使用 AnomalyDINO。

## Windows CPU 使用 venv

已安装 64 位 CPython 3.11 的机器也可直接使用标准库 venv。下列 PowerShell 命令从仓库根目录执行。若已克隆上游代码，保留已有目录并用 `git -C third_party/AnomalyDINO rev-parse HEAD` 核对指定提交。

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

骨干准备脚本会克隆并固定 DINOv2、下载官方 ViT-S/14 权重并校验 SHA-256。终端限制激活脚本时，后续各处的 `python` 均可改为 `& (Join-Path $venv 'Scripts/python.exe')`。

## Linux CPU 手动安装

在仓库根目录使用 Python 3.11、Git 和 curl。以下命令供首次配置。已有上游检出时，直接核对其固定版本。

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

## 从环境检查到实测

先按 [数据说明](../data/README.md) 准备六类官方 `1cls` 数据和共同参考清单。新入口 `python -m part2_anomalydino` 为冻结的 Part 2 运行器指定当前工作环境内的权重和缓存；可显式传入 `--weights` 和 `--cache-dir`。单配置检查仍需要六类输入完整，以校验整套数据和参考清单。

```powershell
python scripts/generate_references.py
python -m part2_anomalydino --device cpu --categories candle --shots 1 --seeds 0 --results-dir results_part2/smoke
```

正式评价去掉类别、shot 和 seed 的限制。按设备选用 `--device cpu --results-dir results_part2/cpu` 或 `--device cuda:0 --results-dir results_part2/gpu`。待同一运行的全部 72 个配置完成并通过汇总与审计，再准备 Part 3。示例采用 CPU 的结果目录。

```powershell
python -m part2_anomalydino --device cpu --results-dir results_part2/cpu
python -m part2_anomalydino.summarize --results-dir results_part2/cpu
python scripts/audit_part2.py --results-dir results_part2/cpu
python -m part3_selective.prepare --data-root data/VisA_pytorch/1cls --part2-results results_part2/cpu --references results_part1/references.json --output results_part3
python -m part3_selective.run all --results-dir results_part3
python scripts/audit_part3.py --results-dir results_part3
python scripts/benchmark_part3.py --results-dir results_part3
```

Part 3 读取选定运行的 `run_manifest.json`，从该运行记载的缓存根路径和设备、模型、权重等身份字段计算实际子目录，并校验 `identity.json`。若转移了既有缓存，使用 `--feature-cache "<含 identity.json 的完整子目录>"`。旧版运行器及其正式结果的源文件哈希校验保留；历史命令中显式指定的路径仍可用于重放。

需要重新生成 Part 3 展示图表时，在独立的实验检出目录执行 `python scripts/report_part3.py --results-dir results_part3`。它读取该运行的两份审计及计时数据，写入 `docs/figures/part3`、`docs/tables/part3`、`docs/part3_report.md` 与 LaTeX 表。随仓库交付的图表保留在原提交。

## 版本与既有实验

| 组件 | 版本或哈希 |
| --- | --- |
| [AnomalyDINO](https://github.com/dammsi/AnomalyDINO) | `b9d1c2648e3a5247437d4d953d907a8f3d994457` |
| [DINOv2](https://github.com/facebookresearch/dinov2) | `7764ea0f912e53c92e82eb78a2a1631e92725fc8` |
| DINOv2 ViT-S/14 权重 | SHA-256 `b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9` |
| [可选 AnomalyCLIP](https://github.com/zqhang/AnomalyCLIP) | `3911738c0867544f545a076ad78f3f11d9ecbfdf` |

已有论文表格来自原实验机器，含独立的 CPU/GPU 运行、完整 72 配置审计和测时边界。[实验审计](experiment_audit_20261128.md) 与 [Part 2 报告](part2_report.md) 记录其证据。复现使用的骨干冻结，项目没有 VisA 训练阶段。CPU 和 GPU 的效率使用各自设备的实测值。

2026-12-08 在新建的 Windows CPython 3.11.17 CPU 环境验证了上游模块、CPU 张量与检索操作。在官方数据上运行 candle、1-shot、seed 0，参考图为 `0023.JPG`；100 张正常图和 100 张异常图的图像 AUROC 为 0.9140，像素 AUROC 为 0.981627。逐图 CSV 与全部 200 张 patch 图独立重算得到相同结果。这次单配置检查也验证了 Part 3 可从该运行记录的相对缓存路径读取真实特征。
