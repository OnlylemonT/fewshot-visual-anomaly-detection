# AnomalyDINO / AnomalyCLIP 复现环境

返回[项目说明](../README.md)。本次任务关联 [Issue #16](https://github.com/OnlylemonT/fewshot-visual-anomaly-detection/issues/16)。
配置日期：2026-11-12；范围仅为官方代码克隆、依赖安装与环境检查。

**2026-11-13 补充**：本页下方 CUDA PASS 是配置当天的历史检查。当前会话受限进程及用户
普通 PowerShell 起初无法访问显卡；提升权限只读检查后，RTX 4060 状态正常，CUDA
实际运算再次通过。Part 2 的 CPU 与 GPU 运行分目录保存；不要把环境检查
当作 GPU 模型评价。实际骨干加载、准确性结果及效率口径见
[项目进度](project_status_20261113.md)。`general` 未改动。

## 1. 课程依据与边界

已阅读当前本地课程 PDF 全部 5 页，核对第 5.2、6.1、6.2 节：必做复现为
AnomalyDINO，AnomalyCLIP 是可选扩展；本次按用户要求同时准备两个方法。
当前 PDF 要求 VisA 官方 `1cls` 六类，像素 AUROC 必做，AP/AUPRO 可选。
本地 2026-11-09 可行性核查中关于 MVTec/Wild 必做、像素 AP/AUPRO 必做的描述
与当前 PDF 不符，不能继续用作本次需求依据。

本次不加载模型、不下载骨干权重、不训练、不推理、不评价。官方 AnomalyCLIP 仓库
自带的提示检查点随 Git 克隆保留在本地，未加载。未修改官方源代码、算法或
[接口契约](contracts.md)。环境检查通过不等于复现完成。

后续 AnomalyDINO 必须使用 `dinov2_vits14`、448、agnostic、1/2/4/8-shot、seed
0/1/2，并复用 `results_part1/references.json`。当前历史参考清单尚未恢复，不能
用官方默认采样静默替代；正式运行前还要接入六类筛选与参考/校准排除。
逐图 CSV 继续使用 `file,label,score,threshold,pred,error`，测试标签只用于评价。

## 2. 官方代码与版本

| 方法 | 本地目录（Git 忽略） | 官方仓库 | 固定提交 |
| --- | --- | --- | --- |
| AnomalyDINO | `third_party/AnomalyDINO` | [dammsi/AnomalyDINO](https://github.com/dammsi/AnomalyDINO) | `b9d1c2648e3a5247437d4d953d907a8f3d994457` |
| AnomalyCLIP | `third_party/AnomalyCLIP` | [zqhang/AnomalyCLIP](https://github.com/zqhang/AnomalyCLIP) | `3911738c0867544f545a076ad78f3f11d9ecbfdf` |

AnomalyCLIP 的 VisA 评价提示检查点为
`checkpoints/9_12_4_multiscale_visa/epoch_15.pth`；根据官方 README，这是用 MVTec AD
辅助训练、用于其他数据集评价的版本。官方 `test.sh` 中 VisA 段也指向此目录，
不能使用为 MVTec 评价准备的另一组检查点。文件 SHA-256：

```text
415c5dcb52668b8c33fb9c1a351c686d632b919df5b384d63fa9ce7a2338ced4
```

该文件是提示参数检查点，不是完整 CLIP 骨干权重。未来首次模型加载仍需获取骨干权重，
本次未做这一步。克隆时上游两份仅大小写不同的旧 `.pyc` 文件触发 Windows 警告；
冲突涉及 Python 3.8 缓存，不涉及源代码。

## 3. 为什么没有直接安装到 general

实测 `general` 是 Python 3.11.16、PyTorch 2.7.1+cu118、torchvision 0.22.1+cu118、
NumPy 2.4.6，CUDA 可用，显卡为 RTX 4060 Laptop（8188 MiB），驱动 555.97。
它同时装有多种其他项目依赖。

- AnomalyDINO 官方要求 `numpy==1.26`，直接安装会降级共享环境的 NumPy。
- AnomalyCLIP 官方固定 PyTorch 2.0.0、torchvision 0.15.1、SciPy 1.9.1；这组依赖
  使用 Python 3.10 更合适，不能直接套到当前 Python 3.11 的 `general`。
- 两模型独立环境也避免 SciPy 1.9.1 的 NumPy `<1.25` 限制与 DINO 的 NumPy 1.26 冲突。

因此保留 `general`，在 D 盘新建环境。D 盘根目录对当前账号只读；选用实测可写的
`D:\SteamLibrary\fewshot-envs` 独立目录，只存放本任务文件。

| 项目 | AnomalyDINO | AnomalyCLIP |
| --- | --- | --- |
| 环境 | `D:\SteamLibrary\fewshot-envs\anomalydino` | `D:\SteamLibrary\fewshot-envs\anomalyclip` |
| Python 实测版本 | 3.11.18 | 3.10.22 |
| PyTorch / torchvision | 2.7.1+cu118 / 0.22.1+cu118 | 2.0.0+cu118 / 0.15.1+cu118 |
| NumPy / SciPy | 1.26.0 / 1.11.4 | 1.24.4 / 1.9.1 |
| 检索 | faiss-cpu 1.7.4 | 不需要 FAISS |
| 依赖入口 | [DINO 固定依赖](../config/requirements-anomalydino.txt) | [CLIP 固定依赖](../config/requirements-anomalyclip.txt) |

DINO 官方没有固定 PyTorch 版本，因此沿用 `general` 中已验证的 CUDA 版本组合；
CPU FAISS 是官方支持的选项，未来运行需加 `--faiss_on_cpu`，GPU 仍负责特征提取。
AnomalyCLIP 保留官方列出的版本，并补齐遗漏的 `ftfy`、`regex`、`tabulate`、`thop`、
OpenCV 等实际导入依赖。其代码使用 `pkg_resources`，故固定 setuptools 69.5.1。

初次检查发现 faiss-cpu 1.8.0.post1 的 `libomp140.x86_64.dll` 与 PyTorch 的
`libiomp5md.dll` 同时初始化会导致进程退出；换成 1.7.4 后检查通过。没有设置
`KMP_DUPLICATE_LIB_OK`，也没有删除或替换 DLL 来掩盖问题。

## 4. 配置与使用

从项目根目录执行下列脚本只安装环境并检查可用性；脚本不会调用官方训练或评价入口。
支持用 `-EnvRoot 'D:\其他可写目录\fewshot-envs'` 指定其他 D 盘位置。

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/setup_reproduction_envs.ps1
```

[配置脚本](../scripts/setup_reproduction_envs.ps1) 将 Conda 包缓存、pip 缓存与安装临时文件
放在同一 D 盘根目录的 `conda_pkgs`、`pip_cache`、`tmp` 子目录；通过环境变量为
后续 DINOv2/Hub 下载设置 `TORCH_HOME`、`HF_HOME`、`XDG_CACHE_HOME`，同样位于 D 盘。
已有第三方克隆若提交不同，脚本会停止以便检查，不覆盖已有代码。

注意：此版 AnomalyCLIP 的 `model_load.py` 实际默认下载路径写死为作者的 Linux
`/remote-home/.../.cache/clip`，不会读取上述环境变量。后续实现评价适配时，必须向
`AnomalyCLIP_lib.load` 显式传入 `download_root`（如
`D:\SteamLibrary\fewshot-envs\clip_cache`）；本次保留官方源码，未执行这段加载。

日常在项目根目录激活所需环境：

```powershell
conda activate D:\SteamLibrary\fewshot-envs\anomalydino
python scripts/check_reproduction_env.py anomalydino

conda activate D:\SteamLibrary\fewshot-envs\anomalyclip
python scripts/check_reproduction_env.py anomalyclip
```

配置脚本使用前需能调用 `conda`、`git`，并能联网访问 GitHub、Conda、PyPI 和
PyTorch cu118 下载源。不会自动安装 GPU 驱动。

## 5. 验证记录

两个环境均通过检查：

| 检查 | AnomalyDINO | AnomalyCLIP |
| --- | --- | --- |
| 官方模块及实际依赖导入 | PASS | PASS |
| CUDA 11.8 合成张量运算 | PASS | PASS |
| torchvision CUDA NMS | PASS | PASS |
| CPU FAISS 合成检索 | PASS | 不适用 |
| `pip check` | 无损坏依赖 | 无损坏依赖 |

检查设备为同一块 RTX 4060 Laptop。PyTorch 安装包通过官方索引提供的 SHA-256
校验后安装；未改动 `general`。仓库文档/配置另执行
`python scripts/check_repository.py`；此检查仅为仓库卫生检查，不是 ML 评价。
完整配置脚本随后在这两个已安装环境上重复执行成功（退出码 0），两次环境检查均 PASS。

检查程序仅做官方模块导入、合成 CUDA 张量运算、torchvision CUDA NMS、DINO 的
CPU FAISS 合成向量检索及 `pip check`。不实例化模型，不读取数据集或检查点。
依赖快照与检查日志留在被忽略的 `third_party/`，第三方代码、检查点、原始课程 PDF、
数据与环境均不上传 GitHub。
