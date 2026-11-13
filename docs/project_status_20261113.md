# 项目进度与 Part 1/Part 2 交接（2026-11-13）

## 结论

目前已经完成复现代码和环境的接线，但 **Part 2 正式结果尚未完成**。VisA 数据已经下载、校验并整理，确定性 `results_part1/references.json` 已生成并通过校验；本会话中的 GPU 驱动仍暂时不可用（两个 Python 环境均报告 `torch.cuda.is_available() == False`）。我没有用 DINO 默认参考图、CPU 冒充 GPU 结果或测试标签选择阈值。

VisA 官方 S3 归档已按带 `Content-Range` 校验的 4 MiB 分块下载，归档 SHA-256 为 `2eb8690c803ab37de0324772964100169ec8ba1fa3f7e94291c9ca673f40f362`，已整理到 `data/VisA_pytorch/1cls`。数据和结果只保留本地。

## 当前已完成

### 环境和代码

- `third_party/AnomalyDINO` 固定在 `b9d1c2648e3a5247437d4d953d907a8f3d994457`。
- DINO 环境在 `D:\SteamLibrary\fewshot-envs\anomalydino`，CUDA PyTorch 2.7.1+cu118、Python 3.11、FAISS CPU 1.7.4。
- Part 2 运行器位于 `part2_anomalydino/runner.py`，协议校验位于 `part2_anomalydino/protocol.py`。
- 运行器只接受契约中的六类、1/2/4/8-shot、seed 0/1/2；强制读取 `results_part1/references.json`。
- 它对参考图使用官方 agnostic 旋转增强，对测试图使用官方 DINOv2 PCA 前景处理；输入为 448×448 BICUBIC；FAISS 在 CPU 上检索。
- 输出每个配置的 `file,label,score,threshold,pred,error` CSV，并保存 JSON 指标、参考文件、阈值、图像 AUROC/AP、像素 AUROC、记忆库 patch 数、平均推理时间和峰值显存。
- `scripts/generate_references.py` 已生成 6×4×3 的共享清单，`scripts/validate_part2_protocol.py` 已 PASS。

### Part 1 交接

队友必须把自己的 `results_part1/references.json` 放到本地，或在数据准备完成后运行：

```powershell
python scripts/generate_references.py
python scripts/validate_part2_protocol.py
```

第二条命令会逐类逐 shot/seed 比对文件名、校准图排除情况和数据文件存在性。失败时 Part 2 会停止，不会悄悄改采样。若队友的 Part 1 结果使用了不同清单，应先共同确认并重跑受影响配置。

GPU 恢复后，队友在项目根目录运行完整 Part 2：

```powershell
conda activate D:\SteamLibrary\fewshot-envs\anomalydino
$env:TORCH_HOME = 'D:\SteamLibrary\fewshot-envs\torch_cache'
python -m part2_anomalydino.runner --device cuda:0 --data-root data/VisA_pytorch/1cls --references results_part1/references.json --results-dir results_part2
python -m part2_anomalydino.summarize --results-dir results_part2
```

正式运行前先确认 `python -c "import torch; print(torch.cuda.is_available())"` 为 `True`；若为 `False`，运行器会在模型加载前停止。

### 角色交接

| 工作 | 当前主责 | 交接条件 |
| --- | --- | --- |
| Part 1 参考/校准/结果 | 队友（原主责 A） | 交付 `references.json`、summary 和代表 CSV |
| Part 2 DINO 运行 | 本任务侧已完成代码接线，正式矩阵需 GPU | 队友环境确认后按同一清单跑 #6/#7 |
| Part 3 改进、消融、效率 | 队友 | 基于 Part 2 原始结果，保留未改动 DINO 对照 |
| Wild 采集与 mask | 我 | 按 `docs/wild_采集清单.md` 命名、记录和存放 |
| CVPR 报告 | 我主笔，队友供表格 | Part 2/3 结果、消融与效率表交付后合并 |

## 仍需共同确认老师的事项

Issue #1 和 #3 仍是 open，不能自行假设：截止日期与提交形式、AnomalyCLIP 是否必做、校准图是否计入 shot。当前 PDF 的文字是 VisA 六类唯一必做，AnomalyCLIP 与 AP/AUPRO 为可选；如果老师口头要求不同，应把确认结果写回 Issue 和 `docs/contracts.md` 后再冻结正式矩阵。

## Wild mask 交接

我负责拍摄日常物体数据。异常图片命名为 `{物体}_{缺陷类型}_{序号}.jpg`，mask 使用同一主名的 `.png`，图像和 mask 同尺寸；记录缺陷类型、光照、视角、背景和设备。若队友协助标注，直接在相同相对目录生成同名 PNG，不把原始图像或 mask 提交 Git。

## 完成标准

Part 2 只有在六类 × 4 shot × 3 seed 的 72 个配置均有原始 CSV/JSON、统一指标和效率记录，且与 Part 1 使用同一参考清单后，才能称为完成。当前状态是“代码和环境完成、正式数据与 GPU 阻塞、结果未完成”。
