VisA 工业缺陷单图演示

直接观看
打开课程包中的 inspection_demo.mp4，或解压 Windows 离线包双击 Start-VisA.cmd。视频和截图均为真实浏览器操作。

现场演示
选择对应的 VisA 类别，选择 JPEG/PNG 后点击 Inspect upload；也可在 Examples 里选有真值说明的示例，点击 Inspect example。六类均有正常、缺陷测试图。首次使用某类别会计算参考库与阈值。缩放至 448 × 448；热图颜色不直接跨图比较。分数严格高于该类阈值判 NG。

本次固定为 4-shot / seed 0，正常参考每张做八个角度增强。阈值取同一类别另 20 张正常图得分的 95 分位。Single-image review 使用 PR #24 的单图距离规则。Review 表示建议人工看图，Automatic 表示沿用模型判断。课程报告的 15% 复检预算适用于离线整批实验。

Review 不代表已纠错，Automatic 不保证正确。7.94% 不是 demo 的单图漏放率。正常蜡烛 good/0674.JPG 被送审不能算挽救漏检，bad/058.JPG 是实际未送审漏检。

重新打包（维护者；使用者无需此步骤）
Windows x64 标准 CPython 3.12.14 完整发行目录，安装 windows.lock 中固定的 CPU 依赖；使用 python -m pip install -r anomaly_demo/windows.lock（CPU 版 torch/torchvision，版本须与锁一致）。将官方 AnomalyDINO 和 dinov2 克隆放至 third_party 对应目录，使用 docs/reproduction_setup.md 与 scripts/prepare_part2_backbone.ps1 记录的固定提交和官方权重。工作树应在所发源码提交上。
设置 VISA_REFERENCES 为仓库内 config/references.json 的绝对路径，VISA_WEIGHTS 为官方 ViT-S/14 权重路径。PROJECT 为含 data/VisA_pytorch/1cls 和 data/LICENSE-DATASET 的数据根目录，OUT 为仓库外的新目录：
  python -m anomaly_demo.build_share PROJECT OUT live
  Get-FileHash OUT/VisA-Live-Windows-x64.zip -Algorithm SHA256
包内 version.json 记载源提交、权重、清单，upstream.json 记载上游提交与 Python 源文件哈希，runtime-packages.json 应与 windows.lock 一致。运行包、视频和验收原始输出只作为 Release 附件，不提交 Git。

换电脑启动
1. 克隆含本说明的课程项目版本，进入仓库根目录。Windows 离线运行包用户可直接双击 Start-VisA.cmd。
2. 按项目 README 配置 Part 2 的 AnomalyDINO Python 环境、两个固定版本的第三方克隆、官方 DINOv2 ViT-S/14 权重及 VisA 六类官方 1cls 数据。仓库内 config/references.json 已附正式六类清单（SHA-256 5918de6acb0f0d4849512ce2ce4e0ab46abf72e89804cdbf75321ab377563d53）。
3. 在仓库根目录运行下列命令，将占位路径换成本机的文件位置。
   python -m anomaly_demo.app --weights "PATH/TO/dinov2_vits14_pretrain.pth" --references config/references.json --data "PATH/TO/VisA_pytorch/1cls" --open
4. 浏览器打开 http://127.0.0.1:8765/ 。Ctrl+C 可结束服务。缓存默认在 results_demo/demo_cache，包含上传图片的特征。网页通过本机回环地址提供服务。

来源
测试图像来自 Amazon VisA，Zou et al., SPot-the-Difference, ECCV 2022，CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/)。图像在本演示中缩放并叠加模型热图。案例的 test/good 或 test/bad 真值仅供讲解。方法与引用见课程仓库的 Part 2 / Part 3 报告。
