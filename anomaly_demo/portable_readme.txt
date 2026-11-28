VisA · Windows x64 离线推理版

版本 2026.11.28.1。先选择类别，可选择本类的正常或缺陷样例，也可上传自己的 JPEG/PNG。Automatic 是未送审，不保证正确；Review 是建议人工检查，不代表已经纠正。单图使用固定 4-shot / seed 0；离线整批的 15% 预算和 7.94% 漏放率不能用于单图演示。热图颜色只在当前图片内缩放，不直接跨图比较。candle/good/0674.JPG 是真正常图触发复检；candle/bad/058.JPG 是判 OK 且未送审的真实漏检。

在 Windows 10/11 64 位电脑上先完整解压到一个可写的短目录（如 C:\VisADemo），双击 Start-VisA.cmd。浏览器在接收方自己的电脑上打开，不访问发送方电脑。保持控制台开启，关闭控制台结束服务。首次检测某类别会生成特征缓存，需要额外磁盘空间。支持六个 VisA 类别，手动选类后上传 JPEG 或 PNG。

包内自带 CPython、CPU PyTorch、DINOv2 权重、项目源码和所需 VisA 样本，不需另外安装 Python、Git 或 CUDA。每个类别只使用冻结清单中指定的 4 张正常参考图打分；其余提供的正常样本用于既有清单校验和 20 张图的阈值校准。CPU、4-shot、seed 0。网页“Automatic”表示不送审，不能理解为一定判对。上传图像仅在本机处理，缓存位于 results_demo/demo_cache，可在退出后清除。此版不面向 macOS、手机或 ARM。

来源：Amazon VisA（Zou 等，ECCV 2022），图像按 CC BY 4.0 提供，许可见 LICENSE-VisA.txt。AnomalyDINO（dammsi/AnomalyDINO）、DINOv2（facebookresearch/dinov2）固定源码与许可证在 third_party，原始预训练权重来自 Meta；其余组件的软件包版本见 runtime-packages.json，对应许可在 runtime/Lib/site-packages 的 dist-info 目录。仅含演示所需样本，非完整数据集。
