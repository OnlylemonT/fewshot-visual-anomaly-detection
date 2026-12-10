# AIAA 3201 · Project 2 提交文件

**Yin Ming · Liu Jingyao**

报告采用 CVPR 格式，正文 8 页、参考文献 1 页。课程演示包包含真实演示视频 `inspection_demo.mp4`、14 张截图和验收记录。打开视频即可查看输入产品图像、异常分数、OK/NG 判断和像素热图。

| 交付物 | 获取或查看 |
| --- | --- |
| 完整课程提交包 | [下载合并 ZIP（7.6 MiB）](AIAA3201_Project2_Yin_Ming_Liu_Jingyao.zip?raw=true) |
| 署名报告 PDF | [仓库内报告](../report/main.pdf) |
| 课程演示包 | [下载 anomaly_demo.zip](https://github.com/OnlylemonT/fewshot-visual-anomaly-detection/releases/download/demo-win-2026.11.28.2/anomaly_demo.zip) |
| 现场运行演示（可选） | [Windows x64 离线运行包](https://github.com/OnlylemonT/fewshot-visual-anomaly-detection/releases/download/demo-win-2026.11.28.2/VisA-Live-Windows-x64.zip) |
| 源码与复现 | [项目首页](../README.md) · [安装与复现命令](../docs/reproduction_setup.md) |

## Canvas 上传

- **允许分别上传时**，将报告另存为 `Few-Shot-Anomaly-Detection_Yin-Ming_Liu-Jingyao.pdf`，再上传原名 `anomaly_demo.zip`。两份文件都可通过上表取得。
- **入口要求一个压缩包时**，上传 `AIAA3201_Project2_Yin_Ming_Liu_Jingyao.zip`。该包根目录只有上述署名 PDF 和完整的 `anomaly_demo.zip`。提交入口与截止时间以课程通知为准。

## 重建合并包

从本页下载课程演示包，放到仓库根目录。随后从仓库根目录用 Python 3 执行下列命令，打包只使用标准库。

```sh
python submission/build.py --demo ./anomaly_demo.zip --output-dir ./output
```

脚本读取仓库中的 `report/main.pdf`，核对两项输入的 SHA-256，检查演示包与生成包的 ZIP 完整性，并按固定文件名、顺序和时间写入。生成物位于 `output/AIAA3201_Project2_Yin_Ming_Liu_Jingyao.zip`。

| 文件 | 字节数 | SHA-256 |
| --- | ---: | --- |
| `Few-Shot-Anomaly-Detection_Yin-Ming_Liu-Jingyao.pdf` | 870,803 | `388eb5395b7429925b3deb459d093080668c22f6f3766d6ba937798f1280dec4` |
| `anomaly_demo.zip` | 7,054,823 | `165c277df854a427e2f3035d2a6c773d78e16b816fdb42e674324608d844d948` |
| `AIAA3201_Project2_Yin_Ming_Liu_Jingyao.zip` | 7,925,934 | `a5b122f6a4e36a76631278f736da5c18379c7ccbb5ff4b6786ba2e8685ee5e0b` |
