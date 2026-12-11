# Submission Deliverables & Checksums

**AIAA 3201 · Project 2 · Yin Ming and Liu Jingyao**

Final deliverables for Canvas submission (no raw code files are submitted to Canvas; source code is hosted in this public GitHub repository).

| Deliverable | Download / Location | Size (bytes) | SHA-256 |
| --- | --- | ---: | --- |
| Signed CVPR Report PDF (`Few-Shot-Anomaly-Detection_Yin-Ming_Liu-Jingyao.pdf`) | [report/main.pdf](../report/main.pdf) | 791,187 | `73e2ef9803332c2c47328057325c07feb2fd15a2ae7ef8209741a1145b457dac` |
| Course Demo Package (`anomaly_demo.zip`) | [GitHub Release `v1.0.1-submission`](https://github.com/OnlylemonT/fewshot-visual-anomaly-detection/releases/download/v1.0.1-submission/anomaly_demo.zip) | 9,797,377 | `0189cc9abf29d95eb9aa96b79e8f6109cce5194843820fa1d84d9004f72b87a9` |
| Standalone Windows x64 Live Demo (Optional) | [GitHub Release `v1.0-submission`](https://github.com/OnlylemonT/fewshot-visual-anomaly-detection/releases/download/v1.0-submission/VisA-Live-Windows-x64.zip) | 449,354,885 | `d5a0f8be09f04161c8bbb0466c925f738d3c3e3a9f1c40e875065a0da90232fe` |

## Canvas Upload Instructions

Upload the two required files separately to Canvas (do not upload raw source code):

1. `Few-Shot-Anomaly-Detection_Yin-Ming_Liu-Jingyao.pdf` (8 body pages + 1 reference page, CVPR format, with the public GitHub repository URL at the end of the abstract).
2. `anomaly_demo.zip` (multi-category browser recording `inspection_demo.mp4`, offline viewer `index.html`, English `README.txt`, 14 representative screenshots across all six VisA categories, and verification records).

## Local Verification & Export

Download `anomaly_demo.zip` from the `v1.0.1-submission` GitHub Release and run the standard-library verification/export script from the repository root:

```bash
python submission/build.py --demo ./anomaly_demo.zip --output-dir ./output
```

This verifies the SHA-256 digests of both `report/main.pdf` and `anomaly_demo.zip`, checks internal ZIP integrity, and writes the two Canvas-ready files into `output/`:

- `output/Few-Shot-Anomaly-Detection_Yin-Ming_Liu-Jingyao.pdf`
- `output/anomaly_demo.zip`

If Canvas accepts only one file, use the [combined submission ZIP](https://github.com/OnlylemonT/fewshot-visual-anomaly-detection/releases/download/v1.0.1-submission/AIAA3201_Project2_Yin_Ming_Liu_Jingyao.zip). To rebuild the same archive locally, add `--combined` to the command above.
