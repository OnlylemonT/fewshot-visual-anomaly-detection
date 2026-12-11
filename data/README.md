# Dataset Preparation (VisA)

This directory stores the local VisA archive and the prepared six-category `1cls` split. Raw dataset files are **not committed to Git**.

Expected archive SHA-256 (`VisA_20220922.tar`):
`2eb8690c803ab37de0324772964100169ec8ba1fa3f7e94291c9ca673f40f362`

## Download and Prepare

Download `VisA_20220922.tar` from the official [Amazon VisA release](https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar) (or an accessible mirror such as ModelScope / Hugging Face), extract it into `data/`, and run the preparation script:

```bash
# Official S3 archive
curl -fL -o data/VisA_20220922.tar \
  "https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar"

# Optional mirror (ModelScope)
# curl -fL -o data/VisA_20220922.tar \
#   "https://modelscope.cn/datasets/zxgtwy/VisA_20220922.tar/resolve/master/VisA_20220922.tar"

tar -xf data/VisA_20220922.tar -C data
python scripts/prepare_data_6cls.py
```

The archive contains all 12 VisA categories. `scripts/prepare_data_6cls.py` follows the official `split_csv/1cls.csv` split and populates the six required categories (`candle`, `capsules`, `cashew`, `chewinggum`, `fryum`, `pipe_fryum`) under:

```text
data/VisA_pytorch/1cls/<category>/{train,test,ground_truth}
```

Dataset license: Amazon VisA (Zou et al., *SPot-the-Difference*, ECCV 2022), CC BY 4.0.
