# 本地数据

此目录存放 VisA 原始数据与 `1cls` 整理结果，**不提交到 Git**。原始 tar 校验值
SHA-256：`2eb8690c803ab37de0324772964100169ec8ba1fa3f7e94291c9ca673f40f362`。

下载（国内优先 ModelScope；备选 hf-mirror）：

```powershell
curl.exe -L --ssl-no-revoke -o data/VisA_20220922.tar `
  "https://modelscope.cn/datasets/zxgtwy/VisA_20220922.tar/resolve/master/VisA_20220922.tar"
tar -xf data/VisA_20220922.tar -C data
python scripts/prepare_data_6cls.py
```

原始 tar 包含全部 12 类。整理脚本从官方 `1cls.csv` 读取课程要求的六个类别，生成 `data/VisA_pytorch/1cls/{类别}/{train,test,ground_truth}`。

