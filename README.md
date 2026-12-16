# Micro-Action Fusion

[![tests](https://github.com/Yummybiu/micro-action-fusion/actions/workflows/tests.yml/badge.svg)](https://github.com/Yummybiu/micro-action-fusion/actions/workflows/tests.yml)

MAC 2026 Track 1 的微动作识别后处理脚本，用来合并不同模型对同一批视频的预测。每段视频有 52 个动作分数，按身体部位可以归成 7 组。[下面有个例子](#身体部位排名)，排名第一的动作和排名第一的部位分别来自两组。

## 合并两份预测

```bash
python -m pip install numpy
python demo.py
```

[demo.py](demo.py) 只用一条合成样本。仓库不含训练代码、比赛视频和模型权重。合并自己的预测时，需要准备三个文件。

- `clips.txt` 每行写一个视频文件名。
- `a.npy` 是动作概率，`b.npy` 是还没做 softmax 的 logits。两者的形状都是 `[N, 52]`。

两个数组的第 `i` 行都要对应 `clips.txt` 里的同一个视频，类别顺序也要一致。脚本按行合并，没法从数组里发现顺序错位。

```bash
python -m mac_track1.fuse_score_files \
  --score-files a.npy b.npy \
  --score-formats npy npy-logits \
  --weights 3 1 \
  --video-list clips.txt \
  --body-mode prob-sum \
  --out-csv predictions.csv

python -m mac_track1.validate_submission predictions.csv
```

[融合脚本](mac_track1/fuse_score_files.py)先将每行转成概率，再按 3∶1 加权。如果两份文件都是概率，把 `--score-formats` 改为 `npy npy`。

## 身体部位排名

同一个部位可能对应多个动作。[分组表](mac_track1/label_utils.py)把 52 类动作分成 7 组。上面例子里的两种排名结果如下。

```text
Top action 0 -> group 0 (0.35)
Grouped scores -> group 1 (0.45)
```

动作 0 得到 0.35，单项最高。动作 5 和 6 分别得到 0.24 和 0.21，都属于组 1，加起来是 0.45。

- `prob-sum` 是默认值，先把每组的动作概率相加，再排部位。这个例子里组 1 排第一。
- `mapped` 先取前五个动作，再逐个映射到部位。这个例子里组 0 排第一，同一部位还可能出现多次。检查这类文件时需要给 `validate_submission` 加上 `--allow-duplicate-topk`。

## 评测

有标注时可以用[评测脚本](mac_track1/evaluate_submission.py)比较不同权重和分组方式。`labels.txt` 每行是视频名和动作编号，用空格隔开，例如 `clip1.mp4 5`。如果还想把另一份预测的排名加进来，可以用[排名融合脚本](mac_track1/fuse_scores_with_rank.py)。

```bash
python -m mac_track1.evaluate_submission --gt labels.txt --pred predictions.csv
```

`f1_mean` 取动作和部位各自的 macro F1、micro F1 共四项的平均值。Top-5 命中率单独列出。加 `--json-out metrics.json` 可以保存这次评测。

在小样本上看 macro F1 要注意分母。脚本始终按 52 类动作、7 个部位取平均，没出现也没预测到的类别计 0 分。例如只拿 3 个不同动作的视频试跑，全部预测正确时动作的 micro F1 是 1，macro F1 也只有 3/52。

跑[单元测试](tests/test_fusion.py)需要 `pytest`，在仓库根目录执行 `python -m pytest -q`。
