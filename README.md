# Micro-Action Fusion

[![tests](https://github.com/Yummybiu/micro-action-fusion/actions/workflows/tests.yml/badge.svg)](https://github.com/Yummybiu/micro-action-fusion/actions/workflows/tests.yml)

MAC 2026 Track 1 用到的微动作识别后处理脚本。输入是每段视频的 52 类动作分数，输出是动作和身体部位各自的前五名。这里没有训练代码、比赛视频或模型权重。

## 合并两份预测

```bash
python -m pip install numpy
python demo.py
```

[demo.py](demo.py) 用一条合成样本演示部位分数的计算。换成自己的预测时，准备下面三个文件。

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

跑[单元测试](tests/test_fusion.py)需要 `pytest`，在仓库根目录执行 `python -m pytest -q`。
