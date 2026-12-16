# Micro-Action Fusion

[![tests](https://github.com/Yummybiu/micro-action-fusion/actions/workflows/tests.yml/badge.svg)](https://github.com/Yummybiu/micro-action-fusion/actions/workflows/tests.yml) · [最小示例](demo.py) · [融合代码](mac_track1/fuse_score_files.py) · [测试](tests/test_fusion.py)

**概率最高的动作，是否一定属于概率最高的身体部位？** 在短视频微动作识别中，几个相近的动作会分走同一部位的概率。这个项目从 MAC 2026 Track 1 的分类工作中提取出分数融合、部位聚合和离线评测流程。

## 一个反例

在下面这组自造的 52 类分数中，只有 5 个动作具有非零概率。

| 身体部位组 | 动作编号 | 动作概率 | 合计 |
|---|---|---|---:|
| 0 | 0 | 0.35 | 0.35 |
| 1 | 5、6 | 0.24、0.21 | **0.45** |
| 2 | 11 | 0.12 | 0.12 |
| 3 | 24 | 0.08 | 0.08 |

直接映射最高分动作得到组 0。对组内全部动作求和得到组 1。示例说明两种规则为何会产生不同预测，无法据此判断哪种规则在真实数据上更准。

```bash
git clone https://github.com/Yummybiu/micro-action-fusion.git
cd micro-action-fusion
python -m pip install numpy pytest
python demo.py
python -m pytest -q
```

## 使用自己的预测

准备两个形状均为 `[N, 52]` 的 NumPy 数组和一个每行写一个视频文件名的 `clips.txt`。两个数组必须使用相同的视频顺序与类别编号。对概率或非负分数使用 `npy`，对未归一化的 logits 使用 `npy-logits`。

```bash
python -m mac_track1.fuse_score_files --score-files a.npy b.npy --score-formats npy npy-logits --weights 3 1 --video-list clips.txt --body-mode prob-sum --out-csv predictions.csv
```

程序先归一化每个模型的分数，再按 3∶1 加权。它会分别输出动作和身体部位的前五名。相同分数按类别编号从小到大排列。

- [类别分组](mac_track1/label_utils.py)定义 52 个动作到 7 个身体部位的映射。
- [排名融合](mac_track1/fuse_scores_with_rank.py)支持额外的排名信息和类别先验。
- [评测](mac_track1/evaluate_submission.py)与[格式检查](mac_track1/validate_submission.py)可独立运行。

本仓库仅包含后处理代码和合成示例。视频、比赛划分、实际提交文件、模型权重及第三方训练框架均未打包。

## English overview

Aggregate fine-grained action scores into body-region predictions, combine aligned model outputs and validate the resulting CSV. The synthetic example runs on CPU without video data or pretrained checkpoints.
