from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

if __package__ in (None, ""):
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from mac_track1.label_utils import fine_to_body_label


def read_ground_truth(path: Path) -> dict[str, int]:
    labels: dict[str, int] = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 2:
            raise ValueError(f"Invalid ground-truth row: {line!r}")
        labels[parts[0]] = int(parts[1])
    return labels


def read_predictions(path: Path) -> dict[str, tuple[int, int | None]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"Prediction CSV has no header: {path}")

        if "vid" not in reader.fieldnames:
            raise ValueError(f"Prediction CSV must contain `vid`: {path}")

        if "action_pred_1" in reader.fieldnames:
            label_col = "action_pred_1"
        elif "label" in reader.fieldnames:
            label_col = "label"
        elif "action" in reader.fieldnames:
            label_col = "action"
        else:
            raise ValueError(
                "Prediction CSV must contain `action_pred_1`, `label`, or `action`."
            )

        body_col = "body_pred_1" if "body_pred_1" in reader.fieldnames else None

        predictions: dict[str, tuple[int, int | None]] = {}
        for row in reader:
            vid = row["vid"]
            if vid in predictions:
                raise ValueError(f"Duplicate prediction vid: {vid}")
            action_label = int(row[label_col])
            body_label = int(row[body_col]) if body_col is not None else None
            predictions[vid] = (action_label, body_label)
    return predictions


def confusion_counts(y_true: list[int], y_pred: list[int], num_classes: int) -> tuple[list[int], list[int], list[int]]:
    tp = [0] * num_classes
    fp = [0] * num_classes
    fn = [0] * num_classes
    for true_label, pred_label in zip(y_true, y_pred):
        if true_label == pred_label:
            tp[true_label] += 1
        else:
            fp[pred_label] += 1
            fn[true_label] += 1
    return tp, fp, fn


def f1_from_counts(tp: int, fp: int, fn: int) -> float:
    denom = 2 * tp + fp + fn
    if denom == 0:
        return 0.0
    return (2 * tp) / denom


def macro_micro_f1(y_true: list[int], y_pred: list[int], num_classes: int) -> dict[str, float]:
    tp, fp, fn = confusion_counts(y_true, y_pred, num_classes)
    per_class = [f1_from_counts(tp[idx], fp[idx], fn[idx]) for idx in range(num_classes)]
    macro = sum(per_class) / num_classes
    total_tp = sum(tp)
    total_fp = sum(fp)
    total_fn = sum(fn)
    micro = f1_from_counts(total_tp, total_fp, total_fn)
    return {
        "macro_f1": macro,
        "micro_f1": micro,
        "per_class_f1": per_class,
    }


def top_k_hit_rate(path: Path, gt: dict[str, int], prefix: str, k: int = 5) -> float | None:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        first_col = f"{prefix}_pred_1"
        if reader.fieldnames is None or first_col not in reader.fieldnames:
            return None

        pred_cols = [f"{prefix}_pred_{idx}" for idx in range(1, k + 1)]
        if not all(col in reader.fieldnames for col in pred_cols):
            return None

        hits = 0
        total = 0
        for row in reader:
            vid = row["vid"]
            if vid not in gt:
                continue
            if prefix == "action":
                true_label = gt[vid]
            elif prefix == "body":
                true_label = fine_to_body_label(gt[vid])
            else:
                raise ValueError(f"Unsupported prefix: {prefix}")
            preds = {int(row[col]) for col in pred_cols}
            hits += int(true_label in preds)
            total += 1
        if total == 0:
            return None
        return hits / total


def evaluate(gt_path: Path, pred_path: Path, allow_subset: bool = False) -> dict[str, object]:
    gt = read_ground_truth(gt_path)
    pred = read_predictions(pred_path)

    missing = sorted(set(gt) - set(pred))
    extra = sorted(set(pred) - set(gt))
    if missing and not allow_subset:
        raise ValueError(f"Missing predictions for {len(missing)} videos. First: {missing[:5]}")
    if extra:
        raise ValueError(f"Predictions contain {len(extra)} unknown videos. First: {extra[:5]}")

    vids = [vid for vid in gt if vid in pred]
    action_true = [gt[vid] for vid in vids]
    action_pred = [pred[vid][0] for vid in vids]
    body_true = [fine_to_body_label(label) for label in action_true]
    body_pred = [
        pred[vid][1] if pred[vid][1] is not None else fine_to_body_label(pred[vid][0])
        for vid in vids
    ]

    action_metrics = macro_micro_f1(action_true, action_pred, 52)
    body_metrics = macro_micro_f1(body_true, body_pred, 7)
    f1_mean = (
        action_metrics["macro_f1"]
        + action_metrics["micro_f1"]
        + body_metrics["macro_f1"]
        + body_metrics["micro_f1"]
    ) / 4

    action_top5 = top_k_hit_rate(pred_path, gt, prefix="action", k=5)
    body_top5 = top_k_hit_rate(pred_path, gt, prefix="body", k=5)
    action_counter = Counter(action_true)

    return {
        "num_samples": len(vids),
        "action_macro_f1": action_metrics["macro_f1"],
        "action_micro_f1": action_metrics["micro_f1"],
        "body_macro_f1": body_metrics["macro_f1"],
        "body_micro_f1": body_metrics["micro_f1"],
        "f1_mean": f1_mean,
        "action_top5_hit_rate": action_top5,
        "body_top5_hit_rate": body_top5,
        "rarest_action_classes": action_counter.most_common()[-10:],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Score action and body-part predictions by video ID. The mean covers the four F1 scores."
    )
    parser.add_argument("--gt", type=Path, required=True,
                        help="Text file with a video ID and action label per line, e.g. clip.mp4 5.")
    parser.add_argument("--pred", type=Path, required=True,
                        help="Prediction CSV with vid and action_pred_1, label or action.")
    parser.add_argument("--json-out", type=Path, default=None,
                        help="Also write the metrics to this JSON file.")
    parser.add_argument("--allow-subset", action="store_true",
                        help="Allow missing predictions. Unknown video IDs still fail validation.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = evaluate(args.gt, args.pred, allow_subset=args.allow_subset)
    text = json.dumps(result, ensure_ascii=False, indent=2)
    print(text)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
