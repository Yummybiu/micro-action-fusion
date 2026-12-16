from __future__ import annotations

import argparse
import csv
import sys
import zipfile
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from mac_track1.label_utils import BODY_RANGES, action_topk_to_body_topk


HEADER = [
    "vid",
    "action_pred_1",
    "action_pred_2",
    "action_pred_3",
    "action_pred_4",
    "action_pred_5",
    "body_pred_1",
    "body_pred_2",
    "body_pred_3",
    "body_pred_4",
    "body_pred_5",
]


def load_numpy_scores(path: Path) -> list[np.ndarray]:
    arr = np.load(path, allow_pickle=False)
    if arr.ndim != 2 or arr.shape[1] != 52:
        raise ValueError(f"Expected score array shape [N, 52], found {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError(f"Score array contains NaN or Inf values: {path}")
    return [arr[i].astype(np.float32) for i in range(arr.shape[0])]


def load_video_list(path: Path) -> list[str]:
    names: list[str] = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line:
            continue
        names.append(line.split()[0])
    return names


def topk_indices(scores: np.ndarray, k: int = 5) -> list[int]:
    return np.argsort(-np.asarray(scores), kind="stable")[:k].astype(int).tolist()


def body_topk_from_scores(scores: np.ndarray, k: int = 5) -> list[int]:
    body_scores = []
    for start, end in BODY_RANGES:
        body_scores.append(float(scores[start : end + 1].sum()))
    return topk_indices(np.asarray(body_scores), k=k)


def write_submission(
    video_names: list[str],
    scores: list[np.ndarray],
    out_csv: Path,
    body_mode: str = "prob-sum",
) -> None:
    if len(video_names) != len(scores):
        raise ValueError(f"Video count {len(video_names)} != score count {len(scores)}")

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(HEADER)
        for video_name, score in zip(video_names, scores):
            action_top5 = topk_indices(score, k=5)
            if body_mode == "mapped":
                body_top5 = action_topk_to_body_topk(action_top5)
            elif body_mode == "prob-sum":
                body_top5 = body_topk_from_scores(score, k=5)
            else:
                raise ValueError(f"Unsupported body mode: {body_mode}")
            writer.writerow([video_name] + action_top5 + body_top5)


def zip_submission(csv_path: Path, zip_path: Path) -> None:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.write(csv_path, arcname="prediction.csv")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Rank actions and body parts for each video in a single score array."
    )
    parser.add_argument("--scores", type=Path, required=True,
                        help="A NumPy .npy file with one row per video and 52 action scores per row.")
    parser.add_argument("--video-list", type=Path, required=True,
                        help="One video ID per line, in the same order as the score rows.")
    parser.add_argument("--out-csv", type=Path, default=Path("outputs/submissions/prediction.csv"),
                        help="Write the top five of each ranking (default %(default)s).")
    parser.add_argument("--out-zip", type=Path, default=None,
                        help="Also package prediction.csv in a ZIP archive.")
    parser.add_argument("--body-mode", choices=("mapped", "prob-sum"), default="prob-sum",
                        help="Sum scores by body part (default) or map the top five actions, allowing repeats.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    scores = load_numpy_scores(args.scores)
    video_names = load_video_list(args.video_list)
    write_submission(video_names, scores, args.out_csv, body_mode=args.body_mode)
    print(f"Wrote CSV submission: {args.out_csv}")

    if args.out_zip is not None:
        zip_submission(args.out_csv, args.out_zip)
        print(f"Wrote ZIP submission: {args.out_zip}")


if __name__ == "__main__":
    main()
