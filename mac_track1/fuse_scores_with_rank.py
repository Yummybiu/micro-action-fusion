from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from mac_track1.make_submission_from_scores import (
    load_numpy_scores,
    load_video_list,
    write_submission,
)
from mac_track1.validate_submission import EXPECTED_COLUMNS


DEFAULT_RANK_WEIGHTS = np.asarray([1.0, 0.75, 0.55, 0.40, 0.30], dtype=np.float32)


def load_scores(path: Path, score_format: str) -> list[np.ndarray]:
    if score_format == "npy":
        return load_numpy_scores(path)
    if score_format == "npy-logits":
        logits = np.stack(load_numpy_scores(path))
        shifted = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(shifted)
        probabilities = exp / exp.sum(axis=1, keepdims=True)
        return [probabilities[idx].astype(np.float32) for idx in range(probabilities.shape[0])]
    raise ValueError(f"Unsupported score format: {score_format}")


def load_rank_csv(path: Path) -> dict[str, list[int]]:
    ranks: dict[str, list[int]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != EXPECTED_COLUMNS:
            raise ValueError(f"Unexpected rank CSV columns: {reader.fieldnames}")
        for row in reader:
            ranks[row["vid"]] = [int(row[f"action_pred_{idx}"]) for idx in range(1, 6)]
    return ranks


def class_prior_from_list(path: Path, num_classes: int = 52, smoothing: float = 1.0) -> np.ndarray:
    counts = np.full(num_classes, smoothing, dtype=np.float64)
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 2:
            raise ValueError(f"Invalid labeled row: {line!r}")
        counts[int(parts[1])] += 1.0
    return (counts / counts.sum()).astype(np.float32)


def calibrate_scores(
    score: np.ndarray,
    temperature: float,
    class_prior: np.ndarray | None,
    prior_alpha: float,
) -> np.ndarray:
    arr = np.asarray(score, dtype=np.float32).copy()
    arr = np.maximum(arr, 1e-12)
    if temperature <= 0:
        raise ValueError(f"Temperature must be positive, found {temperature}")
    if temperature != 1.0:
        arr = np.power(arr, 1.0 / temperature)
    if class_prior is not None and prior_alpha != 0.0:
        arr = arr / np.power(class_prior, prior_alpha)
    total = float(arr.sum())
    if total > 0:
        arr /= total
    return arr.astype(np.float32)


def fuse_scores(
    video_names: list[str],
    scores: list[np.ndarray],
    ranks: dict[str, list[int]],
    rank_weight: float,
    rank_weights: np.ndarray = DEFAULT_RANK_WEIGHTS,
    temperature: float = 1.0,
    class_prior: np.ndarray | None = None,
    prior_alpha: float = 0.0,
) -> list[np.ndarray]:
    if len(video_names) != len(scores):
        raise ValueError("Video and prediction counts must match")
    fused: list[np.ndarray] = []
    for video_name, score in zip(video_names, scores):
        arr = calibrate_scores(
            score,
            temperature=temperature,
            class_prior=class_prior,
            prior_alpha=prior_alpha,
        )
        if video_name not in ranks:
            raise KeyError(f"Rank CSV missing video: {video_name}")
        if any(label < 0 or label >= len(arr) for label in ranks[video_name]):
            raise ValueError("Ranked action label out of range")
        for label, weight in zip(ranks[video_name], rank_weights):
            arr[label] += rank_weight * float(weight)
        fused.append(arr)
    return fused


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Add top-five action ranks from a CSV to model scores, matching videos by ID."
    )
    parser.add_argument("--scores", type=Path, required=True,
                        help="A .npy array with shape [N, 52].")
    parser.add_argument("--score-format", choices=("npy", "npy-logits"), default="npy",
                        help="Use npy for probabilities (default) or npy-logits to apply softmax.")
    parser.add_argument("--video-list", type=Path, required=True,
                        help="One video ID per line, in the same order as the score rows.")
    parser.add_argument("--rank-csv", type=Path, required=True,
                        help="Submission CSV with action ranks keyed by video ID.")
    parser.add_argument("--rank-weight", type=float, default=0.10,
                        help="Scale the bonus for each ranked action (default 0.10).")
    parser.add_argument("--temperature", type=float, default=1.0,
                        help="Rescale probabilities before adding ranks (default 1, must be positive).")
    parser.add_argument("--class-prior-list", type=Path, default=None,
                        help="Estimate class frequencies from lines like clip.mp4 5 for rank fusion.")
    parser.add_argument("--prior-alpha", type=float, default=0.0,
                        help="Divide scores by class frequency raised to this power during rank fusion (default 0).")
    parser.add_argument("--body-mode", choices=("mapped", "prob-sum"), default="prob-sum",
                        help="Sum scores by body part (default) or map the top five actions, allowing repeats.")
    parser.add_argument("--out-csv", type=Path, required=True,
                        help="Write the top five actions and body parts for each video to this CSV.")
    parser.add_argument("--out-scores", type=Path, default=None,
                        help="Save the fused [N, 52] array as a .npy file.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    scores = load_scores(args.scores, args.score_format)
    video_names = load_video_list(args.video_list)
    ranks = load_rank_csv(args.rank_csv)
    class_prior = (
        class_prior_from_list(args.class_prior_list)
        if args.class_prior_list is not None
        else None
    )
    fused = fuse_scores(
        video_names,
        scores,
        ranks,
        rank_weight=args.rank_weight,
        temperature=args.temperature,
        class_prior=class_prior,
        prior_alpha=args.prior_alpha,
    )
    write_submission(video_names, fused, args.out_csv, body_mode=args.body_mode)
    print(f"Wrote fused submission: {args.out_csv}")
    if args.out_scores is not None:
        args.out_scores.parent.mkdir(parents=True, exist_ok=True)
        np.save(args.out_scores, np.stack(fused).astype(np.float32))
        print(f"Wrote fused scores: {args.out_scores}")


if __name__ == "__main__":
    main()
