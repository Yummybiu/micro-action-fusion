from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from mac_track1.fuse_scores_with_rank import (
    class_prior_from_list,
    fuse_scores,
    load_rank_csv,
    load_scores,
)
from mac_track1.label_utils import BODY_RANGES
from mac_track1.make_submission_from_scores import load_video_list, write_submission, zip_submission


def normalize_rows(scores: np.ndarray) -> np.ndarray:
    if not np.isfinite(scores).all() or (scores < 0).any() or (scores.sum(axis=1) <= 0).any():
        raise ValueError("Use non-negative scores with positive row sums, or select npy-logits")
    scores = scores.astype(np.float32)
    return scores / scores.sum(axis=1, keepdims=True)


def apply_body_gate(scores: np.ndarray, power: float) -> np.ndarray:
    if power == 0.0:
        return scores
    body_scores = np.stack([scores[:, start : end + 1].sum(axis=1) for start, end in BODY_RANGES], axis=1)
    gated = scores.astype(np.float64).copy()
    for body_idx, (start, end) in enumerate(BODY_RANGES):
        gated[:, start : end + 1] *= np.maximum(body_scores[:, body_idx], 1e-12)[:, None] ** power
    return normalize_rows(gated)


def parse_weights(values: list[float], count: int) -> np.ndarray:
    if values:
        if len(values) != count:
            raise ValueError(f"Expected {count} weights, found {len(values)}")
        weights = np.asarray(values, dtype=np.float32)
    else:
        weights = np.ones(count, dtype=np.float32)
    total = float(weights.sum())
    if not np.isfinite(total) or (weights < 0).any() or total <= 0:
        raise ValueError("Fusion weights must sum to a positive value.")
    return weights / total


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fuse aligned [N, 52] action scores. Use the same video and class order in every file."
    )
    parser.add_argument("--score-files", type=Path, nargs="+", required=True,
                        help="One .npy array per model, in weight order.")
    parser.add_argument(
        "--score-formats",
        choices=("npy", "npy-logits"),
        help="One format per file. Use npy for non-negative scores or npy-logits to apply softmax.",
        nargs="+",
        required=True,
    )
    parser.add_argument("--weights", type=float, nargs="*", default=[],
                        help="One non-negative weight per model. Weights are normalized and default to equal shares.")
    parser.add_argument("--video-list", type=Path, required=True,
                        help="One video ID per line, in the same order as the score rows.")
    parser.add_argument("--rank-csv", type=Path, default=None,
                        help="Submission CSV with action ranks keyed by video ID.")
    parser.add_argument("--rank-weight", type=float, default=0.0,
                        help="Set a positive weight to include --rank-csv (default 0, disabled).")
    parser.add_argument("--temperature", type=float, default=1.0,
                        help="Rescale probabilities before adding ranks (default 1, must be positive).")
    parser.add_argument("--class-prior-list", type=Path, default=None,
                        help="Estimate class frequencies from lines like clip.mp4 5 for rank fusion.")
    parser.add_argument("--prior-alpha", type=float, default=0.0,
                        help="Divide scores by class frequency raised to this power during rank fusion (default 0).")
    parser.add_argument("--body-gate-power", type=float, default=0.0,
                        help="Multiply each action score by its body-part probability raised to this power (default 0).")
    parser.add_argument("--body-mode", choices=("mapped", "prob-sum"), default="prob-sum",
                        help="Sum scores by body part (default) or map the top five actions, allowing repeats.")
    parser.add_argument("--out-csv", type=Path, required=True,
                        help="Write the top five actions and body parts for each video to this CSV.")
    parser.add_argument("--out-scores", type=Path, default=None,
                        help="Save the fused [N, 52] array as a .npy file.")
    parser.add_argument("--out-zip", type=Path, default=None,
                        help="Also package prediction.csv in a ZIP archive.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if len(args.score_files) != len(args.score_formats):
        raise ValueError("`--score-files` and `--score-formats` must have the same length.")

    weights = parse_weights(args.weights, len(args.score_files))
    arrays = []
    for path, score_format in zip(args.score_files, args.score_formats):
        arrays.append(np.stack(load_scores(path, score_format)).astype(np.float32))

    shape = arrays[0].shape
    if any(arr.shape != shape for arr in arrays):
        raise ValueError(f"Score shapes do not match: {[arr.shape for arr in arrays]}")

    fused = np.zeros(shape, dtype=np.float32)
    for weight, arr in zip(weights, arrays):
        fused += float(weight) * normalize_rows(arr)

    video_names = load_video_list(args.video_list)
    if args.rank_csv is not None and args.rank_weight > 0:
        ranks = load_rank_csv(args.rank_csv)
        class_prior = (
            class_prior_from_list(args.class_prior_list)
            if args.class_prior_list is not None
            else None
        )
        score_list = fuse_scores(
            video_names,
            [fused[idx] for idx in range(fused.shape[0])],
            ranks,
            rank_weight=args.rank_weight,
            temperature=args.temperature,
            class_prior=class_prior,
            prior_alpha=args.prior_alpha,
        )
        fused = np.stack(score_list).astype(np.float32)
    else:
        fused = normalize_rows(fused)

    fused = apply_body_gate(fused, args.body_gate_power)

    write_submission(video_names, [fused[idx] for idx in range(fused.shape[0])], args.out_csv, body_mode=args.body_mode)
    print(f"Wrote fused submission: {args.out_csv}")
    if args.out_scores is not None:
        args.out_scores.parent.mkdir(parents=True, exist_ok=True)
        np.save(args.out_scores, fused)
        print(f"Wrote fused scores: {args.out_scores}")
    if args.out_zip is not None:
        zip_submission(args.out_csv, args.out_zip)
        print(f"Wrote ZIP submission: {args.out_zip}")


if __name__ == "__main__":
    main()
