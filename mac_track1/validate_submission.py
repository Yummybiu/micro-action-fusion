from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path


EXPECTED_COLUMNS = [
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


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != EXPECTED_COLUMNS:
            raise ValueError(
                "Unexpected columns.\n"
                f"Expected: {EXPECTED_COLUMNS}\n"
                f"Found:    {reader.fieldnames}"
            )
        return [dict(row) for row in reader]


def parse_int(value: str, column: str, row_idx: int) -> int:
    try:
        return int(value)
    except ValueError as exc:
        raise ValueError(f"Row {row_idx}: `{column}` is not an int: {value!r}") from exc


def validate_rows(rows: list[dict[str, str]], allow_duplicate_topk: bool) -> list[str]:
    if not rows:
        raise ValueError("Submission has no rows.")

    errors: list[str] = []
    vids = [row["vid"] for row in rows]
    vid_counts = Counter(vids)
    duplicate_vids = [vid for vid, count in vid_counts.items() if count > 1]
    if duplicate_vids:
        errors.append(f"Duplicate vid values: {duplicate_vids[:10]}")

    for idx, row in enumerate(rows, start=2):
        vid = row["vid"]
        if not vid:
            errors.append(f"Row {idx}: empty vid")
        if not vid.lower().endswith(".mp4"):
            errors.append(f"Row {idx}: vid does not end with .mp4: {vid!r}")

        action_values = []
        for column in EXPECTED_COLUMNS[1:6]:
            value = parse_int(row[column], column, idx)
            if not 0 <= value <= 51:
                errors.append(f"Row {idx}: `{column}` out of action range [0, 51]: {value}")
            action_values.append(value)

        body_values = []
        for column in EXPECTED_COLUMNS[6:]:
            value = parse_int(row[column], column, idx)
            if not 0 <= value <= 6:
                errors.append(f"Row {idx}: `{column}` out of body range [0, 6]: {value}")
            body_values.append(value)

        if not allow_duplicate_topk:
            if len(set(action_values)) != len(action_values):
                errors.append(f"Row {idx}: duplicate action top-5 values: {action_values}")
            if len(set(body_values)) != len(body_values):
                errors.append(f"Row {idx}: duplicate body top-5 values: {body_values}")

    return errors


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Check the CSV header, video IDs, label ranges and duplicate top-five entries."
    )
    parser.add_argument("submission", type=Path,
                        help="Prediction CSV with vid and five columns each for action and body ranks.")
    parser.add_argument("--expected-rows", type=int, default=None,
                        help="Require one prediction per video for this many videos.")
    parser.add_argument(
        "--allow-duplicate-topk",
        action="store_true",
        help="Allow repeats in either ranking. Use this for mapped body labels.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = read_rows(args.submission)
    if args.expected_rows is not None and len(rows) != args.expected_rows:
        raise ValueError(f"Expected {args.expected_rows} rows, found {len(rows)}")

    errors = validate_rows(rows, allow_duplicate_topk=args.allow_duplicate_topk)
    if errors:
        print(f"Validation failed: {len(errors)} issue(s)")
        for error in errors[:50]:
            print(f"- {error}")
        if len(errors) > 50:
            print(f"... {len(errors) - 50} more")
        raise SystemExit(1)

    print("Submission validation passed.")
    print(f"Rows: {len(rows)}")
    print(f"Columns: {', '.join(EXPECTED_COLUMNS)}")


if __name__ == "__main__":
    main()
