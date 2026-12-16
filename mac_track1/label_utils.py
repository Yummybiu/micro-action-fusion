from __future__ import annotations


NUM_ACTIONS = 52


BODY_RANGES = (
    (0, 4),
    (5, 10),
    (11, 23),
    (24, 31),
    (32, 37),
    (38, 47),
    (48, 51),
)


def fine_to_body_label(action_label: int) -> int:
    for body_label, (start, end) in enumerate(BODY_RANGES):
        if start <= action_label <= end:
            return body_label
    raise ValueError(f"Action label out of range [0, 51]: {action_label}")


def action_topk_to_body_topk(action_topk: list[int]) -> list[int]:
    return [fine_to_body_label(label) for label in action_topk]


def validate_action_label(label: int) -> None:
    if not 0 <= label < NUM_ACTIONS:
        raise ValueError(f"Action label out of range [0, 51]: {label}")


def validate_body_label(label: int) -> None:
    if not 0 <= label < len(BODY_RANGES):
        raise ValueError(f"Body label out of range [0, 6]: {label}")
