"""A synthetic one-clip example with two competing body regions."""
import numpy as np

from mac_track1.label_utils import fine_to_body_label
from mac_track1.make_submission_from_scores import body_topk_from_scores, topk_indices


def example():
    scores = np.zeros(52)
    scores[[0, 5, 6, 11, 24]] = [0.35, 0.24, 0.21, 0.12, 0.08]
    return scores


if __name__ == "__main__":
    scores = example()
    action = topk_indices(scores, k=1)[0]
    print(f"Top action {action} -> group {fine_to_body_label(action)} ({scores[action]:.2f})")
    print(f"Grouped scores -> group {body_topk_from_scores(scores, k=1)[0]} ({scores[5:11].sum():.2f})")
