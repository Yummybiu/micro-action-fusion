import numpy as np
import pytest

from demo import example
from mac_track1.fuse_score_files import normalize_rows, parse_weights
from mac_track1.fuse_scores_with_rank import load_scores, fuse_scores
from mac_track1.label_utils import BODY_RANGES, fine_to_body_label
from mac_track1.make_submission_from_scores import body_topk_from_scores, topk_indices, write_submission
from mac_track1.validate_submission import validate_rows, read_rows


def test_body_mapping_covers_all_actions_once():
    assert [x for lo, hi in BODY_RANGES for x in range(lo, hi + 1)] == list(range(52))
    with pytest.raises(ValueError):
        fine_to_body_label(52)


def test_group_mass_can_outweigh_the_top_class():
    assert fine_to_body_label(topk_indices(example())[0]) == 0
    assert body_topk_from_scores(example(), 2) == [1, 0]


def test_ties_break_by_index():
    assert topk_indices(np.ones(52), 3) == [0, 1, 2]


@pytest.mark.parametrize("weights", [[-1, 2], [0, 0], [1], [1, np.nan]])
def test_invalid_weights(weights):
    with pytest.raises(ValueError):
        parse_weights(weights, 2)


def test_weight_normalisation_and_zero_mass():
    np.testing.assert_allclose(parse_weights([3, 1], 2), [0.75, 0.25])
    with pytest.raises(ValueError):
        normalize_rows(np.zeros((1, 52)))


def test_logits_to_probabilities(tmp_path):
    f = tmp_path / "scores.npy"
    np.save(f, np.full((1, 52), 1000.0))
    np.testing.assert_allclose(load_scores(f, "npy-logits")[0], np.ones(52) / 52)


def test_check_video_alignment():
    with pytest.raises(ValueError):
        fuse_scores([], [example()], {}, rank_weight=0.1)


def test_reject_out_of_range_rank():
    with pytest.raises(ValueError):
        fuse_scores(["clip"], [example()], {"clip": [-1]}, rank_weight=0.1)


def test_csv_round_trip(tmp_path):
    path = tmp_path / "pred.csv"
    write_submission(["clip.mp4"], [example()], path)
    rows = read_rows(path)
    assert rows[0]["body_pred_1"] == "1"
    assert not validate_rows(rows, allow_duplicate_topk=False)
