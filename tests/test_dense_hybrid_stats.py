"""Check pooled inference and conservative advancement independently of the data."""

import numpy as np
import pytest

from lookwhere.dense_hybrid import METHODS
from lookwhere.dense_hybrid_stats import block_stats, decisions, paired


def test_pooled_scores_preserve_pairs_and_omit_void():
    x = np.zeros((2, 16, 2, 3), dtype=np.int64)
    x[0, :, :, 0] = 90
    x[1, :, 1, :2] = 10
    # All methods except the candidate mislabel every class-1 pixel.
    idx = METHODS.index("soft_gap8")
    x[1, idx] = [[0, 10, 0], [0, 10, 0]]
    result = paired(x, ["same", "same"], draws=30)
    assert result["percent"]["soft_native"] == [45.] * 3
    assert result["delta_pp"]["soft_gap8-soft_native"] == [55.] * 3
    assert result["delta_pp"]["matched_gap8-soft_gap8"] == [-55.] * 3
    hits = np.zeros((2, 16, 2, 1), dtype=np.int64)
    hits[0] = 3
    hits[1, :, 1] = 9
    assert paired(hits, ["a", "b"], draws=10)["percent"]["grid"][0] == 25
    x[1, 0, 0, 2] = 11
    with pytest.raises(ValueError):
        paired(x, ["a", "b"])


def test_strict_block_wins_and_ratio_gate():
    ns = np.full((32, 32, 12), 100, dtype=np.int64)
    idx = METHODS.index("soft_gap8")
    for t, wins, accepted in ((95, 24, False), (96, 25, False), (95, 25, True)):
        ns[:wins, :, idx] = t
        result = block_stats(ns)["soft_gap8-grid"]
        assert result["wins"] == wins
        assert "passed" not in result
        assert bool(result["screen"]) == accepted
    with pytest.raises(ValueError):
        block_stats(ns[:-1])


def test_no_rescue_from_ties_or_nonidentical_predictions():
    effects = {f"soft_gap8-{m}": [2., 1., 3.] for m in METHODS}
    study = dict(shared=dict(delta_pp=effects),
                 components={k: dict(any_hit=dict(delta_pp={"soft_gap8-soft_native": [0., -.5, .1]}))
                             for k in ("crowded", "eligible")},
                 latency={k: {"screen": True} for k in effects},
                 timing={m: dict(mask_changes=0, site_changes=0, count_changes=0) for m in METHODS})
    assert all(decisions(study).values())
    study["timing"]["grid"]["mask_changes"] = 1
    assert not decisions(study)["parity_grid"]
    effects["soft_gap8-grid"][1] = .5
    assert not decisions(study)["miou_grid"]
