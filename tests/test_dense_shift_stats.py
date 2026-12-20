"""Counterexamples for pooled pixels, joint randomization and decision gates."""

from copy import deepcopy

import numpy as np
import pytest

from lookwhere import dense_shift_stats as st
from lookwhere.dense_disruption import K, NAMES, mild_moves, paired_moves
from lookwhere.dense_shift_run import _pick


def test_pooled_counts_and_paired_scene_draws():
    groups = ["a", "a", "b"]
    x = np.zeros((3, len(NAMES)+1, 2, 3), dtype=np.int64)
    x[:, :, 1, :2] = np.array([[3, 4], [19, 2], [5, 2]])[:, None]
    x[:, 0, 0, 0] = [3, 13, 5]
    x[:, 0, 0, 1] = [4, 2, 2]
    x[:, 1, 0, 0] = [1, 9, 0]
    x[:, 2, 0, 0] = [2, 6, 0]
    x[:, 2, 1, 0] = [4, 15, 5]
    x[:, 10:13] = x[:, :3]
    result = st.paired(x, groups, draws=333)
    # Literal whole-scene sampling and ratio of sums, omitting class 2.
    rng = np.random.default_rng(42)
    values = []
    for draw in ([0, 1], *rng.integers(2, size=(333, 2))):
        ids = [i for j in draw for i in ((0, 1), (2,))[j]]
        base, shifted = x[ids, 0].sum(axis=0), x[ids, 1:3].sum(axis=(0, 1))
        def score(k):
            return (k[0, :2] / k[1, :2]).mean()
        values.append(100*(score(base)-score(shifted)))
    assert np.allclose(result["delta_pp"]["soft_r4_loss"],
                       [values[0], *np.quantile(values[1:], [0.025, 0.975])])
    assert result["delta_pp"]["r4_interaction"] == [0, 0, 0]
    x[:, 0, 0, 2] = 1
    with pytest.raises(ValueError):
        st.paired(x, groups, draws=10)


def test_spatial_controls_and_effective_sites():
    scores = np.random.default_rng(77).normal(size=(2, 4, 1369)).astype("f")
    old = _pick(scores)
    a = paired_moves(old, "sample", 42, 4)
    b = paired_moves(old, "sample", 42, 8)
    c = mild_moves(old, a, "sample", 42)
    arr = np.concatenate([old[:, None], a, b, c, np.repeat(old[:, None], 3, axis=1)], axis=1)
    rows = arr.reshape(1, 20, K)
    output = st.moves(rows)
    assert output["mild"]["counts"] == {"8": 1}
    assert output["r4"]["counts"] == {"24": 1}
    assert 2 <= min(output["r4"]["old_to_new"]) <= max(output["r4"]["old_to_new"]) <= 4
    stats = st.position(np.concatenate([rows, rows[:, :1]], axis=1))
    assert stats["soft_native"]["effective"] == pytest.approx(72)
    assert stats["matched_mild"]["retained_median"] == 64
    assert stats["soft_r4"]["retained_mean"] == 48


def test_strict_conjunctions_and_independent_thresholds():
    arm = {"delta_pp": {k: [1.0, 0.001, 2] for k in (*st.PRIMARY_B, "soft_r4_loss", "r4_interaction")}}
    proof = dict(shared=arm, dense=deepcopy(arm),
                 position={"soft_native": {"counts": [3, 0, 1]}, "soft_corrected": {"counts": [1, 2, 1]}},
                 moves={"r4": {"counts": {"24": 1999}}})
    both = {"42": proof, "43": deepcopy(proof)}
    assert st.decisions(both)["A_supported"] and st.decisions(both)["B_followup"]
    both["43"]["moves"]["r4"]["counts"]["24"] = 1998
    assert not st.decisions(both)["A_supported"] and st.decisions(both)["B_followup"]
    both["43"]["dense"]["delta_pp"]["soft_vs_sham"][1] = 0
    assert not st.decisions(both)["B_followup"]
    both["43"] = deepcopy(proof)
    both["42"]["position"]["soft_corrected"]["counts"] = [1, 3, 0]
    assert st.decisions(both)["A_supported"] and not st.decisions(both)["B_followup"]
    with pytest.raises(ValueError):
        st.decisions({"42": proof})


def test_reject_partial_shutdown(tmp_path):
    p = tmp_path/"disruption-42"
    p.mkdir()
    (p/"complete.json").write_text("{}")
    with pytest.raises(ValueError, match="launcher receipt"):
        st.validate_run(p, {}, 42, [], "a"*40)
