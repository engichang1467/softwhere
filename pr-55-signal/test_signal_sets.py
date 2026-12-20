"""Tiny, hand-computable checks on the independent calibration calculator."""

import numpy as np
import pytest

from signal_sets import spatial, action


def toy():
    path = np.array([37*r+c for r in range(0, 37, 4) for c in range(0, 37, 4)][:72])
    loc = np.tile(path, (2, 3, 1))
    loc[0, 1:, 0] = 1
    loc[0, 2, 1] = 5
    loc[1, 1:, 71] = path[-1] + 1
    P = dict(ok=np.ones(2, bool), robust=np.array([True, False]), step=np.array([0, 71]),
             sites=loc, gain=np.array([[-.003, .004], [0., 0.]]))
    labels = np.full((2, 1369), -1)
    for i, c in enumerate([1, 5, 20, 24, 28, 32]):
        labels[:, [c, c+37, c+38]] = i
    return P, labels, path


def test_explicit_counterfactual():
    P, y, _ = toy()
    x = np.array([[1, 2], [0, 0]])
    counts = spatial(P, y, x, np.array([6, 6]), np.array([4, 4]))
    assert counts["ok"]["last_slot"] == 1
    assert counts["ok"]["unchanged_exchange_replay_set"] == 1
    assert counts["robust"]["last_slot"] == 0
    for row in counts.values():
        assert row["geometry"]["cascade"]["added"] == 1
        assert row["net"] == dict(EE=0, RE=1, AE=1, BE=1, ER=0, RR=2, AR=2, BR=2,
                                  switchE=1, switchR=2, joint=2, room=0)
        assert row["agreement"]["ER"]["opposed"] == 1
        assert row["agreement"]["RR"]["aligned"] == 1


@pytest.mark.parametrize("failure", ["final", "coverage", "original", "capacity"])
def test_changed_inputs(failure):
    P, y, _ = toy()
    x = np.array([[1, 2], [0, 0]])
    if failure == "final":
        P["sites"][1, 2, 70] += 1
    if failure == "coverage":
        x[0, 0] = -1
    if failure == "original":
        y[0, 20] = -1
    if failure == "capacity":
        P["sites"][0, 2, 1] = 1
    with pytest.raises(ValueError):
        spatial(P, y, x, np.array([6, 6]), np.array([4, 4]))


def test_actual_choice():
    P, _, path = toy()
    arm = dict(sites=np.tile(path, (2, 1)), scores=np.zeros((2, 4, 1369)))
    subset = np.ones(2, bool)
    r = action(P, arm, subset)
    assert (r["n"], r["chosen"], r["match"], r["ties"]) == (1, 1, 0, 1)
    arm["scores"][0, 0, 1] = 1.
    with pytest.raises(ValueError, match="ranking"):
        action(P, arm, subset)
    arm["sites"][0, 0] = 1
    assert action(P, arm, subset)["match"] == 1
    arm["sites"][0, 1] = 0
    with pytest.raises(ValueError, match="Adjacent"):
        action(P, arm, subset)
