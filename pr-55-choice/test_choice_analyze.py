"""Small full-path probes with known slot winners, blocking and hit sets."""
from copy import deepcopy

import numpy as np
import pytest

import choice_analyze as c


def sample():
    row = np.arange(4)
    pool = np.array([37*i+j for i in range(0, 37, 4) for j in range(0, 36, 4)])
    original = np.tile(pool[:72], (4, 1))
    step = np.array([0, 18, 36, 54])
    X = original[row, step]
    Y = X + 1
    exchange = original.copy()
    exchange[row, step] = Y
    replay = exchange.copy()
    replay[:, -1] = pool[72]
    raw = dict(robust=np.ones(4, bool), sites=np.stack([original, exchange, replay], axis=1),
               step=step, gain=np.array([[-1., 1.], [1., -1.], [-1., 1.], [1., -1.]]))
    labels = np.full((4, 1369), -1)
    labels[row, X] = 0
    labels[row, Y] = 1
    labels[[0, 2], -4:] = [2, 3, 4, 5]
    labels[0, Y[0]] = -1
    labels[0, -5] = 1
    # One natural preferred Y pick, one X blocked by a prior X, one third
    # winner and one preferred X pick. Y beats X in rows zero and two.
    actual = original.copy()
    actual[0, 0] = Y[0]
    actual[1, [0, 18]] = actual[1, [18, 0]]
    actual[2, 36] = pool[74]
    scores = np.zeros((4, 4, 1369), np.float32)
    for i in row:
        scores[i, :, actual[i]] = (100 - np.arange(72))[:, None]
    scores[2, 2, Y[2]] = .5
    D, L, old = c.hypotheses(raw, labels)
    T = c.choice_trace.compute(D, scores, actual)
    c.choice_verify.verify(D, scores, actual, T)
    return D, L, old, actual, T


def tile():
    D, L, old, A, T = sample()
    ranks = c.choice_rank.summarize(D, A, T)
    changes = c.choice_geometry.summarize(D, A, T, L, old)
    for k, mask in [("crowd", D["crowd"]), ("all", np.ones(len(L), bool))]:
        cell = c.compact(D, A, T, L, old, mask)
        c.check_rollup(cell, ranks[k], changes[k])
    return cell, ranks["all"], changes["all"]


def test_known_slots_and_forced_effect():
    v, r, g = tile()
    assert v["n"] == 4 and v["both"] == 3 and v["third"] == 1
    assert v["winner"] == 2 and v["preferred_any"] == 3 and not v["rival"]
    assert v["strict_x"] == v["strict_y"] == 2
    assert v["original_effect"] == v["forced_effect"] == -1
    assert v["forced_gain"] == 2 and v["forced_loss"] == 3
    assert v["change_count"] == 1 and v["vs_natural"] == 1
    assert r["blockers"]["preferred"]["prior_self"] == 1
    assert g["pooled"]["comparisons"]["preferred_rival"]["balanced_turnover"] == 2


@pytest.mark.parametrize("key", ["strict_y", "x", "ties_y", "n", "preferred_any", "forced_loss",
                                 "both", "original_effect", "forced_effect", "vs_natural"])
def test_disagreeing_totals_fail_closed(key):
    v, r, g = tile()
    altered = deepcopy(v)
    altered[key] += 1
    with pytest.raises(ValueError):
        c.check_rollup(altered, r, g)


def test_archived_count_guard():
    v, _, _ = tile()
    prior = dict(n=4, preferred=4, ties=0, available=3, chosen=2, match=2, any_preferred=3)
    c.check_prior(v, prior)
    with pytest.raises(ValueError):
        c.check_prior(v, dict(prior, chosen=1))


def test_empty_reachability_has_no_interpreted_effect():
    D, L, old, A, T = sample()
    cell = c.compact(D, A, T, L, old, np.array([False, True, False, False]))
    assert cell["n"] == cell["preferred_any"] == 1
    assert cell["both"] == cell["forced_gain"] == cell["forced_loss"] == 0
    assert cell["rank"][-1] == 1 and cell["old_rank"][-1] == 0
