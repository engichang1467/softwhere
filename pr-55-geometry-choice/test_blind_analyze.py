"""Integration checks for PR55 position-only choices on synthetic observations."""
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

import blind_analyze as run


def toy(seed):
    rng = np.random.default_rng(seed)
    n, c = 9, 4
    labels = np.tile(np.arange(c), 6)
    pool = {}
    for name in run.ARMS + run.BASES:
        guess = rng.integers(c, size=(n, len(labels)))
        i, u = [], []
        for y in range(c):
            i.append(((guess == y) & (labels == y)).sum(1))
            u.append(((guess == y) | (labels == y)).sum(1))
        pool[name] = dict(intersection=np.array(i).T, union=np.array(u).T,
                          correct=(guess == labels).sum(1), pixels=np.full(n, len(labels)),
                          hits=rng.integers(0, 6, n), targets=np.array([6, 7, 5, 8, 7, 8, 7, 6, 8]),
                          sites=np.stack([rng.choice(1369, 72, replace=False) for _ in range(n)]))
    return pool


def test_protocol():
    protocol = Path(__file__).with_name("blind_protocol.md").read_bytes()
    assert sha256(protocol).hexdigest() == run.PROTOCOL


@pytest.mark.parametrize("seed", range(5))
def test_only_sites_are_consulted(seed):
    pool = toy(seed)
    scores, w = run.decide(*run.layouts(pool, np.arange(9)))
    order = np.arange(8,-1,-1)
    for arm in run.ARMS + ("frozen",):
        pool[arm] = {"sites":pool[arm]["sites"][:, ::-1]}
    del pool["lookwhere"], pool["grid"]
    alt, z = run.decide(*run.layouts(pool, order))
    assert run.digests(w) == run.digests({k:v[order] for k,v in z.items()})
    for name in run.RULES:
        assert np.array_equal(scores[name], alt[name][order])
        assert np.array_equal(w[name], scores[name].argmax(1))


@pytest.mark.parametrize("seed", range(4))
def test_shuffled_choice_reference_is_ratio_of_expected_counts(seed):
    pool, order = toy(seed), np.arange(9)
    seq = list("abcdeefgh")
    batch = run.ordered_counts(pool, run.ARMS, order, seq)
    assert batch["targets"][2] == 0 and not batch["hits"][2].any()
    assert len(batch["targets"]) == 9
    route = np.random.default_rng(seed).integers(0, 5, 9)
    # Cyclic shifts achieve the same marginals as a uniform permutation.
    sums = {}
    for name in ("I","U","hits"):
        sums[name] = sum(batch[name][order, np.roll(route,t)].sum(0) for t in range(9))
    zero = run.frequency_reference(batch, route)
    np.testing.assert_allclose(zero["neutral_miou"], 100*np.mean(sums["I"]/sums["U"]))
    np.testing.assert_allclose(zero["neutral_crowded"], 100*sums["hits"]/(9*batch["targets"].sum()))


@pytest.mark.parametrize("how", ["same","duplicate","float","overflow","negative","shape"])
def test_integrity(how):
    pool, order = toy(37), np.arange(9)
    a = pool["exchange"]
    if how == "same":
        order[1] = order[0]
    elif how == "float":
        a["sites"] = a["sites"].astype(float)
    elif how == "overflow":
        a["sites"] = a["sites"].astype(np.uint64)
        a["sites"][0,0] = np.iinfo(np.uint64).max
    elif how == "negative":
        a["sites"][2,1] = -1
    elif how == "shape":
        a["sites"] = a["sites"][:,:-1]
    else:
        a["sites"][0,0] = a["sites"][0,1]
    with pytest.raises(ValueError):
        run.decide(*run.layouts(pool,order))


@pytest.mark.parametrize("error", ["counts","ties","covered","miou","neutral_miou",
                                    "delta_crowded","range_miou","adj_crowded"])
def test_independent_exact_check_detects_invalid_reports(error):
    seq = list("abcdeefgh")
    pool, order = toy(7), np.arange(9)
    batch = run.ordered_counts(pool, run.ARMS, order, seq)
    scores, winners = run.decide(*run.layouts(pool, order))
    cell = run.blind_ties.sensitivity(batch, scores)["retain"]
    route = winners["retain"]
    intervals = {}
    for key in run.METRICS:
        intervals.update({"delta_"+key:cell["delta_"+key], "ci_"+key:[-15,15],
                          "adj_"+key:[-30,30]})
    run.validate_point(batch,route,cell,intervals,scores["retain"])
    if error.startswith("adj_"):
        intervals[error] = [-2,1]
    elif error.startswith("range_"):
        cell[error] = [110,120]
    elif error == "counts":
        cell["counts"] = [0]*5
    else:
        cell[error] += 1
    with pytest.raises(ValueError):
        run.validate_point(batch,route,cell,intervals,scores["retain"])
