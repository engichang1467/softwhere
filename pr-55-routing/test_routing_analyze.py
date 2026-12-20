"""End-to-end public checks of the ceiling statements on tiny, artificial panels."""
from fractions import Fraction as F
from itertools import product

import numpy as np
import pytest

import routing_analyze as ra


def toy(seed, classes=3, arms=3):
    rng = np.random.default_rng(seed)
    labels = np.tile(np.arange(classes), 8)
    n = 5
    pool = {}
    for j in range(arms):
        preds = rng.integers(classes, size=(n, len(labels)))
        i, u = [], []
        for y in range(classes):
            i.append(((preds == y) & (labels == y)).sum(1))
            u.append(((preds == y) | (labels == y)).sum(1))
        pool[j] = dict(intersection=np.array(i).T, union=np.array(u).T,
                       correct=(preds == labels).sum(1), pixels=np.full(n, len(labels)),
                       hits=rng.integers(0, 6, n), targets=np.array([6, 7, 5, 6, 6]))
    return ra.cohort(pool, tuple(pool), ["a", "b", "b", "c", "d"])


@pytest.mark.parametrize("k", range(12))
def test_every_witness_and_bound_brackets_attainable_maxima(k):
    batch = toy(k, 3+k%2, 2+k%3)
    hits = batch["hits"]
    n, a = hits.shape
    results = []
    for r in product(range(a), repeat=n):
        choice = np.array(r)
        score = ra.exact(batch, choice)
        count = int(hits[np.arange(n), choice].sum())
        results.append((score, count))
    top = max(h for _, h in results)
    constraints = {"weak":0, "near":top-1, "beyond":top+1, "maximum":top}
    cell, log = ra.assess(batch, constraints)
    assert cell["max_hits"] == top
    assert cell["components"] == 25
    assert cell["witness"] <= float(max(results)[0]) <= cell["upper"] <= cell["independent"]
    for k, threshold in constraints.items():
        v = cell["constraints"][k]
        if threshold > top:
            assert v["witness"] is v["upper"] is log["constrained"][k] is None
            continue
        ref = [(q,h) for q,h in results if h >= threshold]
        exact = max(ref)[0]
        assert v["witness"] <= float(exact) <= v["upper"] <= cell["upper"]
        p = log["constrained"][k]
        assert any(h == p["covered"] and ra.floor_pp(q) == v["witness"] for q,h in ref)
        assert sum(p["counts"]) == 4 and sum(p["images"]) == 5


@pytest.mark.parametrize("x", [F(1,3), F(3,2), F(0), F(50), F(2**53+1, 2**53)])
def test_rounding(x):
    assert F(str(ra.floor_pp(x))) <= x <= F(str(ra.ceil_pp(x)))
    assert F(str(ra.ceil_pp(x))) - F(str(ra.floor_pp(x))) <= F(1,10**8)


def test_dual_tampering(monkeypatch):
    c = np.array([[0,1],[0,1]], dtype=np.int64)
    h = np.array([[1,2],[0,1]], dtype=np.int64)
    monkeypatch.setattr(ra, "constrained", lambda *args: (F(0), F(0)))
    with pytest.raises(ValueError):
        ra.dual(c, h, 2, 3)


def test_all_equal_witness():
    b = toy(42)
    for key in ("I", "U", "hits", "correct"):
        b[key][:,1:] = b[key][:,:1]
    v, log = ra.assess(b, {"zero":0})
    assert abs(v["upper"] - v["witness"]) <= 1.1e-8
    assert v["constant_hits"] == v["max_hits"]
    assert log["supported"] == 1
