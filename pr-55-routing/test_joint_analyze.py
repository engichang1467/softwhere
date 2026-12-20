"""Synthetic combined endpoint checks with full assignment enumeration."""
from copy import deepcopy
from itertools import product

import numpy as np
import pytest

import joint_analyze as m
from test_routing_analyze import toy


@pytest.mark.parametrize("n", range(12))
def test_exact_two_seed_contrasts(n):
    k = (2, 5)[n%2]
    b0, b1 = (toy(seed, 3, k) for seed in (n, n+17))
    certs = [m.construct(b["I"], b["U"]) for b in (b0, b1)]
    out = m.envelope(b0, b1, *certs)
    m.validate_quality(b0, b1, *certs, out)
    h0, h1 = (b["hits"] for b in (b0, b1))
    f0, f1 = 8+n%2, 7+n%3
    summary = m.summarize(h0, h1, f0, f1)
    candidates, quality = [], []
    for indexes in product(range(k), repeat=len(h0)):
        route = np.array(indexes)
        a, b = [int(h[np.arange(len(route)),route].sum()) for h in (h0,h1)]
        candidates.append((min(a-f0,b-f1), a+b, a, b))
        quality.append((m.exact(b0,route)+m.exact(b1,route))/2)
    best = max(candidates)
    assert (summary["margin"], summary["best0"], summary["best1"]) == (best[0], best[2], best[3])
    assert summary["maxsum"] == max(row[1] for row in candidates)
    assert out["witness"] <= float(max(quality)) <= out["upper"]
    bad = deepcopy(out)
    bad["evaluations"]["first"]["hits1"] += 1
    with pytest.raises(ValueError):
        m.validate_quality(b0, b1, *certs, bad)


@pytest.mark.parametrize("k", [3,4])
def test_reject_other_pools(k):
    b = toy(0, 3, k)
    cert = m.construct(b["I"], b["U"])
    with pytest.raises(ValueError):
        m.envelope(b, b, cert, cert)
    with pytest.raises(ValueError):
        m.summarize(b["hits"], b["hits"], 3, 3)


def test_sum_does_not_guarantee_feasibility():
    # Exact maximum summed hit count clears both thresholds combined,
    # yet all routes miss at least one of the two individual thresholds.
    r = m.summarize(np.array([[8,1]]), np.array([[1,9]]), 3, 3)
    assert r["maxsum"] == 10
    assert r["margin"] == -2 and (r["best0"], r["best1"]) == (1,9)


def test_less_extreme_unsupported_choice():
    r = m.summarize(np.array([[8,3,0,1,3]]), np.array([[0,3,8,1,3]]), 3, 3)
    assert r["maxsum"] == 8 and r["margin"] == 0
    assert r["frontier_size"] == 3 and (r["best0"], r["best1"]) == (3,3)
