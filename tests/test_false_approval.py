"""Synthetic regression fixtures, no image downloads or learning."""

import math

import numpy as np
import pytest

from tools.false_approval import MatchDraws, decide, flags, intervals, matched
from tools.false_approval_audit import band, criteria, describe
from tools.scale_verification import RADIUS


def box(x, w=200, h=200):
    return {"box": [x - w / 2, 200 - h / 2, x + w / 2, 200 + h / 2]}


def test_half_separation_ties_and_competitor():
    # Same offsets leave spacing unchanged; equality passes both checks.
    x = [box(110), box(310)]
    a = decide(x, [(210, 200), (410, 200)])
    assert a.scale and not a.fixed and a.cap and a.inside and a.competes
    b = decide(x, [(211, 200), (411, 200)])
    assert b.overreach and not b.cap and not b.inside and b.scale


def test_closed_rectangle_and_circle():
    x = [box(110, 200, 100), box(390)]
    z = decide(x, [(110, 300), (390, 200)])
    assert z.scale and z.elongated and not z.long_box and z.outside and not z.inside
    assert z.cap
    f = decide(x, [(110, 251), (390, 200)])
    assert f.scale and f.fixed and not f.inside and not f.outside and f.long_box
    assert decide(x, [(210, 250), (390, 200)]).inside


def test_noncontributing_elongation_and_missing():
    z = decide([box(110), box(390, 200, 60)], [(110, 280), (390, 200)])
    assert z.scale and z.long_box and not z.elongated
    for d, p in [
        ([None, box(320)], [(110, 200), (320, 200)]),
        ([box(110), box(320)], [None, (320, 200)]),
    ]:
        x = decide(d, p)
        assert not any((x.eligible, x.fixed, x.scale, x.cap, x.inside, x.long_box))


def test_distance_boundary_and_spacing():
    a = [box(110), box(390)]
    y = 200 + RADIUS
    below = math.nextafter(y, -math.inf)
    above = math.nextafter(y, math.inf)
    assert decide(a, [(110, below), (390, 200)]).fixed
    assert not decide(a, [(110, above), (390, 200)]).fixed
    assert not decide(a, [(230, 200), (260, 200)]).eligible


@pytest.mark.parametrize(
    ("a", "p", "kind", "why"),
    [
        ((2, 1), (2, 1), "reversal", "shared"),
        ((2, 2), (1, 2), "collapse", "good_pointer"),
        ((2, 0), (0, 2), "one_out", "residual"),
        ((0, 0), (0, 0), "two_out", "residual"),
        ((0, 2), (1, 2), "one_out", "good_pointer"),
    ],
)
def test_wrong_classes(a, p, kind, why):
    mask = np.zeros((518, 518), np.uint8)
    mask[200, [110, 390]] = a
    mask[301, [110, 390]] = p
    pts = [(110, 301), (390, 301)]
    x = decide([box(110), box(390)], pts)
    good, w = flags(x, pts, mask, [0, 1])
    assert not good and w[kind] and w[why]


def test_zero_and_all():
    scores = [1.0, 3.0, 2.0]
    e = [1, 0, 1]
    assert matched(scores, e, 0).tolist() == [0, 0, 0]
    assert matched(scores, e, 2).tolist() == [1, 0, 1]
    with pytest.raises(ValueError):
        matched(scores, e, 3)
    with pytest.raises(ValueError):
        matched(scores, e, 1.5)
    with pytest.raises(ValueError):
        matched([math.nan], [True], 1)
    job = MatchDraws([0], [False], [False], [True])
    assert job(np.ones((2, 1), int)).tolist() == [0.0, 0.0]


def test_uniform_ties_and_permutation():
    d = np.array([0, 1, 2, 2, 2, 4], float)
    e = np.array([0, 1, 1, 1, 1, 1], bool)
    ref = matched(d, e, 2)
    np.testing.assert_allclose(ref, [0, 1, 1 / 3, 1 / 3, 1 / 3, 0])
    idx = [4, 1, 5, 3, 0, 2]
    np.testing.assert_allclose(matched(d[idx], e[idx], 2), ref[idx])


def test_each_draw_recalculates_cutoffs_against_expanded_rows():
    r = np.random.default_rng(918)
    s = r.integers(7, size=28)
    e = r.random(28) < 0.8
    a = e & (r.random(28) < 0.6)
    y = r.random(28) < 0.5
    task = MatchDraws(s, e, a, y)
    ids = r.integers(28, size=(181, 28))
    counts = np.array([np.bincount(t, minlength=len(s)) for t in ids])
    observed = task(counts)
    expected = []
    for draw in ids:
        ref = matched(s[draw], e[draw], sum(a[draw]))
        expected.append(100 * np.mean((a[draw] - ref) * y[draw]))
    np.testing.assert_allclose(observed, expected, atol=1e-11)
    v = intervals([task, task], 28, 513)
    assert v[0] == v[1] and v[0]["adjusted"][0] <= v[0]["nominal"][0]


def test_constant_and_reject_noneligible():
    a = MatchDraws([1, 2], [True, True], [True, False], [True, True])
    assert intervals([a], 2, 20)[0]["constant"]
    with pytest.raises(ValueError):
        MatchDraws([1], [False], [True], [False])


def test_protected_reporting_and_decision_gate():
    assert [band(x, 97) for x in (9, 10, 87, 88)] == ["low", 10, 90, "high"]
    from collections import Counter

    assert (
        describe(97, Counter({"shared": 2, "good_pointer": 25, "residual": 70, "one_out": 97}), True)[
            "attribution"
        ]
        is None
    )
    c = {
        "scale": {"tp": 160, "fp": 40},
        "probes": {"cap": {"tp": 135, "fp": 15}},
        "equal": {"adjusted": [1, 2]},
    }
    assert all(criteria(c).values())
    c["probes"]["cap"]["fp"] = 16
    assert not criteria(c)["rates"]
    c["equal"]["adjusted"][0] = 0.0
    assert not criteria(c)["ranking"]


def test_full_and_tied_draws():
    weights = np.array([[4, 0, 0, 0], [0, 0, 0, 4], [2, 1, 0, 1]])
    for d in [[1, 1, 1, 1], [1, 2, 3, 4]]:
        y = np.array([True, False, True, False])
        a = MatchDraws(d, [True] * 4, [True, False, True, False], y)
        ref = []
        for w in weights:
            row = np.repeat(np.arange(4), w)
            z = matched(np.array(d)[row], [True] * 4, y[row].sum())
            ref.append(100 * np.mean(y[row] * (y[row] - z)))
        np.testing.assert_allclose(a(weights), ref)


def test_private_partition_suppression_and_bounds():
    from collections import Counter

    from tools.false_approval_audit import protect

    assert (
        describe(97, Counter({"shared": 5, "good_pointer": 32, "residual": 60, "one_out": 97}), True)[
            "pointer_correct"
        ]
        is None
    )
    group = {
        m: {
            k: {
                "movement": {"correct_added": v, "errors_added": b},
                "scale": {"tp": 110, "fp": 45},
                "probes": {"long_box": {"tp": 109, "fp": 44}},
            }
            for k, v, b in (("first", 55, 24), ("second", 55, 24 if m == "dino" else 25))
        }
        for m in ("dino", "owl")
    }
    p = protect(group, {"wrong": {"elongated": "low"}, "correct": {"elongated": "low"}})
    assert all(x == [0, 9] for x in p["dino"]["first"]["probes"]["long_box"].values())
    assert group["dino"]["first"]["probes"]["long_box"]["tp"] == 109
