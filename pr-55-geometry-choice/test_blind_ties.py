"""Deterministic synthetic checks with an exhaustive reshuffle oracle."""

from fractions import Fraction as F
from itertools import permutations
import json

import numpy as np
import pytest

from blind_ties import sensitivity
from routing_cohorts import cohort


RULES = ("retain", "medoid", "spread")


def _fields(x):
    return {rule: np.array(x, np.int64) for rule in RULES}


def _fixture():
    # Three classes. Each error moves a pixel to the next class cyclically.
    truth = np.array([[8, 3, 6], [5, 7, 4], [10, 6, 8], [0, 0, 0]], np.int64)
    rows = {}
    for a in range(5):
        error = np.array([[(r+2*a+j*a+2*j) % (min(5, t[j]+1))
                           for j in range(3)] for r, t in enumerate(truth)])
        i = truth-error
        rows[a] = dict(intersection=i, union=truth+np.roll(error, 1, 1),
                       pixels=truth.sum(1), correct=i.sum(1), targets=np.array([6, 3, 8, 0]),
                       hits=np.array([6-a, a%4, (3*a+2)%9, 0]))
    b = cohort(rows, tuple(rows), [0, 1, 0, 2], grouped=False)
    s = dict(retain=np.array([[5, 5, 2, 0, 0], [8, 8, 0, 4, 4],
                              [1, 7, 7, 7, 1], [1, 1, 1, 1, 4]]),
             medoid=np.array([[9, 8, 8, 8, 8], [0, 7, 0, 0, 0],
                              [0, 1, 2, 1, 1], [6, 6, 5, 7, 6]]),
             spread=-np.array([[4, 4, 3, 4, 3], [3, 3, 3, 3, 3],
                               [2, 7, 1, 4, 9], [1, 3, 1, 1, 2]]))
    return b, s


def _oracle(b, s):
    # Select each image directly using Python integers. Compute the neutral
    # by pooling all distinct permutations of each observed arm multiset.
    n, arms, c = b["I"].shape
    matrix = s.tolist()
    components = sum(b["targets"].tolist())

    def pool(routes):
        def dense(key, j):
            return sum(int(b[key][r, arm, j]) for z in routes for r, arm in enumerate(z))
        m = F(100, c)*sum(F(dense("I", j), dense("U", j)) for j in range(c))
        h = sum(int(b["hits"][r, arm]) for z in routes for r, arm in enumerate(z))
        return m, F(100*h, components*len(routes)), h

    outcomes = {}
    for order in permutations(range(arms)):
        z = tuple(min(order, key=lambda a: -row[a]) for row in matrix)
        if z not in outcomes:
            m, h, covered = pool([z])
            nm, nh, _ = pool(set(permutations(z)))
            outcomes[z] = m-nm, h-nh
            if order == tuple(range(arms)):
                main = dict(counts=[z.count(j) for j in range(arms)],
                            ties=sum(row.count(max(row)) > 1 for row in matrix),
                            covered=covered, miou=float(m), crowded=float(h),
                            neutral_miou=float(nm), neutral_crowded=float(nh),
                            delta_miou=float(m-nm), delta_crowded=float(h-nh))
    assert sum(main["counts"]) == n
    for field, changes in zip(("range_miou", "range_crowded"), zip(*outcomes.values()), strict=True):
        main[field] = [float(min(changes)), float(max(changes))]
    return main


def test_all_orders_and_distinct_frequency_preserving_reshuffles():
    b, scores = _fixture()
    for x in (*b.values(), *scores.values()):
        x.flags.writeable = False
    actual = sensitivity(b, dict(reversed(list(scores.items()))))
    assert tuple(actual) == RULES
    assert json.loads(json.dumps(actual, allow_nan=False)) == actual
    for k in RULES:
        assert actual[k] == _oracle(b, scores[k])
    assert actual["retain"]["ties"] == 3
    assert actual["retain"]["counts"] == [2, 1, 0, 0, 1]
    assert actual["medoid"]["ties"] == 0  # Ties below first place do not count.
    assert actual["medoid"]["range_miou"] == [actual["medoid"]["delta_miou"]]*2


def _two():
    # Balanced binary class support. Each arm is perfect on at most one row.
    i = np.zeros((2, 5, 2), np.int64)
    i[0, 0] = i[1, 1] = 5
    return dict(I=i, U=10-i, hits=np.array([[6, 0, 0, 0, 0], [0]*5]), targets=np.array([6, 0]))


def test_ratio_of_expected_totals_and_neutral_changes_with_each_order():
    b = _two()
    s = _fields([[4, 4, 1, 0, 0], [1, 8, 7, 2, 2]])
    r = sensitivity(b, s)["retain"]
    # Both perfect versus both wrong after swapping. Averaging the ratios
    # gives 50, while (10+0)/(10+20) gives 1/3 for each pooled class.
    assert r["miou"] == r["crowded"] == 100.
    assert r["neutral_miou"] == float(F(100, 3))
    assert r["neutral_crowded"] == 50.  # Arm frequencies include sparse images.
    assert r["delta_miou"] == float(F(200, 3))
    # Reversing the tie selects arm one everywhere. Its own neutral matches.
    assert r["range_miou"] == [0., float(F(200, 3))]
    assert r["range_crowded"] == [0., 50.]


def test_priority_is_global_and_all_equal_orders_have_zero_delta():
    b = _two()
    s = _fields([[7, 7, 5, 6, 6], [8, 8, 2, 1, 1]])
    s["spread"].fill(np.iinfo(np.int64).min)
    for r in sensitivity(b, s).values():
        # Independent tie choices could select both correct or both wrong.
        assert r["counts"] == [2, 0, 0, 0, 0] and r["ties"] == 2
        assert r["covered"] == 6
        assert r["range_miou"] == r["range_crowded"] == [0., 0.]
        assert r["delta_miou"] == r["delta_crowded"] == 0.


def test_signed_extremes_and_negative_advantage_without_float_comparisons():
    lo, hi = np.iinfo(np.int64).min, np.iinfo(np.int64).max
    s = _fields([[hi-1, hi, lo, lo, lo], [lo+1, lo, lo, lo, lo]])
    with np.errstate(over="raise"):
        r = sensitivity(_two(), s)["spread"]
    assert r["ties"] == 0 and r["counts"] == [1, 1, 0, 0, 0]
    assert r["delta_miou"] == -float(F(100, 3))
    assert r["range_crowded"] == [-50., -50.]
    assert r["covered"] == 0


def test_large_panel_integer_totals_and_exact_subtraction_before_rounding():
    n, p = 2019, 130000
    # One swapped pixel per class in only one arm on one image.
    i = np.full((n, 5, 2), p, np.int64)
    i[0, 0] -= 1
    b = dict(I=i, U=2*p-i, hits=np.full((n, 5), 7, np.int64),
             targets=np.full(n, 8, np.int64))
    b["hits"][0, 0] = 6
    s = _fields([[1, 0, 0, 0, 0]]*n)
    for x in s.values():
        x[-1, 1] = 2
    r = sensitivity(b, s)["medoid"]
    chosen = F(100*(p*n-1), p*n+1)
    neutral = F(100*(p*n*n-n+1), p*n*n+n-1)
    assert r["counts"] == [n-1, 1, 0, 0, 0]
    assert r["miou"] == float(chosen) and r["neutral_miou"] == float(neutral)
    assert r["delta_miou"] == float(chosen-neutral) < 0
    assert r["delta_crowded"] == float(F(-100, n*n*8))


def test_single_image_and_class_with_positive_union_zero_intersection():
    b = dict(I=np.zeros((1, 5, 1), np.int64), U=np.full((1, 5, 1), 7, np.int64),
             hits=np.zeros((1, 5), np.int64), targets=np.array([6]))
    r = sensitivity(b, _fields([[3, 5, 5, 5, 4]]))["retain"]
    assert r["counts"] == [0, 1, 0, 0, 0] and r["ties"] == 1
    assert r["miou"] == r["crowded"] == r["neutral_miou"] == r["neutral_crowded"] == 0


def test_all_31_nonempty_winning_sets_against_direct_priority_scan():
    bits = np.arange(1, 32)[:, None] & (1 << np.arange(5))
    scores = _fields((bits > 0).astype(np.int64))
    d = np.arange(31*5, dtype=np.int64).reshape(31, 5) % 7
    i = np.stack((8-d, 9-d), axis=2)
    b = dict(I=i, U=i+2*d[:, :, None], hits=d, targets=np.full(31, 6, np.int64))
    r = sensitivity(b, scores)["medoid"]
    assert r["ties"] == 26 and r["counts"] == [16, 8, 4, 2, 1]
    deltas = []
    for order in permutations(range(5)):
        z = [next(j for j in order if row[j]) for row in bits]
        seen = sum(int(d[k, j]) for k, j in enumerate(z))
        # Average over the image rows holding each chosen arm fixed.
        null = F(sum(int(d[:, j].sum()) for j in z), 31)
        deltas.append(100*(seen-null)/(6*31))
    assert r["range_crowded"] == [float(min(deltas)), float(max(deltas))]


@pytest.mark.parametrize("bad", ["missing", "extra", "empty", "float", "unsigned", "masked",
                                 "wrong_rows", "wrong_arms", "bool", "narrow", "list"])
def test_reject_malformed_scores(bad):
    b, s = _fixture()
    if bad == "missing":
        del s["medoid"]
    elif bad == "extra":
        s["extra"] = s["retain"]
    elif bad == "empty":
        s = None
    elif bad in ("float", "unsigned", "bool", "narrow"):
        s["retain"] = s["retain"].astype(dict(float=float, unsigned=np.uint64, bool=bool,
                                              narrow=np.int32)[bad])
    elif bad == "masked":
        s["spread"] = np.ma.array(s["spread"])
    elif bad == "wrong_rows":
        s["retain"] = s["retain"][:-1]
    elif bad == "wrong_arms":
        s["medoid"] = s["medoid"][:, :4]
    elif bad == "list":
        s["retain"] = s["retain"].tolist()
    with pytest.raises(ValueError):
        sensitivity(b, s)


@pytest.mark.parametrize("bad", ["missing", "wrong_shape", "grouped", "wrong_units", "void",
                                 "zero_class", "lost_class", "excess", "negative", "overflow",
                                 "masked", "sparse", "overhit", "negative_hit", "no_crowds",
                                 "wrong_targets", "too_many_classes", "too_many_images", "zero_rows"])
def test_reject_invalid_panel_and_missing_support(bad):
    b, s = _fixture()
    if bad == "missing":
        del b["hits"]
    elif bad == "wrong_shape":
        b["U"] = b["U"][:, :4]
    elif bad == "grouped":
        b["unit"] = np.array([0, 1, 0, 2])
    elif bad == "wrong_units":
        b["unit"] = b["unit"][::-1]
    elif bad == "void":
        b["I"].fill(0)
        b["U"].fill(0)
    elif bad == "zero_class":
        b["I"][:, :, -1] = b["U"][:, :, -1] = 0
    elif bad == "lost_class":
        # The default order is supported, a later order picks only arm four.
        b["I"][:, 4, 0] = b["U"][:, 4, 0] = 0
        s["spread"].fill(0)
    elif bad == "excess":
        b["I"][0, 0, 0] = b["U"][0, 0, 0]+1
    elif bad == "negative":
        b["I"][0, 4, 0] = -1
    elif bad == "overflow":
        b["U"][0, 4, 0] = np.iinfo(np.int64).max
    elif bad == "masked":
        b["hits"] = np.ma.array(b["hits"])
    elif bad == "sparse":
        b["targets"][1] = 4
    elif bad == "overhit":
        b["hits"][1, 3] = 1
    elif bad == "negative_hit":
        b["hits"][1, 0] = -1
    elif bad == "no_crowds":
        b["hits"].fill(0)
        b["targets"].fill(0)
    elif bad == "wrong_targets":
        b["targets"] = b["targets"][:, None]
    elif bad == "too_many_classes":
        b["I"] = np.ones((4, 5, 151), np.int64)
    elif bad == "too_many_images":
        b["I"] = np.ones((2020, 5, 1), np.int64)
    elif bad == "zero_rows":
        b["I"] = b["I"][:0]
    with pytest.raises(ValueError):
        sensitivity(b, s)
