"""Outcome-free tests of the archive census, frozen contrast and power plan."""

import math

import numpy as np
import pytest
from scipy.stats import binom

from tools.instance_archive import band, coverage
from tools.instance_power import ALPHA, CALIBRATION, combine, curve, design
from tools.instance_support import (
    IMAGE,
    SIDE,
    apply_cutoff,
    calibrate,
    exclusive,
    field_result,
    fixtures,
    ranks,
    weights,
    witness,
)
from tools.scale_power import critical


def test_archive_geometry_without_scores_or_ids():
    a = {"candidate": 1, "box": [0, 0, 150, 140]}
    b = {"candidate": 2, "box": [250, 50, 400, 400]}
    c = {"candidate": 1, "box": [1, 0, 150, 140]}
    z = coverage([[a, b], [c, b]])
    assert z["shared_index"] and z["shared_geometry"] and not z["first"]
    z = coverage([[a, b], [b, a]])
    assert all(z[k] for k in ("original", "first", "second"))
    assert not coverage([[None, None], [b, None]])["original"]


def test_counts():
    assert [band(k, 654) for k in (0, 1, 10, 644, 645, 654)] == [
        "low",
        "low",
        10,
        "high",
        "high",
        "high",
    ]
    with pytest.raises(ValueError):
        band(-1, 654)


def test_peak_collision_witness():
    boxes, a, b = witness()
    r, t = field_result(a, boxes), field_result(b, boxes)
    assert r["peaks"] == t["peaks"] and r["spacing"] and t["spacing"]
    assert np.array_equal(a.max((1, 2)), b.max((1, 2)))
    assert r["margin"] > 0 > t["margin"] and r["accept"] and not t["accept"]
    assert np.array_equal(np.sort(a.reshape(2, -1)), np.sort(b.reshape(2, -1)))


def test_controls():
    rows = fixtures()
    assert {k for k, v in rows.items() if v["accepted"]} == {
        "supports_assignment",
        "co_permute",
        "monotone",
    }
    assert rows["supports_assignment"] == rows["monotone"]
    assert rows["swap_queries"]["margin"] < 0
    assert rows["duplicate"]["margin"] <= 0
    assert rows["constant"]["margin"] == 0
    assert rows["missing"]["margin"] is None


@pytest.mark.parametrize("kind", ["badshape", "nonfinite", "dtype", "box"])
def test_invalid(kind):
    z, x, _ = witness()
    if kind == "badshape":
        x = x[:, :-1]
    if kind == "nonfinite":
        x[0, 0, 0] = float("nan")
    if kind == "box":
        z[0, 0] = -1
    if kind == "dtype":
        x = x.astype(float)
    with pytest.raises(ValueError):
        field_result(x, z)


def test_subpixel_and_overlap():
    a = [0.25, 2.5, 30.5, 52]
    b = [18.75, 10, 54, 55.25]
    both = (30.5 - 18.75) * (52 - 10)
    w, sizes, ok = exclusive(a, b)
    assert ok
    assert np.allclose(sizes, [(30.5 - 0.25) * 49.5 - both, (54 - 18.75) * (55.25 - 10) - both])
    assert math.isclose(weights([0.1, 0.2, 0.6, 0.8]).sum(), 0.30)
    assert np.all(w.sum(0) <= 1 + 1.0e-9)
    assert np.allclose(w[0], weights(a) - weights([18.75, 10, 30.5, 52]))


def test_area_boundary():
    assert exclusive([0, 0, 16, 16], [50, 50, 66, 66])[2]
    assert not exclusive([0, 0, 16, 15.99], [50, 50, 66, 66])[2]
    assert exclusive([0, 0, 100, 100], [10, 0, 110, 100])[2]
    assert not exclusive([0, 0, 100, 100], [9, 0, 109, 100])[2]
    assert not exclusive([0, 0, 300, 300], [50, 50, 66, 66])[2]
    assert not exclusive([0, 0, 300, 300], [0, 0, 300, 300])[2]


def test_coordinates_and_orientation():
    b, x, _ = witness()
    r = field_result(x, b)
    assert np.allclose(r["peaks"][0], np.array([88.5, 176.5]) * IMAGE / SIDE)
    assert field_result(x.transpose(0, 2, 1), b[:, [1, 0, 3, 2]])["margin"] == pytest.approx(
        r["margin"]
    )
    assert field_result(x[:, :, ::-1], b[:, [2, 1, 0, 3]] * [-1, 1, -1, 1] + [IMAGE, 0, IMAGE, 0])[
        "margin"
    ] == pytest.approx(r["margin"])
    assert not field_result(x, b[[0, 0]])["accept"]


def test_tied_maximum_first():
    b, x, _ = witness()
    x[0, 0, 0] = 2
    assert np.allclose(field_result(x, b)["peaks"][0], np.array([0.5, 0.5]) * IMAGE / SIDE)


def test_calibration_tie_breaks_by_domain():
    keys = ["a", "b", "c", "d"]
    scores = [0.3, 0.2, 0.2, None]
    accept = [False, True, False, False]
    t = calibrate(scores, accept, keys, "fixed", "a")
    assert t == calibrate(scores[::-1], accept[::-1], keys[::-1], "fixed", "a")
    assert t[1] == min(x for x in ranks(scores, keys, "fixed", "a", "calibration") if x)
    assert t[1] not in ranks(scores, keys, "fixed", "a", "validation")
    assert apply_cutoff([0, None, 0.5], ["x", "y", "z"], t, "fixed", "a") == [True, False, False]


def test_calibration_extremes():
    t = calibrate([0.2, None], [True, False], ["a", "b"], "seed", "setting")
    assert t == ("all", None) and apply_cutoff([0.4, None], ["x", "y"], t, "seed", "setting") == [
        True,
        False,
    ]
    with pytest.raises(ValueError):
        calibrate([0.2], [False], ["a"], "seed", "setting")
    with pytest.raises(ValueError):
        calibrate([None], [True], ["a"], "seed", "setting")
    with pytest.raises(ValueError):
        ranks([0.1, 0.2], ["x", "x"], "seed", "a", "calibration")


def test_grid_and_lower_bound():
    plan = design([654, 10000, 10500, 11000])
    assert CALIBRATION == 4615 and plan["validation"] == 10500
    assert plan["photos"] == 15115 and plan["requests"] == 90786
    assert plan["joint"][1]["floor"] == pytest.approx(0.76284369181)
    assert plan["joint"][2]["floor"] == pytest.approx(0.80889577128)
    assert (
        16 * math.exp(-2 * CALIBRATION * (0.025**2))
        <= 0.05
        < 16 * math.exp(-2 * (CALIBRATION - 1) * (0.025**2))
    )
    assert combine(1, 1, 1) == 1 and combine(1, 0.5, 1) == 0


def test_power_boundaries():
    assert critical(49, 0.9, ALPHA)[48:50].tolist() == [49, 49]
    assert curve([654], "gate", 0.30, 0.95)[654] == pytest.approx(0.466631381885)
    assert curve([300], "useful", 0, 0)[300] == 0
    assert curve([100], "shared", 0.10, 0)[100] <= ALPHA
    with pytest.raises(ValueError):
        curve([100], "useful", 0.01, 0.02)
    assert curve([20], "useful", 1, 1)[20] == 1
    for n in (0, 20, 100):
        x = critical(100, 0.5, ALPHA)[n]
        assert binom.sf(x - 1, n, 0.5) <= ALPHA < binom.sf(x - 2, n, 0.5)


def test_feasible_marginals():
    from tools.instance_power import compatible

    assert compatible("gate", 0.30, 0.95)
    assert not compatible("gate", 0.30, 0.99)
    assert compatible("shared", 0.015, 0.005)


def test_release_guards():
    from tools.instance_support import check_partitions, operational_cutoff

    with pytest.raises(ValueError):
        operational_cutoff([1], [True], ["z"], "s", "slot")
    with pytest.raises(ValueError):
        apply_cutoff([1], ["x"], None, "s", "slot")
    rows = [dict.fromkeys(("source", "author", "component"), str(i)) for i in range(15115)]
    banned = {field: set() for field in ("source", "author", "component")}
    check_partitions(rows[:4615], rows[4615:], banned)
    with pytest.raises(ValueError):
        check_partitions(rows[:4615], rows[4614:-1], banned)
    banned["author"] = {"666"}
    with pytest.raises(ValueError):
        check_partitions(rows[:4615], rows[4615:], banned)


@pytest.mark.parametrize("polarity", [1, -1])
def test_means_match_exact_histogram(polarity):
    boxes, positive, negative = witness()
    actual = field_result(positive if polarity > 0 else negative, boxes)
    n = SIDE * SIDE
    count = (144 - 32) * (272 - 80) - 1
    low = count / 2
    high = n - 1 - count / 2
    first, other = (high, low) if polarity > 0 else (low, high)
    assigned = (count * first + n - 0.5) / ((count + 1) * n)
    competitor = (count * other + (n - 1) / 2) / ((count + 1) * n)
    np.testing.assert_allclose(
        actual["matrix"], [[assigned, competitor], [competitor, assigned]], rtol=0, atol=1.0e-11
    )
