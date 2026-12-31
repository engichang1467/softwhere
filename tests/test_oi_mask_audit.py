"""Synthetic-only regression and exact inference fixtures. No data or GPU dependencies."""

import math

import numpy as np
import pytest

from tools import oi_mask_audit as a
from tools.natural_power import critical, power
from tools.oi_natural_panel import color_map, language, mode, tasks
from tools.synthetic_panel import SIZE


def artificial(shift=False):
    return {
        "rgb": "0" * 64,
        "rects": [[0.05, 0.45, 0.32, 0.8], [0.56, 0.12, 0.98, 0.44]],
        "noun": "ball",
        "colors": ["red", "blue"],
        "areas": [8, 12],
        "order": [1, 0] if shift else [0, 1],
    }


def test_attribute_visibility():
    z = language(artificial(True))
    assert z == {
        "color": ["the blue ball", "the red ball"],
        "axis": ["the ball on the right", "the ball on the left"],
        "size": ["the larger ball", "the smaller ball"],
        "blind": ["an object"],
        "noun": ["the ball"],
    }
    r = artificial()
    r["areas"] = [10, 11]
    r["rects"] = [[0.1, 0.77, 0.3, 0.94], [0.2, 0.08, 0.4, 0.32]]
    assert "size" not in language(r)
    assert language(r)["axis"] == ["the ball at the bottom", "the ball at the top"]


def test_categorical_hsv_rules():
    pixels = np.array(
        [
            [
                [0, 0, 0],
                [255, 255, 255],
                [110, 110, 110],
                [255, 0, 0],
                [0, 0, 255],
                [0, 255, 0],
                [50, 0, 0],
                [85, 43, 0],
                [200, 200, 0],
            ]
        ],
        np.uint8,
    )
    assert color_map(pixels).tolist() == [[8, 9, 10, 0, 4, 3, 8, 7, 2]]
    assert mode(np.array([0, 0, 3, 4]), 0.5) == "red"
    assert mode(np.array([0, 0, 3, 4]), 0.501) is None
    assert mode(np.array([1, 3]), 0.1) is None


def test_separated_inference_tasks():
    rows = [artificial(i % 2) for i in range(17)]
    for m, count in (("dino", 17 * 8 + 32), ("owl", 17 * 8 + 32), ("clip", 17 * 2 + 16)):
        t = tasks(rows, m)
        assert t == tasks(rows, m)
        assert len(t) == len({v["id"] for v in t}) == count
        assert all(set(j) == {"text", "rgb", "id"} for j in t)
        if m == "clip":
            assert all(j["text"] in ["the red ball", "the blue ball"] for j in t)


def test_same_photo_reverse_and_mask_boundaries():
    mask = np.zeros((SIZE, SIZE), np.uint8)
    mask[:10, :10] = 1
    mask[10:20, 10:20] = 2
    pts = [[9.999, 4], [10, 10]]
    assert a.classify(pts, mask, [0, 1])[0] == "both"
    assert a.classify(pts, mask, [1, 0])[0] == "reversed"
    assert a.classify(pts[:1] * 2, mask, [1, 0])[0] == "collapsed"
    assert a.classify([None, [10, 0]], mask, [0, 1])[1] == ("missing", "outside")
    assert a.strip([[10, 10], [10, 4]]) == [[10, 4], [10, 10]]
    assert a.strip([None, pts[1]]) == [pts[1], None]
    for x in (-1, 518, math.inf, math.nan):
        with pytest.raises(ValueError):
            a.classify([[x, 1], None], mask, [0, 1])
    with pytest.raises(ValueError):
        a.classify(pts, mask, [0, 0])


def test_agreement_radius_separation_and_order():
    d = 0.10 * math.hypot(SIZE, SIZE)
    original = [[0, 0], [400, 400]]
    assert a.agrees(original, [[d, 0], [400, 400]])
    assert not a.agrees(original, [[d + 0.001, 0], [400, 400]])
    assert not a.agrees(original, original[::-1])
    assert not a.agrees(original, [None, original[1]])
    assert a.agrees([[0, 0], [d, 0]], [[0, 0], [d, 0]])
    assert not a.agrees([[0, 0], [d - 0.01, 0]], [[0, 0], [d, 0]])


@pytest.mark.parametrize("m", [0, 1, 5, 6, 29, 70, 135, 219, 450])
def test_nonrandomized_tail(m):
    j = critical(m)
    assert sum(math.comb(m, k) for k in range(j, m + 1)) * 40 <= 2**m
    assert sum(math.comb(m, k) for k in range(j - 1, m + 1)) * 40 > 2**m


def test_power_against_reference():
    assert power(450, 0.10, 0.30) == pytest.approx(0.9707859586293855, abs=1e-12)
    assert power(450, 0.0, 0.30) < 0.025
    assert 2 * power(450, 0.1, 0.50) - 1 < 0.80
    assert power(450, 0, 0) == 0
    assert power(450, 1, 1) == 1
    with pytest.raises(ValueError):
        power(450, 0.5, 0.2)


def test_paired_success_and_bootstrap():
    assert a.signed_test([True] * 5, [False] * 5)["pass"] is False
    assert a.signed_test([True] * 6, [False] * 6)["pass"] is True
    assert a.signed_test([1, 0], [1, 0])["p"] == 1.0
    assert not a.signed_test([False] * 6, [True] * 6)["pass"]
    values = np.tile(np.array([[1, 0], [-1, 1], [0, 0]]), (150, 1))
    r = np.random.default_rng(111)
    sums = []
    for _ in range(751):
        hist = np.bincount(r.integers(450, size=450), minlength=450)
        sums.append(hist @ values / 450 * 100)
    expected = np.percentile(sums, [2.5, 97.5, 1.25, 98.75], axis=0).T
    np.testing.assert_allclose(expected, a.paired_intervals(values, 751))
    with pytest.raises(ValueError):
        a.paired_intervals(values[:200])


def test_acceptance_and_missingness():
    case = a.screen([1, 0, 0, 1], [1, 0, 1, 0])
    assert [case[k] for k in ("tp", "fp", "fn", "tn")] == [1] * 4
    assert case["yield"] == 0.25 and case["recall"] == case["precision"] == 0.5
    empty = a.screen([False] * 450, [False] * 450)
    assert empty["precision"] is None and empty["precision_lower"] == 0 and not empty["pass"]
    assert a.screen([True] * 450, [True] * 450)["pass"]
    assert not a.screen([True] * 450, [True] * 90 + [False] * 360)["pass"]
    assert not a.screen([True] * 405 + [False] * 45, [True] * 450)["pass"]


def test_screen_bounded_perturbations():
    assert len(a.perturb([450, 0, 0], 1)) == 3
    r = a.perturb([90, 45, 315])
    assert (87, 48, 315) in r and (86, 49, 315) not in r
    assert all(
        sum(row) == 450
        and min(row) >= 0
        and sum(abs(x - y) for x, y in zip(row, (90, 45, 315), strict=True)) <= 6
        for row in r
    )
    model = {
        "primary": a.signed_test([True] * 450, [False] * 450),
        "proxy": a.screen([True] * 450, [True] * 450),
    }
    bounds = a.robustness(model)
    assert bounds["signal"] == bounds["gate"] == [True, True]
    assert bounds["gain"][0] == pytest.approx(100 * 444 / 450)


def test_no_individual_export():
    with pytest.raises(ValueError):
        a.public({"secret": "do not release"})
    assert a.stratum(list(range(29)), {}) is None
    selection = {k: [False] * 15 + [True] * 15 for k in ("color", "blind", "sorted", "accepted")}
    assert a.stratum(list(range(30)), selection) == {"n": 30, "rates": [50] * 4}
