"""Synthetic boundary tests. No external model or dataset."""

import math

import numpy as np
import pytest

from tools.oi_mask_audit import classify
from tools.oi_verifier import (
    PANEL,
    RADIUS,
    ceiling,
    design,
    diagnose,
    draw_intervals,
    geometry,
    state,
    witness,
)
from tools.oi_verifier_audit import PINS, WORKER, check_pins
from tools.vg_blind_locate import digest
from tools.vg_retired_draw import write

ZERO = (0.0, 0.0)
TOP = [ZERO, (300.0, 0.0)]
OK = ("intended", "intended")
SWAP = ("alternate", "alternate")


def test_separation_boundary():
    for x, passes in [
        (RADIUS, True),
        (math.nextafter(RADIUS, 0), False),
        (math.nextafter(RADIUS, math.inf), True),
    ]:
        pts = [ZERO, (x, 0)]
        g = geometry(pts, pts)
        assert g.screens[3] == passes
        assert g.cause == ("accept" if passes else "spacing")
        assert g.detector == g.pointer == passes


def test_distance_boundary():
    for x, passes in [
        (RADIUS, True),
        (math.nextafter(RADIUS, 0), True),
        (math.nextafter(RADIUS, math.inf), False),
    ]:
        g = geometry(TOP, [(0, x), (300, 0)])
        assert g.screens[3] == passes
        assert g.cause == ("accept" if passes else "distance")


@pytest.mark.parametrize("bad", [(518, 1), (-1, 4), (math.nan, 0), (1, math.inf)])
def test_reject_range(bad):
    with pytest.raises(ValueError):
        geometry([None, bad], TOP)


@pytest.mark.parametrize(
    ("a", "b", "cause", "flags"),
    [
        (TOP, TOP, "accept", "1111111"),
        (TOP, TOP[::-1], "distance", "1010001"),
        (TOP, [ZERO, None], "missing", "0000000"),
        ([ZERO, ZERO], TOP, "joint", "1000000"),
        ([ZERO, (55, 0)], [ZERO, (85, 0)], "spacing", "1100100"),
        ([ZERO, (85, 0)], [ZERO, (55, 0)], "spacing", "1100010"),
        ([ZERO, (55, 0)], [ZERO, (55, 0)], "spacing", "1100000"),
    ],
)
def test_fixed_variants(a, b, cause, flags):
    d = geometry(a, b)
    assert d.screens == tuple(x == "1" for x in flags)
    assert d.cause == cause


def test_crossed_only_vs_both():
    a = [(50, 90), (130, 90)]
    b = [(90, 50), (90, 130)]
    g = geometry(a, b)
    assert g.direct and g.crossed and g.screens[3]
    h = geometry(TOP, TOP[::-1])
    assert not h.direct and h.crossed
    assert h.screens[-1] and not h.screens[3]


def test_mask_floor_and_reverse():
    m = np.zeros((518, 518), dtype=np.uint8)
    m[6, 5], m[72, 120] = 2, 1
    a = [(5.999, 6.999), (120.999, 72.0)]
    assert state(classify(a, m, [1, 0])[1]) == "aligned"
    assert state(classify(a, m, [0, 1])[1]) == "reversed"
    m[6, 5] = 0
    assert state(classify(a, m, [0, 1])[1]) == "one_out"
    assert state(("missing", "outside")) == "missing"


def test_wrong_identity_not_shared_outside():
    assert "shared_wrong_instance" in witness(SWAP, SWAP)
    assert "shared_wrong_instance" not in witness(("outside",) * 2, ("outside",) * 2)
    assert "shared_wrong_instance" not in witness(SWAP, OK)


def test_exchange_does_not_change_truth():
    g = [geometry(TOP, TOP[::-1])] * PANEL
    t, _, _ = diagnose(g, [OK, SWAP] * (PANEL // 2), [SWAP] * PANEL)
    assert t["tables"]["fixed"]["tp"] == 0
    assert t["tables"]["exchange"] == {"fp": 172, "tp": 172}
    assert t["rejections"]["distance"] == 172 and t["correspondence"]["crossed"] == 344


def test_factor_order():
    a = np.array([[0.1, 0.3, 0.4, 0.5]])
    assert np.allclose(design(a), [[0.1, 0.3, 0.4, 0.5, 0.15, 0.25, -0.1]])


def test_resampling_is_paired_and_reproducible():
    x = np.zeros((PANEL, 28))
    x[:6, 0] = 1
    x[:6, 1] = -1
    x[:, 2] = 0.25
    t = draw_intervals(x, 513)
    assert draw_intervals(x, 513) == t
    assert np.allclose(t[0]["adjusted"], [-v for v in t[1]["adjusted"][::-1]])
    assert t[0]["sparse"] and not t[0]["constant"]
    assert t[2]["constant"] and t[2]["nominal"] == [25.0, 25.0]


def test_oracle_limits():
    assert ceiling(0, 0, 0)["min_clean"] is None
    assert ceiling(PANEL, 0, 0)["min_clean"] == 0
    assert ceiling(0, PANEL - 10, 10)["min_clean"] is None
    assert 0 < ceiling(55, 6, 240)["min_clean"] < 240


@pytest.mark.parametrize("file", PINS)
def test_pins(tmp_path, file):
    pinned = {}
    for k in PINS:
        p = tmp_path / (k + ".json")
        write(p, {"revision": WORKER})
        pinned[k] = digest(p)
    check_pins(tmp_path, pinned)
    (tmp_path / (file + ".json")).write_text("{}")
    with pytest.raises(ValueError, match="changed parent"):
        check_pins(tmp_path, pinned)


def test_wrong_acceptance_categories():
    assert "other_error" in witness(SWAP, ("outside",) * 2)
    assert "correct_pointer" in witness(SWAP, OK)
    assert "other_error" not in witness(SWAP, SWAP)


def test_incomplete_pointer_and_concurrent_spacing():
    missing = geometry(TOP, [None, ZERO])
    same = geometry([ZERO, ZERO], [ZERO, ZERO])
    cells, _, _ = diagnose(
        [missing] + [same] * (PANEL - 1), [OK] * PANEL, [("missing", "outside")] + [OK] * (PANEL - 1)
    )
    assert cells["rejections"] == {"distance": 0, "missing": 1, "joint": 0, "spacing": PANEL - 1}
    assert cells["spacing"]["both"] == PANEL - 1
    assert cells["tables"]["omit_pointer"]["tp"] == cells["tables"]["omit_detector"]["tp"] == 0
