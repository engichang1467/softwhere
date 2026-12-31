"""Synthetic fixtures only. No learned model, weights, image or network needed."""

import math

import numpy as np
import pytest
from scipy.stats import binom

from tools.oi_fresh_score import lower
from tools.scale_frame import select
from tools.scale_power import EFFICACY, GATE, critical, power
from tools.scale_queue import jobs, ticket
from tools.scale_verification import (
    RADIUS,
    labels,
    paired,
    radius,
    screen,
    selected,
    tally,
    uncertainty,
)


def box(x, w=24, h=32):
    return {"box": [x - w / 2, 160 - h / 2, x + w / 2, 160 + h / 2]}


A = box(100)
B = box(370)
BIG = box(100, 120, 160)


def test_own_radius_can_tighten_and_loosen():
    assert radius(A) == 20 and radius(BIG) == 100
    v = screen([A, B], [(100, 181), (370, 160)])
    assert v.fixed and not v.scale
    v = screen([BIG, B], [(100, 250), (370, 160)])
    assert not v.fixed and v.scale
    assert v.radii == (100, 20)
    assert not screen([BIG, B], [(100, 250), (370, 181)]).scale


def test_unchanged_spacing_and_direct_correspondence():
    assert not screen([BIG, B], [(370, 160), (100, 160)]).scale
    v = screen([BIG, box(110, 120, 160)], [(25, 160), (190, 160)])
    assert not v.scale and not v.fixed
    v = screen([BIG, box(230, 120, 160)], [(150, 160), (160, 160)])
    assert not v.scale and not v.fixed


def test_equality_and_adjacent_radii():
    for y, expected in [
        (180.0, True),
        (math.nextafter(180.0, math.inf), False),
        (math.nextafter(180.0, 0), True),
    ]:
        v = screen([A, B], [(100, y), (370, 160)])
        assert v.scale is expected and v.fixed
    # Boundary at zero avoids cancellation in distance.
    x = {"box": [0, 0, 10, 10]}
    assert radius(x) == math.hypot(5, 5)
    assert screen([x, B], [(0, 0), (370, 160)]).scale
    assert 73 < RADIUS < 74


def test_missing_and_invalid_coordinates():
    for pair, ptr in [([None, B], [(10, 10), (370, 160)]), ([BIG, B], [None, (370, 160)])]:
        d = screen(pair, ptr)
        assert not d.scale and not d.fixed
    with pytest.raises(ValueError):
        screen([box(2), B], [(0, 0), (370, 160)])
    with pytest.raises(ValueError):
        screen([A, B], [(math.nan, 0), (370, 160)])
    with pytest.raises(ValueError):
        screen([A, box(370, 0)], [(100, 160), (370, 160)])


def test_recompute_on_selected_boxes():
    alt = box(370, 120, 160)
    original, first, second = selected([[A, None], [A, alt]])
    assert original == second == [A, A]
    assert first == [A, alt]
    result = screen(first, [(100, 160), (370, 249)])
    assert result.radii == (20, 100) and result.scale and not result.fixed


def test_masks_do_not_change_decisions():
    v = screen([A, B], [(100, 160), (370, 160)])
    mask = np.zeros((518, 518), dtype=np.uint8)
    mask[160, 100], mask[160, 370] = 1, 2
    ptr = [(100, 160), (370, 160)]
    assert labels(v, ptr, mask, [0, 1]) == (True, True, True, True, 1)
    assert labels(v, ptr, mask, [1, 0]) == (False, False, True, True, 1)


def test_direction_of_movements():
    r, d = tally([[1, 1, 0, 1, 2], [1, 0, 1, 0, 1], [0, 0, 1, 0, 1], [0, 1, 0, 1, 3], [1, 1, 0, 1, 2]])
    assert [
        r["change"][k] for k in ("correct_added", "correct_lost", "errors_added", "errors_removed")
    ] == [2, 1, 1, 1]
    assert r["change"]["p"] == pytest.approx(0.5)
    assert np.array_equal(d[:, 0] + d[:, 1], d[:, 2])
    assert paired(0, 0) == 1 and paired(7, 0) < EFFICACY < paired(6, 0)
    assert paired(0, 80) == 1


def test_thresholds_exact():
    for p, alpha in ((0.5, EFFICACY), (0.9, GATE), (0.2, GATE)):
        for n, k in enumerate(critical(500, p, alpha)):
            assert binom.sf(k - 1, n, p) <= alpha < binom.sf(k - 2, n, p)
    assert lower(48, 48, GATE) < 0.9 <= lower(49, 49, GATE)


def test_joint_power():
    t = power(1000, 0.1, 0.04, 0.97, 0.3)
    assert t["paired"] == pytest.approx(0.95986508781578)
    assert t["gate"] == pytest.approx(0.993892634271)
    assert t["all"] == pytest.approx(0.81503088834785)
    assert power(30, 0, 0, 0.99, 1)["paired"] == 0
    assert power(100, 0.1, 0.05, 0.90, 0)["gate"] == 0
    with pytest.raises(ValueError):
        power(80, 0.01, 0.02, 0.93, 0.3)


def test_photo_weights_match_direct():
    p = np.arange(140).reshape(35, 4) % 3 - 1
    q = uncertainty(p, 521)
    draws = np.random.default_rng(115).integers(len(p), size=(521, len(p)))
    assert np.allclose(
        np.quantile(p[draws].mean(1) * 100, [0.025, 0.975], axis=0).T, [c["nominal"] for c in q]
    )
    assert uncertainty(np.zeros((30, 1), int), 100)[0]["constant"]


def test_author_and_identity_exclusions():
    pool = [
        {
            "key": str(i),
            "md": str(i),
            "id": str(i),
            "author": str(i // 2),
            "group": "eligible",
            "noun": "toy",
        }
        for i in range(10)
    ]
    assert len(select(pool, ["eligible"])) == 5
    assert select(pool, ["eligible"]) == select(pool[::-1], ["eligible"])
    assert select(pool, ["other"]) == []


def test_tickets_and_repeats():
    rows = [
        {
            "rgb": str(i),
            "noun": "toy",
            "colors": ["red", "green"],
            "rects": [[0, 0, 1, 1], [2, 2, 3, 3]],
            "areas": [1, 1],
            "order": [1, 0],
        }
        for i in range(20)
    ]
    for name in ("clip", "dino", "owl"):
        q = jobs(rows, name)
        assert len(q) == 56 and len({(r["rgb"], r["text"]) for r in q}) == 40
        assert all(set(r) == {"id", "rgb", "text"} for r in q)
        assert [r["text"] for r in q if r["id"] == ticket(name, 0, 2)] == ["the green toy"]


def test_empty_and_malformed():
    v, _ = tally([[0, 0, 0, 0, 4], [1, 1, 0, 0, 0]])
    assert v["radii"] == [1, 0, 0, 0, 1]
    assert v["scale"]["precision"] is None and not v["scale"]["passes"]
    assert v["change"]["p"] == 1
    with pytest.raises(ValueError):
        tally([[1, 0.9, 0, 0, 4]])


def test_mixed_and_identical_radius():
    from tools.scale_verification import Screen

    zero = np.zeros((518, 518), np.uint8)
    for radii, kind in [((RADIUS, RADIUS), 0), ((20, 100), 3), ((None, 45), 4)]:
        decision = Screen((None, None), radii, False, False)
        assert labels(decision, [None, None], zero, [0, 1])[-1] == kind


def test_all_four_must_pass():
    from tools.scale_verification import report

    y = [[True, True, False, True, 2]] * 64
    z = [[True, True, False, False, 2]] * 64
    cells = {"dino": [z, y, y], "owl": [z, y, z]}
    stats = report(cells)
    assert not stats["efficacy"] and not stats["safety"]
    assert stats["cells"]["owl"]["first"]["scale"]["passes"]


@pytest.mark.parametrize("field", ["noun", "rects", "paths", "credit"])
def test_preflight_requires_reconstructed_metadata(field, monkeypatch, tmp_path):
    from tools import scale_screen as screening

    rows = [dict(key="a", noun="bird", rects=[], paths=["a", "b"], credit=["owner"])]
    monkeypatch.setattr(screening, "metadata", lambda _: rows)
    monkeypatch.setattr(screening, "select", lambda candidates, mode: candidates)
    screening.check_frame(tmp_path, rows)
    with pytest.raises(ValueError, match="frame reconstruction"):
        screening.check_frame(tmp_path, [dict(rows[0], **{field: "changed"})])
