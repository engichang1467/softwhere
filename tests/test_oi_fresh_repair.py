"""No network, foundation models, private archives or device required."""

import math
from itertools import product

import numpy as np
import pytest

from tools.oi_failure import choose, collision, repair_choices
from tools.oi_fresh import independent, stamp, suffix
from tools.oi_fresh_queue import jobs, ticket
from tools.oi_fresh_score import (
    bootstrap,
    contrast,
    matched,
    opportunities,
    outcome,
    summarize,
    upper,
    verification,
)
from tools.oi_train_frame import rank
from tools.repair_power import ALPHA, BETS, cutoffs, evidence, power


def box(x, width=20):
    return {"box": [x, 0, x + width, 20]}


def test_threshold_is_asymmetric():
    top = box(0)
    half = box(0, 10)
    assert not collision([top, half])
    assert choose([top, top], half, 0) == ([top, half], True)
    assert not choose([top, top], box(0, 11), 1)[1]
    assert not choose([top, top], None, 0)[1]
    assert not choose([top, None], box(120), 0)[1]


def fixture():
    top = box(0)
    second = box(140)
    proposals = [[top, None], [top, second]]
    options = repair_choices(proposals, [top, second], [None, None])
    mask = np.zeros((518, 518), dtype=np.uint8)
    mask[10, 10], mask[10, 150] = 1, 2
    return outcome(([top, top], options), mask, [0, 1], [(10, 10), (150, 10)])


def test_matched_falls_back_before_averaging():
    z = fixture()
    assert z[0] == "collapsed" and z[1]
    assert z[2][:, 0].tolist() == [1, 0]
    assert z[5] == [False, True, False]
    out = summarize([z] * 40, bootstrap(40, 1000))
    assert out["rules"]["displaced"]["gain"]["pp"] == 50
    diff = out["contrasts"]["incumbent"]
    assert diff["unmatched"]["pp"] == 50 and diff["effect"]["pp"] == 0
    assert diff["resources"] == {"both": 0, "own_only": 40, "other_only": 40, "neither": 0}
    assert diff["effect"]["degenerate"] and not out["additional"]
    assert out["common_orders"] == 0
    assert out["uniform_permutation"] == 0


def test_retained_order_and_gross_harm():
    # Two overlapping predictions can center on different objects.
    tops = [box(0), box(4)]
    m = np.zeros((518, 518), dtype=np.uint8)
    m[10, 10], m[10, 14] = 1, 2
    decided = repair_choices([[tops[0], None], [tops[1], box(140)]], [None, None], [None, None])
    r = outcome((tops, decided), m, [0, 1], [(10, 10), (14, 10)])
    assert r[0] == "both"
    s = summarize([r] * 30, bootstrap(30, 100))
    assert s["rules"]["displaced"]["gain"]["pp"] == -50
    assert s["harm"]["any"] == 30 and s["harm"]["bound"] == 1 and not s["repair"]


def test_common_opportunity_only():
    y = np.array([1, 0])
    a = np.array([[1, 0], [1, 0]])
    b = np.array([[0, 1], [0, 0]])
    allowed = np.array([[False, False], [True, False]])
    x, z = matched(y, a, b, allowed)
    assert (x - z).tolist() == [0, 0.5]
    assert z.tolist() == [1, 0]
    assert opportunities(allowed, ~allowed, np.array([False, True])) == {
        "both": 0,
        "neither": 0,
        "own_only": 1,
        "other_only": 1,
    }


def test_verifier_and_small_sample_boundary():
    v = verification(np.array([1, 0, 1]), np.array([True, True, False]))
    assert [v[k] for k in ("tp", "fp", "tn", "fn")] == [1, 1, 0, 1]
    assert v["precision"] == v["recall"] == 0.5
    v = verification(np.ones(30), np.zeros(30, bool))
    assert v["precision"] is None and v["precision_lb"] == 0 and not v["passes"]
    assert upper(0, 183, 0.025) < 0.02 < upper(0, 182, 0.025)


def test_resampler_consistency():
    w = bootstrap(61, 506)
    a = np.random.default_rng(113).integers(61, size=(506, 61))
    x = np.arange(61, dtype=float)
    assert np.array_equal(x[a].sum(1), w @ x)
    v = contrast(np.ones(61), w, True)
    assert v["passes"] and v["degenerate"] and v["counts"] == [0, 0, 0, 0, 61]


@pytest.mark.parametrize("x", [[0] * 20, [-1, 0, 0.5], [0.5, -0.5, 1, -1], [0.5] * 30])
def test_nonnegative_bets(x):
    e = np.mean([math.prod(1 + b * j for j in x) for b in BETS])
    t, p = evidence(x)
    assert math.exp(t) == pytest.approx(e) and p == pytest.approx(min(1.0, 1 / e))


@pytest.mark.parametrize("jump", [0.5, 1.0])
def test_conditional_thresholds(jump):
    cuts = cutoffs(35, jump)
    for m, c in enumerate(cuts):
        expected = next(
            (
                w
                for w in range(m + 1)
                if sum((1 + b * jump) ** w * (1 - b * jump) ** (m - w) for b in BETS) >= 5 / ALPHA
            ),
            m + 1,
        )
        assert c == expected
    assert 0 <= power(35, 0, 0.4, jump, cuts) <= ALPHA
    assert power(35, jump, 1.0, jump, cuts) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        power(35, 0.2, 0.1, jump, cuts)


def test_domains_and_repeats():
    rows = [
        {
            "noun": "test",
            "rects": [[0, 0, 1, 1], [2, 2, 3, 3]],
            "areas": [1, 1],
            "colors": ["a", "b"],
            "rgb": str(i),
            "order": [1, 0],
        }
        for i in range(17)
    ]
    for model, count in [("clip", 50), ("owl", 100), ("dino", 100)]:
        q = jobs(rows, model)
        assert len(q) == count and all(set(j) == {"rgb", "text", "id"} for j in q)
        assert q == jobs(rows, model)
        assert next(j["text"] for j in q if j["id"] == ticket(model, 0, "color")) == "the b test"
    assert len({ticket(k, 0, v) for k, v in product(("dino", "owl"), ("color", "noun"))}) == 4


def test_exclusion_includes_prefetch():
    rows = [dict.fromkeys(("key", "md", "id", "author"), str(i)) for i in range(3314)]
    rows.sort(key=lambda r: rank("draw", r["key"]))
    screen = {"attempted": 1971, "prefetch": 13, "rejected": {"excluded": 1521}}
    assert suffix(rows, screen) == rows[1984:]


def test_deduplication():
    a = stamp(np.zeros((128, 128, 3), dtype=np.uint8), "one")
    b = stamp(np.full((128, 128, 3), 255, dtype=np.uint8), "two")
    assert independent([a], [b, dict(a, jpeg="three"), b]) == [0]


def test_rebuild_rejects_same_size_mutation(monkeypatch, tmp_path):
    from tools import oi_fresh

    rows = [{"key": "a", "noun": "dog"}, {"key": "b", "noun": "bird"}]
    monkeypatch.setattr(oi_fresh, "frame", lambda _: (rows, {}))
    oi_fresh.check_frame(tmp_path, rows)
    with pytest.raises(ValueError, match="frame reconstruction"):
        oi_fresh.check_frame(tmp_path, [dict(rows[0], noun="cat"), rows[1]])


def test_all_inspector_exclusions_are_reportable():
    from tools.oi_fresh_score import validate_screen

    for reason in ("alignment", "unstable_color", "same_color", "mask_size", "overlap", "duplicate",
                   "geometry", "invalid_mask", "known", "invalid", "unavailable"):
        record = dict(rejected={reason: 1}, n=8, scanned=9, screen_seconds=1)
        validate_screen(record)
        assert record["rejected"] == {reason: 1}
    for bad in ({"surplus": 1}, {"unknown": 1}, {"known": -1}, {"duplicate": True}):
        with pytest.raises(ValueError):
            validate_screen(dict(record, rejected=bad))
