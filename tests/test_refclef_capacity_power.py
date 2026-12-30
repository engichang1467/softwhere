"""Generated, non-sensitive controls. No image data, network, models or credentials."""

from copy import deepcopy
from itertools import product
from math import isclose

import numpy as np
import pytest

from tools import refclef_capacity as cap
from tools import refclef_power as power


def fixture():
    rows = [dict(group_id=str(i), image_id=i, sha256=str(i), size=[i+2, 8],
                 expressions=[{"text": "blue", "box": [0, 0, 1, 1]},
                              {"text": "red", "box": [1, 1, 2, 2]}]) for i in range(4)]
    ordered = sorted(rows, key=lambda r: cap.key("allocation", r["group_id"]))
    queue = [dict(ticket=cap.key("ticket", r["group_id"]), **deepcopy(r)) for r in rows[::-1]]
    return queue, ordered


def test_join_uses_ticket_and_original_edges():
    q, r = fixture()
    summary = cap.join(q, [0, 2, 2, 2], {"demo": (r, cap.original_pairs(r), [])})["demo"]
    assert summary["photo_bins"] == [1, 0, 3]
    assert summary["block_bins"] == [0, 1, 1]
    assert summary["expressions_pass"] == 6


@pytest.mark.parametrize("change", ["swap", "foreign", "missing", "extra", "duplicate", "size",
                                    "membership", "box", "order", "rewire", "collide"])
def test_refuse_join_drift(change):
    q, r = fixture()
    if change == "swap":
        q[0]["expressions"].reverse()
    elif change == "foreign":
        q[0]["ticket"] = "stranger"
    elif change == "missing":
        q.pop()
    elif change == "extra":
        q.append(dict(q[-1], ticket="extra"))
    elif change == "duplicate":
        q[0]["ticket"] = q[1]["ticket"]
    elif change == "size":
        q[0]["size"][0] += 1
    elif change == "membership":
        r[0]["image_id"] = r[1]["image_id"]
    elif change == "box":
        q[1]["expressions"][0]["box"][2] += 1
    elif change == "order":
        r.reverse()
    elif change == "collide":
        r[0]["sha256"] = r[1]["sha256"]
    donors = cap.original_pairs(r)
    if change == "rewire":
        donors = [3, 2, 1, 0] if donors != [3, 2, 1, 0] else [1, 0, 3, 2]
    with pytest.raises(ValueError):
        cap.join(q, [2]*len(q), {"r": (r, donors, [])})


@pytest.mark.parametrize("donors", [[0, 1], [1, 1], [1], [1, -1], [1, 2], [True, 0]])
def test_reject_nonreciprocal(donors):
    with pytest.raises(ValueError):
        cap.census([2, 1], donors, [])


def test_singletons_are_never_paired():
    data = cap.census([2, 1, 2, 0], [1, 0, 3, 2], [(0, 1)])
    assert data["photo_bins"] == [1, 1, 2] and data["block_bins"] == [0, 2, 0]
    assert data["equal_block_bins"] == [0, 1, 0]
    with pytest.raises(ValueError):
        cap.census([2, 2], [1, 0], [(1, 0)])


def test_aggregate_invariants_and_reserve_bounds():
    cell = cap.census([2, 2, 2, 1], [1, 0, 3, 2], [])
    panels = {"80": cell, "80-alternates": cap.census([2, 0], [1, 0], [])}
    assert power.designs(panels, "80") == {
        "primary": (1, 3), "ceiling": (1, 4), "planned": (2, 4)}
    cell["expressions_pass"] -= 1
    with pytest.raises(ValueError):
        power.designs(panels, "80")


@pytest.mark.parametrize("sd,expected,need", [
    ((12, 16), .850013782115, 1475), ((16, 20), .370947943588, 2491)])
def test_published_planning_reference(sd, expected, need):
    out = power.gate80(1600, 3200, sd, 1.)
    assert out["floor"] == pytest.approx(expected)
    assert out["ceiling"] == min(out["donor"], out["additions"])
    assert power.minimum_blocks(sd, .8, "floor") == need
    assert power.gate80(need-1, 2*(need-1), sd, 1.)["floor"] < .8
    for threshold in (.8, .9):
        effect = power.minimum_effect(1600, 3200, sd, threshold)
        assert power.gate80(1600, 3200, sd, effect)["floor"] == pytest.approx(threshold)
    null = power.gate80(1600, 3200, sd, 0)
    assert null["floor"] == 0 and null["ceiling"] == pytest.approx(.05)


@pytest.mark.parametrize("value", [0, -1, float("inf"), float("nan")])
def test_reject_invalid_sd(value):
    with pytest.raises(ValueError):
        power.marginal(10, 1., value)


def test_count_compression_against_exhaustive_resampling():
    for data in ([1, 0, -1, 0], [1, 0, 1, 0], [-1, -1, -1, -1], [0]*4, [1]*4):
        exact = sum(sum(draw) <= 0 for draw in product(data, repeat=4)) / 4**4
        mass, = power.signed_mass(4, [data.count(1)], [data.count(-1)])
        assert isclose(mass, exact, abs_tol=1e-12)


def test_paired_simulation_is_deterministic():
    inputs = [power.discrete80(18, 12, 25, 1, np.random.default_rng(42)) for _ in range(2)]
    assert inputs[0] == inputs[1]
    assert 0 <= inputs[0]["finite_lower"] <= inputs[0]["finite_upper"] <= 1


def test_all_success_sets_with_ties():
    gains = []
    for a, b in product(range(16), repeat=2):
        layouts = [(int(bool(a & (1 << i))), int(bool(b & (1 << i)))) for i in range(4)]
        separate = sum(max(v) for v in zip(*layouts, strict=True))
        shared = max(sum(v) for v in layouts)
        gains.append(power.oracle_gain(a, b))
        assert gains[-1] == (separate-shared)/2
    assert gains.count(.5) == 50 and gains.count(0.) == 206


@pytest.mark.parametrize("n,thresholds", [(110, [3, 7, 5]), (256, [3, 11, 7]), (100, [3, 7, 5])])
def test_strict_oracle_thresholds(n, thresholds):
    for expected, (step, threshold) in zip(thresholds, [(50, 0), (50, 1), (100, 1)], strict=True):
        values = power.gate76(n, step, threshold)
        assert values["limiting_min_events"] == expected
        assert values["sensitivity"][0]["zero_or_below"] >= .05
        assert values["sensitivity"][1]["zero_or_below"] < .05
        assert values["curve"][0]["one"] == 0
        assert values["rate80_both_floor"] > values["rate80_one"]


def test_rare_shared_conflict_and_fractional_quantile():
    q, finite = power.empirical76(256, 50, 0)
    assert q[3] == pytest.approx((1-3/256)**256)
    assert .75 < finite[3] < .79
    assert finite[4] > .999
    for n in [49, 99, 148, 199, 249]:
        _, values = power.empirical76(n, 50, 1)
        assert np.isfinite(values).all() and (np.diff(values) >= -1e-10).all()

def test_shared_events_and_finite_pass():
    q, finite = power.empirical76(119, 50, 0)
    assert q[3] == pytest.approx(.04790847119)
    assert finite[3] == pytest.approx(.91876767276)
    assert power.gate76(119)["curve"][20]["one"] == pytest.approx(.4089797345)


def test_reject_ineligible_public_inputs():
    with pytest.raises(ValueError):
        power.compute({"panels": {}, "training_cleared": True, "scoring_cleared": False})
    with pytest.raises(ValueError):
        power.compute({"panels": {}, "training_cleared": False, "scoring_cleared": False})
    with pytest.raises(ValueError):
        power.oracle_gain(16, 1)
    with pytest.raises(ValueError):
        power.bounds([1.2, 0.])
    with pytest.raises(ValueError):
        power.marginal(0, 1., 10.)


def test_unchanged_commitments(tmp_path):
    p = tmp_path / "input"
    p.write_bytes(b"before")
    pin = cap.sha256(b"before").hexdigest()
    assert cap.pinned(p, pin) == b"before"
    p.write_bytes(b"after")
    with pytest.raises(ValueError):
        cap.pinned(p, pin)


def test_constant_gain_exact_strict_equality():
    # At N=100 the one-point lower threshold is exactly one full event.
    q, _ = power.empirical76(100, 100, 1)
    assert q[4] == pytest.approx(.96**100 + 100*.04*.96**99)
    assert q[4] > .05 > q[5]


def test_order_changes_which_endpoints_survive():
    q, r = fixture()
    donor = cap.original_pairs(r)
    # The queue runs backwards, separately from the salted membership order.
    result = cap.join(q, [0, 0, 2, 2], {"demo": (r, donor, [])})
    assert result["demo"]["block_bins"] == [1, 0, 1]
    separated = cap.join(q, [0, 2, 0, 2], {"demo": (r, donor, [])})
    assert separated["demo"]["block_bins"] == [0, 2, 0]


def test_threshold_exact_at_linear_interpolation():
    observations = np.ones(20000, dtype=int)
    observations[:1000] = 0
    assert power.linear_q05(observations, 95, 100, 1) == (1.0, False)
    assert power.linear_q05(observations, 94, 100, 1)[1]
    assert not power.linear_q05(observations, 96, 100, 1)[1]


def test_non_integer_histogram():
    with pytest.raises(ValueError):
        power.signed_mass(4, [1.5], [1])
    with pytest.raises(ValueError):
        power.signed_mass(4, [1, 2], [0])


def test_no_reserve_subgroups_in_release():
    row = cap.census([2, 1, 2, 2], [3, 2, 1, 0], [(0, 3)])
    out = cap.public_counts({"76-alternates": row})["panels"]["76-alternates"]
    assert set(out) == {"photos", "expressions_pass", "photo_bins", "blocks", "block_bins"}


def test_count_authentication_even_if_marginals_preserved(tmp_path):
    f = tmp_path / "census.json"
    f.write_text('{"block_bins":[458,813,329]}')
    pin = cap.sha256(f.read_bytes()).hexdigest()
    assert power.read_capacity(f, pin)["block_bins"][2] == 329
    f.write_text('{"block_bins":[459,811,330]}')
    with pytest.raises(ValueError, match="differs"):
        power.read_capacity(f, pin)
