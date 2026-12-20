"""Denominators, uncertainty, thresholds and the matched K72 decision control."""

import numpy as np
import pytest

from lookwhere.dense_budget import BUDGETS, METHODS, WIDTHS
from lookwhere.dense_budget_latency import PAIRS
from lookwhere.dense_budget_probes import classify
from lookwhere.dense_budget_stats import (interval, probe_tables, quality, ratio_intervals,
                                          screens, specificity)


def event(loss=None, *, fp64=None, changed=1, slots=2, skip="", valid=20, step=0):
    r = dict(owner=0, step=step, mismatch=False, skip=skip, valid=valid)
    if not skip:
        r.update(changed=changed, slots=slots)
    if loss:
        r["loss"] = loss
    if fp64:
        r["fp64"] = fp64
    return dict(r, outcome=classify(r))


def test_paired_ratio_recomputes_denominator_per_scene_draw():
    scene = np.array([2, 0, 2, 1, 3])
    x, y = np.array([0, 3, 1, 2, 0]), np.array([0, 4, 6, 4, 0])
    r = ratio_intervals({"x": (x, y)}, scene, 800)["x"]
    rows = np.random.default_rng(42).integers(4, size=(800, 4))
    a, b = np.array([3, 2, 1, 0])[rows].sum(1), np.array([4, 4, 6, 0])[rows].sum(1)
    assert r["estimate"] == 6/14
    assert r["draws"] == int((b > 0).sum())
    assert [r["lower"], r["upper"]] == pytest.approx(np.quantile(a[b > 0]/b[b > 0], [.025, .975]))


def test_coverage_adjustment_across_eight():
    r = interval(500, np.arange(16001), adjusted=True)
    assert (r["lower_adjusted"], r["upper_adjusted"]) == (50, 15950)
    assert (r["lower"], r["upper"]) == (400, 15600)


def test_paired_directions_exclusions_and_numerical_confirmation():
    plus, minus = (2., 1., 2.5), (2., 2.5, 1.)
    rows = [event(plus, fp64=plus), event(minus, fp64=minus),
            event(plus, fp64=minus), event(plus, fp64=plus, changed=0),
            event((2., 2.0000005, 1.)), event((2., 1., 1.), changed=0, slots=0, step=71),
            event(skip="exchange: illegal"), event(skip="no eligible neighbor"), event(valid=0)]
    votes, stats, by_map = probe_tables(42, "soft72", [{"soft72": r} for r in rows], np.arange(9), draws=200)
    values = {r["metric"]: r for r in stats}
    assert votes["legal"] == 7 and votes["accepted"] == 5 and votes["ties"] == votes["void"] == 1
    assert votes["reversed"] == 4 and votes["robust"] == 3 and votes["confirmed"] == 2
    assert votes["numeric_disagreements"] == votes["order_only_reversed"] == 1
    assert votes["reversed_confirmed"] == 3
    assert votes["exchange_only"] == 3 and votes["replay_only"] == 1
    assert votes["confirmed_exchange_only"] == votes["confirmed_replay_only"] == 1
    assert votes["last_legal"] == votes["unchanged"] == 1
    assert values["confirmed_pct"]["estimate"] == pytest.approx(200/9)
    assert values["abs_replay_gain_confirmed_per_attempt"]["estimate"] == pytest.approx(1.5/9)
    assert values["abs_replay_gain_confirmed"]["estimate"] == .75
    assert values["native_ce"]["denominator"] == 6 and values["native_ce"]["estimate"] == 2.
    assert values["exchange_minus_replay_accepted"]["estimate"] == pytest.approx(-3/5)
    assert by_map[0]["confirmed"] == 2 and sum(x["attempts"] for x in by_map) == 9
    assert by_map[0]["confirmed_exchange_only"] == by_map[0]["confirmed_replay_only"] == 1


def test_missing_events_are_undefined_conditional_but_zero_per_attempt():
    d = [{"soft16": event(skip="exchange: illegal")} for _ in range(6)]
    c, stats, _ = probe_tables(42, "soft16", d, np.arange(6), draws=40)
    values = {r["metric"]: r for r in stats}
    assert c["attempts"] == 6 and c["pilot_pass"] is None
    assert values["confirmed_pct"]["lower"] == values["confirmed_pct"]["upper"] == 0
    assert "estimate" not in values["abs_replay_gain_confirmed"]
    assert values["abs_replay_gain_confirmed"]["draws"] == 0
    assert values["abs_replay_gain_confirmed_per_attempt"]["estimate"] == 0


def test_fp64_disagreement_blocks_reversal_gate_and_opposite_directions_count():
    changed = event((1., .998, 1.002), fp64=(1., 1.002, .998))
    rows = [{"soft72": changed}] * 20
    c, _, _ = probe_tables(43, "soft72", rows, np.arange(20), draws=40)
    assert c["robust"] == 20 and c["confirmed"] == 0 and not c["pilot_pass"]
    changed["fp64"] = (1., .99, 1.01)
    c, _, _ = probe_tables(43, "soft72", rows, np.arange(20), draws=40)
    assert c["pilot_pass"] and c["confirmed"] == 20
    del changed["fp64"]
    with pytest.raises((ValueError, KeyError)):
        probe_tables(43, "soft72", rows, np.arange(20), draws=40)


def test_specificity_uses_all_shared_draws():
    row = event((2., 1.99, 2.01), fp64=(2., 1.99, 2.01))
    data = [{"soft72": row, "matched72": event(skip="exchange: illegal")} for _ in range(16)]
    ratios = specificity(42, data, np.arange(16), draws=20)
    assert all(r["estimate"] == r["lower"] == r["upper"] == 100 for r in ratios)
    data[0]["matched72"]["step"] += 1
    with pytest.raises(ValueError, match="not paired"):
        specificity(42, data, np.arange(16), draws=20)


def test_joint_screen_requires_one_width_both_controls_both_rotations_and_seeds():
    ok = dict(screen=True, wins=25, joint_required_ms=0., pooled_median_ratio=.95)
    sessions = {(s, r): {f"{a}_vs_{b}": dict(ok) for a, b in PAIRS} for s in (42, 43) for r in "AB"}
    rows = [dict(seed=s, candidate=a, reference=b, metric=metric, estimate=.5, lower=-.5)
            for s in (42, 43) for a, b in PAIRS for metric in ("crowded", "miou")]
    assert all(g["joint"] for g in screens(rows, sessions))
    sessions[43, "B"]["soft16_vs_grid16"].update(screen=False, wins=24)
    primary = screens(rows, sessions)[0]
    assert primary["faster_than_k72"] and not primary["faster"] and not primary["joint"]
    sessions[43, "B"]["soft16_vs_grid72"].update(screen=False, wins=24)
    sessions[42, "B"]["soft32_vs_matched32"].update(screen=False, wins=24)
    for r in rows:
        if r["seed"] == 42 and r["candidate"] == "soft48" and r["metric"] == "miou":
            r["estimate"] = .4999
        if r["seed"] == 43 and r["candidate"] == "soft64" and r["metric"] == "crowded":
            r["lower"] = -.5001
    result = screens(rows, sessions)
    assert [g["k"] for g in result] == list(WIDTHS)
    assert [g["joint"] for g in result] == [False]*4 + [True]
    assert not result[0]["faster_than_k72"]
    assert result[0]["comparisons"]["grid72"]["speed_sessions"] == 3
    assert not result[1]["faster"] and not result[2]["accurate"] and not result[3]["retained"]
    sessions.pop((43, "A"))
    with pytest.raises(ValueError):
        screens(rows, sessions)


def test_pooled_quality_uses_only_real_sites_and_tracks_gains_and_losses():
    n = 2019
    scene = np.arange(n) % 2010
    labels = np.full((n, 37**2), -1, dtype=np.int16)
    sizes = [11]*389+[10]*421+[4]*488+[3]*58
    for i, m in enumerate(sizes):
        labels[i, :m] = np.arange(m)
    ids = np.full((n, len(METHODS), 72), -1, dtype=np.int16)
    for j, k in enumerate(BUDGETS.values()):
        ids[:, j, :k] = np.arange(k)
    ids[0, 0, 0] = 900
    counts = np.zeros((n, len(METHODS), 2, 150), dtype=np.int32)
    counts[:, :, :, 0] = 1
    counts[0, 0, :, :2] = [[0, 0], [1, 1]]
    results, differences = quality(42, labels, scene, dict(counts=counts, sites=ids), draws=8)
    primary = [r for r in differences if "lower_adjusted" in r]
    assert len(primary) == 4 and all(r["reference"] == "soft72" for r in primary)
    assert primary[0]["lost"] == 1 and primary[0]["gained"] == 0
    assert primary[0]["estimate"] == pytest.approx(-100/8489)
    point = {r["metric"]: r["estimate"] for r in results if r["method"] == "soft16"}
    assert point["pixel_accuracy"] == pytest.approx(100-100/n)
    assert point["miou"] == pytest.approx(50*(n-1)/n)
    assert point["crowded_two"] == 0
    ids[0, 0, -1] = 999
    with pytest.raises(ValueError, match="suffix"):
        quality(42, labels, scene, dict(counts=counts, sites=ids), draws=8)
