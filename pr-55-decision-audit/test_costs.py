"""Synthetic clocks and counterexamples only. No external records or dependencies."""

import copy
import json
import math

import numpy as np
import pytest

from costs import analyze


ARMS = ("control", "exchange", "replay", "live_exchange", "live_replay")
SHADOW = {0, 136, 280, 424, 560}


def synthetic():
    history = {}
    # Dyadic durations keep these clock identities exact even at Unix scale.
    for k, arm in enumerate(ARMS):
        now = 1700000000 + k * 10000
        rows = []
        for i in range(568):
            live = arm.startswith("live_")
            slot = i % 8 == 0
            base = 1.25 if arm.endswith("replay") else 1.
            wait = .125 + .25 * (i < 8) + (i == 0) + .0625 * (slot and live)
            step = base + wait + .125 * (arm != "control" and slot) + .125 * live
            row = dict(index=i, pixels=12000 + i, wait=wait, private_field="SYNTHETIC-SECRET")
            if live:
                price = (.5 if arm == "live_replay" else .25) if slot else 0.
                audit = .5 if slot else 0.
                row.update(attempts=32 if slot else 0, price_s=price, audit_s=audit)
                step += price + audit
            if arm == "control" and i in SHADOW:
                row.update(shadow_wall_s=.75, shadow_seconds=.5, shadow_update=i)
                step += .75
            now += step
            rows.append(dict(row, unix=now, seconds=step))
            now += 1/64 + .5 * ((i+1) % 142 == 0)
        history[arm] = rows
    return history


def test_all_clocks_and_cache_once():
    history = synthetic()
    original = copy.deepcopy(history)
    report = analyze(history, 37.5)
    assert original == history
    assert set(report) == {"schedule", "arms", "pairs", "shared"}
    assert report["schedule"] == dict(
        steps=568, batch=32, images=18176, scheduled_slots=71, scheduled_images=2272,
        startup_blocks=1, checkpoint_blocks=4, shadow_probes=5, clean_blocks=66,
        clean_scheduled=66, clean_ordinary=462)
    spans = 0.
    for name, rows in history.items():
        out = report["arms"][name]
        for phase, window in (("full", rows), ("startup", rows[:8]), ("warm", rows[8:])):
            got = out[phase]
            assert got["step_s"] == sum(r["seconds"] for r in window)
            assert got["step_images_s"] == 32 * len(window) / got["step_s"]
            assert got["wait_s"] == sum(r["wait"] for r in window)
            assert got["wait_pct"] == 100 * got["wait_s"] / got["step_s"]
            assert got["elapsed_s"] == window[-1]["unix"] - window[0]["unix"] + window[0]["seconds"]
            assert got["step_s"] + got["between_step_s"] == got["elapsed_s"]
            assert got["scheduled_step_s"] == sum(r["seconds"] for r in window[::8])
            assert got["scheduled_step_s"] + got["ordinary_step_s"] == got["step_s"]
            assert got["step_s"] == sum(got[k] for k in (
                "wait_s", "price_s", "audit_s", "shadow_s", "residual_s"))
        assert out["startup"]["first_step_s"] == rows[0]["seconds"]
        assert out["startup"]["first_wait_s"] == rows[0]["wait"]
        assert out["startup"]["checkpoint_gaps"] == 0
        assert out["warm"]["checkpoint_gaps"] == 3
        assert out["full"]["checkpoint_gap_s"] == 3 * (.5 + 1/64)
        assert out["full"]["between_step_s"] == 567/64 + 1.5
        assert (out["warm"]["elapsed_s"] + out["startup"]["elapsed_s"]
                + out["startup"]["gap_to_warm_s"] == out["full"]["elapsed_s"])
        spans += out["full"]["elapsed_s"]

    shared = report["shared"]
    assert shared["elapsed_plus_targets_s"] == spans + 37.5
    assert shared["audit_s"] == 2 * 71 * .5
    assert shared["price_s"] == 71 * (.25 + .5)
    assert shared["shadow_s"] == 5 * .75  # Outer wall only.
    assert shared["diagnostic_s"] == shared["audit_s"] + shared["shadow_s"]
    assert shared["elapsed_plus_targets_s_if_removed"] == spans + 37.5 - shared["diagnostic_s"]
    assert analyze(history, 67.5)["shared"]["elapsed_plus_targets_s_if_removed"] == (
        shared["elapsed_plus_targets_s_if_removed"] + 30)
    assert report["arms"]["control"]["sensitivity"]["diagnostic_s"] == 5 * .75
    assert report["arms"]["exchange"]["sensitivity"]["diagnostic_s"] == 0
    for name in ("live_exchange", "live_replay"):
        arm = report["arms"][name]
        net = arm["full"]["step_s"] - 71 * .5
        assert arm["sensitivity"]["step_s_if_removed"] == net
        assert arm["sensitivity"]["step_images_s_if_removed"] == 18176 / net


def test_fractional_durations_reproduce_registered_window_clocks():
    history = synthetic()
    rows = history["exchange"]
    for row in rows:
        row["seconds"] -= .003
    out = analyze(history, 10.)["arms"]["exchange"]
    for phase, window in (("full", rows), ("startup", rows[:8]), ("warm", rows[8:])):
        first = window[0]["unix"] - window[0]["seconds"]
        expected = window[-1]["unix"] - first
        got = out[phase]
        assert got["elapsed_s"] == expected
        assert got["step_s"] == math.fsum(r["seconds"] for r in window)
        assert got["between_step_s"] == math.fsum(
            (b["unix"] - b["seconds"]) - a["unix"] for a, b in zip(window, window[1:]))
        # Unix epochs round individual starts. Adding the pieces loses precision.
        assert got["step_s"] + got["between_step_s"] != expected


def test_step_pairing_and_clean_blocks():
    history = synthetic()
    report = analyze(history, 5.)
    assert set(report["pairs"]) == {"live_exchange-exchange", "live_replay-replay"}
    assert report["arms"]["control"]["clean_blocks"]["scheduled_minus_ordinary_ms"]["mean"] == 0
    for frozen, price in (("exchange", .25), ("replay", .5)):
        result = report["pairs"]["live_" + frozen + "-" + frozen]
        extra = price + .5 + .0625
        for phase, n in (("full", 71), ("startup", 1), ("warm", 70)):
            diff = result[phase]
            assert diff["step_s"] == n * (extra + 8 * .125)
            assert diff["price_s"] == n * price
            assert diff["audit_s"] == n * .5
            assert diff["step_s_without_audit"] == diff["step_s"] - n * .5
            assert diff["ordinary_step_s"] == n * 7 * .125
            assert diff["scheduled_step_s"] == n * (extra + .125)
            assert diff["step_pct"] == 100 * diff["step_s"] / report["arms"][frozen][phase]["step_s"]
        b = result["clean_blocks"]
        assert b["scheduled_ms"]["mean"] == (extra + .125) * 1000
        assert b["ordinary_mean_ms"]["mean"] == 125
        assert b["block_total_ms"]["mean"] == (extra + 1) * 1000
        assert b["scheduled_minus_ordinary_ms"]["median"] == 1000 * extra
        assert b["difference_without_audit_ms"]["mean"] == 1000 * (price + .0625)
        assert b["scheduled_minus_ordinary_ms"]["positive"] == 66
        assert b["wait_difference_ms"]["mean"] == 62.5
        assert b["residual_difference_ms"]["mean"] == 0
        assert b["scheduled_ms"]["sd"] == 0


def test_excludes_whole_contaminated_blocks_only():
    history = synthetic()
    baseline = analyze(history, 8.)
    # Include last pre-checkpoint, first post-checkpoint, and the last step.
    for i in (0, 7, 141, 142, 280, 284, 425, 426, 561, 567):
        history["live_replay"][i]["seconds"] -= .5
    again = analyze(history, 8.)
    before, after = [r["pairs"]["live_replay-replay"] for r in (baseline, again)]
    assert after["full"]["step_s"] == before["full"]["step_s"] - 5
    assert after["clean_blocks"] == before["clean_blocks"]
    assert after["full"]["elapsed_s"] == before["full"]["elapsed_s"] - .5


def test_negative_contrasts_dispersion_and_pair_before_quantile():
    history = synthetic()
    # Change the seven-position mean in only the frozen arm. Add a common
    # per-block drift so subtracting marginal percentiles is incorrect.
    for i in range(568):
        a, b = history["live_exchange"][i], history["exchange"][i]
        a["seconds"] -= (i // 8 % 2) * .25
        b["seconds"] -= (i // 8 % 2) * .25
        if i % 8:
            b["seconds"] -= (i % 8) / 16
        elif i // 8 % 3 == 0:
            a["seconds"] -= 1
    diff = analyze(history, 10.)["pairs"]["live_exchange-exchange"]["clean_blocks"]
    direct = []
    for start in range(8, 568, 8):
        if start in (136, 280, 424, 560):
            continue
        def contrast(arm):
            block = history[arm][start:start+8]
            return block[0]["seconds"] - sum(row["seconds"] for row in block[1:]) / 7
        direct.append(1000 * (contrast("live_exchange") - contrast("exchange")))
    got = diff["scheduled_minus_ordinary_ms"]
    assert got["n"] == 66 and 0 < got["positive"] == sum(x > 0 for x in direct) < 66
    assert got["mean"] == pytest.approx(np.mean(direct))
    assert got["sd"] == pytest.approx(np.std(direct))
    np.testing.assert_allclose([got["p10"], got["median"], got["p90"]], np.percentile(direct, [10, 50, 90]))


def test_public_summary_invariant_to_clock_origin_and_input_order():
    fixture = synthetic()
    expected = analyze(fixture, 1.)
    for rows in fixture.values():
        for r in rows:
            r["unix"] += 10000000.
            r["private_field"] = object()
    output = analyze(dict(reversed(list(fixture.items()))), 1.)
    serialized = json.dumps(output, allow_nan=False)
    assert json.loads(serialized) == expected
    assert "unix" not in serialized and "private" not in serialized
    assert "SYNTHETIC-SECRET" not in serialized

    def safe(tree):
        if isinstance(tree, dict):
            for item in tree.values():
                safe(item)
        else:
            assert type(tree) in (int, float) and math.isfinite(tree)
    safe(output)


@pytest.mark.parametrize("arm,i,key,value", [
    ("control", 0, "shadow_wall_s", None),
    ("control", 0, "shadow_update", None),
    ("control", 0, "shadow_update", False),
    ("control", 424, "shadow_seconds", None),
    ("control", 1, "shadow_seconds", 0.),
    ("exchange", 136, "shadow_update", 136),
    ("live_exchange", 8, "attempts", None),
    ("live_replay", 567, "attempts", None),
    ("live_replay", 567, "attempts", False),
    ("live_exchange", 8, "attempts", 32.),
    ("replay", 8, "attempts", 32),
    ("control", 1, "pixels", None),
    ("control", 136, "shadow_seconds", 1),
    ("control", 137, "shadow_wall_s", .25),
    ("control", 560, "shadow_update", 0),
    ("exchange", 22, "price_s", .001),
    ("live_exchange", 0, "price_s", 0),
    ("live_exchange", 1, "audit_s", .01),
    ("live_exchange", 16, "attempts", 31),
    ("live_replay", 560, "audit_s", None),
    ("live_replay", 559, "price_s", None),
    # This 2.6875 s step has .1875 s wait and .5 s audit. At 2 s pricing
    # the components exactly fill the step. Exceed it by .125 s here.
    ("live_replay", 160, "price_s", 2.125),
    ("replay", 8, "seconds", 0),
    ("replay", 8, "seconds", 5.),
    ("replay", 101, "seconds", float("inf")),
    ("control", 20, "wait", float("nan")),
    ("exchange", 21, "wait", -1),
    ("live_replay", 567, "wait", True),
    ("exchange", 80, "pixels", 1),
    ("live_replay", 200, "unix", None),
    ("exchange", 567, "index", 566),
    ("exchange", 0, "index", False),
])
def test_invalid_or_stripped_history(arm, i, key, value):
    history = synthetic()
    if value is None:
        del history[arm][i][key]
    else:
        history[arm][i][key] = value
    with pytest.raises(ValueError):
        analyze(history, 10.)


@pytest.mark.parametrize("value", [None, 0, -1, True, 12080.])
def test_invalid_pixel_counts_cannot_pass_by_matching_across_all_arms(value):
    history = synthetic()
    for rows in history.values():
        if value is None:
            del rows[80]["pixels"]
        else:
            rows[80]["pixels"] = value
    with pytest.raises(ValueError, match="pixel count"):
        analyze(history, 10.)


def test_exact_timer_budget_is_not_an_overrun():
    history = synthetic()
    row = history["live_replay"][160]
    row["price_s"] = row["seconds"] - row["wait"] - row["audit_s"]
    assert row["price_s"] == 2.
    full = analyze(history, 10.)["arms"]["live_replay"]["full"]
    assert full["step_s"] == math.fsum(full[k] for k in (
        "price_s", "audit_s", "wait_s", "residual_s"))


def test_reject_incomplete_or_invalid_inputs():
    history = synthetic()
    for bad in (0., -1., True, "10", float("nan"), float("inf"), None):
        with pytest.raises(ValueError):
            analyze(history, bad)
    with pytest.raises(ValueError):
        analyze(dict(history, unregistered=[]), 10.)
    with pytest.raises(ValueError):
        analyze(dict(history, exchange=history["exchange"][:-1]), 10.)
    del history["replay"]
    with pytest.raises(ValueError):
        analyze(history, 10.)
