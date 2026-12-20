"""Only synthetic, in-memory PR55 training clocks. No trace or history files."""

from copy import deepcopy
import json
from statistics import median

import numpy as np
import pytest

from profile_blocks import _windows, summarize


ARMS = ("control", "exchange", "replay", "live_exchange", "live_replay")
SHADOW = {0, 136, 280, 424, 560}
WARM = [k for k in range(16, 568, 8) if k not in {136, 144, 280, 424, 560}]


def _history():
    history = {}
    for a, arm in enumerate(ARMS):
        live = arm.startswith("live_")
        rows = []
        for i in range(568):
            cadence = i % 8 == 0
            scheduled = cadence and arm != "control"
            active = (17 if live else 19) if scheduled else 0
            row = dict(index=i, seconds=(100+5*a)*1e-9, wait=1.e-9,
                       pixels=123456+i, active=active, unix=1700000000.+a*1000+i)
            if live:
                row.update(attempts=32 if scheduled else 0, accepted=active,
                           frozen_accepted=19 if scheduled else 0,
                           price_s=12e-9 if scheduled else 0., audit_s=4e-9 if scheduled else 0.)
            if arm == "control" and i in SHADOW:
                row.update(shadow_wall_s=30e-9, shadow_update=i)
            rows.append(row)
        history[arm] = rows
    return history


def _quantiles(samples):
    # Linear percentiles via explicit order statistics.
    v = sorted(samples)
    def percentile(p):
        x = (len(v)-1)*p
        j = int(x)
        return v[j]+(x-j)*(v[j+1]-v[j])
    return dict(q25=percentile(.25), median=median(v), q75=percentile(.75),
                iqr=percentile(.75)-percentile(.25))


def test_recovery_edges_diagnostics_and_first_window():
    rows, counts = _windows()
    assert counts == dict(steps_per_arm=568, cadence=8, preceding_steps=4,
                          candidates=70, first=1, warm=64, skipped_checkpoint=1, skipped_diagnostic=4)
    assert rows.tolist() == [list(range(i-4, i+1)) for i in (8, *WARM)]
    assert 284 in rows and 288 in rows and 432 in rows
    assert not set(rows.ravel()) & SHADOW
    assert all(not (start < b <= end) for start, *_, end in rows for b in (142, 284, 426, 568))
    h = _history()
    baseline = summarize(h)
    for arm in ARMS:
        # Give every unused update extreme durations, including step 0,
        # skipped windows, and the off-window tail of every period.
        for r in h[arm]:
            if r["index"] not in rows:
                r["seconds"] = .42
                r["wait"] = .02
    assert baseline == summarize(h)


def test_concrete_slot_pairing_and_algebraic_subtraction():
    h = _history()
    for arm, times, waits in (
        ("exchange", (10, 50, 90, 100, 120), (1, 2, 3, 4, 5)),
        ("live_exchange", (100, 70, 110, 50, 200), (10, 14, 18, 22, 30)),
    ):
        for i, (t, w) in enumerate(zip(times, waits, strict=True), 4):
            h[arm][i].update(seconds=t*1.e-9, wait=w*1.e-9)
    h["live_exchange"][8].update(price_s=50e-9, audit_s=20e-9, active=0, accepted=0)
    d = summarize(h)
    assert set(d["pairs"]) == {"live_exchange-exchange", "live_replay-replay"}
    a = d["arms"]["live_exchange"]["first"]
    assert a["step_ns"] == dict(scheduled=200, preceding=85, excess=115)
    assert a["wait_ns"] == dict(scheduled=30, preceding=16, excess=14)
    assert (a["price_ns"], a["audit_ns"]) == (50, 20)
    assert a["algebraic_step_minus_audit_ns"] == dict(scheduled=180, preceding=85, excess=95)
    assert d["arms"]["exchange"]["first"]["step_ns"]["preceding"] == 70
    assert "audit_ns" not in d["arms"]["exchange"]["warm"]
    p = d["pairs"]["live_exchange-exchange"]["first"]
    # Differences of medians are 85-70 = 15. Paired differences have
    # median (20+20)/2 = 20. The two did values must remain distinct.
    assert p["step_ns"] == dict(scheduled=80, preceding=15, did=65, matched_preceding=20, matched_did=60)
    assert p["wait_ns"]["did"] == 11.5
    assert p["algebraic_step_minus_audit_ns"] == dict(
        scheduled=60, preceding=15, did=45, matched_preceding=20, matched_did=40)
    assert d["pairs"]["live_replay-replay"]["first"]["step_ns"]["did"] == 0
    assert d["arms"]["live_exchange"]["warm"]["step_ns"]["excess"]["median"] == 0


def test_warm_differences_are_paired_before_quantiles():
    h = _history()
    rng = np.random.default_rng(20255)
    expected = {k: [] for k in ("scheduled", "preceding", "did", "matched_preceding", "matched_did")}
    audited, audits, prices, live_excess = [], [], [], []
    for j, k in enumerate(WARM):
        x, y = rng.integers(100, 1000, size=(2, 5)).tolist()
        price, audit = (j*7) % 29, j+1
        for arm, series in (("live_replay", x), ("replay", y)):
            for i, v in enumerate(series, k-4):
                h[arm][i]["seconds"] = v*1e-9
        h["live_replay"][k].update(price_s=price*1e-9, audit_s=audit*1e-9)
        scheduled = x[4]-y[4]
        previous = median(x[:4])-median(y[:4])
        matched = median([x[i]-y[i] for i in range(4)])
        excess = x[4]-median(x[:4])
        did = excess - (y[4]-median(y[:4]))
        for name, value in zip(expected, (scheduled, previous, did, matched, scheduled-matched), strict=True):
            expected[name].append(value)
        audits.append(audit)
        prices.append(price)
        audited.append(did-audit)
        live_excess.append(excess)
    result = summarize(h)
    pair = result["pairs"]["live_replay-replay"]["warm"]
    live = result["arms"]["live_replay"]["warm"]
    assert pair["step_ns"] == {k: _quantiles(v) for k, v in expected.items()}
    assert pair["algebraic_step_minus_audit_ns"]["did"] == _quantiles(audited)
    assert live["price_ns"] == _quantiles(prices)
    assert live["audit_ns"] == _quantiles(audits)
    assert live["step_ns"]["excess"] == _quantiles(live_excess)
    assert pair["step_ns"]["did"]["median"] != (
        live["step_ns"]["excess"]["median"] - result["arms"]["replay"]["warm"]["step_ns"]["excess"]["median"])
    assert pair["algebraic_step_minus_audit_ns"]["did"]["median"] != (
        pair["step_ns"]["did"]["median"] - live["audit_ns"]["median"])


def test_clock_origins_invariant_json_only_and_histories_preserved():
    h = _history()
    h["control"][8]["seconds"] = 200.49e-9
    h["control"][4]["seconds"] = 100.51e-9
    original = deepcopy(h)
    out = summarize(h)
    assert h == original
    assert out["arms"]["control"]["first"]["step_ns"] == dict(scheduled=200, preceding=100, excess=100)
    for records in h.values():
        for row in records:
            row["unix"] += 8765.
            row["irrelevant"] = object()
    assert summarize(dict(reversed(h.items()))) == out
    text = json.dumps(out, allow_nan=False)
    assert not any(k in text for k in ("unix", "pixels", "irrelevant", "index", "1700000000"))

    def check(x):
        if isinstance(x, dict):
            for v in x.values():
                check(v)
        else:
            assert type(x) in (int, float)
    check(out)


@pytest.mark.parametrize("case", [
    "arm", "extra", "short", "order", "pixel", "wait_negative", "wait_long", "nonfinite",
    "bad_time", "end", "end_missing", "reader_missing", "active", "frozen", "live",
    "pricing", "skipped_price", "off", "joint", "attempts", "control_pricing", "missing_shadow",
    "wrong_shadow", "extra_shadow", "shadow_long", "unknown_arm_history", "frozen_count",
])
def test_invalid_histories_fail_even_on_omitted_rows(case):
    h = _history()
    live = h["live_replay"]
    if case == "arm":
        del h["control"]
    elif case == "extra":
        h["grid"] = h["control"]
    elif case == "short":
        live.pop()
    elif case == "order":
        live[7], live[8] = live[8], live[7]
    elif case == "pixel":
        live[424]["pixels"] += 1
    elif case == "wait_negative":
        live[0]["wait"] = -1
    elif case == "wait_long":
        live[7]["wait"] = 1.
    elif case == "nonfinite":
        live[5]["seconds"] = np.inf
    elif case == "bad_time":
        live[141]["seconds"] = 0
    elif case == "end":
        live[2]["unix"] = live[1]["unix"]
    elif case == "end_missing":
        live[-1].pop("unix")
    elif case == "reader_missing":
        live[8].pop("wait")
    elif case == "active":
        h["control"][8]["active"] = 1
    elif case == "frozen":
        h["replay"][16]["active"] -= 1
    elif case == "live":
        live[16]["accepted"] -= 1
    elif case == "pricing":
        live[16]["price_s"] = np.nan
    elif case == "skipped_price":
        live[12].pop("price_s")
    elif case == "off":
        live[11]["audit_s"] = 1e-9
    elif case == "joint":
        live[16].update(wait=50e-9, price_s=40e-9, audit_s=40e-9)
    elif case == "attempts":
        live[16]["attempts"] = 0
    elif case == "control_pricing":
        h["control"][16]["price_s"] = 1e-9
    elif case == "missing_shadow":
        h["control"][560].pop("shadow_wall_s")
    elif case == "wrong_shadow":
        h["control"][136]["shadow_update"] += 1
    elif case == "extra_shadow":
        live[16]["shadow_update"] = 16
    elif case == "shadow_long":
        h["control"][280]["shadow_wall_s"] = 1.
    elif case == "unknown_arm_history":
        h["exchange"] = {}
    elif case == "frozen_count":
        live[8]["frozen_accepted"] = 1
    with pytest.raises(ValueError):
        summarize(h)
