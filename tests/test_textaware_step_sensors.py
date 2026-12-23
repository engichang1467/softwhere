"""Synthetic tpu-top panes only. No accelerator or live monitoring."""

from decimal import Decimal
import json

import pytest

from textaware.step_sensors import summarize_sensors


def _row(t, i=0):
    return dict(unix=t, hbm_pct=[10+i, 20+i, 30+i, 95.4-i],
                duty_pct=[25, 50, 75, 100], tensorcore_pct=[0., 0., 1.5, 1.5])


def _write(tmp_path, rows):
    path = tmp_path / "private-test.sensor"
    with path.open("x") as f:
        for r in rows:
            print(r if isinstance(r, str) else json.dumps(r), file=f)
    return path


def test_order_alignment_scope_and_units(tmp_path):
    # Numeric order crosses a power of ten. Exclude a reading from either side.
    rows = [_row(t, i) for i, t in enumerate([9.125, 9.635, 10.145, 10.655, 11.165])]
    outside = [dict(_row(t), hbm_pct=[100]*4) for t in (9.12499, 11.675)]
    path = _write(tmp_path, [*outside, *rows[::-1]])
    report = summarize_sensors(path, 9.125, 11.675)
    assert report["raw_count"] == report["sample_count"] == 5
    assert report["incomplete_count"] == 0
    assert not any(report["flags"].values())
    assert report["window_s"] == 2.55 and report["span_s"] == 2.04
    assert report["span_fraction"] == .8 and report["max_gap_s"] == .51
    assert report["interval_s"] == dict(min=.51, median=.51, max=.51)
    assert report["worst_observed_hbm_headroom_pct"] == 4.6
    hbm = report["metrics"]["hbm_pct"]
    assert hbm["chips"][0] == dict(min=10, median=12, max=14)
    assert hbm["chips"][3] == dict(min=91.4, median=93.4, max=95.4)
    assert hbm["pooled"] == dict(min=10, median=27, max=95.4)
    assert hbm["imbalance_pp"] == dict(min=77.4, median=81.4, max=85.4)
    assert [s["median"] for s in report["metrics"]["duty_pct"]["chips"]] == [25, 50, 75, 100]
    assert report["metrics"]["tensorcore_pct"]["pooled"]["median"] == .75
    public = json.dumps(report, allow_nan=False)
    assert not any(s in public for s in (str(path), path.name, "unix", "9.125", "11.675"))


def test_imbalance_uses_simultaneous_snapshots(tmp_path):
    rows = [dict(_row(1), duty_pct=[100, 100, 0, 0]), dict(_row(1.6), duty_pct=[0, 0, 100, 100])]
    report = summarize_sensors(_write(tmp_path, rows), 1, 2)
    duty = report["metrics"]["duty_pct"]
    assert {s["median"] for s in duty["chips"]} == {50}
    assert duty["imbalance_pp"] == dict(min=100, median=100, max=100)
    assert report["flags"]["insufficient_sampling"] and report["flags"]["insufficient_coverage"]


def test_decimal_precision_at_shared_boundary(tmp_path):
    # Two timestamps round to the same float. The stage boundary belongs only
    # to the second stage, even when the file is out of order.
    t = Decimal("1800000000.6543453")
    rows = [json.dumps(_row("time", i)).replace('"time"', str(t+offset))
            for i, offset in enumerate([Decimal("0"), Decimal("-0.00000001")])]
    path = _write(tmp_path, rows)
    before = summarize_sensors(path, t-1, t)
    after = summarize_sensors(path, t, t+1)
    assert before["sample_count"] == after["sample_count"] == 1
    assert before["worst_observed_hbm_headroom_pct"] == 5.6
    assert after["worst_observed_hbm_headroom_pct"] == 4.6
    assert after["interval_s"] is None and after["span_s"] == 0


def test_missing_samples_remain_unavailable(tmp_path):
    rows = [_row(2), _row(3), _row(4)]
    for row in rows:
        del row["hbm_pct"]
    rows[1]["duty_pct"][2] = None
    rows[2]["tensorcore_pct"] = None
    path = _write(tmp_path, [*rows, dict(_row(5), hbm_pct=[100]*4)])
    for start, end, expected in [(2, 5, 3), (10, 20, 0)]:
        r = summarize_sensors(path, start, end)
        assert r["sample_count"] == 0 and r["incomplete_count"] == r["raw_count"] == expected
        assert r["flags"]["incomplete_samples"] == bool(expected)
        assert r["flags"]["insufficient_sampling"] and r["flags"]["insufficient_coverage"]
        for field in ("interval_s", "max_gap_s", "span_s", "span_fraction", "worst_observed_hbm_headroom_pct"):
            assert r[field] is None
        for metric in r["metrics"].values():
            assert metric == dict(chips=[None]*4, pooled=None, imbalance_pp=None)
        json.dumps(r, allow_nan=False)
    r = summarize_sensors(path, 2, 6)
    assert r["sample_count"] == 1 and r["incomplete_count"] == 3
    assert r["metrics"]["hbm_pct"]["pooled"]["min"] == 100
    assert r["metrics"]["tensorcore_pct"]["chips"][0]["median"] == 0
    assert r["worst_observed_hbm_headroom_pct"] == 0
    assert r["hbm_reading_count"] == 4


def test_missing_duty_does_not_hide_observed_hbm(tmp_path):
    missing = dict(_row(2), duty_pct=[None, 50, 75, 100], hbm_pct=[99.9, None, 50, 50])
    path = _write(tmp_path, [_row(1), missing])
    r = summarize_sensors(path, 1, 3)
    assert r["hbm_reading_count"] == 7
    assert r["sample_count"] == r["incomplete_count"] == 1
    assert r["metrics"]["hbm_pct"]["pooled"]["max"] == 95.4
    assert r["worst_observed_hbm_headroom_pct"] == .1
    partial = summarize_sensors(path, 2, 3)
    assert partial["sample_count"] == 0 and partial["hbm_reading_count"] == 3
    assert partial["metrics"]["hbm_pct"]["pooled"] is None
    assert partial["worst_observed_hbm_headroom_pct"] == .1


@pytest.mark.parametrize("missing", [range(4), range(8, 11), range(16, 20)])
def test_boundary_and_internal_gaps_flagged_even_with_enough_polls(tmp_path, missing):
    path = _write(tmp_path, [_row(i*51/100) for i in range(20) if i not in missing])
    r = summarize_sensors(path, 0, 10.2)
    assert r["flags"] == dict(insufficient_sampling=False, insufficient_coverage=True, incomplete_samples=False)
    assert r["max_gap_s"] >= 2.04


def test_sparse_but_well_spanned_and_repeated_values(tmp_path):
    # Repeated panes at different epochs are still separate polls.
    r = summarize_sensors(_write(tmp_path, [_row(t) for t in range(10)]), 0, 10)
    assert r["sample_count"] == 10
    assert r["flags"]["insufficient_sampling"] and not r["flags"]["insufficient_coverage"]


@pytest.mark.parametrize("bad", [
    {"unix": True}, {"unix": "2.1"}, {"unix": None}, {"unix": 1800000000000},
    {"unix": [2.0]*4}, {"unix": float("nan")}, {"chip_unix": [2.1]*4},
    {"tensorcore_pct": [0, 1, 2]}, {"duty_pct": [0]*5}, {"duty_pct": "1234"},
    {"hbm_pct": [0, 2, -1, 3]}, {"hbm_pct": [0, 0, 0, 100.01]},
    {"tensorcore_pct": [True]*4}, {"hbm_pct": ["0"]*4}, {"duty_pct": [float("inf")]*4},
    {"hbm_pct": [None, 102, 0, 0]},
])
def test_malformed_observation(tmp_path, bad):
    with pytest.raises(ValueError):
        summarize_sensors(_write(tmp_path, [dict(_row(2), **bad)]), 1, 3)


@pytest.mark.parametrize("rows", [[_row(1), _row(1.0, 2)], ['{"unix":1,"unix":2}'], [{}], ["{"], [[]]])
def test_ambiguous_or_truncated_input(tmp_path, rows):
    with pytest.raises(ValueError):
        summarize_sensors(_write(tmp_path, rows), 1, 3)


@pytest.mark.parametrize("window", [(1, 1), (2, 1), (-1, 2), (True, 5), (1, float("inf")), (1, "3")])
def test_invalid_window(tmp_path, window):
    with pytest.raises(ValueError):
        summarize_sensors(_write(tmp_path, []), *window)
