"""CPU-only fixtures for unprofiled PR54 step windows."""

from hashlib import sha256
import json

import pytest

from lookwhere.dense_credit_windows import COUNTERS, windows


def _steps(base=100, count=10, stride=2):
    return [dict(index=i, unix=base + stride*(i+1), seconds=1., name="private-image")
            for i in range(count)]


def _poll(time, duty=(10, 11, 12, 13)):
    return dict(unix=time, duty_pct=list(duty), tensorcore_pct=[0, 0, 0, 0],
                hbm_pct=[4, 5, 6, 7], source="private-device")


def _write(root, history, polls, role=None):
    raw = json.dumps(history, sort_keys=True).encode()
    (root / "history.json").write_bytes(raw)
    (root / "monitor.jsonl").write_text("".join(json.dumps(s)+"\n" for s in polls))
    if role:
        cfg = dict(role=role, steps=10 if role == "smoke" else 568)
        receipt = dict(history_sha256=sha256(raw).hexdigest(), config=cfg, run_id="private-run")
        (root / "complete.json").write_text(json.dumps(receipt))


def test_smoke_stage_order_timing_and_privacy(tmp_path):
    # A monitor poll on the left edge or during an inter-step pause is outside.
    history = dict(train=_steps(200), targets=_steps())
    polls = [_poll(t, [100]*4) for t in (90, 101, 103, 108.5)]
    polls += [_poll(t) for t in (110, 111.5, 116, 117.5, 120)]
    polls += [_poll(t, [0]*4) for t in (150, 202, 205.5, 220, 221, 400)]
    _write(tmp_path, history, polls, "smoke")
    report = windows(tmp_path)
    assert list(report) == ["targets", "train"]
    public = json.dumps(report, allow_nan=False)
    assert all(key not in public for key in ("unix", "index", "private", str(tmp_path), "sha256"))
    full, warm = report["targets"]["full"], report["targets"]["warm"]
    assert (full["steps"], full["elapsed_s"], full["step_s"]) == (10, 19, 10)
    assert full["between_step_s"] == 9 and full["max_between_step_s"] == 1
    assert (full["samples"], full["between_step_samples"], full["steps_with_samples"]) == (5, 2, 5)
    assert (warm["steps"], warm["elapsed_s"], warm["step_s"], warm["samples"]) == (2, 3, 2, 2)
    assert warm["duty_pct"] == dict(slots=[10, 11, 12, 13], median=11.5, spread_pp=3, pooled_median=11.5)
    assert warm["hbm_pct"]["slots"] == [4, 5, 6, 7]
    assert report["train"]["full"]["samples"] == 3
    assert report["train"]["warm"]["duty_pct"]["median"] == 0


@pytest.mark.parametrize("stage", ["targets", "train"])
def test_complete_568_step_jobs_and_hash_binding(tmp_path, stage):
    steps = _steps(1000, 568, 1)
    polls = [_poll(1000+i) for i in range(570)]
    _write(tmp_path, {stage: steps}, polls, stage)
    report = windows(tmp_path)
    assert list(report) == [stage]
    for key, n in (("full", 568), ("warm", 560)):
        phase = report[stage][key]
        assert phase["samples"] == phase["steps"] == phase["steps_with_samples"] == n
        assert phase["elapsed_s"] == phase["step_s"] == n
        assert phase["between_step_s"] == phase["max_between_step_s"] == 0
        assert phase["max_gap_s"] == 1 and phase["gaps_over_5s"] == 0
    steps[0]["seconds"] = .5
    _write(tmp_path, {stage: steps}, polls)
    with pytest.raises(ValueError, match="Changed history"):
        windows(tmp_path)


def test_slot_medians_and_pooled_median_have_distinct_meanings(tmp_path):
    polls = [_poll(117.1, [0, 0, 0, 90]), _poll(117.7, [5, 5, 100, 90]),
             _poll(118, [100, 100, 100, 90])]
    _write(tmp_path, dict(train=_steps()), polls)
    warm = windows(tmp_path)["train"]["warm"]
    assert (warm["samples"], warm["steps_with_samples"]) == (3, 1)
    assert warm["duty_pct"] == dict(slots=[5, 5, 100, 90], median=47.5, spread_pp=95, pooled_median=90)
    assert warm["tensorcore_pct"]["median"] == 0


def test_count_monitor_gaps_and_keep_missing_distinct_from_zero(tmp_path):
    _write(tmp_path, dict(targets=_steps()), [_poll(107.5), _poll(112)])
    stage = windows(tmp_path)["targets"]
    assert stage["full"]["gaps_over_5s"] == 2 and stage["full"]["max_gap_s"] == 8
    assert stage["full"]["tensorcore_pct"]["slots"] == [0]*4
    warm = stage["warm"]
    assert warm["samples"] == 0 and warm["max_gap_s"] == 3
    for field in COUNTERS:
        assert warm[field] == dict(slots=[None]*4, median=None, spread_pp=None, pooled_median=None)
    # Adjacent polls can prove the monitor was alive without hitting a step.
    _write(tmp_path, dict(targets=_steps()), [_poll(t) for t in (105, 109, 113, 117)])
    full = windows(tmp_path)["targets"]["full"]
    assert full["samples"] == full["gaps_over_5s"] == 0
    assert full["between_step_samples"] == 4 and full["max_gap_s"] == 4


@pytest.mark.parametrize("bad", [
    dict(seconds=0), dict(seconds=-1), dict(seconds=float("inf")), dict(seconds=True),
    dict(seconds=2.01), dict(unix=float("nan")), dict(unix=10**12), dict(unix=102),
    dict(index=True), dict(index=0), dict(index=2),
])
def test_reject_invalid_step_or_clock(tmp_path, bad):
    steps = _steps()
    steps[1].update(bad)
    _write(tmp_path, dict(train=steps), [_poll(110)])
    with pytest.raises(ValueError):
        windows(tmp_path)


@pytest.mark.parametrize("bad", [
    dict(unix=110), dict(unix=109), dict(unix=-1), dict(unix=float("inf")),
    dict(hbm_pct=[2, 3, 4]), dict(tensorcore_pct=[1, False, 2, 3]),
    dict(duty_pct=[101]*4), dict(duty_pct=[float("nan")]*4), dict(hbm_pct=[-1]*4),
])
def test_reject_broken_four_slot_series(tmp_path, bad):
    _write(tmp_path, dict(train=_steps()), [_poll(110), {**_poll(111), **bad}])
    with pytest.raises(ValueError):
        windows(tmp_path)


@pytest.mark.parametrize("history", [
    {}, dict(eval=_steps()), dict(train=_steps()[:8]),
    dict(targets=_steps(), train=_steps(119, stride=1)),
    dict(targets=_steps(), train=_steps(200)[:-1]),
])
def test_reject_mixed_stages_or_incomplete_history(tmp_path, history):
    _write(tmp_path, history, [_poll(110)])
    with pytest.raises(ValueError):
        windows(tmp_path)


def test_receipt_fails_closed_on_partial_or_wrong_stage(tmp_path):
    for role in ("smoke", "targets", "train"):
        _write(tmp_path, dict(train=_steps()), [], role)
        with pytest.raises(ValueError, match="completed stages"):
            windows(tmp_path)


@pytest.mark.parametrize("key", ["prep/wall_s", "train/wall_s"])
def test_unix_span_must_fit_monotonic_wall(tmp_path, key):
    _write(tmp_path, dict(targets=_steps(), train=_steps(200)), [], "smoke")
    receipt = tmp_path / "complete.json"
    data = json.loads(receipt.read_bytes())
    data["metrics"] = {"prep/wall_s": 19.5, "train/wall_s": 19.25}
    receipt.write_text(json.dumps(data))
    assert windows(tmp_path)["train"]["full"]["elapsed_s"] == 19
    data["metrics"][key] = 18.5
    receipt.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="wall time"):
        windows(tmp_path)
