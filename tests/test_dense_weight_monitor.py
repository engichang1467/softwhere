"""Synthetic CPU checks for PR56. No live tmux or worker access."""

from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from tpu import validate_credit_monitor as gate


@pytest.fixture
def root():
    with TemporaryDirectory(dir=Path.cwd()) as tmp:
        yield Path(tmp)


def _poll(t):
    return dict(unix=t, hbm_pct=[0, 1, 99, 100], tensorcore_pct=[0]*4, duty_pct=[0]*4)


def _log(root, times):
    path = root / "monitor.jsonl"
    path.write_text("".join(json.dumps(_poll(t)) + "\n" for t in times))
    return path


def _job(root, arm="control"):
    role = arm if arm in ("targets", "smoke") else "train"
    n = 10 if role == "smoke" else 568
    cfg = dict(study="pr56", role=role, arm=arm, world_size=4, steps=n)
    stages = {"targets": 100, "train": 200} if role == "smoke" else {role: 100}
    rows = {s: [dict(index=i, unix=t+i+1, seconds=.5) for i in range(n)] for s, t in stages.items()}
    data = json.dumps(rows).encode()
    (root / "history.json").write_bytes(data)
    done = dict(config=cfg, history_sha256=sha256(data).hexdigest(),
                metrics={"prep/wall_s": n, "train/wall_s": n})
    (root / "complete.json").write_text(json.dumps(done))


def test_wait_uses_flushed_row_and_metadata_only(root, monkeypatch):
    path = root / "monitor.jsonl"
    path.write_text('{"unix":')
    monkeypatch.setattr(gate.time, "time", lambda: 102.)
    monkeypatch.setattr(gate.time, "sleep", lambda _: _log(root, [101]))
    calls = []

    def metadata(cmd, **kwargs):
        calls.append(cmd)
        return "0:0:python3.12\n"

    monkeypatch.setattr(gate.subprocess, "check_output", metadata)
    gate.ready(path, "test:0.1")
    assert len(calls) == 1 and calls[0][:5] == ["tmux", "display-message", "-p", "-t", "test:0.1"]


@pytest.mark.parametrize("state", ["1:0:tpu-top", "0:1:tpu-top", "0:0:bash", ""])
def test_inactive_pane_rejected_even_with_fresh_timestamp(root, monkeypatch, state):
    monkeypatch.setattr(gate.time, "time", lambda: 101.)
    monkeypatch.setattr(gate.subprocess, "check_output", lambda *a, **kw: state)
    with pytest.raises(ValueError, match="inactive"):
        gate.ready(_log(root, [101]), "test")


@pytest.mark.parametrize("times", [[], [90], [102]])
def test_timeout_for_missing_stale_or_future_rows(root, monkeypatch, times):
    path = _log(root, times)
    ticks = iter((0, 0, 13))
    monkeypatch.setattr(gate.time, "time", lambda: 101.)
    monkeypatch.setattr(gate.time, "monotonic", lambda: next(ticks))
    monkeypatch.setattr(gate.time, "sleep", lambda _: None)
    monkeypatch.setattr(gate.subprocess, "check_output", lambda *a, **kw: pytest.fail("unexpected query"))
    with pytest.raises(ValueError, match="No fresh"):
        gate.ready(path, "test")


@pytest.mark.parametrize("bad", [[0]*3, [0]*5, [-1]*4, [101]*4, [True]*4, [float("nan")]*4])
def test_invalid_observations_rejected_at_both_gates(root, bad):
    _job(root)
    path = root / "monitor.jsonl"
    path.write_text(json.dumps(dict(_poll(101), tensorcore_pct=bad)) + "\n")
    with pytest.raises(ValueError, match="four bounded"):
        gate.ready(path, "test")
    with pytest.raises(ValueError, match="four bounded"):
        gate.coverage(root, "control")


@pytest.mark.parametrize("arm", ["targets", "control", "flip_replay"])
def test_foreground_coverage_and_history_binding(root, arm):
    _job(root, arm)
    _log(root, range(101, 669))
    gate.coverage(root, arm)
    assert not (root / "confirmed.sha256").exists()
    history = root / "history.json"
    history.write_bytes(history.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="Changed history"):
        gate.coverage(root, arm)


def test_smoke_requires_both_stages_but_not_two_short_warm_steps(root):
    _job(root, "smoke")
    _log(root, range(101, 109))
    with pytest.raises(ValueError, match="train/full"):
        gate.coverage(root, "smoke")
    _log(root, [*range(101, 109), *range(201, 209)])
    gate.coverage(root, "smoke")


def test_outside_step_samples_and_long_outage_do_not_qualify(root):
    _job(root)
    # Startup, inter-step boundaries and later XProf samples never count.
    _log(root, [t + .5 for t in range(90, 700)])
    with pytest.raises(ValueError, match="train/full"):
        gate.coverage(root, "control")
    _log(root, [*range(101, 660), 668])
    with pytest.raises(ValueError, match="train/full"):
        gate.coverage(root, "control")


def test_first_steps_cannot_mask_sparse_warm_coverage(root):
    _job(root)
    _log(root, [*range(101, 109), *range(109, 665, 2)])
    with pytest.raises(ValueError, match="train/warm"):
        gate.coverage(root, "control")


def test_weight_and_retention_gates_bracket_trial_before_confirmation():
    script = (Path(__file__).parents[1] / "tpu" / "run_credit.sh").read_text()
    assert script.count("tpu/observe41.py") == 1
    guard = 'if [[ ${3:-} == --weight-study || ${3:-} == --retention-study ]]; then\n  credit_monitor_gate '
    ready, end = (script.index(guard + action) for action in ("ready", "coverage"))
    assert script.index("trap 'stop_monitor;") < ready < script.index('trial "$name"')
    assert script.index('test ! -e "$address_file"') < end < script.index('> "$out/.confirmed"')
