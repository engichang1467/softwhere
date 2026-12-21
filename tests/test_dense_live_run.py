"""Public launch metadata, cadence and diagnostic isolation for the refresh study."""

import json
import sys

import pytest

from lookwhere import dense_credit_fit as fit
from lookwhere import dense_credit_run as worker
from lookwhere import dense_live, wandb_xprof


@pytest.mark.parametrize("arm", (*dense_live.ARMS, "smoke", "targets"))
def test_credit_metadata_omits_private_inputs(monkeypatch, arm):
    monkeypatch.setenv("SOFTWHERE_LAUNCHER", "tpu/run_credit.sh")
    monkeypatch.delenv("SOFTWHERE_MAKE_TARGET", raising=False)
    args = ["dense_credit_run.py", "--arm", arm, "--seed=42", "--live-study",
            "--output", "/private/task", "--targets", "/private/shards"]
    monkeypatch.setattr(sys, "argv", args)
    meta = wandb_xprof._launch_metadata()
    assert meta["launch_command"] == f"./tpu/run_credit.sh 42 {arm} --live-study"
    assert meta["script_command"].endswith(f"--arm {arm} --seed 42 --live-study")
    assert "private" not in json.dumps(meta)


@pytest.mark.parametrize("arm,flags", [
    ("live_exchange", ["--targets", "cache"]),
    ("live_replay", ["--live-study"]),
    ("exchange1", ["--targets", "cache", "--live-study"]),
    ("smoke", ["--live-study", "--targets", "cache"]),
    ("targets", ["--live-study", "--targets", "cache"]),
])
def test_runner_rejects_mixed_protocol_before_device_init(monkeypatch, arm, flags):
    monkeypatch.setattr(worker, "init_distributed", lambda: pytest.fail("touched device"))
    monkeypatch.setattr(sys, "argv", ["run", "--seed", "42", "--arm", arm, "--output", "tmp", *flags])
    with pytest.raises(SystemExit) as error:
        worker.main()
    assert error.value.code == 2


def test_live_smoke_exercises_fresh_labels_only_when_selected():
    assert fit._fit_arm(dict(role="smoke", arm="smoke")) == "replay"
    assert fit._fit_arm(dict(role="smoke", arm="smoke", study="pr55")) == "live_replay"
    for arm in dense_live.ARMS:
        assert fit._fit_arm(dict(role="train", arm=arm, study="pr55")) == arm


def test_cadence_can_change_eligible_cohort():
    rows = [dict(active=0) for _ in range(9)]
    rows[8]["active"] = 29
    cache = {"primary": {"accepted": 30}}
    fit._verify_counts("live_exchange", rows, cache)
    with pytest.raises(ValueError):
        fit._verify_counts("exchange", rows, cache)
    rows[3]["active"] = 1
    with pytest.raises(ValueError):
        fit._verify_counts("live_replay", rows, cache)


def test_diagnostic_reads_only_last_fit_batch(monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace

    seen = []

    def reader(*args, start):
        seen.append(start)
        yield None, None, list(range(8))

    monkeypatch.setattr(fit, "loader_for", reader)
    monkeypatch.setattr(fit, "rank_order", lambda *a: list(range(8)))
    monkeypatch.setattr(fit, "coordinated", lambda *a: nullcontext())
    assert fit._diagnostic(SimpleNamespace(rank=0), (), {}, 42)[2] == list(range(8))
    assert seen == [567]
