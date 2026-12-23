"""Proof that alternate assignment policies cannot leak into earlier studies."""
import json
import sys

import pytest

from lookwhere import dense_credit, dense_credit_fit, dense_credit_run, dense_live, dense_weight, wandb_xprof
from lookwhere.dense_credit_protocol import FROZEN, LIVE, WEIGHT, protocol


def test_preregistered_arms_preserve_historical_launches():
    assert FROZEN.arms == dense_credit.ARMS
    assert LIVE.arms == dense_live.ARMS
    assert WEIGHT.arms == dense_weight.ARMS
    assert [WEIGHT.period(x) for x in WEIGHT.cells] == [0] * 3 + [1] * 6
    assert [FROZEN.period(x) for x in FROZEN.arms] == [0, 8, 8, 1, 1]
    assert [LIVE.period(x) for x in LIVE.arms] == [0, 8, 8, 8, 8]
    with pytest.raises(ValueError):
        WEIGHT.period("exchange")
    with pytest.raises(ValueError):
        protocol(True, True)


@pytest.mark.parametrize("arm", WEIGHT.cells)
def test_weight_metadata_omits_private_paths(monkeypatch, arm):
    monkeypatch.setenv("SOFTWHERE_LAUNCHER", "tpu/run_credit.sh")
    monkeypatch.delenv("SOFTWHERE_MAKE_TARGET", raising=False)
    monkeypatch.setattr(sys, "argv", ["dense_credit_run.py", "--seed=43", "--arm", arm, WEIGHT.flag,
                                     "--output", "/private/runtime", "--targets", "/private/data"])
    fields = wandb_xprof._launch_metadata()
    assert fields["launch_command"] == f"./tpu/run_credit.sh 43 {arm} --weight-study"
    assert "private" not in json.dumps(fields)


@pytest.mark.parametrize("arm,flags", [
    ("control", ["--weight-study", "--live-study", "--targets", "cache"]),
    ("live_exchange", ["--weight-study", "--targets", "cache"]),
    ("exchange", ["--weight-study", "--targets", "cache"]),
    ("flip_replay", ["--live-study", "--targets", "cache"]),
    ("uniform_exchange", ["--targets", "cache"]),
    ("smoke", ["--weight-study", "--targets", "cache"]),
    ("uniform_replay", ["--weight-study"]),
])
def test_no_cross_study_training(monkeypatch, arm, flags):
    monkeypatch.setattr(dense_credit_run, "init_distributed", lambda: pytest.fail("device accessed"))
    monkeypatch.setattr(sys, "argv", ["run", "--seed", "43", "--output", "o", "--arm", arm, *flags])
    with pytest.raises(SystemExit) as exc:
        dense_credit_run.main()
    assert exc.value.code == 2


def test_weighted_proof_uses_all_accepted_sites_as_denominator():
    fit = dense_credit_fit
    assert fit._fit_arm(dict(study="pr56", role="smoke", arm="smoke")) == "flip_replay"
    rows = [dict(active=30, weight_accepted=30, weight_flips=2)]
    cache = dict(full=dict(accepted=30, reversed=2))
    fit._verify_counts("flip_replay", rows, cache, weight=True)
    with pytest.raises(ValueError):
        fit._verify_counts("flip_replay", [dict(rows[0], active=2)], cache, weight=True)
    with pytest.raises(ValueError):
        fit._verify_counts("uniform_exchange", [dict(rows[0], weight_flips=0)], cache, weight=True)
    fit._verify_counts("control", [dict(rows[0], active=0)], cache, weight=True)
