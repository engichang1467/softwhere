import json
import os
import sys

import numpy as np
import pytest

from lookwhere import dense_credit_report as report
from lookwhere import wandb_xprof


def test_replay_command_redacts_paths_and_ignores_dotenv_identity(tmp_path, monkeypatch):
    private = tmp_path / ".env"
    private.write_text("WANDB_RUN_ID=old\nWANDB_RESUME=must\nWANDB_PROJECT=test\nUNRELATED=hidden\n")
    env = {"SOFTWHERE_LAUNCHER": "tpu/run_credit.sh"}
    monkeypatch.setattr(os, "environ", env)
    with monkeypatch.context() as stub:
        stub.setattr(type(private), "is_file", lambda path: path == private)
        wandb_xprof.load_dotenv_files([private])
    assert env == {"SOFTWHERE_LAUNCHER": "tpu/run_credit.sh", "WANDB_PROJECT": "test"}
    monkeypatch.setattr(sys, "argv", ["dense_credit_run.py", "--seed", "42", "--arm=replay1",
                                    "--targets", "hidden", "--steps", "987", "--output", "private"])
    meta = wandb_xprof._launch_metadata()
    assert meta["script_command"] == "python -m lookwhere.dense_credit_run --seed 42 --arm replay1"
    assert meta["launch_command"] == "./tpu/run_credit.sh 42 replay1"
    assert "TARGETS" in meta["target_source"]
    assert all(v not in json.dumps(meta) for v in ("hidden", "987", "private"))
    monkeypatch.setattr(sys, "argv", ["dense_credit_run.py", "--seed", "42", "--arm=/tmp/secret"])
    assert "secret" not in json.dumps(wandb_xprof._launch_metadata())


def _history(monkeypatch):
    monkeypatch.setattr(report, "STEPS", 2)
    history = {name: [dict(index=i, pixels=50, task_ce=1.2, pair_loss=0., active=0,
                           seconds=1., wait=0.1, grad_norm=2., step_matches=32)
                      for i in range(2)] for name in report.ARMS}
    receipts = {k: dict(done=dict(metrics={"train/pixels": 100, "train/updates": 2,
                                          "train/active": 0, "train/task_ce": 1.2,
                                          "train/pair_loss": 0., "train/matched_slots": 1.}))
                for k in report.ARMS}
    return history, receipts


@pytest.mark.parametrize("field,v", [("pixels", 60), ("grad_norm", float("inf")), ("task_ce", 1.3),
                                     ("active", 1), ("step_matches", 31), ("wait", -1)])
def test_history_rejects_arm_drift(monkeypatch, field, v):
    history, receipts = _history(monkeypatch)
    report._check_history(history, receipts)
    history["exchange1"][0][field] = v
    with pytest.raises(ValueError):
        report._check_history(history, receipts)


def test_recompute_by_pooling_counts():
    a = dict(intersection=np.array([[1, 0, 0], [3, 2, 0]]), union=np.array([[2, 0, 0], [3, 4, 0]]),
             pixels=np.array([3, 6]), correct=np.array([1, 5]),
             targets=np.array([0, 3, 7]), hits=np.array([0, 1, 4]))
    assert report._scores(a) == pytest.approx(dict(miou=65, pixel_accuracy=100*6/9,
                                                   small_recall=50, crowded_recall=100*4/7))


def test_reject_changed_checkpoint_before_bootstrap(tmp_path):
    cfg = dict(seed=42, arm="control", labels_sha256=report.digest({"common": {}}))
    done = dict(config=cfg, labels_sha256=cfg["labels_sha256"], metrics={}, selector_sha256="bad")
    (tmp_path / "selector.pt").write_bytes(b"bad checkpoint bytes")
    with pytest.raises(ValueError, match="Checkpoint changed"):
        report.verify_fit(tmp_path, done, {"common": {}}, [], [], {})
    with pytest.raises(ValueError, match="Unpaired fit"):
        report.verify_fit(tmp_path, done, {"common": {"seed": 43}}, [], [], {})


def test_public_curves_fail_closed():
    row = dict(index=0, step_matches=32, pair_loss=0., task_ce=1., active=0,
               pixels=50, seconds=.1, wait=.02, grad_norm=1., unix=1797000301.)
    assert "unix" not in report._curves({"control": [row]})["control"][0]
    for item in ({"image": "private"}, {"seconds": "unsafe"}, {"wait": float("nan")}):
        with pytest.raises(ValueError, match="history field"):
            report._curves({"control": [dict(row, **item)]})


def test_optimizer_matches_registration():
    params = dict(lr=3e-5, weight_decay=.01, betas=(.9, .999),
                  eps=1e-8, amsgrad=False, maximize=False)
    report._optimizer([params])
    for k in params:
        with pytest.raises(ValueError, match="Optimizer"):
            report._optimizer([dict(params, **{k: None})])
    with pytest.raises(ValueError, match="Optimizer"):
        report._optimizer([params, params])


def test_clock_recomputed_from_warm_durations():
    phase = {"train": dict(warm=dict(steps=560, step_s=80.))}
    metrics = {"train/warm_images_s": 224., "train/wall_s": 100., "train/images_s": 181.76}
    report._check_clock(phase, metrics)
    for key in metrics:
        with pytest.raises(ValueError, match="timing"):
            report._check_clock(phase, {**metrics, key: metrics[key]+1})


def test_weight_curves_keep_exact_dose_fields_without_leaking_timestamps():
    from lookwhere.dense_weight_audit import WEIGHT_FIELDS

    row = dict(index=0, step_matches=32, pair_loss=0., task_ce=1., active=0,
               pixels=50, seconds=.1, wait=.02, grad_norm=1., unix=1797000301.)
    full = {**row, **dict.fromkeys(WEIGHT_FIELDS, 0.)}
    curves = report._curves({"flip_replay": [full]}, weight=True)
    assert set(curves["flip_replay"][0]) == set(full) - {"unix"}
    for partial in (row, dict(full, image=1), dict(full, **{next(iter(WEIGHT_FIELDS)): float("inf")})):
        with pytest.raises(ValueError, match="history field"):
            report._curves({"flip_replay": [partial]}, weight=True)
    with pytest.raises(ValueError, match="history field"):
        report._curves({"flip_replay": [full]})


def test_monitor_check_rejects_frozen_display_and_changed_data(tmp_path, monkeypatch):
    from lookwhere import dense_credit_windows as clocks

    root = tmp_path / "job"
    root.mkdir()
    path = root / "monitor.jsonl"
    path.write_bytes(b"test")
    (tmp_path / "monitor.sha256").write_text(report._checksum(path))
    monkeypatch.setattr(clocks, "_history", lambda _: {"train": [(0., 1., 1.)] * clocks.SKIP + [(1., 2., 1.)]})
    def row(k):
        return dict(duty_pct=[k]*4, tensorcore_pct=[19]*4, hbm_pct=[10]*4)
    samples = [row(2), row(3), row(3), row(4)]
    monkeypatch.setattr(clocks, "_monitor", lambda _: ([1., 1.5, 2., 2.1], samples))
    with pytest.raises(ValueError, match="Invariant"):
        report._verify_monitor(root, smoke=False)
    report._verify_monitor(root, smoke=True)
    samples[2] = row(5)
    report._verify_monitor(root, smoke=False)
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        report._verify_monitor(root, smoke=True)
