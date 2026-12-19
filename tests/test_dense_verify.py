"""The recovery audit must distinguish completed reference cells from new evidence."""

import hashlib

import pytest
import torch

from lookwhere import dense_verify as verify
from lookwhere.dense_audit import write_json


def _config():
    return dict(mode="pilot", evaluation_split="train_calibration", world_size=4,
                registration_sha256=None, common_allocation=True, train_count=18176, seed=42,
                eval_count=2019, train_k=72, eval_k=[16, 72, 128, 136, 219], epochs=1,
                ade_sha256=verify.ADE_SHA256, groups_sha256=verify.ADE_GROUPS_SHA256, batch=32)


@pytest.mark.parametrize("key,value", [
    ("evaluation_split", "validation"), ("train_count", 67), ("eval_count", 259),
    ("world_size", 1), ("common_allocation", False), ("seed", 44),
    ("eval_k", [16, 72, 128, 136]), ("eval_k", [219, 136, 128, 72, 16]),
    ("registration_sha256", "new"), ("groups_sha256", "different"),
])
def test_audit_requires_complete_pilot_inputs(key, value):
    run = _config()
    verify._check_config(run)
    with pytest.raises(ValueError, match="training-only"):
        verify._check_config({**run, key: value})


def test_interrupted_does_not_certify_partial_budget(tmp_path):
    (tmp_path / "readout.pt").write_bytes(b"retained")
    write_json(tmp_path / "run.json", _config())
    for k in (16, 72, 128, 136, 219):
        write_json(tmp_path / f"k{k}-report.json", {"k": k})
    with pytest.raises(ValueError, match="digest"):
        verify._reference(tmp_path, "0" * 64)
    sha = hashlib.sha256(b"retained").hexdigest()
    _, reports, _, _ = verify._reference(tmp_path, sha)
    assert list(reports) == ["16", "72", "128", "136"]
    assert not (tmp_path / "complete.json").exists()


def test_all_ranks_must_attest_to_no_further_fit(tmp_path):
    for rank in range(4):
        write_json(tmp_path / f"fit-time-{rank}.json",
                   dict(rank=rank, resumed_step=568, input_wait_s=[]))
    verify._fit_cursor(tmp_path, 568)
    write_json(tmp_path / "fit-time-3.json", dict(rank=3, resumed_step=567, input_wait_s=[.3]))
    with pytest.raises(ValueError, match="rank 3"):
        verify._fit_cursor(tmp_path, 568)


def test_equal_weights_can_hide_adam_drift():
    def state(moment, step=568):
        return dict(probe={"w": torch.ones(3)}, cursor=568,
                    optimizer={"state": {i: {"step": step, "exp_avg": torch.full((3,), moment)}
                                         for i in (0, 1)}})
    verify._compare_state(state(1.), state(1.))
    with pytest.raises(ValueError, match="optimizer"):
        verify._compare_state(state(1.), state(2.))
    with pytest.raises(ValueError, match="history"):
        verify._compare_state(state(1., 567), state(1., 567))
