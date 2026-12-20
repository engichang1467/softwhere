"""Verify immutable score-only handoff without adapting a training checkpoint."""

from hashlib import sha256
from types import SimpleNamespace

import pytest
import torch

from lookwhere.dense_audit import digest, write_json
from lookwhere.dense_engine import create_probe, save_progress
from lookwhere.dense_recovery import bind_source, readout_identity, restore_for_scoring


def _configs():
    old = dict(mode="pilot", evaluation_split="train_calibration", seed=42, loader="ray-core",
               commit="1" * 40, train_count=18176, eval_count=2019, batch=32,
               eval_k=[16, 72, 128, 136, 219], common_allocation=True, registration_sha256=None)
    new = dict(old, commit="2" * 40, profile_fit=False, retain_pixels=False, transfer_window=1)
    return old, new


@pytest.mark.parametrize("field,value", [
    ("seed", 43), ("train_count", 67), ("eval_count", 259), ("batch", 16),
    ("profile_fit", True), ("evaluation_split", "val"), ("mode", "study-a"),
    ("transfer_window", 4), ("retain_pixels", True), ("common_allocation", False),
    ("training_order_sha256", "unexpected"), ("loader", "ray-cached"),
])
def test_reject_incompatible_replay(field, value):
    old, config = _configs()
    assert bind_source(config, old, "0" * 64)["identity"] == digest(old)
    with pytest.raises(ValueError):
        bind_source({**config, field: value}, old, "0" * 64)


@pytest.mark.parametrize("change", ("none", "hash", "cursor", "identity", "step"))
def test_validates_unmodified_archived_checkpoint(tmp_path, change):
    old, info = _configs()
    folder = tmp_path / "output"
    folder.mkdir()
    readout, optimizer = create_probe(42, "cpu")
    for p in readout.parameters():
        p.grad = torch.zeros_like(p)
    optimizer.step()
    for state in optimizer.state.values():
        state["step"].fill_(567 if change == "step" else 568)
    original = tmp_path / "readout.pt"
    save_progress(original, digest(old if change != "identity" else info), readout, optimizer,
                  567 if change == "cursor" else 568)
    raw = original.read_bytes()
    checksum = sha256(raw).hexdigest() if change != "hash" else "0" * 64
    info["score_source"] = bind_source(info, old, checksum)
    args = SimpleNamespace(seed=42, score_from=tmp_path, output=folder, score_sha256=checksum)
    ctx = SimpleNamespace(device=torch.device("cpu"), is_main=True, rank=0)
    if change != "none":
        with pytest.raises(ValueError):
            restore_for_scoring(args, ctx, info, old, lambda _: None)
        return
    frozen = restore_for_scoring(args, ctx, info, old, lambda _: None)
    assert all(not p.requires_grad for p in frozen.parameters())
    assert (folder / "readout.pt").read_bytes() == raw == original.read_bytes()
    assert readout_identity(folder, info, checksum) == digest(old)
    write_json(folder / "source.json", dict(old, commit="3" * 40))
    with pytest.raises(ValueError, match="Source manifest"):
        readout_identity(folder, info, checksum)

def test_require_launcher_confirmation_and_zero_update_receipts(tmp_path):
    from lookwhere.dense_verify import _fit_cursor, _receipt

    run = tmp_path / "pilot-42"
    run.mkdir()
    write_json(run / "complete.json", {"mode": "pilot"})
    run.with_suffix(".status").write_text("0")
    with pytest.raises(ValueError, match="launcher"):
        _receipt(run)
    checksum = sha256((run / "complete.json").read_bytes()).hexdigest()
    (tmp_path / "confirmed.sha256").write_text(checksum + "  pilot-42/complete.json")
    _receipt(run)
    for rank in range(4):
        write_json(run / f"fit-time-{rank}.json", dict(
            rank=rank, resumed_step=568, phase="restore", updates=0, input_wait_s=[]))
    _fit_cursor(run, 568, score_only=True)
    write_json(run / "fit-time-3.json", dict(
        rank=3, resumed_step=568, phase="restore", updates=1, input_wait_s=[]))
    with pytest.raises(ValueError, match="zero-update"):
        _fit_cursor(run, 568, score_only=True)


@pytest.mark.parametrize("extra", [["--resume"], ["--profile-fit"], ["--limit-eval", "259"]])
def test_reject_score_only_with_training_resume_or_limits(tmp_path, extra):
    from lookwhere.dense_replay import main

    args = ["pilot", "--output", str(tmp_path / "out"), "--common", "--budgets",
            "16", "72", "128", "136", "219", "--score-from", str(tmp_path),
            "--score-sha256", "0" * 64]
    with pytest.raises(SystemExit) as exc:
        main(args + extra)
    assert exc.value.code == 2
