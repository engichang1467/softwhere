"""Offline checks for H5 telemetry, journal replay and milestone identity."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from lookwhere import imagenet_telemetry as telemetry
from tools.imagenet_schedule import workload


CPU = SimpleNamespace(device=torch.device("cpu"), is_main=True, enabled=False)
H5 = dict(recipe="h5-b128", input_dtype="bf16", batch_per_rank=32, lr_extractor=1e-4)
WARM, FINAL = 150_150, 350_350


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    monkeypatch.setenv("WANDB_MODE", "disabled")
    monkeypatch.setenv("SOFTWHERE_XPROF", "0")
    monkeypatch.setattr(telemetry.wb, "init_wandb_run", Mock(side_effect=AssertionError("Unexpected SDK call")))
    monkeypatch.setattr(telemetry.wb.wandb, "teardown", Mock())


def test_h5_milestone_retry_and_identity(tmp_path, monkeypatch):
    runs = []

    def open_run(**options):
        assert options["config"] == dict(H5, phase="train", hostname="four-chip-v6e")
        run = Mock(id=options["run_id"], options=options, summary={}, settings=SimpleNamespace(mode="online"),
                   url="https://example.invalid/runs/" + options["run_id"])
        run.log_artifact.return_value.wait.return_value = SimpleNamespace(
            state="COMMITTED" if runs else "PENDING", id="artifact", url=run.url + "/weights")
        runs.append(run)
        return run

    monkeypatch.setenv("WANDB_MODE", "online")
    monkeypatch.setenv("WANDB_LOG_ARTIFACT", "1")
    monkeypatch.setattr(telemetry.wb, "init_wandb_run", open_run)
    monkeypatch.setattr(telemetry.wb.wandb, "Artifact", Mock())
    cfg = dict(H5, root="/private", token=123, extra="h5-b128")
    folder = tmp_path / "recovery"
    folder.mkdir()
    for name in ("warmup", "final"):
        (folder / f"{name}.pt").touch()

    first = telemetry.Tracker(tmp_path, cfg, CPU)
    first.log(0, {"train/starting_update": 0})
    with pytest.raises(RuntimeError, match="not committed"):
        first.log(WARM, {"checkpoint/milestone": True})
    first.finish(False)

    retry = telemetry.Tracker(tmp_path, cfg, CPU)
    retry.log(WARM + 10, {"train/starting_update": WARM + 10})
    assert runs[-1].options["resume"] == "allow"
    assert runs[-1].id == runs[0].id
    assert runs[-1].log_artifact.call_args.kwargs["aliases"] == ["latest", "warmup", f"step-{WARM}"]
    with pytest.raises(ValueError, match="committed"):
        retry.log(300_285, {"checkpoint/milestone": "warmup"})
    retry.log(FINAL, {"checkpoint/milestone": "final", "checkpoint/path": folder / "final.pt"})
    retry.finish(True)
    assert runs[-1].log_artifact.call_count == 2
    assert runs[-1].log_artifact.call_args.kwargs["aliases"] == ["latest", "final", f"step-{FINAL}"]

    resumed = telemetry.Tracker(tmp_path, cfg, CPU)
    resumed.log(FINAL, {"checkpoint/milestone": True})
    resumed.finish(True)
    runs[-1].log_artifact.assert_not_called()
    state = json.loads((tmp_path / "telemetry.json").read_bytes())
    assert {k: v["step"] for k, v in state["confirmed_milestones"].items()} == {"warmup": WARM, "final": FINAL}
    assert state["run_id"] == runs[0].id and state["success"]
    journal = tmp_path / "history.ndjson"
    assert list(telemetry._read_history(journal, workload(32))) == [0, WARM, WARM + 10, FINAL]
    assert str(tmp_path) not in journal.read_text()
    with pytest.raises(ValueError, match="milestone"):
        telemetry._read_history(journal)


@pytest.mark.parametrize("step, marker", [(300_285, "warmup"), (WARM, "final"), (1, True), (FINAL + 1, None)])
def test_h5_invalid_journal_rejected_before_open(tmp_path, step, marker):
    row = {"step": step}
    if marker is not None:
        row["checkpoint/milestone"] = marker
    path = tmp_path / "history.ndjson"
    path.write_text(json.dumps(row) + "\n")
    tracker = telemetry.Tracker(tmp_path, H5, CPU)
    with pytest.raises(ValueError, match="journal"):
        tracker.log(0, {"train/starting_update": 0})
    assert not (tmp_path / "telemetry.json").exists()


@pytest.mark.parametrize("first, second", [({}, H5), (H5, {})])
def test_resume_never_reuses_other_recipe_id(tmp_path, first, second):
    original = telemetry.Tracker(tmp_path, first, CPU)
    original.log(1, {"train/epoch": 1})
    original.finish(False)
    receipt = tmp_path / "telemetry.json"
    before = receipt.read_bytes()
    assert json.loads(before).get("recipe") == first.get("recipe")
    with pytest.raises(ValueError, match="recipe"):
        telemetry.Tracker(tmp_path, second, CPU).log(1, {"train/epoch": 1})
    assert receipt.read_bytes() == before


def test_h5_chart_boundaries_are_local_to_tracker(tmp_path, monkeypatch):
    from matplotlib.axes import Axes

    lines = []
    original = Axes.axvline

    def record(ax, x, **kwargs):
        lines.append(x)
        return original(ax, x, **kwargs)

    monkeypatch.setattr(Axes, "axvline", record)
    h5 = telemetry.Tracker(tmp_path / "h5", H5, CPU)
    legacy = telemetry.Tracker(tmp_path / "legacy", {}, CPU)
    for tracker, end, boundaries in ((h5, FINAL, [WARM, 216_883, 283_616]),
                                     (legacy, 700_665, [300_285, 433_745, 567_205])):
        lines.clear()
        tracker.log(1, {"train/loss": 6.9})
        tracker.log(end, {"train/loss": 4.5})
        tracker.finish(True)
        assert lines == boundaries
        assert (tracker.output / "progress.png").read_bytes().startswith(b"\x89PNG")


def test_recipe_only_defaults_to_h5_profile_batch(tmp_path, monkeypatch):
    assert telemetry._config({"recipe": "/private", "extra": "h5-b128"}) == {}
    upload = Mock(return_value={})
    monkeypatch.setattr(telemetry.wb.XProfCapture, "log_to_wandb", upload)
    tracker = telemetry.Tracker(tmp_path, {"recipe": H5["recipe"]}, CPU)
    steps = []
    receipt = tracker.profile("dense", steps.append)
    tracker.finish(True)
    assert steps == list(range(8))
    assert receipt["batch_per_rank"] == 32
    assert upload.call_args.kwargs["perf_tracker"].total_images == 8 * 32
