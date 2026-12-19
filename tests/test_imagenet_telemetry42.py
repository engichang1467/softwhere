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
    monkeypatch.setenv("WANDB_PROJECT", "softwhere")
    monkeypatch.setenv("WANDB_ENTITY", "team")
    monkeypatch.setenv("WANDB_GROUP", "trial")

    def lookup(path):
        entity, project, run_id = path.split("/")
        return SimpleNamespace(id=run_id, project=project, entity=entity,
                               url=f"https://wandb.ai/{entity}/{project}/runs/{run_id}",
                               group=telemetry.os.environ["WANDB_GROUP"], scan_history=Mock(return_value=[]))

    monkeypatch.setattr(telemetry.wb.wandb, "Api", lambda: SimpleNamespace(run=lookup))


def test_h5_milestone_retry_and_identity(tmp_path, monkeypatch):
    runs = []

    def open_run(**options):
        assert options["config"] == dict(H5, phase="train", hostname="four-chip-v6e")
        run = Mock(id=options["run_id"], options=options, summary={}, settings=SimpleNamespace(mode="online"),
                   url="https://wandb.ai/team/softwhere/runs/" + options["run_id"])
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
    assert runs[-1].options["resume"] == "must"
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


@pytest.mark.parametrize("change", ["WANDB_PROJECT", "WANDB_ENTITY", "WANDB_GROUP", "url", "mode", "metric"])
def test_h5_refuses_online_identity_drift_without_rewriting_receipt(tmp_path, monkeypatch, change):
    calls = []

    def open_run(**opts):
        run = Mock(id=opts["run_id"], summary={}, settings=SimpleNamespace(mode="online"),
                   url="https://wandb.ai/initial/initial/runs/" + opts["run_id"])
        if calls and change == "url":
            run.url = "https://other.invalid/runs/" + run.id
        if calls and change == "metric":
            run.define_metric.side_effect = RuntimeError("identity setup failed")
        calls.append(run)
        return run

    for key in ("WANDB_PROJECT", "WANDB_ENTITY", "WANDB_GROUP"):
        monkeypatch.setenv(key, "initial")
    monkeypatch.setenv("WANDB_MODE", "online")
    monkeypatch.setattr(telemetry.wb, "init_wandb_run", open_run)
    first = telemetry.Tracker(tmp_path, H5, CPU)
    first.log(0, {"train/starting_update": 0})
    first.finish(False)
    path = tmp_path / "telemetry.json"
    snapshot = path.read_bytes()
    if change.startswith("WANDB"):
        monkeypatch.setenv(change, "other")
    elif change == "mode":
        monkeypatch.setenv("WANDB_MODE", "disabled")
    retry = telemetry.Tracker(tmp_path, H5, CPU)
    with pytest.raises((RuntimeError, ValueError), match="identity"):
        retry.log(0, {"train/starting_update": 0})
    retry.finish(False)
    if change in {"url", "metric"}:
        calls[-1].finish.assert_called_once_with(exit_code=1)
    else:
        assert len(calls) == 1
    assert path.read_bytes() == snapshot


def test_reconcile_upload_gap_replays_only_the_committed_suffix(monkeypatch):
    from tools.verify_imagenet41 import Mismatch

    run = SimpleNamespace(id="abcd12345678", url="https://wandb.ai/team/softwhere/runs/abcd12345678")
    prior = {"run_id": run.id, "wandb_url": run.url}
    remote = SimpleNamespace(id=run.id, url=run.url, project="softwhere", group="trial", entity="team",
                             scan_history=Mock())
    api = Mock()
    api.run.return_value = remote
    monkeypatch.setattr(telemetry.wb.wandb, "Api", lambda: api)
    scope = dict(project="softwhere", group="trial", entity="team")
    journal = {s: {"step": s, "train/loss": 1., "train/window_images": 6400} for s in (50, 100, 150, 200)}
    saved = [{"train/step": s, "train/loss": 1., "train/window_images": 6400} for s in journal]
    remote.scan_history.return_value = saved
    assert telemetry._resume_prefix(prior, journal, 150, scope) == ("team", [])
    remote.scan_history.assert_called_once_with(use_cache=False)
    del saved[1]["train/window_images"]
    _, pending = telemetry._resume_prefix(prior, journal, 150, scope)
    assert pending == [
        {"train/step": s, "train/loss": 1., "train/window_images": 6400} for s in (100, 150)]
    saved[2]["train/loss"] = 9.
    with pytest.raises(Mismatch, match="conflicting_resume_history"):
        telemetry._resume_prefix(prior, journal, 150, scope)
    remote.group = "other"
    with pytest.raises(ValueError, match="identity"):
        telemetry._resume_prefix(prior, journal, 150, scope)


def test_scope_resolves_dotenv_before_opening_run(tmp_path, monkeypatch):
    monkeypatch.setenv("WANDB_MODE", "online")
    seen = []

    def load(*args):
        monkeypatch.setenv("WANDB_PROJECT", "from-file")
        seen.append(1)

    monkeypatch.setattr(telemetry.wb, "load_dotenv_files", load)
    monkeypatch.setattr(telemetry.wb, "init_wandb_run", lambda **kw: Mock(
        id=kw["run_id"], summary={}, settings=SimpleNamespace(mode="online"),
        url="https://example.invalid/runs/" + kw["run_id"]))
    tracker = telemetry.Tracker(tmp_path, H5, CPU)
    tracker.log(0, {"train/starting_update": 0})
    tracker.finish(False)
    assert seen
    assert json.loads((tmp_path / "telemetry.json").read_bytes())["wandb_scope"]["project"] == "from-file"


@pytest.mark.parametrize("conflict", ["group", "value", "receipt"])
def test_remote_conflict_rejected_before_any_wandb_write(tmp_path, monkeypatch, conflict):
    from tools.verify_imagenet41 import Mismatch

    monkeypatch.setenv("WANDB_MODE", "online")
    run_id = "0123456789ab"
    url = f"https://wandb.ai/team/softwhere/runs/{run_id}"
    path = tmp_path / "telemetry.json"
    prior = dict(run_id=run_id, recipe="h5-b128", wandb_mode="online",
                 wandb_url=url + ("f" if conflict == "receipt" else ""))
    path.write_text(json.dumps(prior))
    history = tmp_path / "history.ndjson"
    history.write_text(json.dumps({"step": 50, "train/window_images": 6400, "train/loss": 1.}) + "\n")
    before = path.read_bytes(), history.read_bytes()
    remote = SimpleNamespace(id=run_id, project="softwhere", entity="team", url=url,
                             group="other" if conflict == "group" else "trial",
                             scan_history=Mock(return_value=[{"train/step": 50, "train/loss": 9.}]))
    api = Mock()
    api.run.return_value = remote
    monkeypatch.setattr(telemetry.wb.wandb, "Api", lambda: api)
    tracker = telemetry.Tracker(tmp_path, H5, CPU)
    with pytest.raises((ValueError, Mismatch), match="identity|conflicting_resume_history"):
        tracker.log(50, {"train/starting_update": 50})
    tracker.finish(False)
    telemetry.wb.init_wandb_run.assert_not_called()
    if conflict == "receipt":
        api.run.assert_not_called()
    assert (path.read_bytes(), history.read_bytes()) == before
