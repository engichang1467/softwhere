"""H5 integration checks for the existing four-rank training entry point."""
import json
import os
import subprocess
from types import SimpleNamespace

import pytest
import torch

from lookwhere import imagenet_perf_log as perf, imagenet_train as it


def test_h5_identity_and_transport(tmp_path, monkeypatch):
    manifest = dict(revision=it.REVISION, source_sha256=it.SOURCE, splits={
        "train": {"sha256": "fed3dbff016200c4d6a9a1f76469dfc90ea44322b8bb12136f9902a61738a245"},
        "val": {"sha256": "d17756897a44bca8034bd6ddac3e03243698cfd5a187841683206a979bb3582e"}})
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    base = it.config(tmp_path, "train")
    cfg = it.config(tmp_path, "train", h5=True)
    assert base["batch_per_rank"] == 16 and base["input_dtype"] == "fp32"
    assert cfg["code_sha256"] != base["code_sha256"]
    assert (cfg["recipe"], cfg["global_batch"], cfg["lr_extractor"]) == ("h5-b128", 128, 1e-4)
    image = torch.tensor([1.003])
    source = [(image, 1, 0)]
    assert it.Padded(source)[0][0] is image
    batch = it.Padded(source, bf16=True)[0]
    assert batch[0].dtype == torch.bfloat16
    monkeypatch.setattr(it, "update", lambda model, opts, images, *a, **kw: (images, kw))
    widened, kwargs = it._batch_stats(None, None, tuple(map(torch.as_tensor, batch)),
                                       SimpleNamespace(device="cpu"), 0, True)
    assert torch.equal(widened, image.bfloat16().float())
    assert widened.dtype == torch.float32 and kwargs == {"h5": True}


def test_h5_checkpoints_and_tails():
    plan = it.workload(32)
    assert it._starts(plan) == [0, 150150, 216883, 283616]
    for i in [50, 1000, 1920, 10010, 150150, 216883, 283616, 350350]:
        assert it._checkpoint_due(i, plan, True)
    assert not it._checkpoint_due(1921, plan, True)
    assert not it._checkpoint_due(1920, it.PLAN, False)
    for rank in range(4):
        ctx = SimpleNamespace(rank=rank)
        mask = torch.arange(32) < (15 if rank == 0 else 0)
        batch = None, torch.zeros(32, dtype=torch.long), None, mask
        assert it._next_batch(iter([batch]), ctx, plan, 10009) is batch
        mask[-1] = True
        with pytest.raises(ValueError, match="mask"):
            it._next_batch(iter([batch]), ctx, plan, 10009)


def test_window_flush_and_invalid():
    window = it.Window(3)
    for v in (1., 2., 3., 4.):
        window.add({"loss": torch.tensor(v)})
    assert len(window.pending) == 1
    assert window.flush() == window.flush() == {"loss": 10.}
    with pytest.raises(ValueError, match="Metrics changed"):
        window.add({"extra": torch.tensor(0.)})
    window.add({"loss": torch.tensor(float("nan"))})
    with pytest.raises(FloatingPointError):
        window.flush()


def test_peak_checks_all_ranks(monkeypatch):
    peaks = [21., 29., 20., 19.]
    monkeypatch.setattr(perf, "_ranks", lambda *a: {"peak_gib": peaks, "capacity_gib": [32.] * 4})
    assert it._headroom(None)["memory/headroom_pct"] == pytest.approx(9.375)
    peaks[-1] = None
    with pytest.raises(RuntimeError, match="HBM"):
        it._headroom(None)


@pytest.mark.parametrize("bad", [dict(images=4999), dict(fp32_top1_pct=1.), dict(fp32_ce=6.8),
                                 dict(top1_low_pp=-.501), dict(bf16_ce=float("nan"))])
def test_stability_check_fails_closed(bad):
    metrics = dict(images=5000, fp32_top1_pct=2., fp32_ce=6.5, top1_low_pp=-.5, bf16_ce=6.51)
    it._safety(metrics)
    with pytest.raises(RuntimeError, match="stability"):
        it._safety({**metrics, **bad})


def test_resume_at_probe_cannot_skip_failure(monkeypatch, tmp_path):
    ctx = SimpleNamespace(is_main=True, device=torch.device("cpu"))
    data = SimpleNamespace(batch_sampler=SimpleNamespace(source=SimpleNamespace(root=tmp_path)))
    monkeypatch.setattr(it, "validation_overlap", lambda _: torch.ones(799))
    monkeypatch.setattr(it, "restore", lambda *args: it.GATE)
    monkeypatch.setattr(it, "_verify_history", lambda *args: None)
    def refuse(*args):
        raise RuntimeError("gate stopped fit")
    monkeypatch.setattr(it, "_gate", refuse)
    tracker = SimpleNamespace(log=lambda *a: None)
    with pytest.raises(RuntimeError, match="gate stopped fit"):
        it.train_fit(None, None, data, data, ctx, tracker, tmp_path, dict(recipe=it.H5, batch_per_rank=32))
    tracker.log = refuse
    with pytest.raises(RuntimeError, match="one rank"):
        it._log(tracker, ctx, 5, {})


@pytest.mark.parametrize(("recipe", "group"), [
    ("reference", "in1k-h5-launch"), ("h5-b128", "in1k-38f1e79b"), ("unrecognized", "in1k-h5-launch")])
def test_h5_launcher_group_guard(recipe, group):
    env = dict(os.environ, IMAGENET_RECIPE=recipe, WANDB_GROUP=group, IMAGENET_PACK=".", DINO_WEIGHTS=".")
    run = subprocess.run(["bash", "tpu/run_imagenet_study.sh", "train"], env=env, cwd=it.ROOT)
    assert run.returncode == 2


def test_resume_checks_wandb_identity_and_training_coverage(tmp_path):
    ctx = SimpleNamespace(is_main=True)
    with pytest.raises(RuntimeError, match="telemetry"):
        it._verify_history(tmp_path, 1000, ctx)
    receipt = tmp_path / "telemetry.json"
    receipt.write_text(json.dumps(dict(recipe=it.H5, run_id="123456abcdef", wandb_mode="online",
                                       wandb_url="https://wandb.example/run/123456abcdef")))
    journal = tmp_path / "history.ndjson"
    journal.write_text(json.dumps({"step": 1000, "train/window_images": 12800}) + "\n")
    it._verify_history(tmp_path, 1000, ctx)
    with pytest.raises(RuntimeError, match="cover"):
        it._verify_history(tmp_path, 2000, ctx)
    receipt.write_text("{}")
    with pytest.raises(RuntimeError, match="identity"):
        it._verify_history(tmp_path, 1000, ctx)


@pytest.mark.parametrize("timed", [True, False])
def test_resume_after_pointer_commit_before_timing(monkeypatch, tmp_path, timed):
    ctx = SimpleNamespace(is_main=True, device=torch.device("cpu"))
    data = SimpleNamespace(batch_sampler=SimpleNamespace(source=SimpleNamespace(root=tmp_path)))
    (tmp_path / "telemetry.json").write_text(json.dumps(dict(
        recipe=it.H5, run_id="123456abcdef", wandb_mode="online",
        wandb_url="https://wandb.example/runs/123456abcdef")))
    window = {"step": it.GATE, "train/window_images": 2560}
    if timed:
        window["checkpoint/seconds"] = 3.
    (tmp_path / "history.ndjson").write_text(json.dumps(window) + "\n")
    monkeypatch.setattr(it, "validation_overlap", lambda _: torch.ones(799))
    monkeypatch.setattr(it, "restore", lambda *args: it.GATE)

    def stop(*args):
        raise RuntimeError("stop at probe")

    monkeypatch.setattr(it, "_gate", stop)
    events = []
    tracker = SimpleNamespace(log=lambda step, row: events.append((step, row)))
    with pytest.raises(RuntimeError, match="stop at probe"):
        it.train_fit(None, None, data, data, ctx, tracker, tmp_path, dict(recipe=it.H5, batch_per_rank=32))
    assert events == [(it.GATE, {"train/starting_update": it.GATE, **(
        {} if timed else {"checkpoint/restored_without_timing": 1})})]


def test_final_upload_failure_reaches_all_four_ranks(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    from unittest.mock import Mock

    parts = []
    barrier = Barrier(4, timeout=10)

    def reduce(status):
        parts.append(status)
        barrier.wait()
        return torch.stack(parts).sum(0)

    monkeypatch.setattr(it, "all_reduce_sum", reduce)
    local = OSError("owner upload failed")

    def finish(rank):
        ctx = SimpleNamespace(is_main=rank == 0, enabled=True, device=torch.device("cpu"))
        tracker = it.Tracker(tmp_path, {}, ctx, enabled=False)
        if ctx.is_main:
            tracker.run = Mock()
            tracker.run.finish.side_effect = local
        with pytest.raises(RuntimeError, match="one rank") as err:
            with it._finish_training(tracker, ctx):
                pass
        assert err.value.__cause__ is (local if ctx.is_main else None)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(finish, range(4)))


def test_cleanup_does_not_mask_training_error():
    from unittest.mock import Mock

    tracker = Mock()
    tracker.finish.side_effect = OSError("bad upload")
    with pytest.raises(RuntimeError, match="data failed"):
        with it._finish_training(tracker, None):
            raise RuntimeError("data failed")
    tracker.finish.assert_called_once_with(False)
