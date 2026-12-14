"""Synthetic H5 training journals, including a complete schedule and a replay."""

import json

import pytest

from tools import imagenet_summary42 as summary
from tpu.rank_checkpoint import state_digest


def _validation(step):
    dense = step <= 150_150
    k = 1369 if dense else 136
    return {"step": step, "val/images": 50_000, "val/batches": 1563, "val/seconds": 20.,
            "val/images_per_second": 2500., "val/correct": 40_000 if dense else 41_000,
            "val/correct5": 45_000, "val/top1_pct": 80. if dense else 82., "val/top5_pct": 90.,
            "val/ce": .8, "val/mean_k": k, "val/mean_capacity": 1369 if dense else 256,
            "val/fallback": 0 if dense else 2, "val/sparsity_pct": 100 * (1 - k / 1369),
            "val/disjoint_images": 49_201, "val/disjoint_top1_pct": (39_360 if dense else 40_360)*100/49_201,
            "val/disjoint_top5_pct": 44_280*100/49_201, "val/disjoint_ce": .8,
            "val/disjoint_sparsity_pct": 0. if dense else 100 * (1 - 135/1369)}


def _events(stop):
    yield {"step": 0, "train/starting_update": 0}
    yield _validation(0)
    start = 0
    for step in range(1, stop+1):
        save = step in (50, 1920, 216_883, 283_616) or not step % 1000 or not step % 10_010
        if not save and step not in (1, 10) and step % 100:
            continue
        grid = 0 if step <= 150_150 else 6 if step <= 216_883 else 18 if step <= 283_616 else 37
        count = (step-start)*128 - (113 if step % 10_010 == 0 else 0)
        speed = 100 if grid else 200
        row = {"step": step, "train/phase": f"grpo{grid}" if grid else "dense",
               "train/grid": grid, "train/window_images": count, "train/epoch": (step-1)//10_010+1,
               "train/keep": 140 if grid else 1369, "train/loss": .7,
               "train/images_per_second": speed, "timing/window_seconds": count/speed,
               "memory/headroom_pct": 18., **{f"memory/peak_gib_{i}": 20+i for i in range(4)}}
        if grid:
            row.update({"train/capacity": 256, "train/fallback": .02})
        yield row
        if step % 10_010 == 0:
            yield {"step": step, "timing/epoch_seconds": 9999.}  # Includes already-recorded work.
            yield _validation(step)
        if save:
            receipt = {"step": step, "checkpoint/seconds": 2.}
            if step in (150_150, 350_350):
                receipt["checkpoint/milestone"] = "warmup" if step == 150_150 else "final"
            yield receipt
        if step == 1920:
            yield {"step": step, "probe/images": 5000, "probe/fp32_top1_pct": 15., "probe/bf16_top1_pct": 15.,
                   "probe/fp32_ce": 4., "probe/bf16_ce": 4., "probe/top1_low_pp": -.5, "probe/top1_high_pp": .5}
        start = step


def _study(root, events, checkpoint=50):
    train = root / "train"
    (train / "recovery").mkdir(parents=True)
    (train / "config.json").write_text(json.dumps({**summary._CONFIG, "path": "never-publish"}))
    with (train / "history.ndjson").open("w") as stream:
        for event in events:
            stream.write(json.dumps(event) + "\n")
    milestones = {name: {"sha256": "a"*64} for step, name in ((150_150, "warmup"), (350_350, "final"))
                  if checkpoint >= step}
    pointer = dict(completed=checkpoint, slot=0, milestones=milestones)
    pointer["index_sha256"] = state_digest(pointer)
    (train / "recovery/latest.json").write_text(json.dumps(pointer))
    done = checkpoint == 350_350
    telemetry = dict(recipe="h5-b128", success=done, wandb_url="never-publish",
                     summary={"final/step": checkpoint, "final/success": done})
    if done:
        telemetry["summary"].update({"final/" + k: v for k, v in _validation(checkpoint).items() if k != "step"})
    (train / "telemetry.json").write_text(json.dumps(telemetry))
    if done:
        (root / "train.ok").write_text("2026-12-15T00:00:00+00:00\n")
    return train


def test_complete_schedule_and_disjoint_endpoints(tmp_path):
    _study(tmp_path, _events(350_350), 350_350)
    out = summary.summarize(tmp_path, strict=True)
    assert out["status"] == "complete" and all(out["checks"].values())
    assert out["training"]["images"] == 44_840_845
    assert out["training"]["valid_rollouts"] == 204_986_720
    assert out["grpo"]["images"] == 25_623_340 and out["grpo"]["mean_k"] == 140
    assert out["progress"]["checkpoints"] == 389 and out["progress"]["completed_epochs"] == 35
    assert len(out["validation"]) == 36 and out["validation"][-1]["disjoint_images"] == 49_201
    assert all(e["images"] == 1_281_167 and e["updates"] == 10_010 for e in out["epochs"])
    assert [s["images"] for s in out["phases"].values()] == [19_217_505, 8_541_146, 8_541_033, 8_541_161]
    assert [s["updates"] for s in out["phases"].values()] == [150_150, 66_733, 66_733, 66_734]
    assert out["phases"]["grpo6"]["sparsity_pct"] == pytest.approx(100 * (1 - 140/1369))
    assert out["phases"]["grpo37"]["fallback_pct"] == pytest.approx(2.)
    assert out["validation"][-1]["sparsity_pct"] == pytest.approx(100 * (1 - 136/1369))
    assert out["final_minus_dense"]["top1_pp"] == 2
    assert out["final_minus_dense"]["disjoint_top1_pp"] == pytest.approx(100_000 / 49_201)
    assert out["probe"]["passed"]
    assert out["cost"]["logged_seconds"] == pytest.approx(19_217_505/200 + 25_623_340/100 + 36*20 + 389*2)
    assert out["cost"]["elapsed_usd"] is None
    path = tmp_path / "train/telemetry.json"
    telemetry = json.loads(path.read_bytes())
    telemetry["summary"]["final/val/top1_pct"] = 99.
    path.write_text(json.dumps(telemetry))
    with pytest.raises(ValueError, match="telemetry"):
        summary.summarize(tmp_path, strict=True)
    (tmp_path / "train.ok").unlink()
    with pytest.raises(ValueError, match="launcher"):
        summary.summarize(tmp_path, strict=True)


def test_recovery_and_cost_keep_elapsed_work_without_recounting_images(tmp_path, capsys):
    events = list(_events(200))
    replacement = dict(events[-2], **{"train/images_per_second": 100, "timing/window_seconds": 64.,
                                      "train/loss": 1., "private": "never-publish"})
    events += [{"step": 50, "train/starting_update": 50}, replacement]
    train = _study(tmp_path, events)
    path = train / "history.ndjson"
    original = path.read_bytes() + b'{"step":2'
    path.write_bytes(original)
    summary.main([str(train), "--elapsed-seconds", "3600", "--usd-per-chip-hour", "2"])
    raw = capsys.readouterr().out
    assert "never-publish" not in raw and str(tmp_path) not in raw
    result = json.loads(raw)
    assert path.read_bytes() == original and not result["checks"]["journal_intact"]
    assert result["status"] == "partial" and result["final_minus_dense"] is None
    assert result["progress"]["committed_updates"] == 50 and result["progress"]["updates"] == 100
    assert result["progress"]["committed_images"] == 6400
    assert result["progress"]["restarts"] == 1 and result["progress"]["superseded_windows"] == 2
    assert result["training"]["images"] == 12_800
    assert result["training"]["loss"] == pytest.approx(.85)
    assert result["phases"]["dense"]["images_per_second"] == pytest.approx(12800/96)
    cost = result["cost"]
    assert cost["training_seconds"] == 96 and cost["superseded_seconds"] == pytest.approx(96)
    assert cost["logged_seconds"] == pytest.approx(96+96+20+2)
    assert cost["elapsed_chip_hours"] == 4 and cost["elapsed_usd"] == 8
    with pytest.raises(ValueError, match="Incomplete"):
        summary.summarize(train, strict=True)
    with pytest.raises(ValueError, match="Wall time"):
        summary.summarize(train, elapsed_seconds=10)


@pytest.mark.parametrize("key,value", [("train/grid", 6), ("train/epoch", 2),
                                       ("train/window_images", 12), ("train/loss", float("nan")),
                                       ("timing/window_seconds", 1.)])
def test_invalid_window(tmp_path, key, value):
    events = list(_events(100))
    events[-1][key] = value
    _study(tmp_path, events)
    with pytest.raises(ValueError):
        summary.summarize(tmp_path)


def test_incomplete_probe_and_bad_index(tmp_path):
    events = list(_events(1920))
    events[-1]["probe/top1_low_pp"] = -.501
    train = _study(tmp_path, events, 1920)
    out = summary.summarize(tmp_path)
    assert out["probe"]["passed"] is False and not out["checks"]["probe"]
    path = train / "recovery/latest.json"
    pointer = json.loads(path.read_bytes())
    pointer["completed"] = 1000
    path.write_text(json.dumps(pointer))
    with pytest.raises(ValueError, match="checksum"):
        summary.summarize(tmp_path)


def test_bad_sensitivity_count_or_wrong_recipe(tmp_path):
    events = list(_events(50))
    events[1]["val/disjoint_images"] = 50_000
    train = _study(tmp_path, events)
    with pytest.raises(ValueError, match="validation"):
        summary.summarize(tmp_path)
    (train / "config.json").write_text(json.dumps({"recipe": "reference"}))
    with pytest.raises(ValueError, match="recipe"):
        summary.summarize(tmp_path)


def test_reject_missing_window_and_arbitrary_rewind(tmp_path):
    events = list(_events(200))
    train = _study(tmp_path, events[:-2] + [events[-1]])
    with pytest.raises(ValueError, match="window"):
        summary.summarize(train)
    with (train / "history.ndjson").open("a") as f:
        f.write(json.dumps({"step": 100, "train/starting_update": 100}) + "\n")
    with pytest.raises(ValueError, match="recovery boundary"):
        summary.summarize(train)
