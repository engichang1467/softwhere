"""Synthetic launcher receipts and offline W&B readback for PR56."""

import json

import pytest

from lookwhere import dense_credit_readback as rb
from lookwhere.dense_credit_protocol import WEIGHT
from test_dense_credit_readback import Artifact, confirm, job, sha, write


def _seal(root, done):
    path = root / "complete.json"
    write(path, done)
    (root.parent / "confirmed.sha256").write_text(f"{sha(path.read_bytes())}  {path}\n")


def _job(tmp_path, monkeypatch, arm="smoke", seed=42, study="pr56"):
    root, run, arts, _ = job(tmp_path / f"{study}-{arm}{seed}", monkeypatch, seed, arm)
    done = json.loads((root / "complete.json").read_bytes())
    cfg, metrics = done["config"], done["metrics"]
    cfg.update(study=study)
    if study == "pr56":
        cfg.update(cadence=WEIGHT.period(arm), backend="tpu", batch=32, loader="ray-cached",
                   resolution=518, grid=37, maps=4, patch_budget=72, distance=2, inference_batch=1)
        steps = cfg["steps"]
        history, logs = {}, []
        for stage, prefix in (("targets", "target_rank0"), ("train", "fit")):
            if cfg["role"] not in ("smoke", stage):
                continue
            if stage == "targets":
                values = dict(local_active=3, local_flips=1)
                metrics.update({"full/attempts": 32 * steps, "prep/wall_s": steps,
                                "primary/attempts": 64 if steps == 10 else 2272})
            else:
                active = 0 if arm == "control" else 12
                mass = active if arm in ("control", "exchange1", "replay1") else 4
                values = dict(task_ce=1., pair_loss=mass / 12, active=active, pixels=300,
                              step_matches=32, grad_norm=1., weight_displacement=.004,
                              weight_accepted=12, weight_flips=4, weight_mass=mass, weight_raw=active / 12)
                metrics.update({"train/active": active * steps, "train/updates": steps, "train/wall_s": steps,
                                "train/exposures": steps * 32, "eval/images": 8 if steps == 10 else 2019})
                if cfg["role"] == "train":
                    metrics.update({"eval/scenes": 2010, "eval/crowded_images": 810, "eval/crowded_targets": 8489,
                                    "eval/small_images": 1356, "eval/small_targets": 10615})
            history[stage] = [dict(index=i, seconds=.8, wait=.1, unix=1000 + len(logs) + i, **values)
                              for i in range(steps)]
            logs.extend({f"{prefix}/{k}": v for k, v in r.items()} for r in history[stage])
        run.scan_history = lambda: iter(logs)
        write(root / "history.json", history)
        sample = dict(hbm_pct=[1]*4, tensorcore_pct=[2]*4, duty_pct=[3]*4)
        (root / "monitor.jsonl").write_text("".join(
            json.dumps(dict(sample, unix=1000 + i)) + "\n" for i in range(len(logs))))
        root.with_suffix(".status").write_text("0\n")
    run.config.update(cfg)
    run.summary.update(metrics)
    write(root / "config.json", cfg)
    write(root / "metrics.json", dict(config=cfg, metrics=metrics))
    data = {name: (root / name).read_bytes() for name in arts[0].files}
    arts[0] = Artifact(f"{study}-evidence", done["artifacts"][0], data)
    for key in ("history", "metrics"):
        done[key + "_sha256"] = sha(data[key + ".json"])
    if study == "pr56":
        _seal(root, done)
    else:
        write(root / "complete.json", done)
    return root, run, done


@pytest.mark.parametrize("arm", WEIGHT.cells)
def test_weight_receipt(tmp_path, monkeypatch, arm):
    root, _, _ = _job(tmp_path, monkeypatch, arm, seed=43)
    receipt = rb.verify(root, tmp_path / "downloads")
    assert receipt["history_rows"] == (20 if arm == "smoke" else 568)
    assert set(receipt["artifacts"]) == {"pr56-evidence", "xprof-profile"}
    assert "monitor.jsonl" not in json.dumps(receipt) and str(root) not in json.dumps(receipt)


def test_live_readback_keeps_legacy_scope(tmp_path, monkeypatch):
    root, _, _ = _job(tmp_path, monkeypatch, "live_exchange", study="pr55")
    confirm(root)
    assert rb.verify(root, tmp_path / "downloads")["history_rows"] == 568


@pytest.mark.parametrize("key,value", [
    ("steps", 71), ("steps", 568.), ("cadence", 8), ("cadence", True), ("batch", 8),
    ("world_size", 4.), ("patch_budget", 64), ("distance", 1), ("role", "targets"),
])
def test_wrong_scope(tmp_path, monkeypatch, key, value):
    root, _, done = _job(tmp_path, monkeypatch, "uniform_exchange")
    done["config"][key] = value
    write(root / "config.json", done["config"])
    write(root / "metrics.json", dict(config=done["config"], metrics=done["metrics"]))
    done["metrics_sha256"] = sha((root / "metrics.json").read_bytes())
    _seal(root, done)
    with pytest.raises(rb.ReadbackError, match="scope|configuration"):
        rb._local(root)


@pytest.mark.parametrize("case", [
    "neither", "missing_status", "failed", "missing_seal", "stale", "no_hash", "wrong_group",
    "no_monitor", "empty", "link", "invalid", "stale_polls", "changed",
])
def test_unconfirmed_or_changed(tmp_path, monkeypatch, case):
    root, run, done = _job(tmp_path, monkeypatch)
    status, seal = root.with_suffix(".status"), root.parent / "confirmed.sha256"
    monitor = root / "monitor.jsonl"
    if case in ("neither", "missing_status"):
        status.unlink()
    if case in ("neither", "missing_seal"):
        seal.unlink()
    if case == "failed":
        status.write_text("15\n")
    elif case == "stale":
        seal.write_text("0"*64 + "  " + str(root / "complete.json"))
    elif case == "no_hash":
        del done["history_sha256"]
        _seal(root, done)
    elif case == "wrong_group":
        run.group = "different"
    elif case == "no_monitor":
        monitor.unlink()
    elif case == "empty":
        monitor.write_bytes(b"")
    elif case == "link":
        monitor.rename(root / "other")
        monitor.symlink_to(root / "other")
    elif case == "invalid":
        write(monitor, {"unix": 1000, "duty_pct": [0]*3})
    elif case == "stale_polls":
        sample = json.loads(monitor.read_text().splitlines()[0])
        write(monitor, dict(sample, unix=1))
    elif case == "changed":
        logs = list(run.scan_history())

        def scan():
            monitor.write_text(monitor.read_text().replace("[1, 1, 1, 1]", "[2, 2, 2, 2]"))
            return iter(logs)

        run.scan_history = scan
    with pytest.raises(rb.ReadbackError, match="monitor changed" if case == "changed" else None):
        rb.verify(root, tmp_path / "downloads")


@pytest.mark.parametrize("case", ["order", "extra", "missing", "fields", "index", "stage", "length"])
def test_history_scope(tmp_path, monkeypatch, case):
    root, run, done = _job(tmp_path, monkeypatch)
    if case in ("order", "extra", "missing"):
        rows = list(run.scan_history())
        if case == "order":
            rows = rows[10:] + rows[:10]
        elif case == "extra":
            rows.append(rows[0])
        else:
            rows.pop()
        run.scan_history = lambda: iter(rows)
        with pytest.raises(rb.ReadbackError, match="history"):
            rb.verify(root, tmp_path / "downloads")
        return
    history = json.loads((root / "history.json").read_bytes())
    if case == "fields":
        del history["train"][0]["weight_flips"]
    elif case == "index":
        history["targets"][0]["index"] = False
    elif case == "stage":
        del history["targets"]
    else:
        history["train"].pop()
    write(root / "history.json", history)
    done["history_sha256"] = sha((root / "history.json").read_bytes())
    _seal(root, done)
    with pytest.raises(rb.ReadbackError, match="history"):
        rb._local(root)


@pytest.mark.parametrize("field,value", [
    ("active", 4), ("weight_accepted", 33), ("weight_flips", 13), ("weight_mass", 12),
])
def test_smoke_uses_flip_replay_on_every_update(tmp_path, monkeypatch, field, value):
    root, _, done = _job(tmp_path, monkeypatch)
    history = json.loads((root / "history.json").read_bytes())
    history["train"][9][field] = value
    with pytest.raises(rb.ReadbackError, match="weight cohort"):
        rb._weight_scope(done["config"], done["metrics"], history)


@pytest.mark.parametrize("field", ["primary/attempts", "full/attempts", "train/exposures", "eval/images"])
def test_wrong_exposure(tmp_path, monkeypatch, field):
    root, _, done = _job(tmp_path, monkeypatch)
    history = json.loads((root / "history.json").read_bytes())
    done["metrics"][field] += 1
    with pytest.raises(rb.ReadbackError, match="exposure"):
        rb._weight_scope(done["config"], done["metrics"], history)


def test_pr56_group_cannot_accept_frozen_legacy_job(tmp_path, monkeypatch):
    root, _, _, _ = job(tmp_path / "pr56-control42", monkeypatch, arm="control")
    with pytest.raises(rb.ReadbackError, match="PR56 group"):
        rb.verify(root, tmp_path / "downloads")


def test_full_calibration_scope(tmp_path, monkeypatch):
    root, _, done = _job(tmp_path, monkeypatch, arm="flip_replay")
    history = json.loads((root / "history.json").read_bytes())
    done["metrics"]["eval/crowded_targets"] -= 1
    with pytest.raises(rb.ReadbackError, match="exposure"):
        rb._weight_scope(done["config"], done["metrics"], history)
