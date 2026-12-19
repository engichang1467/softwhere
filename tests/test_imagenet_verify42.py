"""Synthetic local receipts and mock SDK readbacks only."""

from hashlib import sha256
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tools import imagenet_verify42 as verify


BASE = "https://forge.coreweave.com/wandb/team/softwhere"
GROUP = "in1k-h5-abc1234"
PLANE = "plugins/profile/dir/hidden-machine.xplane.pb"
TRACE = "hidden-machine.pt.trace.json"
CFG = dict(verify._H5, code_sha256="a"*64, lr_selector=2e-5, grids=[6, 18, 37], device_pack=True)


def _encode(value):
    return json.dumps(value, sort_keys=True).encode()


def _write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def _run(phase, i):
    rid = f"{i:012x}"
    kind = "train" if phase == "train" else "profile"
    run = SimpleNamespace(id=rid, group=GROUP, url=f"{BASE}/runs/{rid}", job_type="imagenet-"+kind,
                          name="imagenet-train" if phase == "train" else "imagenet-profile-"+phase,
                          config=dict(CFG, phase=phase), state="finished", summary_metrics={}, data={}, artifacts=[])

    def file(name):
        raw = run.data[name]

        def download(root, replace):
            path = Path(root) / name
            _write(path, raw)
            return path.open()

        return SimpleNamespace(name=name, size=len(raw), download=download)

    run.file = file
    run.logged_artifacts = lambda: run.artifacts
    return run


def _artifact(run, kind, files, metadata=None):
    slug = ("xprof-" if kind == "xprof-profile" else "imagenet-") + run.id
    version = f"v{len(run.artifacts)}"
    entries = {n: SimpleNamespace(path=n, ref=None, size=len(b), digest=sha256(b).hexdigest()) for n, b in files.items()}

    def download(root, skip_cache):
        assert skip_cache
        for n, b in files.items():
            _write(Path(root) / n, b)

    def check(root):
        for n, e in entries.items():
            assert sha256((Path(root) / n).read_bytes()).hexdigest() == e.digest

    art = SimpleNamespace(type=kind, id=slug+version, url=f"{BASE}/artifacts/{kind}/{slug}/{version}",
                          name=f"{slug}:{version}", state="COMMITTED", metadata=metadata, files=files,
                          digest="d"*32, manifest=SimpleNamespace(entries=entries, digest=lambda: "d"*32),
                          size=sum(map(len, files.values())), verify=Mock(side_effect=check),
                          download=Mock(side_effect=download))
    run.artifacts.append(art)
    return art


def _media(run, key, name, raw):
    path = f"media/images/{key}_000.png"
    run.data[path] = run.data[name] = raw
    run.summary_metrics[key] = dict(path=path, sha256=sha256(raw).hexdigest())


def _profile(root, phase, run):
    folder = root / "profile" / "profiles" / f"{phase}-{run.id}"
    metrics = {"xprof/duty_cycle_pct": 80., "perf/mean_step_ms": 100., "perf/total_steps": 8.}
    run.summary_metrics.update(metrics)
    events = [dict(name=f"imagenet_{phase}#{i}", ph="X", ts=i, dur=.5) for i in range(3, 8)]
    run.data["xprof_summary.json"] = _encode(dict(run_name=f"imagenet-{phase}", summary=metrics))
    for key, name in verify._CHARTS.items():
        _media(run, key, name, b"synthetic "+name.encode())
    files = {PLANE: b"plane", TRACE: _encode(dict(traceEvents=events))}
    for name in ["xprof_summary.json", *verify._CHARTS.values()]:
        files[name] = run.data[name]
    art = _artifact(run, "xprof-profile", files)
    receipt = dict(run_id=run.id, wandb_url=run.url, wandb_mode="online", phase=phase, disposable=True,
                   batch_per_rank=32, rank=0, warmup_steps=3, active_steps=5, xprof=True,
                   pngs=list(verify._CHARTS.values()), artifact="xprof-"+run.id, artifact_url=art.url,
                   artifact_id=art.id, metrics=metrics)
    run.data["receipt.json"] = _encode(receipt)
    _write(folder/"receipt.json", run.data["receipt.json"])
    return folder


def _train(root, run, final):
    folder = root/"train"
    run.state = "finished" if final else "running"
    rows = [{"step": 0, "train/starting_update": 0}]
    ack = {}
    def window(step, count):
        phase = "dense" if step <= 150150 else "grpo6" if step <= 216883 else "grpo18" if step <= 283616 else "grpo37"
        rows.append({"step": step, "train/loss": 6.1, "train/images_per_second": 222., "train/phase": phase,
                     "train/window_images": count, "timing/window_seconds": count / 222., "memory/headroom_pct": 15.,
                     **{f"memory/peak_gib_{i}": 24.0 for i in range(4)}})

    previous = 0
    for epoch in range(36 if final else 2):
        step = epoch*10_010
        for save in sorted(s for s in verify._SAVES if previous < s <= step):
            window(save, (save - previous) * 128 - (113 if save == step else 0))
            rows.append({"step": save, "checkpoint/seconds": 2.})
            if save == 1920:
                rows.append({"step": 1920, "probe/images": 5000., "probe/fp32_ce": 6., "probe/bf16_ce": 6.,
                             "probe/fp32_top1_pct": 10., "probe/bf16_top1_pct": 10.,
                             "probe/top1_low_pp": -.5, "probe/top1_high_pp": 0.5})
            previous = save
        rows.append({"step": step, "val/images": 50_000, "val/disjoint_images": 49_201, "val/top1_pct": 20.,
                     "val/top5_pct": 40., "val/disjoint_top1_pct": 19., "val/disjoint_top5_pct": 39.})
        if epoch in (15, 35):
            name = "warmup" if epoch == 15 else "final"
            rows.append({"step": step, "checkpoint/milestone": name})
            raw = name.encode()
            meta = dict(step=step, sha256=sha256(raw).hexdigest(), temperature=1., logit_offset=3.)
            art = _artifact(run, "model", {name+".pt": raw}, meta)
            ack[name] = dict(meta, id=art.id, url=art.url)

    journal = b"".join(_encode(r)+b"\n" for r in rows)
    _write(folder/"history.ndjson", journal if final else journal+b'{"step":')
    run.events = [{"train/step": r["step"], **{k: v for k, v in r.items() if k != "step"}} for r in rows]
    run.scan_history = Mock(side_effect=lambda use_cache: iter(run.events))
    rec = dict(recipe="h5-b128", run_id=run.id, wandb_mode="online", wandb_url=run.url,
               confirmed_milestones=ack, success=True if final else None)
    if final:
        summary = {"final/step": 350_350, "final/success": True, "final/best_top1_pct": 20.}
        for r in rows:
            summary.update({"final/"+k: v for k, v in r.items() if k != "step"})
        rec["summary"] = summary
        run.summary_metrics.update(summary)
        _media(run, "charts/progress", "progress.png", b"progress")
        _write(folder/"progress.png", b"progress")
        run.data.update({"history.ndjson": journal, "telemetry.json": _encode(rec)})
    _write(folder/"telemetry.json", _encode(rec))


def _study(root, final=True):
    runs = {}
    for kind in ("profile", "train"):
        _write(root/kind/"config.json", _encode(dict(CFG, mode=kind)))
    for i, phase in enumerate((*verify._PHASES, "train")):
        run = runs[phase] = _run(phase, i+1)
        if phase == "train":
            _train(root, run, final)
        else:
            _profile(root, phase, run)
    lookup = {"team/softwhere/"+r.id: r for r in runs.values()}
    return runs, SimpleNamespace(run=Mock(side_effect=lookup.__getitem__))


def test_complete_readback_with_fallback_and_source_warning(tmp_path):
    runs, api = _study(tmp_path)
    run = runs["grpo18"]
    folder = next((tmp_path/"profile"/"profiles").glob("grpo18-*"))
    _write(tmp_path/"profile-warnings.json", _encode({folder.name: {"count": 1}}))
    run.data["config.yaml"] = _encode({k: {"value": v} for k, v in run.config.items()})
    run.data["wandb-summary.json"] = _encode(run.summary_metrics)
    run.config, run.summary_metrics = {}, {}
    result = verify.audit(tmp_path, api, final=True, project="team/softwhere", group=GROUP)
    assert result["complete"] and result["ok"], result
    assert result["runs"][2]["trace_status"] == "partial"
    assert result["runs"][2]["metrics"]["xprof/duty_cycle_pct"] == 80.
    assert all(r["charts_verified"] == 3 and r["recorded_steps"] == 5 for r in result["runs"][:4])
    training = result["runs"][-1]
    assert training["local_step"] == training["remote_step"] == 350_350
    assert training["latest_matched"]["probe"]["step"] == 1920
    assert training["latest_matched"]["train"]["images_per_second"] == 222.
    assert training["latest_matched"]["val"]["disjoint_images"] == 49_201
    assert not training["history_pending"]
    assert training["timed_checkpoints"] == 389 and not training["untimed_checkpoint_steps"]
    assert training["milestones"]["warmup"]["sha256"] == sha256(b"warmup").hexdigest()
    assert training["milestones"]["final"]["sha256"] == sha256(b"final").hexdigest()
    assert str(tmp_path) not in json.dumps(result) and "hidden-machine" not in json.dumps(result)
    for run in runs.values():
        for a in run.artifacts:
            a.download.assert_called_once()
            a.verify.assert_called_once()


def test_running_lag_and_partial_append(tmp_path):
    runs, api = _study(tmp_path, final=False)
    history = tmp_path/"train"/"history.ndjson"
    old = history.read_bytes()
    train = runs["train"]
    train.events = train.events[:2]
    report = verify.audit(tmp_path, api)
    assert report["ok"] and not report["complete"] and report["runs"][-1]["history_pending"]
    assert report["runs"][-1]["local_step"] == 10_010 and report["runs"][-1]["remote_step"] == 0
    assert history.read_bytes() == old
    assert set(report["runs"][-1]["latest_matched"]) == {"val"}
    assert verify.audit(tmp_path, api, final=True)["failed"] == ["train"]
    assert verify.audit(tmp_path, api, profiles_only=True)["ok"]
    train.events[1]["val/top1_pct"] = 99.
    assert verify.audit(tmp_path, api)["failed"] == ["train"]


@pytest.mark.parametrize("bad", ["state", "group", "id", "recipe", "sha", "file", "manifest", "ref", "trace",
                                 "metric", "chart", "alias", "receipt", "local", "missing"])
def test_profile_corruption(tmp_path, bad):
    runs, api = _study(tmp_path)
    run = runs["dense"]
    art, = run.artifacts
    folder = next((tmp_path/"profile"/"profiles").glob("dense-*"))
    if bad == "state":
        run.state = "running"
    elif bad == "group":
        run.group = "in1k-h5-wrong"
    elif bad == "id":
        run.id = "wrong"
    elif bad == "recipe":
        run.config["batch_per_rank"] = 16
    elif bad == "sha":
        art.files[PLANE] = b"other"
    elif bad == "file":
        del art.files[PLANE]
    elif bad == "manifest":
        art.digest = "f"*32
    elif bad == "ref":
        art.manifest.entries[PLANE].ref = "https://example.invalid/credential"
    elif bad == "trace":
        del art.manifest.entries[TRACE]
        art.size -= len(art.files.pop(TRACE))
    elif bad == "metric":
        run.summary_metrics["xprof/duty_cycle_pct"] = 1.
    elif bad == "chart":
        run.data[run.summary_metrics["xprof/dashboard"]["path"]] = b"changed"
    elif bad == "alias":
        art.url = art.url.replace("v0", "latest")
    elif bad == "receipt":
        run.data["receipt.json"] += b" "
    elif bad == "local":
        _write(folder/PLANE, b"changed")
    elif bad == "missing":
        (folder/"receipt.json").unlink()
    report = verify.audit(tmp_path, api, final=True, group=GROUP)
    assert report["failed"] == ["dense"] and not report["ok"]
    if bad in ("manifest", "ref", "alias"):
        art.download.assert_not_called()


@pytest.mark.parametrize("bad", ["weights", "id", "metadata", "local", "history", "summary", "progress", "pending"])
def test_final_requires_matching_training_files_and_both_artifacts(tmp_path, bad):
    runs, api = _study(tmp_path)
    run = runs["train"]
    art = run.artifacts[-1]
    if bad == "weights":
        art.files["final.pt"] = b"wrong"
        art.verify = Mock()
    elif bad == "id":
        art.id = "replaced"
    elif bad == "metadata":
        art.metadata["temperature"] = 0.3
    elif bad == "local":
        _write(tmp_path/"train"/"recovery"/"final.pt", b"wrong")
    elif bad == "history":
        run.data["history.ndjson"] += b" "
    elif bad == "summary":
        run.summary_metrics["final/step"] = 100
    elif bad == "progress":
        run.data["progress.png"] = b"changed"
    elif bad == "pending":
        run.state = "running"
    assert verify.audit(tmp_path, api, final=True)["failed"] == ["train"]


@pytest.mark.parametrize("bad", ["incomplete_scan", "missing_rank", "missing_probe", "headroom", "probe",
                                 "duration", "journal_step"])
def test_end_to_end_telemetry_omissions(tmp_path, bad):
    runs, api = _study(tmp_path)
    train = runs["train"]
    probe = next(i for i, row in enumerate(train.events) if "probe/images" in row)
    if bad == "incomplete_scan":
        del train.events[2]
    elif bad == "missing_rank":
        del train.events[2]["memory/peak_gib_3"]
    elif bad == "missing_probe":
        del train.events[probe]["probe/top1_low_pp"]
    else:
        rows = list(map(json.loads, train.data["history.ndjson"].splitlines()))
        i, field, value = {"headroom": (2, "memory/headroom_pct", 9.),
                           "probe": (probe, "probe/fp32_ce", 7.),
                           "duration": (2, "timing/window_seconds", .2),
                           "journal_step": (2, "train/window_images", 128)}[bad]
        rows[i][field] = train.events[i][field] = value
        train.data["history.ndjson"] = b"".join(_encode(r)+b"\n" for r in rows)
        _write(tmp_path/"train"/"history.ndjson", train.data["history.ndjson"])
    result = verify.audit(tmp_path, api, final=True)
    assert not result["complete"] and result["failed"] == ["train"]


def test_recovery_attestation_and_rollback(tmp_path):
    from tpu.rank_checkpoint import state_digest

    runs, api = _study(tmp_path)
    train = runs["train"]
    data = json.loads(train.data["telemetry.json"])
    index = {"completed": 350_350, "milestones": data["confirmed_milestones"]}
    path = tmp_path/"train"/"recovery"/"latest.json"
    index["index_sha256"] = state_digest(index)
    _write(path, _encode(index))
    train.events.insert(2, {"train/step": 5000, "train/loss": 99.})
    train.events.insert(3, {"train/step": 0, "train/starting_update": 0})
    result = verify.audit(tmp_path, api, final=True)
    assert result["ok"] and result["runs"][-1]["committed_step"] == 350_350
    index["completed"] -= 1
    _write(path, _encode(index))
    assert verify.audit(tmp_path, api)["runs"][-1]["error"] == "recovery_index"


def test_live_checkpoint_verifies_only_confirmed_weights(tmp_path):
    runs, api = _study(tmp_path)
    run = runs["train"]
    run.state = "running"
    receipt = json.loads(run.data["telemetry.json"])
    receipt["success"] = None
    del receipt["confirmed_milestones"]["final"]
    _write(tmp_path/"train"/"telemetry.json", _encode(receipt))
    audit = verify.audit(tmp_path, api)
    row = audit["runs"][-1]
    assert audit["ok"] and not audit["complete"]
    assert row["pending_milestones"] == ["final"] and set(row["milestones"]) == {"warmup"}
    run.artifacts[1].download.assert_not_called()
    assert not verify.audit(tmp_path, api, final=True)["ok"]


def test_matching_invalid_spans_and_hostile_link(tmp_path):
    runs, api = _study(tmp_path)
    run = runs["grpo6"]
    art = run.artifacts[0]
    art.verify = Mock()
    art.files[TRACE] = art.files[TRACE].replace(b"#7", b"#0")
    result = verify.audit(tmp_path, api)
    assert result["runs"][1]["error"] == "profile_spans"
    path = tmp_path/"train"/"telemetry.json"
    rec = json.loads(path.read_bytes())
    rec["wandb_url"] += "?credential=hidden"
    _write(path, _encode(rec))
    result = verify.audit(tmp_path, api)
    assert result["runs"][-1]["error"] == "invalid_run_link" and "credential" not in json.dumps(result)


def test_cli_private_output_and_redaction(tmp_path, capsys, monkeypatch):
    _, api = _study(tmp_path)
    monkeypatch.setitem(sys.modules, "wandb", SimpleNamespace(Api=lambda timeout: api))
    path = tmp_path/"audit.json"
    args = ["--root", str(tmp_path), "--final"]
    assert verify.main([*args, "--output", str(path)]) == 0
    assert path.stat().st_mode & 0o777 == 0o600 and json.loads(path.read_text())["complete"]
    assert verify.main([*args, "--output", str(path)]) == 2
    capsys.readouterr()

    def fail(name):
        print("private details", file=sys.stderr)
        raise RuntimeError("private details")

    api.run.side_effect = fail
    assert verify.main(args) == 1
    out = capsys.readouterr()
    assert not out.err and "private" not in out.out
    assert json.loads(out.out)["failed"] == [*verify._PHASES, "train"]


@pytest.mark.parametrize("restart", [True, False])
def test_readback_requires_measured_or_restored_checkpoints(tmp_path, restart):
    from tpu.rank_checkpoint import state_digest

    runs, api = _study(tmp_path)
    run = runs["train"]
    folder = tmp_path / "train"
    rows = list(map(json.loads, run.data["history.ndjson"].splitlines()))
    i = next(i for i, row in enumerate(rows) if "checkpoint/seconds" in row)
    assert rows[i]["step"] == 50
    receipt = json.loads(run.data["telemetry.json"])
    if restart:
        row = {"train/starting_update": 50, "checkpoint/restored_without_timing": 1}
        rows[i] = {"step": 50, **row}
        run.events[i] = {"train/step": 50, **row}
        for key, value in row.items():
            receipt["summary"]["final/" + key] = run.summary_metrics["final/" + key] = value
        run.data["telemetry.json"] = _encode(receipt)
        _write(folder / "telemetry.json", run.data["telemetry.json"])
    else:
        del rows[i], run.events[i]
    run.data["history.ndjson"] = b"".join(_encode(r) + b"\n" for r in rows)
    _write(folder / "history.ndjson", run.data["history.ndjson"])
    assert not verify.audit(tmp_path, api, final=True)["ok"]
    index = {"completed": 350_350, "milestones": receipt["confirmed_milestones"]}
    index["index_sha256"] = state_digest(index)
    _write(folder / "recovery" / "latest.json", _encode(index))
    audit = verify.audit(tmp_path, api, final=True)
    assert audit["ok"] is restart
    if restart:
        training = audit["runs"][-1]
        assert training["untimed_checkpoint_steps"] == [50] and training["timed_checkpoints"] == 388
