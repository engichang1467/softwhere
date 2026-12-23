"""Read back one finished K72 training or decision W&B run. No publishing or accelerator imports.

Call verify(root, destination) in a fresh reporting process. Downloads go in a
new private directory per attempt. Only whitelisted public receipt fields leave
this module. Step metrics are checked against unsampled history when steps are recorded.
"""

import hashlib
import json
import math
import os
from pathlib import Path
import re
from tempfile import mkdtemp

from .dense_credit_protocol import RETENTION, STUDIES, WEIGHT


_EVIDENCE = ("metrics.json", "config.json", "profiles.json", "history.json")
_RUN = re.compile(r"https://(?:wandb\.ai|forge\.coreweave\.com/wandb)/"
                  r"([A-Za-z0-9_-]+)/softwhere/runs/([a-zA-Z0-9_-]+)")


class ReadbackError(ValueError):
    """A missing or mismatched receipt. Messages never contain remote payloads."""


def _require(ok, message):
    if not ok:
        raise ReadbackError(message)


def _sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _digest(value):
    # Same encoding as dense_audit.digest, without pulling in dense_data/torch.
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def _file(root, path):
    _require(path.is_file() and not path.is_symlink() and path.stat().st_size > 0
             and path.resolve().is_relative_to(root.resolve()), "Invalid or missing receipt file")
    return path


def _json(root, name):
    return json.loads(_file(root, root / name).read_bytes())


def _weight_scope(cfg, metrics, history):
    role, arm = cfg["role"], cfg["arm"]
    steps = 10 if role == "smoke" else 568
    scope = dict(world_size=4, steps=steps, cadence=WEIGHT.period(arm), batch=32,
                 backend="tpu", loader="ray-cached", patch_budget=72, maps=4, distance=2,
                 grid=37, resolution=518, inference_batch=1)
    _require(all(type(cfg.get(k)) is type(v) and cfg[k] == v for k, v in scope.items()),
             "Invalid PR56 scope")
    stages = {"targets", "train"} if role == "smoke" else {role}
    _require(isinstance(history, dict) and set(history) == stages, "Wrong PR56 history stages")
    fields = {
        "targets": {"local_active", "local_flips"},
        "train": {"task_ce", "pair_loss", "active", "pixels", "step_matches", "grad_norm",
                  "weight_accepted", "weight_flips", "weight_mass", "weight_raw", "weight_displacement"},
    }
    for stage, rows in history.items():
        keys = fields[stage] | {"index", "unix", "seconds", "wait"}
        _require(isinstance(rows, list) and len(rows) == steps and all(
            isinstance(row, dict) and set(row) == keys and type(row["index"]) is int and row["index"] == i
            and all(type(v) in (int, float) and math.isfinite(v) for v in row.values())
            for i, row in enumerate(rows)), "Invalid PR56 history")
    counts = {}
    if "targets" in stages:
        counts.update({"full/attempts": 32 * steps, "primary/attempts": 32 * ((steps + 7) // 8)})
        _require(all(type(r["local_flips"]) is type(r["local_active"]) is int
                     and 0 <= r["local_flips"] <= r["local_active"] <= 8 for r in history["targets"]),
                 "Invalid PR56 local target counts")
    if "train" in stages:
        for row in history["train"]:
            n, d = row["weight_accepted"], row["weight_flips"]
            active = 0 if arm == "control" else n
            # Smoke fits flip_replay while retaining role=smoke and cadence=0.
            mass = active if arm in ("control", "exchange1", "replay1") else d
            _require(type(n) is type(d) is type(row["active"]) is int and 0 <= d <= n <= 32
                     and row["active"] == active and row["weight_mass"] == mass
                     and (mass > 0 or row["pair_loss"] == 0), "Invalid PR56 weight cohort")
        counts.update({"train/updates": steps, "train/exposures": 32 * steps,
                       "train/active": sum(r["active"] for r in history["train"]),
                       "eval/images": 8 if role == "smoke" else 2019})
    if role == "train":
        counts.update({"eval/scenes": 2010, "eval/crowded_images": 810, "eval/crowded_targets": 8489,
                       "eval/small_images": 1356, "eval/small_targets": 10615})
    _require(all(type(metrics.get(k)) is int and metrics[k] == v for k, v in counts.items()),
             "Wrong PR56 exposure")


def _local(root):
    done = _json(root, "complete.json")
    cfg, metrics = done["config"], done["metrics"]
    seed, arm, role = cfg["seed"], cfg["arm"], cfg["role"]
    from .dense_tile_contract import TILE
    study = next((p for p in (*STUDIES, TILE) if p.series == cfg.get("study", "pr54")), None)
    expected_role = arm if arm in ("targets", "smoke") else ("score" if study == TILE else "train")
    _require(type(seed) is int and seed in (42, 43) and study is not None and arm in study.cells
             and role == expected_role
             and cfg["world_size"] == 4 and re.fullmatch("[0-9a-f]{40}", cfg["commit"]),
             "Invalid credit configuration")
    # A missing --weight-study otherwise selects PR54 for shared arm names.
    if root.parent.name.startswith("pr58-"):
        _require(study == TILE, "Wrong study for tile group")
    if root.parent.name.startswith("pr57-"):
        _require(study == RETENTION, "Wrong study for PR57 group")
    if root.parent.name.startswith("pr56-"):
        _require(study == WEIGHT, "Wrong study for PR56 group")
    match = _RUN.fullmatch(done["url"])
    _require(match and match[2] == done["run_id"], "Invalid W&B identity")
    _require(isinstance(metrics, dict) and metrics and all(
        k and (type(v) in (bool, int, str) or type(v) is float and math.isfinite(v))
        for k, v in metrics.items()), "Invalid summary metrics")
    # A PR55 run can share its arm name with PR54. Require the right
    # protocol and both launcher files even if W&B finished before teardown.
    live = cfg.get("study") == "pr55"
    if live or root.parent.name.startswith("pr55-"):
        _require(live and root.parent.name == f"pr55-{arm}{seed}", "Wrong PR55 group")
        _require(arm not in ("exchange1", "replay1"), "Wrong PR55 arm")
        _file(root.parent, root.with_suffix(".status"))
        _file(root.parent, root.parent / "confirmed.sha256")
    files = {name: _file(root, root / name) for name in _EVIDENCE}
    _require(_digest(_json(root, "config.json")) == _digest(cfg), "Local config mismatch")
    stored = _json(root, "metrics.json")
    _require(_digest(stored) in (_digest(metrics), _digest(dict(config=cfg, metrics=metrics))),
             "Local metrics mismatch")
    if study in (WEIGHT, RETENTION, TILE) or "history_sha256" in done:
        _require(done.get("history_sha256") == _sha(files["history.json"]), "Invalid history checksum")
    names = [f"credit-{seed}-{arm}-{match[2]}", f"xprof-{match[2]}"]
    _require(done.get("artifacts", names) == names, "Wrong recorded artifact names")
    # The shell finalizes its receipt only after both torchrun and Ray exit.
    status = root.with_suffix(".status")
    seal = root.parent / "confirmed.sha256"
    if study in (WEIGHT, RETENTION, TILE) or status.exists() or seal.exists():
        fields = _file(root.parent, seal).read_text().strip().split(maxsplit=1)
        _require(len(fields) == 2, "Malformed launcher confirmation")
        checksum, filename = fields
        _require(Path(filename).resolve() == (root / "complete.json").resolve()
                 and checksum == _sha(root / "complete.json")
                 and _file(root.parent, status).read_text().strip() == "0", "Unconfirmed launcher exit")
    if study == TILE:
        from .dense_ownership_run import bindings
        from .dense_tile_contract import order, verify_scope
        from .dense_tile_windows import windows

        verify_scope(cfg, metrics, _json(root, "history.json"))
        windows(root)
        proof = _json(root, "evaluation.json")
        _require(set(proof) == set(order(seed, arm)) and _digest(proof) == done["evaluation_sha256"]
                 and _digest(bindings(root)) == done["bindings_sha256"], "Changed tile evaluation")
        for name, receipt in proof.items():
            _require(receipt["head_sha256"] == cfg["initial_sha256"]
                     and receipt["probe_sha256"] == cfg["probe_sha256"]
                     and receipt["shards"] == [_sha(_file(root, root / name / f"evaluation-{rank}.npz"))
                                                for rank in range(4)], "Changed tile shard or model")
        _require(_sha(_file(root, root / "monitor.jsonl"))
                 == _file(root.parent, root.parent / "monitor.sha256").read_text().strip(),
                 "Changed tile telemetry")
    if study == RETENTION:
        from .dense_retention_audit import verify_scope

        verify_scope(cfg, metrics, _json(root, "history.json"))
        _require(_sha(_file(root, root / "monitor.jsonl"))
                 == _file(root.parent, root.parent / "monitor.sha256").read_text().strip(),
                 "Changed local telemetry")
    if study == WEIGHT:
        _weight_scope(cfg, metrics, _json(root, "history.json"))
        _file(root, root / "monitor.jsonl")
    proof = _json(root, "profiles.json")
    _require(isinstance(proof, list) and len(proof) == 4, "Expected four profile receipts")
    for name, data in (("metrics", metrics), ("profiles", proof)):
        _require(done[name + "_sha256"] in (_digest(data), _sha(files[name + ".json"])),
                 "Invalid " + name + " checksum")
    planes = {}
    for rank, item in enumerate(proof):
        label = f"{arm}_r{rank}"
        _require(item["rank"] == rank and item["method"] == label and item["active"] == 5,
                 "Wrong profile rank, label or active count")
        folder = root / "xprof" / f"rank-{rank}"
        for suffix, key in (("trace.json", "trace_sha256"), ("xplane.pb", "xplane_sha256")):
            matches = list(folder.rglob("*." + suffix))
            _require(len(matches) == 1 and _sha(_file(root, matches[0])) == item[key],
                     "Missing, duplicate or corrupt profile capture")
            if suffix == "xplane.pb":
                planes[f"{label}/plugins/profile/capture/rank-{rank}.xplane.pb"] = matches[0]
    kind = f"{study.series}-evidence"
    return done, match[1], {kind: files, "xprof-profile": planes}


def _run(entity, run_id):
    # Mirror the protected launcher's dotenv handling, importing only W&B settings.
    for path in (Path(__file__).resolve().parents[1] / ".env", Path("/mnt/data/softwhere/.env"),
                 Path("/mnt/data/.env")):
        if not path.is_file():
            continue
        for raw in path.read_text(encoding="utf-8").splitlines():
            key, sep, value = raw.strip().removeprefix("export ").partition("=")
            key, value = key.strip().upper(), value.strip()
            if sep and key in {"WANDB_API_KEY", "WANDB_BASE_URL", "WANDB_ENTITY", "WANDB_PROJECT"}:
                if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
                    value = value[1:-1]
                os.environ.setdefault(key, value)
    import wandb

    return wandb.Api(timeout=180).run(f"{entity}/softwhere/{run_id}")


def _same(expected, actual):
    if type(expected) in (int, float):
        if type(actual) not in (int, float) or not math.isfinite(actual):
            return False
        return (actual == expected if type(expected) is int else
                math.isclose(expected, actual, abs_tol=1e-8, rel_tol=1e-6))
    if isinstance(expected, dict):
        return (isinstance(actual, dict) and expected.keys() == actual.keys()
                and all(_same(v, actual[k]) for k, v in expected.items()))
    if isinstance(expected, list):
        return (isinstance(actual, list) and len(expected) == len(actual)
                and all(_same(a, b) for a, b in zip(expected, actual)))
    return type(expected) is type(actual) and expected == actual


def _check_values(expected, actual, message):
    _require(all(k in actual and _same(v, actual[k]) for k, v in expected.items()), message)


def _history(run, root, cfg):
    """Compare every rank-zero logged step, ignoring unrelated profiler rows."""
    history = _json(root, "history.json")
    stages = {"targets": "target_rank0", "train": "fit"}
    if cfg.get("study") == "pr58":
        stages = {"score": "score"}
    expected = set(stages) if cfg["role"] == "smoke" else {cfg["role"]}
    _require(set(history) == expected and type(cfg["steps"]) is int and cfg["steps"] > 0
             and all(len(rows) == cfg["steps"] for rows in history.values()), "Invalid history lengths")
    counts = dict.fromkeys(expected, 0)
    for row in run.scan_history():
        if cfg.get("study") in (WEIGHT.series, RETENTION.series, "pr58"):
            logged = [k for k, prefix in stages.items() if row.get(prefix + "/index") is not None]
            if logged:
                pending = [k for k in stages if k in expected and counts[k] < cfg["steps"]]
                _require(logged == pending[:1], "Unexpected PR56/57 history stage" if cfg["study"] != "pr58" else "Unexpected score stage")
        for key in expected:
            prefix = stages[key] + "/"
            if row.get(prefix + "index") is None:
                continue
            index = counts[key]
            _require(index < cfg["steps"] and history[key][index]["index"] == index,
                     "Unexpected history step")
            _check_values({prefix + k: v for k, v in history[key][index].items()}, row,
                          "W&B step history mismatch")
            counts[key] += 1
    _require(all(n == cfg["steps"] for n in counts.values()), "Incomplete W&B history")
    return sum(counts.values())


def _artifact(artifact, name, base, expected, target):
    kind = artifact.type
    collection, sep, version = artifact.name.partition(":")
    _require(collection == name and sep and re.fullmatch("v[0-9]+", version)
             and artifact.url == f"{base}/artifacts/{kind}/{name}/{version}",
             "Wrong artifact identity or version")
    entries = artifact.manifest.entries
    _require(set(entries) == set(expected) and not any(getattr(e, "ref", None) for e in entries.values()),
             "Unexpected artifact manifest")
    hashes = {key: _sha(path) for key, path in expected.items()}
    downloaded = Path(artifact.download(root=str(target), skip_cache=True))
    _require(downloaded.resolve() == target.resolve() and not target.is_symlink(),
             "Unexpected artifact download directory")
    for key, value in hashes.items():
        _require(_sha(_file(target, target / key)) == value, "Downloaded artifact hash mismatch")
    return dict(name=artifact.name, url=artifact.url, files=len(expected), sha256=hashes,
                bytes=sum(p.stat().st_size for p in expected.values()))


def _media(run, summary, root, target):
    folder = root / "xprof" / "rank-0"
    stats = _json(folder, "xprof_summary.json")["summary"]
    _require(stats and all(k.startswith("xprof/") for k in stats), "Invalid XProf summary")
    _check_values(stats, summary, "XProf summary mismatch")
    hashes = {}
    for kind in ("dashboard", "roofline"):
        info = summary["xprof/" + kind]
        name = info["path"]
        _require(re.fullmatch(r"media/images/[A-Za-z0-9_./-]+\.png", name)
                 and ".." not in Path(name).parts and str(Path(name)) == name, "Unsafe media path")
        expected = _sha(_file(root, folder / f"xprof_{kind}.png"))
        _require(info["sha256"] == expected, "XProf media summary mismatch")
        remote = run.file(name)
        _require(remote.name == name, "Wrong W&B image")
        (target / name).parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with remote.download(root=str(target), replace=False) as stream:
            path = Path(stream.name)
        _require(path.resolve() == (target / name).resolve() and _sha(_file(target, path)) == expected,
                 "Downloaded image hash mismatch")
        hashes[kind] = expected
    return hashes


def verify(root: Path, destination: Path) -> dict:
    """Verify a completed run and return a JSON-safe, aggregate-only public receipt."""
    stage = "local receipts"
    try:
        done, entity, files = _local(root)
        cfg, run_id = done["config"], done["run_id"]
        weight = cfg.get("study") in (WEIGHT.series, RETENTION.series)
        if weight:
            from tpu.validate_credit_monitor import coverage

            # The launcher moves the monitor after complete.json is written.
            # Bind its local bytes across readback without changing the public schema.
            monitor = _file(root, root / "monitor.jsonl")
            monitor_hash = _sha(monitor)
            coverage(root, cfg["arm"])
        stage = "W&B run"
        run = _run(entity, run_id)
        _require(run.state == "finished" and run.id == run_id and run.url == done["url"],
                 "Wrong or unfinished W&B run")
        if weight or root.with_suffix(".status").exists():
            _require(run.group == root.parent.name, "Wrong study group")
        elif cfg.get("study") == "pr55":
            raise ReadbackError("Missing PR55 launcher status")
        _check_values(cfg, run.config, "W&B configuration mismatch")
        summary = dict(run.summary)
        _check_values(done["metrics"], summary, "W&B summary mismatch")
        history_rows = _history(run, root, cfg) if "steps" in cfg else 0
        _require(not any((run.metadata or {}).get(k) for k in ("host", "email", "args", "git")),
                 "Private run metadata exposed")
        _require(not any(f.name.endswith((".pt", ".pth", ".safetensors", ".npz", ".npy"))
                         for f in run.files()), "Unexpected private run file")
        stage = "W&B artifacts"
        kind = f"{cfg.get('study', 'pr54')}-evidence"
        names = {kind: f"credit-{cfg['seed']}-{cfg['arm']}-{run_id}",
                 "xprof-profile": f"xprof-{run_id}"}
        found = {}
        for art in run.logged_artifacts():
            if art.type == "run_table":  # Automatic XProf charts.
                continue
            _require(art.type in names and art.type not in found, "Unexpected or duplicate artifact")
            found[art.type] = art
        _require(found.keys() == names.keys(), "Missing W&B artifact")
        destination.mkdir(mode=0o700, parents=True, exist_ok=True)
        _require(not destination.is_symlink(), "Unsafe download directory")
        out = Path(mkdtemp(prefix=run_id + "-", dir=destination))
        base = run.url.rsplit("/runs/", 1)[0]
        artifacts = {k: _artifact(found[k], name, base, files[k], out / k) for k, name in names.items()}
        stage = "W&B profile media"
        media = _media(run, summary, root, out / "media")
        if weight:
            _require(_sha(_file(root, monitor)) == monitor_hash, "PR56 monitor changed during readback")
        return dict(run_id=run_id, url=done["url"], seed=cfg["seed"], role=cfg["role"],
                    arm=cfg["arm"], commit=cfg["commit"], summary_metrics=len(done["metrics"]),
                    history_rows=history_rows, history_sha256=artifacts[kind]["sha256"]["history.json"],
                    metrics_sha256=done["metrics_sha256"], profiles_sha256=done["profiles_sha256"],
                    complete_sha256=_sha(root / "complete.json"), artifacts=artifacts, media=media)
    except ReadbackError:
        raise
    except Exception:
        # SDK exceptions may contain signed URLs, paths or authorization headers.
        raise ReadbackError("Could not verify " + stage) from None
