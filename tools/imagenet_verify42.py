"""Private, read-only W&B audit of the ImageNet H5 fit and its four disposable profiles.

Use --root GROUP_DIR during training, --profiles-only before training and --final
for the completed study. No fit, driver, login, upload or checkpoint deserialization.
"""

import argparse
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import tempfile

from tools.imagenet_schedule import workload
from tools.imagenet_summary42 import _SAVES, _checkpoint_receipts, _journal
from tools.imagenet_trace41 import parser_warnings
from tools.verify_imagenet41 import (
    Mismatch, _CHARTS, _LINK, _PROJECT, _charts, _check, _compare, _download, _matches, _number, _read, _sha,
)


_PLAN = workload(32)
_PHASES = ("dense", "grpo6", "grpo18", "grpo37")
_END = _PLAN["total"]["updates"]
_STEPS = {"warmup": _PLAN["warm"]["updates"], "final": _END}
_GROUP = r"in1k-h5-[a-z0-9-]{3,47}"
_H5 = dict(recipe="h5-b128", seed=42, batch_per_rank=32, global_batch=128, world_size=4,
           input_dtype="bf16", autocast="bf16", lr_extractor=1e-4)
_PREFIXES = ("train/", "val/", "checkpoint/", "timing/", "memory/", "probe/")
_SNAPSHOT = {
    "train": ("loss", "phase", "epoch", "images_per_second", "window_images", "keep", "capacity"),
    "memory": ("headroom_pct", "peak_gib_0", "peak_gib_1", "peak_gib_2", "peak_gib_3"),
    "val": ("images", "top1_pct", "top5_pct", "ce", "disjoint_images", "disjoint_top1_pct", "mean_k"),
    "probe": ("images", "fp32_ce", "bf16_ce", "fp32_top1_pct", "bf16_top1_pct", "top1_low_pp", "top1_high_pp"),
}


def _hash(raw):
    return hashlib.sha256(raw).hexdigest()


def _local(path):
    _check(path.is_file() and not path.is_symlink(), "missing_or_linked_file")
    return path.read_bytes()


def _same_file(run, name, folder, tmp):
    digest = _hash(_download(run, name, tmp))
    _check(digest == _hash(_local(folder / name)), "run_file_sha256")
    return digest


def _metrics(run, expected, media, tmp, row):
    """A partial SDK index may omit keys, but it must not contradict the saved summary."""
    indexed = run.summary_metrics or {}
    _compare(indexed, expected, "summary_mismatch")
    required = expected.keys() | media
    if required <= indexed.keys():
        return indexed
    raw = _download(run, "wandb-summary.json", tmp)
    saved = json.loads(raw)
    _check(required <= saved.keys(), "missing_summary")
    _compare(saved, expected, "saved_summary_mismatch")
    for k in media & indexed.keys():
        _check(saved[k]["sha256"] == indexed[k]["sha256"], "indexed_chart_mismatch")
    row["summary_sha256"] = _hash(raw)
    return saved


def _identity(api, receipt, cfg, phase, context, tmp, row):
    rid = receipt["run_id"]
    link = re.fullmatch(rf"{_LINK}/({_PROJECT})/runs/([a-f0-9]{{12}})/?", receipt["wandb_url"])
    _check(link and link[2] == rid and receipt["wandb_mode"] == "online", "invalid_run_link")
    project = context.setdefault("project", link[1])
    _check(project == link[1] and rid not in context["ids"], "project_or_id")
    context["ids"].add(rid)
    kind = "train" if phase == "train" else "profile"
    name = "imagenet-train" if kind == "train" else f"imagenet-profile-{phase}"
    run = api.run(f"{project}/{rid}")
    _check(run.id == rid and run.name == name and run.job_type == f"imagenet-{kind}"
           and re.fullmatch(rf"{_LINK}/{re.escape(project)}/runs/{rid}/?", run.url)
           and not getattr(run, "sweep_name", None), "wrong_run")
    _check(re.fullmatch(_GROUP, run.group) and context.setdefault("group", run.group) == run.group,
           "wrong_group")
    row.update(run_id=rid, run_url=run.url)
    _check(cfg.get("mode") == kind and _H5.items() <= cfg.items(), "wrong_local_recipe")
    # Tracker omits mode and supplies phase itself. Both jobs must use the same code and source.
    config = {k: v for k, v in cfg.items() if k != "mode"}
    _check(context.setdefault("config", config) == config, "different_study_config")
    expected = dict(config, phase=phase)
    live = run.config or {}
    _compare(live, expected, "config_mismatch")
    if not expected.keys() <= live.keys():
        import yaml

        raw = _download(run, "config.yaml", tmp)
        saved = {k: v["value"] for k, v in yaml.safe_load(raw).items() if isinstance(v, dict) and "value" in v}
        for k, v in expected.items():
            if _number(v) and isinstance(saved.get(k), str):
                saved[k] = float(saved[k])
        _check(expected.keys() <= saved.keys(), "incomplete_config")
        _compare(saved, expected, "saved_config_mismatch")
        row["config_sha256"] = _hash(raw)
    return run


def _artifact(art, slug, kind, ack, project, local, target):
    """Check the immutable version, fetch into empty scratch and hash every member."""
    link = re.fullmatch(rf"{_LINK}/{re.escape(project)}/artifacts/{kind}/{slug}/(v[0-9]+)/?", art.url)
    _check(link and art.name == f"{slug}:{link[1]}" and art.type == kind and art.id and art.id == ack["id"]
           and art.url.rstrip("/") == ack["url"].rstrip("/")
           and str(art.state).upper().split(".")[-1] == "COMMITTED", "artifact_identity")
    digest = art.digest
    manifest = art.manifest
    _check(re.fullmatch("[a-f0-9]{32,64}", digest) and manifest.digest() == digest, "manifest_digest")
    entries = manifest.entries
    _check(entries and art.size == sum(e.size for e in entries.values()) > 0, "artifact_size")
    for name, entry in entries.items():
        p = Path(name)
        _check(name and not p.is_absolute() and ".." not in p.parts and "\\" not in name
               and str(entry.path) == name == p.as_posix() and entry.ref is None, "unsafe_entry")
    if kind == "model":
        _check(set(entries) == {target.name + ".pt"}, "wrong_weights")
    art.download(root=str(target), skip_cache=True)
    _check(target.is_dir() and not target.is_symlink(), "artifact_download")
    files = set()
    for path in target.rglob("*"):
        _check(not path.is_symlink(), "linked_artifact")
        if path.is_file():
            files.add(path.relative_to(target).as_posix())
    _check(files == entries.keys(), "artifact_inventory")
    art.verify(root=str(target))
    hashes = {}
    for name, entry in entries.items():
        path = target / name
        _check(path.stat().st_size == entry.size, "entry_size")
        hashes[name] = _sha(path)
        source = local / name
        if source.exists() or source.is_symlink():
            _check(source.is_file() and source.resolve().is_relative_to(local.resolve())
                   and _sha(source) == hashes[name], "local_artifact_sha256")
    audit = dict(url=art.url, digest=digest, files=len(hashes), bytes=art.size,
                 tree_sha256=_hash(json.dumps(hashes, sort_keys=True).encode()))
    return hashes, audit


def _profile(root, folder, run, receipt, project, tmp, row):
    phase, slug = row["phase"], f"xprof-{run.id}"
    _check(run.state == "finished" and folder.name == f"{phase}-{run.id}" and receipt["phase"] == phase
           and receipt["disposable"] is True and receipt["rank"] == 0 and receipt["batch_per_rank"] == 32
           and receipt["warmup_steps"] == 3 and receipt["active_steps"] == 5 and receipt["xprof"] is True
           and receipt["artifact"] == slug and set(receipt["pngs"]) == set(_CHARTS.values()), "profile_scope")
    metrics = receipt["metrics"]
    _check(metrics.get("perf/total_steps") == 8 and metrics.get("perf/mean_step_ms", 0) > 0
           and all(map(_number, metrics.values())), "profile_steps")
    summary = _metrics(run, metrics, _CHARTS.keys(), tmp, row)
    row["receipt_sha256"] = _same_file(run, "receipt.json", folder, tmp)
    profiles = [a for a in run.logged_artifacts() if a.type == "xprof-profile"]
    _check(len(profiles) == 1, "profile_count")
    target = tmp / "profile"
    ack = dict(id=receipt["artifact_id"], url=receipt["artifact_url"])
    hashes, row["artifact"] = _artifact(profiles[0], slug, "xprof-profile", ack, project, folder, target)
    for path in folder.rglob("*"):
        if path.name.endswith((".pb", ".pt.trace.json", ".png", "xprof_summary.json")):
            _check(path.relative_to(folder).as_posix() in hashes, "missing_profile_member")
    for name in (*_CHARTS.values(), "xprof_summary.json"):
        _check(hashes.get(name) == _hash(_download(run, name, tmp)), "profile_run_file")
    _charts(run, summary, hashes, tmp, row)
    data = _read(target / "xprof_summary.json")
    xprof = {k: v for k, v in metrics.items() if k.startswith("xprof/")}
    _check(data.get("run_name") == f"imagenet-{phase}" and xprof and xprof.keys() <= data["summary"].keys(),
           "xprof_summary")
    _compare(data["summary"], xprof, "xprof_metrics")
    planes = [n for n in hashes if n.endswith(".xplane.pb")]
    traces = [n for n in hashes if n.endswith(".pt.trace.json")]
    _check(planes and all((target / n).stat().st_size > 0 for n in planes) and len(traces) == 1, "raw_trace")
    events = _read(target / traces[0])["traceEvents"]
    prefix = f"imagenet_{phase}#"
    spans = sorted((e for e in events if e.get("ph") == "X" and str(e.get("name")).startswith(prefix)),
                   key=lambda e: e["ts"])
    _check([e["name"] for e in spans] == [prefix + str(i) for i in range(3, 8)]
           and all(_number(e["ts"]) and _number(e["dur"]) and e["dur"] >= 0 for e in spans), "profile_spans")
    row["metrics"] = {k: metrics[k] for k in (
        "perf/mean_step_ms", "perf/steady_imgs_per_sec", "xprof/duty_cycle_pct", "xprof/peak_hbm_gib",
        "xprof/hbm_capacity_gib", "xprof/hbm_bw_gibs", "xprof/roofline_efficiency_pct") if k in metrics}
    warnings = parser_warnings(root, folder)
    if list(root.glob("profile-*.log")):
        from tools.imagenet_report42 import profile_rows
        warnings = next(r["warnings"] for p,r in profile_rows(root) if p == folder)
    row.update(recorded_steps=len(spans), trace_sha256=hashes[traces[0]], xplane_sha256=sorted(hashes[n] for n in planes),
               chart_sha256={k: hashes[v] for k, v in _CHARTS.items()}, xprof_summary_sha256=hashes["xprof_summary.json"],
               trace_limit_warnings=warnings, trace_status="unknown" if warnings is None else "partial" if warnings else "complete")


def _history(records, key):
    """Merge sparse W&B events by completed update and discard superseded journal tails."""
    history = {}
    for event in records:
        step = event.get(key)
        if key == "train/step" and step is None:
            continue
        _check(_number(step) and 0 <= step <= _END and step == int(step), "history_step")
        values = {k: v for k, v in event.items() if k != key and k.startswith(_PREFIXES) and v is not None}
        if key == "step":
            _check(len(values) == len(event) - 1, "journal_fields")
        for k, v in values.items():
            valid = _number(v)
            if k == "train/phase":
                valid = v in _PHASES
            if k == "checkpoint/milestone":
                valid = _STEPS.get(v) == step
            _check(valid, "history_metric")
        if not values:
            continue
        while history and next(reversed(history)) > step:
            history.popitem()
        history.setdefault(int(step), {}).update(values)
    return history


def _final_summary(history):
    """Recompute the receipt from the journal and check the complete masked exposure."""
    epoch = _PLAN["per_epoch"]
    steps = epoch["updates"]
    total = 0
    boundaries = [_STEPS["warmup"] + s["start_update"] for s in _PLAN["rl"]["stages"]]
    probe = history.get(1920, {})
    _check(probe.get("probe/images") == 5000 and probe["probe/fp32_top1_pct"] > 1
           and probe["probe/fp32_ce"] < 6.8 and probe["probe/top1_low_pp"] >= -.5, "early_probe")
    summary = {"final/step": _END, "final/success": True}
    for step, metrics in history.items():
        if "train/window_images" in metrics:
            count = metrics["train/window_images"]
            total += count
            phase = _PHASES[sum(step > start for start in boundaries)]
            _check(type(count) is int and count > 0 and metrics.get("train/phase") == phase
                   and total == step * _PLAN["global_batch"] - step // steps * epoch["padding"]
                   and "train/loss" in metrics, "training_exposure")
            seconds = metrics.get("timing/window_seconds", 0)
            _check(seconds > 0 and _matches(metrics.get("train/images_per_second"), count / seconds)
                   and metrics.get("memory/headroom_pct", 0) >= 10
                   and all(metrics.get(f"memory/peak_gib_{i}", 0) > 0 for i in range(4)), "window_telemetry")
        summary.update({"final/" + k: v for k, v in metrics.items()})
    _check(max(history) == _END and total == _PLAN["total"]["examples"], "incomplete_training")
    epochs = [history.get(step, {}) for step in range(0, _END+1, steps)]
    _check(all(v.get("val/images") == 50_000 and v.get("val/disjoint_images") == 49_201
               and 0 <= v["val/top1_pct"] <= v["val/top5_pct"] <= 100
               and 0 <= v["val/disjoint_top1_pct"] <= v["val/disjoint_top5_pct"] <= 100
               for v in epochs), "validation_coverage")
    summary["final/best_top1_pct"] = max(v["val/top1_pct"] for v in epochs)
    _check(all(history.get(step, {}).get("checkpoint/milestone") == name
               for name, step in _STEPS.items()), "missing_milestone")
    return summary


def _weights(run, folder, receipt, project, tmp, row, complete):
    confirmed = receipt["confirmed_milestones"]
    _check(confirmed.keys() <= _STEPS.keys() and (not complete or confirmed.keys() == _STEPS.keys()),
           "missing_confirmation")
    recovery = folder / "recovery"
    _check(not recovery.is_symlink(), "linked_recovery")
    index = _read(recovery / "latest.json")
    if index:
        from tpu.rank_checkpoint import state_digest

        _check(index.pop("index_sha256", None) == state_digest(index)
               and 0 < index["completed"] <= _END and (not complete or index["completed"] == _END),
               "recovery_index")
        row["committed_step"] = index["completed"]
    elif row.get("untimed_checkpoint_steps"):
        raise Mismatch("missing_recovery_index")
    artifacts = [a for a in run.logged_artifacts() if a.type == "model"] if confirmed else []
    row["milestones"] = {}
    row["pending_milestones"] = [name for name, step in _STEPS.items()
                                 if step <= row["local_step"] and name not in confirmed]
    for name, ack in confirmed.items():
        matches = [a for a in artifacts if a.id == ack["id"]]
        _check(len(matches) == 1 and ack["step"] == _STEPS[name] <= row["local_step"]
               and re.fullmatch("[0-9a-f]{64}", ack["sha256"]), "milestone_identity")
        art = matches[0]
        meta = {k: ack[k] for k in ("step", "temperature", "logit_offset", "sha256")}
        _check(meta.keys() <= art.metadata.keys() and _number(meta["temperature"])
               and _number(meta["logit_offset"]), "milestone_metadata")
        _compare(art.metadata, meta, "milestone_metadata")
        if index:
            descriptor = index["milestones"][name]
            _check(index["completed"] >= ack["step"] and meta.keys() - {"step"} <= descriptor.keys(),
                   "milestone_index")
            _compare(descriptor, meta, "milestone_index")
        hashes, evidence = _artifact(art, f"imagenet-{run.id}", "model", ack, project, recovery, tmp / name)
        _check(hashes[name + ".pt"] == ack["sha256"], "weights_sha256")
        row["milestones"][name] = dict(evidence, step=ack["step"], sha256=ack["sha256"])


def _training(folder, run, receipt, project, tmp, row, final):
    _check(receipt.get("recipe") == "h5-b128", "wrong_recipe")
    complete = run.state == "finished" and receipt["success"] is True
    live = run.state in ("running", "pending") and (receipt["success"] is None or receipt["success"] is True)
    _check(complete or (live and not final), "training_state")
    row.update(state=run.state, complete=complete)
    raw = _local(folder / "history.ndjson")
    # Snapshot an append-only journal without repairing a partial live append.
    if raw and not raw.endswith(b"\n"):
        _check(live, "unterminated_history")
        raw = raw[:raw.rfind(b"\n")+1]
    journal = _history(map(json.loads, raw.splitlines()), "step")
    remote = _history(run.scan_history(use_cache=False), "train/step")
    row.update(history_sha256=_hash(raw), local_step=max(journal, default=0), remote_step=max(remote, default=0))
    checked = 0
    latest = {}
    for step, values in journal.items():
        actual = remote.get(step, {})
        _compare(actual, values, "history_mismatch")
        matched = values.keys() & actual.keys()
        checked += len(matched)
        for prefix, keys in _SNAPSHOT.items():
            snapshot = {k: values[f"{prefix}/{k}"] for k in keys if f"{prefix}/{k}" in matched}
            if snapshot:
                latest[prefix] = dict(step=step, **snapshot)
    row["latest_matched"] = latest
    row["matched_history_values"] = checked
    row["history_pending"] = not remote or row["local_step"] != row["remote_step"] or checked < sum(map(len, journal.values()))
    _check(checked or (live and not remote), "no_common_history")
    if complete:
        # Verify the streamed training and validation windows as well as the
        # durable uploaded journal, which includes superseded restart events.
        # Validate the raw recovery events before merging their fields by step.
        rows, _, _, _, torn = _journal(folder / "history.ndjson")
        timed, restored = _checkpoint_receipts(rows)
        _check(not torn and timed.keys() | set(restored) == _SAVES, "checkpoint_coverage")
        row.update(timed_checkpoints=len(timed), untimed_checkpoint_steps=restored)
        expected = _final_summary(journal)
        _check(row["remote_step"] == _END and receipt["summary"] == expected, "final_summary")
        _check(not row["history_pending"], "incomplete_streamed_history")
        summary = _metrics(run, expected, {"charts/progress"}, tmp, row)
        row["receipt_sha256"] = _same_file(run, "telemetry.json", folder, tmp)
        _check(_hash(_download(run, "history.ndjson", tmp)) == row["history_sha256"], "journal_sha256")
        chart = _same_file(run, "progress.png", folder, tmp)
        image = summary["charts/progress"]
        name = image["path"]
        _check(re.fullmatch(r"media/images/[\w./-]+\.png", name) and ".." not in Path(name).parts
               and image["sha256"] == chart and _hash(_download(run, name, tmp)) == chart, "progress_sha256")
        row["progress_sha256"] = chart
    _weights(run, folder, receipt, project, tmp, row, complete)


def audit(root, api, *, project=None, group=None, final=False, profiles_only=False):
    """Check all five independent identities. Emit only sanitized aggregate evidence."""
    root = Path(root)
    _check(root.is_dir() and not root.is_symlink() and not (final and profiles_only), "invalid_study")
    context = {"ids": set()}
    if project:
        _check(re.fullmatch(_PROJECT, project), "invalid_project")
        context["project"] = project
    if not group and root.name.startswith("in1k-h5-"):
        group = root.name
    if group:
        _check(re.fullmatch(_GROUP, group), "invalid_group")
        context["group"] = group
    runs = []
    for phase in _PHASES + (() if profiles_only else ("train",)):
        row = dict(phase=phase, verified=False)
        runs.append(row)
        stage = "local_evidence"
        try:
            base = root / ("train" if phase == "train" else "profile")
            _check(not base.is_symlink(), "linked_evidence")
            cfg = _read(base / "config.json")
            if phase == "train":
                folder = base
                receipt = _read(base / "telemetry.json")
            else:
                parent = base / "profiles"
                _check(not parent.is_symlink(), "linked_profiles")
                found = list(parent.glob(f"{phase}-*"))
                _check(len(found) == 1 and not found[0].is_symlink(), "missing_or_duplicate_profile")
                folder = found[0]
                receipt = _read(folder / "receipt.json")
            _check(receipt, "missing_receipt")
            with tempfile.TemporaryDirectory() as tmp:
                tmp = Path(tmp).resolve()
                stage = "run_lookup"
                run = _identity(api, receipt, cfg, phase, context, tmp, row)
                stage = "training_readback" if phase == "train" else "profile_readback"
                if phase == "train":
                    _training(folder, run, receipt, context["project"], tmp, row, final)
                else:
                    _profile(root, folder, run, receipt, context["project"], tmp, row)
            row["verified"] = True
        except Mismatch as error:
            row["error"] = str(error)
        except Exception:
            row["error"] = stage
    failed = [r["phase"] for r in runs if not r["verified"]]
    return dict(schema="imagenet42-readback-v1", ok=not failed, final=final, profiles_only=profiles_only,
                project=context.get("project"), group=context.get("group"), failed=failed, runs=runs,
                complete=not failed and not profiles_only and runs[-1].get("complete") is True)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", required=True, type=Path)
    cli.add_argument("--project", help="Pin ENTITY/PROJECT")
    cli.add_argument("--group", help="Pin the in1k-h5 study group")
    cli.add_argument("--output", type=Path, help="New private JSON file, default stdout")
    modes = cli.add_mutually_exclusive_group()
    modes.add_argument("--profiles-only", action="store_true")
    modes.add_argument("--final", "--require-final", action="store_true",
                       help="Require completed fit and both weights")
    args = cli.parse_args(argv)
    level = logging.root.manager.disable
    quiet = {"WANDB_SILENT": "true", "WANDB_DISABLE_GIT": "true", "WANDB_DISABLE_CODE": "true"}
    old = {k: os.environ.get(k) for k in quiet}
    try:
        _check(not args.output or not (args.output.exists() or args.output.is_symlink()), "output_exists")
        logging.disable(logging.CRITICAL)
        with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
            os.environ.update(quiet)
            import wandb

            report = audit(args.root, wandb.Api(timeout=60), project=args.project, group=args.group,
                           final=args.final, profiles_only=args.profiles_only)
        text = json.dumps(report, indent=2, allow_nan=False) + "\n"
        if args.output:
            fd = os.open(args.output, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            with os.fdopen(fd, "w") as stream:
                stream.write(text)
        else:
            print(text, end="")
        return 0 if report["ok"] else 1
    except Exception as exc:
        print(json.dumps(dict(ok=False, error=str(exc) if isinstance(exc, Mismatch) else "audit_unavailable")))
        return 2
    finally:
        logging.disable(level)
        for key, value in old.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


if __name__ == "__main__":
    raise SystemExit(main())
