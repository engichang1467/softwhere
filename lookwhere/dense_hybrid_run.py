"""Protected-anchor scoring and independent latency, pinned to PR 44 calibration."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path

import numpy as np
import torch

from .dense_audit import digest, write_json
from .dense_conditioning import MANIFEST_SHA256, READOUTS
from .dense_disruption import K
from .dense_engine import _checksum, _fp32_matmuls, _inputs, merge_ranks, save_rank
from .dense_hybrid import ARMS, METHODS, audit_panel, native, replace
from .dense_hybrid_latency import Request, _rgb, benchmark, read_blocks, schedule, summarize_timing
from .dense_loader import loader_for, ray_client
from .dense_parity import _read
from .dense_policies import _grid, _random_scores
from .dense_replay import _barrier, _open_output, _prepare
from .dense_shift_inputs import archived, check_native, check_sources
from .dense_shift_run import _maps, _pick, _probe, _time_loop, coordinated, score_layouts
from .dense_stats import miou
from .dense_verify import _receipt
from .device_utils import cleanup_distributed, init_distributed, synchronize


# Each rank profiles one live batch-one path concurrently, after all measurements.
PROFILE = ("soft_gap8", "matched_gap8", "soft_native", "grid")


def panel(maps, ids, seed):
    """Exercise the fast ranking and compare with the archived implementation live."""
    layouts = []
    for scores in maps:
        original = np.stack([native(row) for row in scores])
        if not np.array_equal(original, _pick(scores)):
            raise ValueError("Host ranking differed from the original stable NMS")
        for arm in ARMS:
            layouts.append(np.stack([replace(row, scores.shape[1], arm, k, seed)
                                     for row, k in zip(original, ids, strict=True)]))
    layouts.extend([np.tile(_grid(K).numpy(), (len(ids), 1)),
                    np.stack([native(_random_scores(seed, k)[None].numpy()) for k in ids])])
    return np.stack(layouts, 1)


def read_panel(root, info, ids, methods):
    """Merge both frozen probes and real-row balanced mask hashes by recipient."""
    identity = digest(info)
    panels, hashes, layout = {}, {}, None
    for name in READOUTS:
        data = merge_ranks([root / f"{name}-rank{r}.npz" for r in range(4)], ids,
                           identity=digest([identity, name]), k=K)
        if tuple(data["methods"]) != methods:
            raise ValueError("Unexpected panel methods")
        if layout is None:
            layout = data["sites"]
        elif not np.array_equal(data["sites"], layout):
            raise ValueError("Probe selections differ")
        counts = data["counts"]
        if (counts.shape != (len(ids), len(methods), 2, 150) or counts.dtype.kind not in "iu"
                or counts.min() < 0 or counts.max() > 518**2 or (counts[:, :, 0] > counts[:, :, 1]).any()):
            raise ValueError("Malformed score counts")
        pixels = counts.sum((2, 3))
        if (pixels != pixels[:, :1]).any():
            raise ValueError("Inconsistent valid pixels across policies")
        panels[name] = data
        hashes[name] = {x: data[x] for x in ("shard_sha256", "selection_sha256")}
    stamps, parts = {}, []
    for r in range(4):
        path = root / f"masks-{r}.npz"
        parts.append(_checksum(path))
        with np.load(path, allow_pickle=False) as f:
            if (str(f["identity"]) != identity or f["stamps"].shape != (len(f["ids"]), len(methods))
                    or f["stamps"].dtype != np.dtype("U64")):
                raise ValueError("Mismatched mask receipt")
            for key, row in zip(f["ids"], f["stamps"], strict=True):
                if key in stamps:
                    raise ValueError("Duplicate mask receipt")
                stamps[key] = row
    if set(stamps) != set(ids):
        raise ValueError("Missing masks")
    hashes["masks"] = parts
    return panels, np.stack([stamps[i] for i in ids]), hashes


def merge(root, info, source):
    ids = source["ids"][:info["eval_count"]]
    panels, stamps, hashes = read_panel(root, info, ids, METHODS)
    layout = panels["shared"]["sites"]
    audit_panel(layout, ids, info["seed"])
    reference = [panels[name]["counts"] for name in READOUTS]
    ref = np.stack(reference, axis=1)
    ix = [METHODS.index(x) for x in ("soft_native", "matched_native")]
    check_native(source, ids, layout[:, ix], ref[:, :, ix])
    for name, ref_name in (("grid", "grid"), ("random_d2", "random")):
        i = METHODS.index(name)
        if (not np.array_equal(layout[:, i], source[ref_name][:len(ids)])
                or not np.array_equal(ref[:, :, i], source[ref_name + "_counts"][:len(ids)])):
            raise ValueError("Changed grid or random control")
    return panels, stamps, hashes


def save_panel(out, ctx, info, rows, stamps):
    with coordinated(ctx, "writing panel shards"):
        identity = digest(info)
        for j, name in enumerate(READOUTS):
            save_rank(out / f"{name}-rank{ctx.rank}.npz", [r[j] for r in rows],
                      identity=digest([identity, name]), rank=ctx.rank, k=K)
        with (out / f"masks-{ctx.rank}.npz").open("xb") as f:
            np.savez(f, identity=identity, ids=np.concatenate([x[0]["ids"] for x in rows]),
                     stamps=np.concatenate(stamps))
    _barrier(ctx)


@torch.no_grad()
@_fp32_matmuls()
def run_score(out, ctx, model, probes, source, info, loader):
    rows, stamps = [], []
    with ThreadPoolExecutor(4) as pool:
        def step(batch):
            images, target, keys, _, real, _ = _inputs(batch, ctx.device, probes[0])
            prefix, maps = _maps(model, images, info["seed"])
            sites = panel(maps, keys, info["seed"])
            batch_hashes = []
            scores = score_layouts(images, target, keys, real, model, prefix, probes, sites,
                                   METHODS, ctx, pool, batch_hashes)
            rows.append(scores)
            stamps.append(np.asarray(batch_hashes, dtype="U64").T)
        _time_loop(loader, ctx, "score", out, step)
    save_panel(out, ctx, info, rows, stamps)
    with coordinated(ctx, "replaying archive checks"):
        if ctx.is_main:
            panels, _, pins = merge(out, info, source)
            times = [_read(out / f"score-time-{r}.json") for r in range(4)]
            seconds = max(t["stop_unix"] for t in times) - min(t["start_unix"] for t in times)
            metrics = {"score/span_s": seconds, "score/recipients_per_s": info["eval_count"]/seconds}
            for name, data in panels.items():
                for j, m in enumerate(METHODS):
                    metrics[f"{name}/{m}_miou_pct"] = 100 * miou(data["counts"][:, j])
            write_json(out / "scoring.json", dict(metrics=metrics, panels=pins, times=times))
            print("All four control layouts and both readouts verified", flush=True)


def confirmed(root):
    result = _read(root / "complete.json")
    info = _read(root / "run.json")
    summary = _read(root / "scoring.json")
    _receipt(root)
    metrics = _read(root / "metrics.json")
    if (metrics["config"] != info or metrics["result"] != result or not metrics["wandb_id"]
            or not metrics["wandb_url"].rstrip("/").endswith("/runs/" + metrics["wandb_id"])
            or digest(summary) != result["scoring_sha256"] or result["identity"] != digest(info)
            or not result["profile"] or result["updates"] != 0
            or (root.parent / "commit").read_text().strip() != info["commit"]):
        raise ValueError("Invalid completed run")
    return info, summary


def run_latency(root, ctx, request, evaluation, source, plan, reference, expected):
    cached, report = confirmed(reference)
    if cached != expected or cached["role"] != "scoring":
        raise ValueError("Incompatible replay for latency verification")
    with coordinated(ctx, "authenticating scoring inputs"):
        if ctx.is_main and merge(reference, cached, source)[2] != report["panels"]:
            raise ValueError("Replay input checksum mismatch")
    benchmark(request, evaluation, plan, ctx, root)
    with coordinated(ctx, "comparing standalone and panel outputs"):
        if ctx.is_main:
            panels, masks, pins = merge(reference, cached, source)
            if pins != report["panels"] or confirmed(reference) != (cached, report):
                raise ValueError("Original replay shards changed")
            data = panels["shared"]
            blocks = read_blocks(root, plan, data["sites"], masks, data["counts"],
                                 data["ids"].tolist())
            warm = [_read(root / f"warm-{i}.json") for i in range(4)]
            values = summarize_timing(blocks, data["counts"], warm)
            metrics = {f"{m}/{k}": v for m, a in values.items() for k, v in a.items()
                       if not isinstance(v, list)}
            metrics["audit/exact"] = int(all(m["site_changes"] == m["mask_changes"] == m["count_changes"] == 0
                                             for m in values.values()))
            write_json(root / "scoring.json",
                       dict(metrics=metrics, timing=values, blocks=blocks["hashes"],
                            replay_sha256=digest(report), warm_sha256=digest(warm)))
            print("Latency blocks complete and standalone parity measured", flush=True)

@torch.no_grad()
@_fp32_matmuls()
def profile(ctx, out, run, request, evaluation, plan, methods):
    """Profile four distinct paths separately from the measurement loops."""
    from .wandb_xprof import XProfCapture

    lookup = {r.id: r for r in evaluation}
    with coordinated(ctx, "profile inputs"):
        images = [(k, _rgb(lookup[k])) for k in plan["warm"][:8]]
    target = methods[ctx.rank]
    path = out / "xprof" / f"rank-{ctx.rank}"
    _barrier(ctx)
    with coordinated(ctx, "standalone profiles"):
        with XProfCapture(ctx.device, out.name, 8, enabled=True, start_step=3,
                          active_steps=5, profile_dir=path) as trace:
            for step, (k, rgb) in enumerate(images):
                with trace.step_context(step, label=target):
                    request(rgb, k, target)
                    synchronize(ctx.device)
    _barrier(ctx)
    with coordinated(ctx, "profile verification"):
        traces = list(path.rglob("*.xplane.pb"))
        if len(traces) != 1 or not traces[0].stat().st_size:
            raise RuntimeError("Expected one XPlane on each chip")
    with coordinated(ctx, "logging the first profile"):
        if ctx.is_main:
            label = "Shape diagnostic" if target.endswith(("_chunk8", "_chunk1")) else "Batch one"
            trace.log_to_wandb(run, title=f"{label} · {target} · balanced readout")
    _barrier(ctx)


def config(cfg, source, args, plan, n):
    return dict(mode="hybrid", role="scoring", preflight=args.preflight, seed=args.seed,
                world_size=4, commit=cfg["commit"], batch=32, k=K, distance=2,
                loader=args.loader, workers=2, score_chunk=8, eval_count=n, updates=0,
                profile_by_rank=["soft_gap4", "matched_gap4", "matched_native", "random_d2"],
                readouts=list(READOUTS), methods=list(METHODS), manifest_sha256=MANIFEST_SHA256,
                calibration_order=digest(source["ids"][:n]), plan_sha256=digest(plan),
                checkpoints=cfg["checkpoints"], sources=source["provenance"])


def execute(args, ctx):
    from .wandb_xprof import finish_distributed_run, init_wandb_run

    model, train, evaluation, hashes, _, cfg, groups = _prepare(args, ctx)
    source = archived((args.shared, args.dense), args.manifest, groups, args.seed)
    check_sources(source["config"], cfg)
    if (len(set(r.id for r in train)) != 18176 or [r.id for r in evaluation] != source["ids"]
            or len(set(source["scenes"].values())) != 2010
            or digest([r.id for r in train]) != cfg["training_order_sha256"]):
        raise ValueError("Unexpected source split")
    if args.preflight:
        evaluation = evaluation[:259]
    plan = schedule([r.id for r in evaluation], source["scenes"], args.seed, preflight=args.preflight)
    expected = config(cfg, source, args, plan, len(evaluation))
    root = args.output
    info = expected
    if args.shape_from:
        from .dense_hybrid_shapes import measure, settings, shape_request
        info = settings(expected, args.timing_from, args.shape_from)
    elif args.timing_from:
        if confirmed(args.timing_from)[0] != expected:
            raise ValueError("Run scoring on the same revision, seed and split first")
        info = dict(expected, role="timing", batch=1, loader="decoded-rgb", workers=0,
                    readouts=["shared"], score_chunk=1, profile_by_rank=list(PROFILE),
                    scoring_id=digest(expected), source_receipt=_checksum(args.timing_from / "complete.json"))
    probes = [_probe(p, source["provenance"][arm]["receipt"], args.seed, ctx.device)
              for arm, p in zip(READOUTS, (args.shared, args.dense), strict=True)]
    _open_output(root, info, False, ctx)
    title = f"hybrid-{info['role']}-{args.seed}" + ("-pre" if args.preflight else "")
    with init_wandb_run(name=title, job_type="dense-replay", device=ctx.device,
                        enabled=ctx.is_main, config=info, tags=["ade150", "hybrid", info["role"],
                                                               "preflight" if args.preflight else "calibration"]) as run:
        with coordinated(ctx, "timing plan"):
            request = Request(model, probes[0], args.seed, ctx.device)
            if ctx.is_main:
                write_json(root / "schedule.json", plan)
                print("Frozen schedule", info["plan_sha256"], flush=True)
        if args.shape_from:
            loader = loader_for(args.loader, evaluation, hashes, args.seed, ctx, 32, 2)
            measure(args, ctx, model, probes[0], loader, source, plan, expected, info)
            request = shape_request(model, probes[0], ctx, args.seed)
        elif args.timing_from:
            run_latency(root, ctx, request, evaluation, source, plan, args.timing_from, expected)
        else:
            loader = loader_for(args.loader, evaluation, hashes, args.seed, ctx, 32, 2)
            run_score(root, ctx, model, probes, source, info, loader)
        _barrier(ctx)
        profile(ctx, root, run, request, evaluation, plan, info["profile_by_rank"])
        with coordinated(ctx, "summary"):
            if ctx.is_main:
                report = _read(root / "scoring.json")
                outcome = dict(identity=digest(info), scoring_sha256=digest(report), updates=0, profile=True)
                run.log(report["metrics"])
                run.summary.update({**report["metrics"], **outcome})
                write_json(root / "metrics.json", dict(config=info, result=outcome,
                                                      wandb_url=run.url, wandb_id=run.id))
    finish_distributed_run(ctx)
    if ctx.is_main:
        write_json(root / "complete.json", outcome)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--seed", type=int, choices=(42, 43), required=True)
    p.add_argument("--preflight", action="store_true")
    p.add_argument("--timing-from", type=Path)
    p.add_argument("--shape-from", type=Path)
    for name in ("shared", "dense", "output", "manifest"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--root", type=Path, default=Path("personal/dense-data"))
    p.add_argument("--audit", type=Path, default=Path("personal/ade-audit"))
    p.add_argument("--assets", type=Path, default=Path("personal/dense-assets"))
    p.add_argument("--groups", type=Path, default=Path("personal/ade-neighbors"))
    # Reconstruct the earlier pilot manifest exactly for the provenance check.
    p.set_defaults(mode="pilot", profile=True, loader="ray-cached", workers=2, chunk=1, retain_pixels=True,
                   profile_fit=False, transfer_window=1, score_chunk=8, policy_batch=1, metric_workers=4,
                   budgets=[16, 72, 128, 136, 219], common=True, limit_fit=None, limit_eval=None)
    args = p.parse_args(argv)
    os.umask(0o077)
    ctx = init_distributed()
    try:
        with ray_client("native" if args.timing_from and not args.shape_from else args.loader):
            execute(args, ctx)
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
