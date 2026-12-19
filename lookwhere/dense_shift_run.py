"""Isolated four-rank, frozen K=72 scoring. Only ADE train calibration is supported."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
import hashlib
import io
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.distributed as dist

from .dense_audit import digest, write_json
from .dense_conditioning import MANIFEST_SHA256, READOUTS
from .dense_disruption import K, NAMES, SOURCES, correct, position_penalty, require_d2
from .dense_engine import (_checksum, _features, _fp32_matmuls, _inputs, create_probe,
                           merge_ranks, restore_progress, save_rank)
from .dense_loader import loader_for, ray_client
from .dense_parity import _read
from .dense_policies import _host_scores, _selector_precision, select_per_map_nms_batched
from .dense_readout import dense_argmax
from .dense_replay import _barrier, _open_output, _prepare
from .dense_shift_inputs import archived, check_native, check_sources, fit_counts, recipient_plan
from .dense_stats import image_counts, miou
from .device_utils import cleanup_distributed, init_distributed, synchronize


@contextmanager
def coordinated(ctx, phase):
    """Propagate a local error before peers advance to the next collective."""
    error = None
    try:
        yield
    except Exception as exc:
        error = exc
    if ctx.enabled:
        failed = torch.tensor([float(error is not None)], device=ctx.device)
        dist.all_reduce(failed)
        if failed.item() and error is None:
            raise RuntimeError(f"Another rank failed during {phase}")
    if error is not None:
        raise error


def _probe(root, receipt, seed, device):
    raw = (root / "readout.pt").read_bytes()
    if hashlib.sha256(raw).hexdigest() != receipt["readout_sha256"]:
        raise ValueError("Wrong readout weights")
    probe, opt = create_probe(seed, device)
    step = restore_progress(io.BytesIO(raw), receipt["identity"], probe, opt, 568)
    if step != 568 or len(opt.state) != 2 or any(float(s["step"]) != 568 for s in opt.state.values()):
        raise ValueError("Expected the final readout")
    return probe.eval().requires_grad_(False)


def _pick(x):
    return select_per_map_nms_batched(torch.from_numpy(x), K, 37, min_dist=2).numpy()


def _maps(model, images, seed):
    with torch.no_grad(), _selector_precision(images.device):
        prefix, raw = model._scores(images.float())
        scores = _host_scores(raw).numpy()
    start = 1 if seed == 42 else 5
    return prefix, (scores[:, start:start+4], scores[:, :1])


def _corrected(scores, penalty):
    rolled = np.roll(penalty.reshape(37, 37), (18, 18), axis=(0, 1)).ravel()
    maps = np.concatenate([correct(scores, penalty), correct(scores, penalty, sham=True),
                           correct(scores, rolled)])
    return np.stack(np.split(_pick(maps), 3), axis=1)


def scoring_layouts(maps, penalties, ids, cache):
    planned = np.stack([cache[k] for k in ids])
    blocks = []
    for i, scores in enumerate(maps):
        if not np.array_equal(_pick(scores), planned[:, i, 0]):
            raise ValueError("Live selector does not match the archived native order")
        blocks.append(np.concatenate([planned[:, i], _corrected(scores, penalties[i])], axis=1))
    picks = np.concatenate(blocks, axis=1)
    require_d2(picks)
    return picks


def _time_loop(loader, ctx, phase, output, step):
    _barrier(ctx)
    with coordinated(ctx, phase):
        start = time.time()
        elapsed = []
        previous = time.perf_counter()
        for i, batch in enumerate(loader):
            step(batch)
            now = time.perf_counter()
            elapsed.append(now - previous)
            previous = now
            if ctx.is_main and (i == 0 or (i+1) % 16 == 0 or i+1 == len(loader)):
                print(f"{phase} {i+1}/{len(loader)} last {elapsed[-1]:.3f}s", flush=True)
        synchronize(ctx.device)
        end = time.time()
        write_json(output / f"{phase}-time-{ctx.rank}.json",
                   dict(rank=ctx.rank, start_unix=start, stop_unix=end, elapsed_s=end-start,
                        batch_s=elapsed, input_wait_s=loader.wait))
    _barrier(ctx)


def estimate(loader, ctx, policies, args, fit_ids):
    """Aggregate the native inclusion counts on fit images without using targets."""
    keys, selections = [], []

    def collect(batch):
        rgb, _, ids, _, real = batch
        if (rgb.dtype != torch.float32 or rgb.shape[1:] != (3, 518, 518)
                or not torch.isfinite(rgb).all() or real.dtype != torch.bool):
            raise ValueError("Bad occupancy input")
        _, maps = _maps(policies, rgb.contiguous().to(ctx.device), args.seed)
        selections.append(np.stack([_pick(a) for a in maps], axis=1)[real.numpy()])
        keys.extend(np.asarray(ids)[real.numpy()].tolist())

    _time_loop(loader, ctx, "occupancy", args.output, collect)
    with coordinated(ctx, "fit shard"):
        with (args.output / f"fit-{ctx.rank}.npz").open("xb") as f:
            np.savez(f, ids=np.asarray(keys), sites=np.concatenate(selections).astype(np.int16))
    _barrier(ctx)
    with coordinated(ctx, "fit aggregation"):
        parts = []
        for i in range(ctx.world_size):
            with np.load(args.output / f"fit-{i}.npz", allow_pickle=False) as f:
                parts.append(dict(f))
        counts = fit_counts(parts, fit_ids)
        if ctx.is_main:
            write_json(args.output / "occupancy.json", counts.tolist())
    _barrier(ctx)
    with coordinated(ctx, "fit consensus"):
        if not np.array_equal(counts, _read(args.output / "occupancy.json")):
            raise ValueError("Rank disagreement on positional prior")
        return position_penalty(counts, len(fit_ids))


@torch.no_grad()
@_fp32_matmuls()
def score(batch, model, seed, probes, cache, penalty, ctx, pool):
    images, target, ids, _, real, _ = _inputs(batch, ctx.device, probes[0])
    prefix, maps = _maps(model, images, seed)
    picks = scoring_layouts(maps, penalty, ids, cache)
    return score_layouts(images, target, ids, real, model, prefix, probes, picks, NAMES, ctx, pool)


def score_layouts(images, target, ids, real, model, prefix, probes, picks, names, ctx, pool,
                  mask_hashes=None):
    """Evaluate each layout once, optionally retaining per-image balanced-probe hashes."""
    packed = torch.from_numpy(picks.transpose(1, 0, 2).copy()).to(ctx.device)
    checks = [torch.isfinite(prefix).all()]
    labels = [[] for _ in probes]
    fingerprints = [hashlib.sha256() for _ in probes]
    # One extraction per layout. Both original probes see exactly the same features.
    for selected in packed.unbind():
        features = _features(model, images, prefix, selected)
        checks.append(torch.isfinite(features).all())
        for i, probe in enumerate(probes):
            pred = dense_argmax(features, selected, probe, size=target.shape[-2:], chunk_size=8)
            if pred.dtype not in (torch.int32, torch.int64) or pred.shape != target.shape:
                raise ValueError("Invalid class tensor")
            checks.append(((pred >= 0) & (pred < 150)).all())
            host = pred.to(torch.uint8).cpu()
            labels[i].append(pool.submit(image_counts, host, target, 150))
            actual = host[real].contiguous().numpy()
            fingerprints[i].update(actual.tobytes())
            if mask_hashes is not None and i == 0:
                mask_hashes.append([hashlib.sha256(row).hexdigest() for row in actual])
    if not torch.stack(checks).all():
        raise FloatingPointError("Nonfinite activation or invalid class")
    return [dict(methods=names, ids=np.asarray(ids)[real.numpy()], sites=picks[real.numpy()].astype(np.int16),
                 counts=np.stack([f.result() for f in futures], axis=1)[real.numpy()],
                 predictions_sha256=h.hexdigest()) for h, futures in zip(fingerprints, labels, strict=True)]


def merge_outputs(root, identity, ids, source):
    """Validate the complete score matrix including the real tail on every chip."""
    result, native, layouts = {}, [], None
    for name in READOUTS:
        files = [root / f"{name}-rank{i}.npz" for i in range(4)]
        panel = merge_ranks(files, ids, identity=digest([identity, name]), k=K)
        if tuple(panel["methods"]) != NAMES:
            raise ValueError("Unexpected policy order")
        if layouts is None:
            layouts = panel["sites"]
            require_d2(layouts)
        elif not np.array_equal(layouts, panel["sites"]):
            raise ValueError("Readout arms used different sites")
        data = panel["counts"]
        if (data.shape != (len(ids), len(NAMES), 2, 150) or data.dtype.kind not in "iu"
                or data.min() < 0 or data.max() > 518**2 or (data[:, :, 0] > data[:, :, 1]).any()):
            raise ValueError("Invalid intersection or union counts")
        pixels = data.sum(axis=(2, 3))
        if (pixels != pixels[:, :1]).any():
            raise ValueError("Policy pixel totals disagree")
        native.append(data[:, [NAMES.index(s + "_native") for s in SOURCES]])
        result[name] = panel
    controls = [NAMES.index(s + "_native") for s in SOURCES]
    check_native(source, ids, layouts[:, controls], np.stack(native, axis=1))
    return result


def _scan(args, ctx, policies, probes, source, loader, cache, penalty, info, run):
    out = args.output
    identity = digest(info)
    results = []
    with ThreadPoolExecutor(4) as pool:
        def process(batch):
            results.append(score(batch, policies, args.seed, probes, cache, penalty, ctx, pool))
        _time_loop(loader, ctx, "score", out, process)
    with coordinated(ctx, "write panels"):
        predictions = {}
        for j, name in enumerate(READOUTS):
            rows = [r[j] for r in results]
            save_rank(out / f"{name}-rank{ctx.rank}.npz", rows,
                      identity=digest([identity, name]), rank=ctx.rank, k=K)
            predictions[name] = digest([r["predictions_sha256"] for r in rows])
        write_json(out / f"predictions-{ctx.rank}.json", predictions)
    _barrier(ctx)
    with coordinated(ctx, "score verification"):
        if ctx.is_main:
            _verify(args, info, source, identity, run)
    _barrier(ctx)


def _verify(args, info, source, identity, run):
    out = args.output
    ids = source["ids"][:info["eval_count"]]
    merged = merge_outputs(out, identity, ids, source)
    metrics = {}
    body = {}
    for arm, panel in merged.items():
        body[arm] = {k: panel[k] for k in ("shard_sha256", "selection_sha256")}
        body[arm]["predictions_sha256"] = digest([_read(out / f"predictions-{i}.json")[arm]
                                                   for i in range(4)])
        for i, method in enumerate(NAMES):
            metrics[f"{arm}/{method}_miou_pct"] = 100 * miou(panel["counts"][:, i])
    times = {}
    for phase, n in (("occupancy", info["fit_count"]), ("score", len(ids))):
        rows = [_read(out / f"{phase}-time-{rank}.json") for rank in range(4)]
        times[phase] = rows
        seconds = max(t["stop_unix"] for t in rows) - min(t["start_unix"] for t in rows)
        metrics[f"{phase}/span_s"] = seconds
        metrics[f"{phase}/recipients_per_s"] = n / seconds
    report = dict(metrics=metrics, panels=body, seconds=times,
                  fit_shards=[_checksum(out / f"fit-{rank}.npz") for rank in range(4)],
                  prior_sha256=_checksum(out / "occupancy.json"))
    write_json(out / "scoring.json", report)
    run.log(metrics)
    run.summary.update(metrics)
    print("Native parity on the real rows verified for both readouts", flush=True)


def _profile(args, ctx, policies, probe, penalty, loader, run):
    """Separate profile of one corrected SoftWhere scorer, after scientific scoring."""
    from .wandb_xprof import XProfCapture

    path = args.output / "xprof" / f"rank-{ctx.rank}"
    with coordinated(ctx, "profile capture"):
        with (closing(iter(loader)) as rows, torch.no_grad(), _fp32_matmuls(),
              XProfCapture(ctx.device, args.output.name, 8, enabled=True, start_step=3,
                           active_steps=5, profile_dir=path) as trace):
            for step in range(8):
                with trace.step_context(step, label="corrected_soft"):
                    images = next(rows)[0].contiguous().to(ctx.device)
                    with _selector_precision(ctx.device):
                        prefix, logits = policies._scores(images, f"t2{args.seed}_d2")
                    selected = _pick(correct(_host_scores(logits).numpy(), penalty[0]))
                    sites = torch.from_numpy(selected).to(ctx.device)
                    features = _features(policies, images, prefix, sites)
                    dense_argmax(features, sites, probe, chunk_size=8).to(torch.uint8).cpu()
                    synchronize(ctx.device)
    _barrier(ctx)
    with coordinated(ctx, "trace validation"):
        if not any(p.stat().st_size > 0 for p in path.rglob("*.xplane.pb")):
            raise RuntimeError("Missing rank trace")
    with coordinated(ctx, "trace upload"):
        if ctx.is_main:
            trace.log_to_wandb(run, title="Position-corrected SoftWhere with the balanced readout")
    _barrier(ctx)


def execute(args, ctx):
    from .wandb_xprof import finish_distributed_run, init_wandb_run

    policies, train, evaluation, hashes, _, cfg, groups = _prepare(args, ctx)
    source = archived((args.shared, args.dense), args.manifest, groups, args.seed)
    check_sources(source["config"], cfg)
    fit = [r.id for r in train]
    if (len(set(fit)) != 18176 or set(fit).intersection(source["ids"])
            or digest(fit) != source["config"]["training_order_sha256"]):
        raise ValueError("Fitting and calibration must use the original disjoint populations")
    if args.preflight:
        train, evaluation = train[:256], evaluation[:259]
    ids = [r.id for r in train]
    if [r.id for r in evaluation] != source["ids"][:len(evaluation)]:
        raise ValueError("Unexpected evaluation order")
    start = time.perf_counter()
    cache = recipient_plan(source, args.seed, len(evaluation), ctx.rank, ctx.world_size)
    prep = time.perf_counter() - start
    probes = [_probe(path, source["provenance"][arm]["receipt"], args.seed, ctx.device)
              for arm, path in zip(READOUTS, (args.shared, args.dense), strict=True)]
    info = dict(mode="disruption", preflight=args.preflight, seed=args.seed, world_size=4,
                commit=cfg["commit"], batch=32, k=K, distance=2, loader=args.loader, score_chunk=8,
                fit_count=len(train), eval_count=len(evaluation), updates=0, profile="soft_corrected",
                readouts=list(READOUTS), methods=list(NAMES), manifest_sha256=MANIFEST_SHA256,
                fit_order=digest(ids), calibration_order=digest(source["ids"][:len(evaluation)]),
                checkpoints=cfg["checkpoints"], sources=source["provenance"])
    _open_output(args.output, info, False, ctx)
    write_json(args.output / f"layout-{ctx.rank}.json", dict(seconds=prep, keys=len(cache)))
    with init_wandb_run(name=args.output.name, job_type="dense-replay", device=ctx.device,
                        enabled=ctx.is_main, config=info, tags=["ade150", "layout", "score-only",
                                                               "preflight" if args.preflight else "calibration"]) as run:
        fit = loader_for(args.loader, train, hashes, args.seed, ctx, 32, 2)
        penalty = estimate(fit, ctx, policies, args, ids)
        loader = loader_for(args.loader, evaluation, hashes, args.seed, ctx, 32, 2)
        _scan(args, ctx, policies, probes, source, loader, cache, penalty, info, run)
        _profile(args, ctx, policies, probes[0], penalty, loader, run)
        if ctx.is_main:
            outcome = dict(identity=digest(info), scoring_sha256=digest(_read(args.output / "scoring.json")),
                           updates=0, parity=True, profile=True)
            run.summary.update(outcome)
            write_json(args.output / "metrics.json", dict(config=info, result=outcome,
                                                         wandb_url=run.url, wandb_id=run.id))
    finish_distributed_run(ctx)
    if ctx.is_main:
        write_json(args.output / "complete.json", outcome)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--seed", type=int, choices=(42, 43), required=True)
    p.add_argument("--preflight", action="store_true")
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
        with ray_client(args.loader):
            execute(args, ctx)
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
