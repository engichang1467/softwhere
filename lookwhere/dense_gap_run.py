"""Four-chip, single-owner B1 cost diagnostic with separate XProf capture."""

import argparse
import os
from pathlib import Path

import numpy as np

from . import dense_ranked
from .dense_audit import digest, write_json
from .dense_engine import _checksum
from .dense_gap_inputs import COMMIT
from .dense_gap_latency import comparison
from .dense_gap_timing import (
    METHODS, STAGES, CostRequest, audit_layouts, plan_for, stage_diagnostic,
)
from .dense_hybrid_latency import benchmark, read_blocks, summarize_timing
from .dense_hybrid_run import confirmed, profile, read_panel
from .dense_ownership_run import bindings, device_record, profile_receipt
from .dense_parity import _read
from .dense_replay import _barrier, _open_output, _prepare
from .dense_shift_inputs import archived, check_sources
from .dense_shift_run import _probe, coordinated
from .device_utils import cleanup_distributed, init_distributed


# The original B1 run at seed 43 was superseded. Only its verified retry may be used.
B1 = {
    42: ("b42", "cd364d3839aee73b1d8f7667d1830eeb7c0501093cc0c3a32de2e29b96d85001"),
    43: ("u43", "200b76a762a52d579158ae01b63c839441d284ff462403882aaa9dbfde48ff0a"),
}


def baseline(archives, source, seed):
    tag, receipt = B1[seed]
    root = archives / f"pr49-k72-{tag}" / f"ranked-{seed}"
    if _checksum(root / "complete.json") != receipt:
        raise ValueError("Unrecognized PR49 batch-one source")
    cfg, report = confirmed(root)
    ids = source["ids"]
    if (cfg["commit"] != COMMIT or cfg["mode"] != "ranked" or cfg["role"] != "single"
            or cfg["preflight"] or cfg["seed"] != seed or cfg["eval_count"] != 2019
            or cfg["inference_batch"] != 1 or cfg["calibration_order"] != digest(ids)
            or cfg["sources"] != source["provenance"] or cfg["checkpoints"] != source["config"]["checkpoints"]
            or tuple(cfg["methods"]) != dense_ranked.METHODS):
        raise ValueError("Batch-one population mismatch")
    panels, masks, pins = read_panel(root, cfg, ids, dense_ranked.METHODS)
    if pins != report["panels"]:
        raise ValueError("Batch-one outputs changed")
    source_cols = [dense_ranked.METHODS.index(k if k == "grid" else "soft_rank8") for k in METHODS]
    shared = panels["shared"]
    return dict(sites=shared["sites"][:, source_cols].astype(np.int64),
                masks=masks[:, source_cols], counts=shared["counts"][:, source_cols])


def read_stages(root, plan):
    rows, hashes = [], []
    sig = digest(plan)
    for i, block in enumerate(plan["blocks"]):
        folder = root / "stages"
        done = _read(folder / f"block-{i}.done")
        path = folder / f"block-{i}.json"
        item = _read(path)
        times = np.asarray(item["ns"])
        if (done != dict(plan=sig, rank=i % 4, block=i, ok=True)
                or item["plan"] != sig or item["block"] != i or item["rank"] != i % 4
                or tuple(item["components"]) != STAGES or times.dtype.kind not in "iu"
                or times.shape != (4, 2, len(STAGES)) or times.min() < 0
                or np.any(times[:, 0] == 0) or np.any(times[:, 1, 3:7] != 0)
                or np.any(times[:, 1, [0, 1, 2, 7, 8, 9, 10]] == 0)
                or item["keys_sha256"] != digest(block["keys"][:4])):
            raise ValueError("Invalid stage record")
        hashes.append(_checksum(path))
        rows.append(times)
    return np.stack(rows), hashes


def collect(root, plan, truth, ids):
    """Recompute checks before W&B publication and again for the pooled report."""
    blocks = read_blocks(root, plan, truth["sites"], truth["masks"], truth["counts"], ids,
                         policies=METHODS, audit=audit_layouts)
    warm = [_read(root / f"warm-{i}.json") for i in range(4)]
    if any(set(v) != set(METHODS) or any(len(x) != len(plan["warm"]) or min(x) <= 0
                                        for x in v.values()) for v in warm):
        raise ValueError("Missing or invalid warmup times")
    times = blocks["times_ns"]
    summary = summarize_timing(blocks, truth["counts"], warm, policies=METHODS)
    if any(a[k] for a in summary.values() for k in ("site_changes", "mask_changes", "count_changes")):
        raise ValueError("Measured paths diverged from independent batch-one references")
    stages, hashes = read_stages(root, plan)
    metrics = {"audit/exact": 1, "audit/timed": int(times.size),
               "audit/fenced": int(np.prod(stages.shape[:-1]))}
    comparisons = {}
    draws = np.random.default_rng(42).integers(32, size=(20_000, 32))
    for j, m in enumerate(METHODS):
        metrics.update({f"{m}/{k}": v for k, v in summary[m].items() if not isinstance(v, list)})
        if m != "grid" and len(times) == 32:
            info = comparison(times[:, :, j], times[:, :, 1], draws)
            comparisons[m] = info
            for k in ("pooled_median_ratio", "wins", "median_block_ratio", "joint_required_ms"):
                metrics[f"{m}/{k}"] = info[k]
        if j < 2:
            spans = stages[:, :, j]
            medians = np.median(spans, axis=(0, 1)) / 1e6
            metrics.update({f"stage_{m}/{k}_ms": float(x) for k, x in zip(STAGES, medians, strict=True)})
            metrics[f"stage_{m}/relative_time"] = float(np.median(spans.sum(2) / times[:, :4, j]))
    cache = [_read(root / f"cache-{r}.json") for r in range(4)]
    expected = len(plan["warm"])+len(times)*times.shape[1]//4
    for item in cache:
        if (item["entries"] != expected or item["sites_bytes"] != expected * 72 * 8
                or item["plans_bytes"] <= 0 or item["setup_ns"] <= 0):
            raise ValueError("Missing cache accounting")
    metrics["cache/mean_setup_ms"] = sum(c["setup_ns"] for c in cache)/4e6
    metrics["cache/mean_mib"] = sum(c["sites_bytes"] + c["plans_bytes"] for c in cache)/(4*2**20)
    return dict(metrics=metrics, summary=summary, comparisons=comparisons, stages=hashes, cache=cache,
                blocks=blocks["hashes"], chips=bindings(root), warm_sha256=digest(warm))


def execute(args, ctx):
    from .wandb_xprof import finish_distributed_run, init_wandb_run

    seed, root = args.seed, args.output
    model, train, evaluation, _, _, cfg, groups = _prepare(args, ctx)
    with coordinated(ctx, "authenticating PR49 B1 references"):
        source = archived((args.shared, args.dense), args.manifest, groups, seed, include_donors=True)
        check_sources(source["config"], cfg)
        keys = source["ids"]
        if ([r.id for r in evaluation] != keys or len(train) != 18176
                or digest([r.id for r in train]) != cfg["training_order_sha256"]
                or cfg["donor_sha256"] != source["donor_sha256"]):
            raise ValueError("Study population mismatch")
        truth = baseline(args.archives, source, seed)
        probe = _probe(args.shared, source["provenance"]["shared"]["receipt"], seed, ctx.device)
        plan = plan_for(keys, source["scenes"], seed, args.rotate, args.preflight)
        offset = 2 * (seed-42) + int(args.rotate)
        targets = list(METHODS[offset:] + METHODS[:offset])
        role = "B" if args.rotate else "A"
        info = dict(mode="gap-cost", seed=seed, role=role, preflight=args.preflight, commit=cfg["commit"],
                    world_size=4, k=72, distance=2, inference_batch=1, methods=list(METHODS),
                    calibrated=len(keys), timed_scenes=sum(len(b["keys"]) for b in plan["blocks"]),
                    single_sha256=B1[seed][1], source_commit=COMMIT, checkpoints=cfg["checkpoints"],
                    probe_sha256=source["provenance"]["shared"]["receipt"]["readout_sha256"],
                    calibration_order=digest(keys), plan_sha256=digest(plan), readout="shared",
                    updates=0, profile_by_rank=targets, fence_stages=list(STAGES))
    _open_output(root, info, False, ctx)
    title = f"gap-cost-{seed}-{role}" + ("-pre" if args.preflight else "")
    with init_wandb_run(name=title, job_type="dense-replay", device=ctx.device, config=info,
                        enabled=ctx.is_main, tags=["ade150", "pr50", "diagnostic", role]) as run:
        with coordinated(ctx, "private counterfactual geometry"):
            request = CostRequest(model, probe, seed, ctx.device)
            cache = request.prime(plan, ctx.rank, keys, truth["sites"][:, 0])
            write_json(root / f"cache-{ctx.rank}.json", cache)
            write_json(root / f"chip-{ctx.rank}.json", device_record(ctx.rank))
            if ctx.is_main:
                write_json(root / "schedule.json", plan)
        _barrier(ctx)
        with coordinated(ctx, "checking physical ownership"):
            bindings(root)
        benchmark(request, evaluation, plan, ctx, root, policies=METHODS)
        stage_diagnostic(request, evaluation, plan, ctx, root, truth)
        with coordinated(ctx, "checking B1 counts, order, masks and timings"):
            if ctx.is_main:
                report = collect(root, plan, truth, keys)
                write_json(root / "scoring.json", report)
        _barrier(ctx)
        profile(ctx, root, run, request, evaluation, plan, targets)
        with coordinated(ctx, "final report"):
            if ctx.is_main:
                proof = profile_receipt(root, targets)
                write_json(root / "profiles.json", proof)
                outcome = dict(identity=digest(info), scoring_sha256=digest(report),
                               profile=True, profiles_sha256=digest(proof), updates=0)
                run.log(report["metrics"])
                run.summary.update({**report["metrics"], **outcome})
                write_json(root / "metrics.json", dict(config=info, result=outcome,
                                                      wandb_url=run.url, wandb_id=run.id))
    finish_distributed_run(ctx)
    if ctx.is_main:
        write_json(root / "complete.json", outcome)


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--seed", type=int, choices=(42, 43), required=True)
    p.add_argument("--rotate", action="store_true")
    p.add_argument("--preflight", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--archives", type=Path, default=Path("personal"))
    args = p.parse_args()
    base = args.archives
    args.shared = base / f"pr44-rfast{args.seed}" / f"pilot-{args.seed}"
    args.dense = base / f"pr44-rdense{args.seed}" / f"pilot-{args.seed}"
    args.manifest = base / "readout44/release/quality.json"
    args.root, args.audit = base / "dense-data", base / "ade-audit"
    args.assets, args.groups = base / "dense-assets", base / "ade-neighbors"
    # Reproduce PR44 manifest fields. No Ray producers execute during timing.
    vars(args).update(mode="pilot", profile=True, loader="ray-cached", workers=2, chunk=1,
                      retain_pixels=True, profile_fit=False, transfer_window=1, score_chunk=8,
                      policy_batch=1, metric_workers=4, budgets=[16, 72, 128, 136, 219],
                      common=True, limit_fit=None, limit_eval=None)
    os.umask(0o077)
    ctx = init_distributed()
    try:
        execute(args, ctx)
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
