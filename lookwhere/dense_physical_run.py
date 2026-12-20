"""Independent B1 panels and serialized timing with post-measurement XProf."""

import argparse
import os
from pathlib import Path
import re

import numpy as np

from .dense_audit import digest, write_json
from .dense_engine import _checksum, _fp32_matmuls
from .dense_gap_inputs import COMMIT, load_inputs
from .dense_gap_run import B1
from .dense_hybrid_latency import _rgb, benchmark, read_blocks, summarize_timing
from .dense_hybrid_run import confirmed, profile
from .dense_ownership import session
from .dense_ownership_run import bindings, device_record, profile_receipt
from .dense_parity import _read
from .dense_physical import BUDGETS, METHODS, PhysicalRequest, audit_layouts, encode_sites, inspect_widths
from .dense_physical_audit import (
    configuration, grid_pass, grid_report, isolated_profiles, profile_checks,
)
from .dense_physical_reference import archived_controls, merge, score_rank
from .dense_physical_stats import quality, timing_stats
from .dense_replay import _barrier, _open_output, _prepare
from .dense_shift_inputs import archived, check_sources
from .dense_shift_run import _probe, coordinated
from .device_utils import cleanup_distributed, init_distributed


def design(source, seed, role, commit, *, ref_sha=None, preflight=False):
    if (seed not in B1 or role not in ("reference", "A", "B")
            or (preflight and role != "A")
            or ((role == "reference" or preflight) != (ref_sha is None))):
        raise ValueError("Unexpected phase, seed or reference")
    keys = source["ids"]
    plan = session(keys, source["scenes"], seed, preflight, role == "B", policies=METHODS)
    # Each method gets its own five-step profile for each seed across A and B.
    start = {"reference": 0, "A": 0, "B": 4}[role]
    targets = list(METHODS[start:start+4])
    if seed == 43:
        targets = targets[2:] + targets[:2]
    cfg = dict(mode="physical", seed=seed, role=role, preflight=preflight, commit=commit,
               world_size=4, distance=2, inference_batch=1, methods=list(METHODS), widths=BUDGETS,
               calibrated=len(keys), timed_scenes=0 if role == "reference" else
               sum(len(b["keys"]) for b in plan["blocks"]), source_commit=COMMIT,
               single_sha256=B1[seed][1], reference_sha256=ref_sha, profile_by_rank=targets,
               checkpoints=source["config"]["checkpoints"], readout="shared", updates=0,
               probe_sha256=source["provenance"]["shared"]["receipt"]["readout_sha256"],
               calibration_order=digest(keys), plan_sha256=digest(plan))
    return plan, cfg


def physical_receipt(root):
    shapes = [_read(root / f"shape-{rank}.json") for rank in range(4)]
    if any(s != shapes[0] for s in shapes) or set(shapes[0]) != set(METHODS):
        raise ValueError("Missing or inconsistent width checks")
    for m, width in BUDGETS.items():
        x = shapes[0][m]
        if (x["prefix"] != 5 or x["sequence"] != [1, width + 5, 768]
                or x["sparse"] != [1, width, 768]):
            raise ValueError("Unexpected DINOv2 token count")
    return dict(widths=shapes[0], chips=bindings(root))


def load_reference(root, source, previous, seed, commit):
    plan, expected = design(source, seed, "reference", commit)
    info, report = confirmed(root)
    if info != expected or _read(root / "schedule.json") != plan:
        raise ValueError("Incompatible physical B1 reference")
    truth, checks = merge(root, info, source["ids"], previous)
    if (checks["panels"] != report["panels"] or physical_receipt(root) != report["device"]
            or any(report["metrics"][k] != v for k, v in checks["metrics"].items())):
        raise ValueError("Reference masks, chips or feature hashes changed")
    return truth


def collect(root, plan, truth, keys):
    blocks = read_blocks(root, plan, truth["sites"], truth["masks"], truth["counts"], keys,
                         policies=METHODS, audit=audit_layouts)
    warm = [_read(root / f"warm-{i}.json") for i in range(4)]
    if any(set(v) != set(METHODS) or any(len(x) != len(plan["warm"]) or min(x) <= 0
                                        for x in v.values()) for v in warm):
        raise ValueError("Missing or invalid warmup receipts")
    summary = summarize_timing(blocks, truth["counts"], warm, policies=METHODS)
    if any(a[k] for a in summary.values() for k in ("site_changes", "mask_changes", "count_changes")):
        raise ValueError("Timed sites, mask or counts diverged from independent physical B1")
    ns = blocks["times_ns"]
    metrics = {"audit/exact": 1, "audit/timed": int(ns.size)}
    comparisons = timing_stats(ns) if len(ns) == 32 else {}
    for m, row in summary.items():
        metrics.update({f"{m}/{k}": v for k, v in row.items() if not isinstance(v, list)})
    for pair, result in comparisons.items():
        for k in ("pooled_median_ratio", "wins", "median_block_ratio", "joint_required_ms"):
            metrics[f"{pair}/{k}"] = result[k]
    return dict(metrics=metrics, summary=summary, comparisons=comparisons, blocks=blocks["hashes"],
                device=physical_receipt(root), warm_sha256=digest(warm))


def score_report(root, info, keys, previous, base):
    panel, report = merge(root, info, keys, previous)
    labels, scene, _, pins = load_inputs(base, info["seed"])
    if pins["calibration_order_sha256"] != digest(keys):
        raise ValueError("Label order mismatch")
    scores, _ = quality(labels, scene, panel)
    for name, table in scores["tables"].items():
        for method, value in zip(METHODS, table["percent"], strict=True):
            report["metrics"][f"quality_{method}/{name}_pct"] = value
    report.update(quality=scores, inputs=pins, device=physical_receipt(root))
    return panel, report


def execute(args, ctx):
    from .wandb_xprof import finish_distributed_run, init_wandb_run

    seed, root = args.seed, args.output
    model, train, evaluation, _, _, cfg, groups = _prepare(args, ctx)
    with coordinated(ctx, "authenticating physical B1 controls"):
        source = archived((args.shared, args.dense), args.manifest, groups, seed, include_donors=True)
        check_sources(source["config"], cfg)
        keys = source["ids"]
        if ([r.id for r in evaluation] != keys or len(train) != 18176
                or digest([r.id for r in train]) != cfg["training_order_sha256"]
                or cfg["donor_sha256"] != source["donor_sha256"]):
            raise ValueError("Study population mismatch")
        probe = _probe(args.shared, source["provenance"]["shared"]["receipt"], seed, ctx.device)
        role = "reference" if args.reference else ("B" if args.rotate else "A")
        ref = args.archives / args.source / f"physical-{seed}" if args.source else None
        reference_sha = _checksum(ref / "complete.json") if ref else None
        plan, info = design(source, seed, role, cfg["commit"], ref_sha=reference_sha, preflight=args.preflight)
        ref_commit = cfg["commit"]
        if args.audit_role:
            ref_commit = _read(ref / "run.json")["commit"]
            info = configuration(info, args.audit_role, ref_commit)
            role = args.audit_role
        if ctx.is_main:
            previous = archived_controls(args.archives, source, seed)
            if ref:
                truth = load_reference(ref, source, previous, seed, ref_commit)
    _open_output(root, info, False, ctx)
    title = f"physical-{seed}-{role}" + ("-pre" if args.preflight else "")
    with init_wandb_run(name=title, job_type="dense-replay", device=ctx.device, config=info,
                        enabled=ctx.is_main, tags=["ade150", "pr51", "physical", role]) as run:
        with coordinated(ctx, "physical width checks"), _fp32_matmuls():
            request = PhysicalRequest(model, probe, seed, ctx.device)
            key = plan["warm"][0]
            shapes = inspect_widths(request, _rgb(evaluation[keys.index(key)]), key)
            write_json(root / f"shape-{ctx.rank}.json", shapes)
            write_json(root / f"chip-{ctx.rank}.json", device_record(ctx.rank))
            if ctx.is_main:
                write_json(root / "schedule.json", plan)
        _barrier(ctx)
        with coordinated(ctx, "checking physical ownership"):
            physical_receipt(root)
        if not ref:
            recipients = ([k for b in plan["blocks"] for k in b["keys"]] if args.preflight else keys)
            with coordinated(ctx, "independent full-width scoring"):
                score_rank(request, evaluation, info, recipients, ctx.rank, root)
            _barrier(ctx)
            with coordinated(ctx, "authenticating ordered B1 outputs"):
                if ctx.is_main:
                    if args.preflight:
                        subset = [keys.index(k) for k in recipients]
                        old = {k: v[subset] for k, v in previous.items()}
                        truth, small = merge(root, info, recipients, old)
                    else:
                        truth, report = score_report(root, info, keys, previous, args.archives.parent)
            _barrier(ctx)
        if args.audit_role:
            with coordinated(ctx, "cached versus live grid"), _fp32_matmuls():
                grid_pass(request, evaluation, info, ctx.rank, root, ref)
            _barrier(ctx)
            with coordinated(ctx, "grid parity on all chips"):
                if ctx.is_main:
                    report = grid_report(root, info, truth, physical_receipt(root))
        elif not args.reference:
            benchmark(request, evaluation, plan, ctx, root, policies=METHODS, encode_sites=encode_sites)
            with coordinated(ctx, "parity against physical B1"):
                if ctx.is_main:
                    report = collect(root, plan, truth, recipients if args.preflight else keys)
                    if args.preflight:
                        report["smoke_panel"] = small
        if not args.audit_role:
            with coordinated(ctx, "record unprofiled outputs"):
                if ctx.is_main:
                    write_json(root / "scoring.json", report)
        _barrier(ctx)
        if args.audit_role:
            isolated_profiles(ctx, root, run, request, evaluation, plan, info)
        else:
            profile(ctx, root, run, request, evaluation, plan, info["profile_by_rank"])
        with coordinated(ctx, "verify and publish run"):
            if ctx.is_main:
                if args.audit_role:
                    report.update(profile_checks(root, plan, info, truth, keys, report))
                    write_json(root / "scoring.json", report)
                proof = profile_receipt(root, info["profile_by_rank"])
                write_json(root / "profiles.json", proof)
                outcome = dict(identity=digest(info), scoring_sha256=digest(report),
                               profile=True, profiles_sha256=digest(proof), updates=0)
                run.log(report["metrics"])
                run.summary.update({**report["metrics"], **outcome})
                write_json(root / "metrics.json", dict(config=info, result=outcome,
                                                      wandb_url=run.url, wandb_id=run.id))
    finish_distributed_run(ctx)
    with coordinated(ctx, "recording completion"):
        if ctx.is_main:
            write_json(root / "complete.json", outcome)


def set_inputs(args):
    """Match PR44 materialization, input manifests and pixel preprocessing."""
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


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--seed", type=int, choices=(42, 43), required=True)
    p.add_argument("--audit", dest="audit_role", choices=("C", "D"), help="Separate verification and serial XProf only")
    p.add_argument("--rotate", action="store_true")
    p.add_argument("--preflight", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--archives", type=Path, default=Path("personal"))
    p.add_argument("--reference", action="store_true")
    p.add_argument("--source", help="Authenticated reference group for a full timing session")
    args = p.parse_args()
    if (sum((args.reference, args.preflight, bool(args.source))) != 1
            or (args.source and not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", args.source))
            or (args.rotate and not args.source) or (args.audit_role and (not args.source or args.rotate))):
        p.error("Use reference, preflight, or a source for timing or isolated audit")
    set_inputs(args)
    os.umask(0o077)
    ctx = init_distributed()
    try:
        execute(args, ctx)
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
