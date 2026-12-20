"""Run one preregistered role on the existing four-chip host."""

import argparse
import os
from pathlib import Path
import re
import time

from .dense_audit import digest, write_json
from .dense_budget import BUDGETS, METHODS, BudgetRequest, encode_panel, observe
from .dense_budget_batch import burst, collect_bursts
from .dense_budget_latency import collect, measure, timing
from .dense_budget_probes import probe_rank, read_probes
from .dense_budget_proof import ROLES, bind_passes, check_passes, design, hardware
from .dense_budget_score import audit_prediction, score_report
from .dense_engine import _checksum, _fp32_matmuls
from .dense_hybrid_latency import _rgb
from .dense_mask_latency import benchmark
from .dense_mask_parity import check_graph, reference
from .dense_mask_screen import graph_count
from .dense_mask_xprof import xplanes
from .dense_ownership_run import device_record, profile_receipt
from .dense_parity import _read
from .dense_physical_audit import isolated_profiles, profile_checks
from .dense_physical_reference import score_rank
from .dense_physical_run import set_inputs
from .dense_replay import _barrier, _open_output, _prepare
from .dense_shift_inputs import archived, check_sources
from .dense_shift_run import _probe, coordinated
from .device_utils import cleanup_distributed, init_distributed


def authenticate(args, ctx, train, evaluation, cfg, groups):
    seed, role = args.seed, args.role
    source = archived((args.shared, args.dense), args.manifest, groups, seed, include_donors=True)
    check_sources(source["config"], cfg)
    keys = source["ids"]
    if ([r.id for r in evaluation] != keys or len(keys) != 2019 or len(train) != 18176
            or len({source["scenes"][k] for k in keys}) != 2010
            or digest([r.id for r in train]) != cfg["training_order_sha256"]
            or cfg["donor_sha256"] != source["donor_sha256"]):
        raise ValueError("Wrong development population")
    proof = source["provenance"]["shared"]["receipt"]
    probe = _probe(args.shared, proof, seed, ctx.device)
    roots = [args.archives / g / f"budget-{s}" for g, s in zip(args.passes, (42, 43))]
    pins = [_checksum(path / "complete.json") for path in roots]
    if role == "drift":
        from .dense_budget_drift import prepare_drift
        return prepare_drift(args, source, probe, roots, pins, cfg["commit"])
    plan, info = design(source, seed, role, cfg["commit"], pins)
    truth = reference(args.archives, source, seed) if ctx.is_main else None
    if ctx.is_main and roots:
        truth = check_passes(roots, seed, source, cfg["commit"], truth)
    return probe, plan, info, truth, roots


def execute(args, ctx):
    from .wandb_xprof import finish_distributed_run, init_wandb_run

    seed, role, root = args.seed, args.role, args.output
    start = time.monotonic_ns()
    model, train, evaluation, _, _, cfg, groups = _prepare(args, ctx)
    keys = [r.id for r in evaluation]
    with coordinated(ctx, "authenticating the batch-one references"):
        probe, plan, info, truth, roots = authenticate(args, ctx, train, evaluation, cfg, groups)
    _open_output(root, info, False, ctx)
    smoke = role == "smoke"
    if smoke:
        subset = [k for block in plan["blocks"] for k in block["keys"]] + plan["warm"]
        if ctx.is_main:
            indices = [keys.index(k) for k in subset]
            truth = {k: x[indices] for k, x in truth.items()}
        keys = subset
    with init_wandb_run(name=f"width-{seed}-{role}", job_type="dense-replay", device=ctx.device,
                        config=info, enabled=ctx.is_main, tags=["ade150", "pr53", role]) as run:
        with coordinated(ctx, "checking physical inputs"), _fp32_matmuls():
            request = BudgetRequest(model, probe, seed, ctx.device)
            key = plan["warm"][0]
            graphs = graph_count()
            rec = next(r for r in evaluation if r.id == key)
            shapes = observe(request, _rgb(rec), key)
            check_graph(request, graphs)
            write_json(root / f"shape-{ctx.rank}.json", shapes)
            write_json(root / f"chip-{ctx.rank}.json", device_record(ctx.rank))
            if ctx.is_main:
                write_json(root / "schedule.json", plan)
        _barrier(ctx)
        report = {}
        with coordinated(ctx, "checking four physical bindings"):
            device = hardware(root)
            boot = digest(Path("/proc/sys/kernel/random/boot_id").read_text().strip())
            if ctx.is_main:
                bind_passes(roots, root, device, boot, start, run.id)

        if smoke or role == "score":
            with coordinated(ctx, "checking the full mask and ranking"):
                score_rank(request, evaluation, info, keys, ctx.rank, root,
                           budgets=BUDGETS, check=audit_prediction, encode=encode_panel)
            with coordinated(ctx, "joining score shards"):
                if ctx.is_main:
                    truth, report = score_report(root, info, keys, truth)

        if smoke or role == "probe":
            with coordinated(ctx, "paired pixel probes"):
                probe_rank(request, evaluation, keys, info, ctx.rank, root)
            with coordinated(ctx, "checking intervention receipts"):
                if ctx.is_main:
                    _, evidence = read_probes(root, info, keys, truth)
                    report.setdefault("metrics", {}).update(evidence["metrics"])
                    report["probes"] = evidence["probes"]

        if smoke or role in ("A", "B"):
            benchmark(request, evaluation, plan, ctx, root, graphs, names=METHODS, measure_block=measure)
            with coordinated(ctx, "authenticating latency"):
                if ctx.is_main:
                    if smoke:
                        ns, _, report["blocks"] = collect(root, plan, keys, truth)
                        report["metrics"]["audit/timed"] = int(ns.size)
                    else:
                        report = timing(root, plan, keys, truth)

        if smoke or role == "burst":
            burst(ctx, request, evaluation, root, plan, smoke=smoke)
            with coordinated(ctx, "checking burst receipts"):
                if ctx.is_main and not smoke:
                    report = collect_bursts(root, plan, keys, truth)

        if role == "drift":
            from .dense_budget_drift import collect_drift, drift_rank
            with coordinated(ctx, "reproducing the archived predictions"):
                drift_rank(request, evaluation, plan, truth, roots[-1], root, info, ctx.rank)
            with coordinated(ctx, "checking pixel drift"):
                if ctx.is_main:
                    report = collect_drift(root, roots[-1], info, plan, keys, truth)

        if info["profile_by_rank"]:
            trace = isolated_profiles(ctx, root, run, request, evaluation, plan, info, defer_log=True)
            with coordinated(ctx, "independent profile checks"):
                if ctx.is_main:
                    report = profile_checks(root, plan, info, truth, keys,
                                            methods=METHODS, budgets=BUDGETS)
                    profiles = profile_receipt(root, info["profile_by_rank"])
                    write_json(root / "profiles.json", profiles)
                    report.update(profiles_sha256=digest(profiles),
                                  metrics={"audit/exact": 1, "audit/profile_requests": 32,
                                           "audit/active": 20})
        with coordinated(ctx, "checking compilation and device bindings"):
            check_graph(request, graphs)
            if device_record(ctx.rank) != device["chips"][ctx.rank]:
                raise ValueError("TPU binding changed")
        with coordinated(ctx, "recording final metrics"):
            if ctx.is_main:
                if info["profile_by_rank"]:
                    title = f"Isolated B1 · {info['profile_by_rank'][0]} · balanced readout"
                    trace.log_to_wandb(run, title=title, xplanes=xplanes(root, profiles))
                report["span"] = [start, time.monotonic_ns()]
                report["host"] = boot
                report.update(device=device)
                write_json(root / "scoring.json", report)
                outcome = dict(identity=digest(info), scoring_sha256=digest(report),
                               profile=bool(info["profile_by_rank"]), updates=0,
                               wandb_id=run.id, wandb_url=run.url)
                run.log(report["metrics"])
                run.summary.update({**report["metrics"], **outcome})
                write_json(root / "metrics.json", dict(config=info, result=outcome,
                                                       wandb_url=run.url, wandb_id=run.id))
    finish_distributed_run(ctx)
    with coordinated(ctx, "recording completion"):
        if ctx.is_main:
            write_json(root / "complete.json", outcome)


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--seed", type=int, choices=(42, 43), required=True)
    p.add_argument("--role", choices=(*ROLES, "drift"), required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--archives", type=Path, default=Path("personal"))
    p.add_argument("--passes", nargs=2, default=[])
    p.add_argument("--burst-group")
    args = p.parse_args()
    if (args.role == "drift") != (args.burst_group is not None):
        p.error("Supply --burst-group only for the drift audit")
    groups = args.passes + ([args.burst_group] if args.burst_group is not None else [])
    if any(not re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9_-]*", g) for g in groups):
        p.error("Invalid study group name")
    set_inputs(args)
    os.umask(0o077)
    ctx = init_distributed()
    try:
        execute(args, ctx)
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
