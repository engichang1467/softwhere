"""One locked mask and projection replay, cleanly separated from profile launches."""

import argparse
import os
from pathlib import Path
import re
import time

from .dense_audit import digest, write_json
from .dense_engine import _checksum, _fp32_matmuls
from .dense_hybrid_latency import _rgb
from .dense_mask_latency import benchmark, collect, schedule
from .dense_mask_lookup import ROLES, SOURCE, lookup_profiles, lookup_schedule, lookup_summary
from .dense_mask_parity import PINS, check_graph, hardware, reference, score, score_receipts
from .dense_mask_request import Replay, observe
from .dense_mask_screen import graph_count
from .dense_mask_stats import timing
from .dense_mask_xprof import targets, xplanes
from .dense_ownership_run import device_record, profile_receipt
from .dense_parity import _read
from .dense_physical_audit import isolated_profiles, profile_checks
from .dense_physical_run import set_inputs
from .dense_replay import _barrier, _open_output, _prepare
from .dense_shift_inputs import archived, check_sources
from .dense_shift_run import _probe, coordinated
from .dense_verify import _receipt
from .device_utils import cleanup_distributed, init_distributed


def confirmed(root, *, device_check=hardware):
    _receipt(root)
    info, report, result, meta = [_read(root / f"{x}.json") for x in ("run", "scoring", "complete", "metrics")]
    if ((root.parent / "commit").read_text().strip() != info["commit"]
            or result["identity"] != digest(info) or result["scoring_sha256"] != digest(report)
            or digest(_read(root / "schedule.json")) != info["plan_sha256"]
            or meta["result"] != result or meta["config"] != info or result["updates"] != 0
            or result["wandb_id"] != meta["wandb_id"] or result["wandb_url"] != meta["wandb_url"]
            or not meta["wandb_id"] or not meta["wandb_url"].endswith("/runs/" + meta["wandb_id"])
            or report["device"] != device_check(root)):
        raise ValueError("Invalid replay receipt")
    return info, report


def gate(archives, groups, info, keys, truth):
    """Require accepted full parity receipts from this revision on both seeds."""
    if len(groups) != 2 or any(not re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9_-]*", g) for g in groups):
        raise ValueError("Supply both fresh parity groups")
    lookup = info["role"] in ROLES
    pins = []
    for seed, group in zip((42, 43), groups, strict=True):
        root = archives / group / f"mask-{seed}"
        cfg, report = confirmed(root)
        if (cfg["role"] != ("LP" if lookup else "parity") or cfg["seed"] != seed or cfg["commit"] != info["commit"]
                or cfg["reference_sha256"] != PINS[seed] or cfg["calibrated"] != 2019
                or report["metrics"]["audit/verified"] != 2019 * 32 or report["metrics"]["audit/exact"] != 1):
            raise ValueError("Missing full parity on this revision")
        if lookup and (report["graphs"] != [2] * 4 or cfg.get("pack_sha256") != SOURCE
                       or cfg["projection"] != "compiled_lookup" or cfg["mask"] != "eager_bounded"):
            raise ValueError("Unverified lookup graphs or implementation")
        if [digest(_read(root / f"rows-{r}.json")) for r in range(4)] != report["receipts"]:
            raise ValueError("Missing or corrupt rank proof")
        if seed == info["seed"]:
            for field in ("probe_sha256", "checkpoints", "calibration_order", "mask", "projection"):
                if cfg[field] != info[field]:
                    raise ValueError(f"Incompatible parity {field}")
            proof = score_receipts(root, cfg, keys, list(range(len(keys))), truth)
            if any(report[k] != v for k, v in proof.items()):
                raise ValueError("Parity receipts changed")
        pins.append(_checksum(root / "complete.json"))
    return pins


def check_stage_worker(previous, rank, chip, host, now):
    """Bind each fenced diagnostic worker to the last authenticated parity job."""
    if (previous["host"] != host or previous["device"]["chips"][rank] != chip
            or now <= previous["span"][1]):
        raise ValueError("Changed host, rank binding or chronology for stage replay")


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
    make_plan = lookup_schedule if role in ROLES else schedule
    plan = make_plan(keys, source["scenes"], seed, role)
    info = dict(mode="mask-projection", commit=cfg["commit"], seed=seed, role=role, world_size=4,
                inference_batch=1, mask="screen" if role == "diagnose" else "eager_bounded", projection="WHC256",
                distance=2, calibrated=len(keys), reference_sha256=PINS[seed],
                calibration_order=digest(keys), checkpoints=source["config"]["checkpoints"],
                probe_sha256=proof["readout_sha256"], plan_sha256=digest(plan), updates=0,
                profile_by_rank=targets(seed, role) if role.startswith("P") else [])
    truth = reference(args.archives, source, seed) if ctx.is_main else None
    if role in ROLES:
        from .dense_mask_raw import verify_operators
        info["operators"] = verify_operators()
        if _checksum(Path(__file__).with_name("dense_mask_pack.py")) != SOURCE:
            raise ValueError("Unexpected lookup implementation")
        info.update(projection="compiled_lookup", pack_sha256=SOURCE, profile_by_rank=lookup_profiles(seed, role))
    if role == "stages":
        # Post-study diagnostics can only attach to the pinned historical passes.
        from .dense_mask_raw import MEASURED, verify_operators
        from .dense_mask_report import verify
        info["operators"] = verify_operators()
        if len(args.passes) != 2 or cfg["commit"] == MEASURED:
            raise ValueError("Expected a separate diagnostic with both historical passes")
        completed, _ = verify(args.archives, args.passes, MEASURED)
        boot = digest(Path("/proc/sys/kernel/random/boot_id").read_text().strip())
        check_stage_worker(completed[-1]["report"], ctx.rank, device_record(ctx.rank), boot, time.monotonic_ns())
        for field in ("probe_sha256", "checkpoints", "calibration_order", "mask", "projection"):
            if completed[seed-42]["config"][field] != info[field]:
                raise ValueError(f"Incompatible diagnostic {field}")
        info.update(measured=MEASURED, parity_sha256=[p["receipt"] for p in completed])
    elif role not in ("smoke", "parity", "LP", "diagnose"):
        if len(args.passes) != 2:
            raise ValueError("Need parity receipts")
        pins = [_checksum(args.archives / group / f"mask-{s}" / "complete.json")
                for s, group in zip((42, 43), args.passes, strict=True)]
        if ctx.is_main and gate(args.archives, args.passes, info, keys, truth) != pins:
            raise ValueError("Inconsistent parity pins")
        info["parity_sha256"] = pins
    return probe, plan, info, truth


def execute(args, ctx):
    from .wandb_xprof import finish_distributed_run, init_wandb_run

    seed, role, root = args.seed, args.role, args.output
    start = time.monotonic_ns()
    model, train, evaluation, _, _, cfg, groups = _prepare(args, ctx)
    keys = [r.id for r in evaluation]
    with coordinated(ctx, "authenticating the batch-one references"):
        probe, plan, info, truth = authenticate(args, ctx, train, evaluation, cfg, groups)
    _open_output(root, info, False, ctx)
    if role == "diagnose":
        from .dense_mask_diagnose import diagnose
        return diagnose(ctx, model, probe, evaluation, plan, info, root)
    # No ambient user paths or private receipts are included in the public run.
    with init_wandb_run(name=f"mask-{seed}-{role}", job_type="dense-replay", device=ctx.device,
                        config=info, enabled=ctx.is_main, tags=["ade150", "pr52", role]) as run:
        with coordinated(ctx, "measuring widths"), _fp32_matmuls():
            request = Replay(model, probe, seed, ctx.device)
            if role in ROLES:
                from .dense_mask_pack import LookupProjection
                request.project = LookupProjection(model.transfer.model.extractor.model, compile=True)
            key = plan["warm"][0]
            before = graph_count()
            shapes = observe(request, _rgb(evaluation[keys.index(key)]), key)
            graphs = graph_count()
            if graphs - before != (2 if role in ROLES else 0):
                raise ValueError("Unexpected projection graph count")
            write_json(root / f"shape-{ctx.rank}.json", shapes)
            write_json(root / f"chip-{ctx.rank}.json", device_record(ctx.rank))
            write_json(root / f"graphs-{ctx.rank}.json", {"unique": graphs - before})
            if ctx.is_main:
                write_json(root / "schedule.json", plan)
        _barrier(ctx)
        report = {}
        with coordinated(ctx, "verifying four unique chip owners"):
            device = hardware(root)
        if role in ("smoke", "parity", "LP"):
            indices = ([keys.index(k) for b in plan["blocks"] for k in b["keys"]]
                       if role == "smoke" else list(range(len(keys))))
            with coordinated(ctx, "checking every feature and mask byte"):
                score(request, evaluation, indices, root, info, ctx.rank, graphs)
            _barrier(ctx)
            with coordinated(ctx, "comparing every independent reference"):
                if ctx.is_main:
                    report = score_receipts(root, info, keys, indices, truth)
        if role in ("smoke", "A", "B", "LA", "LB"):
            benchmark(request, evaluation, plan, ctx, root, graphs)
            with coordinated(ctx, "authenticating the timing panels"):
                if ctx.is_main:
                    ns, first, hashes = collect(root, plan, keys, truth, lookup=role in ROLES)
                    if role != "smoke":
                        report = lookup_summary(ns, first) if role in ROLES else timing(ns, first)
                    report.update(blocks=hashes)
                    report["metrics"].update({"audit/exact": 1, "audit/timed": int(ns.size)})
        if role == "stages":
            from .dense_mask_stages import measure_stages
            report = measure_stages(ctx, request, evaluation, plan, info, root, truth)
        if info["profile_by_rank"]:
            trace = isolated_profiles(ctx, root, run, request, evaluation, plan, info, defer_log=True)
            with coordinated(ctx, "independent profile checks"):
                if ctx.is_main:
                    report = profile_checks(root, plan, info, truth, keys,
                                            method_for=lambda label: label.split("__")[1])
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
                report["host"] = digest(Path("/proc/sys/kernel/random/boot_id").read_text().strip())
                report.update(device=device, graphs=[_read(root / f"graphs-{i}.json")["unique"] for i in range(4)])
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
    p.add_argument("--role", choices=["smoke", "parity", "diagnose", "raw", "stages", "A", "B", *(f"P{i}" for i in range(8)), *ROLES],
                   required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--archives", type=Path, default=Path("personal"))
    p.add_argument("--passes", nargs=2, default=[])
    args = p.parse_args()
    if any(not re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9_-]*", g) for g in args.passes):
        p.error("Expected two study group names")
    set_inputs(args)
    os.umask(0o077)
    ctx = init_distributed()
    try:
        if args.role == "raw":
            from .dense_mask_raw import raw_audit
            raw_audit(args, ctx)
        else:
            execute(args, ctx)
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
