"""Score ownership, border or rank-blended layouts and verify live single-image policies separately."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path

import numpy as np
import torch

from . import dense_border as border, dense_ranked as ranked
from .dense_audit import digest, write_json
from .dense_conditioning import MANIFEST_SHA256, READOUTS
from .dense_disruption import K
from .dense_engine import _checksum, _fp32_matmuls, _inputs
from .dense_hybrid import METHODS
from .dense_hybrid_latency import Request, benchmark, read_blocks, summarize_timing
from .dense_hybrid_run import confirmed, profile, read_panel, save_panel
from .dense_loader import loader_for, ray_client
from .dense_ownership import CELLS, ROLES, reference, session, verify_cells
from .dense_parity import _read
from .dense_replay import _barrier, _open_output, _prepare
from .dense_shift_inputs import archived, check_sources
from .dense_shift_run import _maps, _pick, _probe, _time_loop, coordinated, score_layouts
from .dense_stats import miou
from .device_utils import cleanup_distributed, init_distributed


TIMED = ("same", "rotate")
REPLAY = {"border": border, "ranked": ranked}


def settings(source, ref, plan, seed, role, commit, preflight, *, study="ownership"):
    if study != "ownership" and study not in REPLAY:
        raise ValueError("Unknown K72 study")
    timed = role in TIMED
    n = 259 if preflight else 2019
    profiles = ["soft_native", "soft_gap8", "matched_native", "matched_gap8"]
    methods = METHODS if timed else CELLS
    extra = {}
    if study in REPLAY:
        methods = REPLAY[study].METHODS
        if study == "ranked":
            profiles = ranked.profiles(seed, role)
            extra.update(selection_rule=ranked.RULE, score_weight=.5, score_source="slot",
                         shuffle="joint-initial-legal-ring", rank_ties="midrank-distance-id")
        else:
            profiles = list(border.PROFILES)
        extra.update(profile_batch=1, profile_readout="shared", profile_concurrent_chips=4,
                     scene_order_sha256=digest(sorted(ref["units"])))
        if timed:
            extra["single_sha256"] = ref["single_sha256"]
    shift = 0 if study == "ranked" else ROLES.index(role)
    return dict(**extra, mode=study, role=role, commit=commit, world_size=4, k=K, distance=2,
                seed=seed, preflight=preflight, eval_count=n, batch=1 if timed else 32,
                inference_batch=8 if role == "score" else 1, loader="decoded-rgb" if timed else "ray-cached",
                workers=0 if timed else 2, methods=list(methods), updates=0,
                profile_by_rank=profiles[shift:] + profiles[:shift], plan_sha256=digest(plan),
                readouts=["shared"] if timed else list(READOUTS), clusters=ref["clusters"],
                archive_receipts=ref["receipts"], donor_sha256=source["donor_sha256"],
                manifest_sha256=MANIFEST_SHA256, checkpoints=source["config"]["checkpoints"],
                calibration_order=digest(source["ids"][:n]), sources=source["provenance"])


def unpack(batch, ctx, probe, width):
    """Ray transports eight rows per rank. Slice *before* any B1 model operation."""
    images, target, keys, _, real, _ = _inputs(batch, ctx.device, probe)
    n = int(real.sum())
    if len(images) != 8 or not real[:n].all() or real[n:].any() or width not in (1, 8):
        raise ValueError("Bad physical batch or tail")
    for i in range(0, n, width):
        s = slice(i, i + width)
        yield images[s], target[s], keys[s], real[s]


def device_record(rank):
    """Capture Linux accelerator bindings outside timing, without collecting other paths."""
    groups = set()
    for fd in Path("/proc/self/fd").glob("*"):
        try:
            path = fd.readlink()
        except OSError:
            continue
        if path.parent == Path("/dev/vfio") and path.name.isdigit():
            groups.add(int(path.name))
    pci = sorted(d.name for group in groups
                 for d in Path(f"/sys/kernel/iommu_groups/{group}/devices").glob("*"))
    return dict(rank=rank, vfio_groups=sorted(groups), pci=pci)


def device_ids(records):
    """A rank number alone cannot establish a unique physical TPU assignment."""
    if (len(records) != 4 or [row["rank"] for row in records] != list(range(4))
            or any(len(x["pci"]) != 1 or len(x["vfio_groups"]) != 1 or not x["pci"][0]
                   for x in records)
            or len({x["pci"][0] for x in records}) != 4
            or len({x["vfio_groups"][0] for x in records}) != 4):
        raise ValueError("Missing, duplicate or ambiguous physical chip binding")
    return [row["pci"][0] for row in records]


def profile_receipt(root, methods):
    """Bind actual capture bytes and labeled steps independently of W&B publication."""
    if len(methods) != 4 or len(set(methods)) != 4:
        raise ValueError("Expected four distinct profile policies")
    proof = []
    for rank, method in enumerate(methods):
        folder = root / "xprof" / f"rank-{rank}"
        plane, = folder.rglob("*.xplane.pb")
        trace, = folder.rglob("*.trace.json")
        expected = {f"{method}#{step}" for step in range(3, 8)}
        events = _read(trace)["traceEvents"]
        spans = [event for event in events if event.get("name") in expected]
        if (len(spans) != 5 or {e["name"] for e in spans} != expected or not plane.stat().st_size
                or any(not 0 < e.get("dur", 0) < float("inf") for e in spans)):
            raise ValueError("Incomplete XProf steps")
        proof.append(dict(rank=rank, method=method, active=len(spans),
                          xplane_sha256=_checksum(plane), trace_sha256=_checksum(trace)))
    if len(proof) != 4:
        raise ValueError("Expected four profiles")
    return proof


def bindings(root):
    records = [_read(root / f"chip-{r}.json") for r in range(4)]
    device_ids(records)
    return records


def rank_audit(root, ids):
    """Examine the physical tail before joining across ranks."""
    for r in range(4):
        expected = [k for i, k in enumerate(ids) if (i // 8) % 4 == r]
        for name in READOUTS:
            with np.load(root / f"{name}-rank{r}.npz", allow_pickle=False) as z:
                if int(z["rank"]) != r or z["ids"].tolist() != expected:
                    raise ValueError("Incorrect real rows or rank padding")


def collect_score(out, source, ref, info):
    ids = source["ids"][:info["eval_count"]]
    rank_audit(out, ids)
    methods = tuple(info["methods"])
    panels, masks, pins = read_panel(out, info, ids, methods)
    proof = {}
    if info["mode"] == "ranked":
        proof["selection"] = ranked.verify_cells(out, panels, masks, source, ref, info)
    else:
        verify = border.verify_cells if info["mode"] == "border" else verify_cells
        verify(panels, masks, source, ref, info["role"])
    times = [_read(out / f"score-time-{r}.json") for r in range(4)]
    seconds = max(t["stop_unix"] for t in times) - min(t["start_unix"] for t in times)
    metrics = {"score/span_s": seconds, "score/recipients_per_s": len(ids) / seconds,
               "audit/reference_exact": 1}
    if "selection" in proof:
        for m, counts in proof["selection"]["ties_by_step"].items():
            metrics[f"ranking/{m}_ties_pct"] = 100 * sum(counts) / (len(ids) * 8)
    if info["mode"] in REPLAY:
        for start, maps in border.PAIRS:
            fraction = border.binding(ref["panel"][:len(ids)], start, maps).mean()
            metrics[f"geometry/{methods[start].split('_')[0]}_binding_pct"] = 100 * float(fraction)
    for name, data in panels.items():
        for j, m in enumerate(methods):
            metrics[f"{name}/{m}_miou_pct"] = 100 * miou(data["counts"][:, j])
    return dict(metrics=metrics, panels=pins, times=times, chips=bindings(out), **proof), panels, masks


@torch.no_grad()
@_fp32_matmuls()
def replay(out, ctx, model, probes, source, ref, info, loader):
    lookup = {k: j for j, k in enumerate(source["ids"])}
    rows, stamps, map_batches = [], [], []
    methods = tuple(info["methods"])
    native = [methods.index(f"{m}_native" if info["mode"] in REPLAY else f"{m}_native_own")
              for m in ("soft", "matched")]
    with ThreadPoolExecutor(4) as pool:
        def step(batch):
            for images, target, keys, real in unpack(batch, ctx, probes[0], info["inference_batch"]):
                # Padding receives a legal throwaway layout and is excluded by the real mask.
                ix = [lookup[k] if valid else 0 for k, valid in zip(keys, real.tolist(), strict=True)]
                sites = ref["panel"][ix]
                prefix, maps = _maps(model, images, info["seed"])
                for j, raw in enumerate(maps):
                    if not np.array_equal(_pick(raw)[real.numpy()], sites[real.numpy(), native[j]]):
                        raise ValueError("Live selector disagrees with the archived native layout")
                if info["mode"] == "ranked":
                    original = np.concatenate(maps, 1)
                    sites = ranked.panel(sites, maps, keys, info["seed"], real.numpy())
                    if original.tobytes() != np.concatenate(maps, 1).tobytes():
                        raise ValueError("Selection mutated the live score maps")
                    map_batches.append(original[real.numpy()])
                hashes = []
                rows.append(score_layouts(images, target, keys, real, model, prefix, probes,
                                          sites, methods, ctx, pool, hashes))
                stamps.append(np.asarray(hashes, dtype="U64").T)
        _time_loop(loader, ctx, "score", out, step)
    if info["mode"] == "ranked":
        with coordinated(ctx, "private FP32 score receipts"):
            with (out / f"maps-{ctx.rank}.npz").open("xb") as stream:
                np.savez(stream, identity=digest(info), rank=ctx.rank,
                         ids=np.concatenate([row[0]["ids"] for row in rows]),
                         maps=np.concatenate(map_batches))
    save_panel(out, ctx, info, rows, stamps)
    with coordinated(ctx, "rechecking reference counts"):
        if ctx.is_main:
            report, _, _ = collect_score(out, source, ref, info)
            write_json(out / "scoring.json", report)


def collect_timing(root, source, ref, plan, *, study="ownership"):
    policy = REPLAY.get(study)
    methods = policy.METHODS if policy else METHODS
    kwargs = dict(policies=methods, audit=policy.audit_panel) if policy else {}
    expected = ref["single"] if policy else ref
    blocks = read_blocks(root, plan, expected["sites"], expected["masks"], expected["counts"],
                         source["ids"], **kwargs)
    warm = [_read(root / f"warm-{r}.json") for r in range(4)]
    if any(set(w) != set(methods) or any(len(v) != len(plan["warm"]) or min(v) <= 0
                                        for v in w.values()) for w in warm):
        raise ValueError("Incomplete timing warmups")
    values = summarize_timing(blocks, expected["counts"], warm, policies=methods)
    metrics = {f"{m}/{k}": v for m, a in values.items() for k, v in a.items()
               if not isinstance(v, list)}
    metrics["audit/exact"] = int(all(m["site_changes"] == m["mask_changes"] == m["count_changes"] == 0
                                      for m in values.values()))
    return dict(metrics=metrics, timing=values, blocks=blocks["hashes"], chips=bindings(root),
                warm_sha256=digest(warm)), blocks


def bind_single(root, source, ref, seed, commit, preflight, *, study="border"):
    """Require an authenticated standalone replay at the same seed, shape and revision."""
    plan = session(source["ids"][:259 if preflight else 2019], source["scenes"], seed, preflight,
                   False, policies=REPLAY[study].METHODS)
    expected = settings(source, ref, plan, seed, "single", commit, preflight, study=study)
    cfg, report = confirmed(root)
    if cfg != expected or _read(root / "schedule.json") != plan:
        raise ValueError("Unexpected independent B1 source")
    proof = profile_receipt(root, cfg["profile_by_rank"])
    if (proof != _read(root / "profiles.json")
            or _read(root / "complete.json")["profiles_sha256"] != digest(proof)):
        raise ValueError("Independent B1 profiles changed")
    rebuilt, panels, masks = collect_score(root, source, ref, cfg)
    if rebuilt != report:
        raise ValueError("Independent B1 scores changed")
    shared = panels["shared"]
    ref["single"] = dict(sites=shared["sites"], counts=shared["counts"], masks=masks)
    ref["single_sha256"] = _checksum(root / "complete.json")


def execute(args, ctx):
    from .wandb_xprof import finish_distributed_run, init_wandb_run

    model, train, evaluation, hashes, _, cfg, groups = _prepare(args, ctx)
    with coordinated(ctx, "authentication"):
        source = archived((args.shared, args.dense), args.manifest, groups, args.seed, include_donors=True)
        check_sources(source["config"], cfg)
        if ([r.id for r in evaluation] != source["ids"] or len(set(r.id for r in train)) != 18176
                or digest([r.id for r in train]) != cfg["training_order_sha256"]
                or cfg["donor_sha256"] != source["donor_sha256"]):
            raise ValueError("Unexpected calibration or fit population")
        policies = METHODS
        prepare = reference
        if args.study in REPLAY:
            policy = REPLAY[args.study]
            policies, prepare = policy.METHODS, policy.reference
        ref = prepare(args.archives, source, args.seed, args.role)
        if args.single_from:
            bind_single(args.single_from, source, ref, args.seed, cfg["commit"], args.preflight,
                        study=args.study)
        if args.preflight:
            evaluation = evaluation[:259]
        plan = session([r.id for r in evaluation], source["scenes"], args.seed,
                       args.preflight, args.role == "rotate", policies=policies)
        info = settings(source, ref, plan, args.seed, args.role, cfg["commit"], args.preflight,
                        study=args.study)
        probes = [_probe(p, source["provenance"][arm]["receipt"], args.seed, ctx.device)
                  for arm, p in zip(READOUTS, (args.shared, args.dense), strict=True)]
    root = args.output
    _open_output(root, info, False, ctx)
    title = f"{args.study}-{args.role}-{args.seed}" + ("-pre" if args.preflight else "")
    tags = ["ade150", args.study, args.role, "preflight" if args.preflight else "calibration"]
    with init_wandb_run(name=title, job_type="dense-replay", device=ctx.device,
                        enabled=ctx.is_main, config=info, tags=tags) as run:
        with coordinated(ctx, "frozen evaluation plan"):
            request = Request(model, probes[0], args.seed, ctx.device)
            write_json(root / f"chip-{ctx.rank}.json", device_record(ctx.rank))
            if ctx.is_main:
                write_json(root / "schedule.json", plan)
                print("Frozen schedule", info["plan_sha256"], flush=True)
        _barrier(ctx)
        with coordinated(ctx, "verifying physical owners"):
            bindings(root)
        if args.role in TIMED:
            benchmark(request, evaluation, plan, ctx, root, policies=policies)
            with coordinated(ctx, "comparing complete B1 predictions"):
                if ctx.is_main:
                    report, _ = collect_timing(root, source, ref, plan, study=args.study)
                    write_json(root / "scoring.json", report)
        else:
            loader = loader_for(args.loader, evaluation, hashes, args.seed, ctx, 32, 2)
            replay(root, ctx, model, probes, source, ref, info, loader)
        _barrier(ctx)
        profile(ctx, root, run, request, evaluation, plan, info["profile_by_rank"])
        with coordinated(ctx, "summary"):
            if ctx.is_main:
                report = _read(root / "scoring.json")
                proof = profile_receipt(root, info["profile_by_rank"])
                write_json(root / "profiles.json", proof)
                outcome = dict(identity=digest(info), scoring_sha256=digest(report), updates=0,
                               profile=True, profiles_sha256=digest(proof))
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
    p.add_argument("--role", choices=ROLES, required=True)
    p.add_argument("--study", choices=("ownership", *REPLAY), default="ownership")
    p.add_argument("--single-from", type=Path)
    p.add_argument("--archives", type=Path, default=Path("personal"))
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
    if (args.study in REPLAY and args.role in TIMED) != (args.single_from is not None):
        p.error("--single-from is required only for border or ranked timing")
    os.umask(0o077)
    ctx = init_distributed()
    try:
        with ray_client("native" if args.role in TIMED else args.loader):
            execute(args, ctx)
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
