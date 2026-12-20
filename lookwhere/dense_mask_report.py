"""Authenticate PR #52 from the private calibration archives before aggregate export."""

import argparse
import os
from pathlib import Path
import re
import shlex
from tempfile import TemporaryDirectory

from .dense_audit import digest
from .dense_engine import _checksum
from .dense_gap_report import ORDER, require
from .dense_mask_latency import collect, schedule
from .dense_mask_lookup import ROLES, SOURCE, lookup_profiles, lookup_schedule, lookup_summary
from .dense_mask_parity import PINS, reference, score_receipts
from .dense_mask_request import LABELS
from .dense_mask_run import confirmed
from .dense_mask_stats import timing
from .dense_mask_xprof import targets, xplanes
from .dense_overlap import load_overlap
from .dense_ownership_run import device_ids, profile_receipt
from .dense_ownership_stats import verify_rotation
from .dense_parity import _read
from .dense_physical import METHODS
from .dense_physical_audit import profile_checks, valid_interval
from .dense_shift_inputs import archived


SEEDS = (42, 43)
CAPTURES = tuple((s, f"P{i}") for s in SEEDS for i in range(8))
PASSES = tuple((s, "parity") for s in SEEDS)
STUDY = PASSES + ORDER + CAPTURES
LOOKUP = (tuple((s, "LP") for s in SEEDS) + tuple((s, "L"+r) for s, r in ORDER)
          + tuple((s, f"L{i}") for s in SEEDS for i in range(4)))


def turns(folder, n, signature):
    """Authenticate the exact number of serialized owners including warmup."""
    require({p.name for p in folder.glob("block-*.done")} == {f"block-{i}.done" for i in range(n)},
            "Missing or extra turn")
    for i in range(n):
        require(_read(folder / f"block-{i}.done") == dict(plan=signature, rank=i % 4, block=i, ok=True),
                "Wrong owner, order or plan")


def lookup_log(log):
    """Allow just the initial width change."""
    require(not re.search(r"SLICE_FAILURE|Traceback|SIGSEGV|core dumped|\[__graph_breaks\]|"
                          r"CPU fallback|falls? back to CPU|falling back to CPU", log, re.I),
            "Failure, graph break or fallback")
    guards = [line for line in log.splitlines() if "[__recompiles]" in line]
    reason = "'sites' size mismatch at index 1. expected 72, actual 64"
    for rank in range(4):
        lines = [line for line in guards if f"[rank{rank}]" in line]
        require(sum("Recompiling function " in line for line in lines) == 1
                and any("Recompiling function pack " in line for line in lines)
                and sum(reason in line for line in lines) == 1,
                f"Wrong packing guard on rank {rank}")
    require(len(guards) == 12, "Extra graph guard")


def check_job(root, source, seed, role, commit, parity):
    """Rebuild the expected launch independently of its on-disk configuration."""
    keys = source["ids"]
    require(len(keys) == 2019 and len({source["scenes"][k] for k in keys}) == 2010, "Split changed")
    lookup = role in ROLES
    make_plan = lookup_schedule if lookup else schedule
    plan = make_plan(keys, source["scenes"], seed, role)
    methods = targets(seed, role) if role.startswith("P") else []
    cfg = dict(mode="mask-projection", commit=commit, seed=seed, role=role, world_size=4,
               inference_batch=1, mask="eager_bounded", projection="WHC256", distance=2,
               calibrated=2019, reference_sha256=PINS[seed], calibration_order=digest(keys),
               checkpoints=source["config"]["checkpoints"], updates=0,
               probe_sha256=source["provenance"]["shared"]["receipt"]["readout_sha256"],
               plan_sha256=digest(plan), profile_by_rank=methods)
    if lookup:
        methods = lookup_profiles(seed, role)
        cfg.update(profile_by_rank=methods, projection="compiled_lookup", pack_sha256=SOURCE)
    args = ["./tpu/run_tpu_dist.sh", "-m", "lookwhere.dense_mask_run",
            "--seed", str(seed), "--role", role]
    if role not in ("parity", "LP"):
        require(len(parity) == 2, "Require both independent passes")
        args.extend(["--passes", *(r["root"].parent.name for r in parity)])
        cfg["parity_sha256"] = [r["receipt"] for r in parity]
    actual = shlex.split(root.with_suffix(".command").read_text())
    require(actual[:-1] == [*args, "--output"] and root.name == f"mask-{seed}"
            and actual[-1] == f"personal/{root.parent.name}/mask-{seed}",
            "Unexpected launch")
    info, report = confirmed(root)
    if lookup:
        lookup_log(root.with_suffix(".log").read_text(errors="replace"))
    require(info == cfg and _read(root / "schedule.json") == plan, "Changed inputs, code or schedule")
    complete = _read(root / "complete.json")
    graphs = 2 if lookup else 0
    require(complete["profile"] == bool(methods) and report["graphs"] == [graphs] * 4, "Profile or graph mismatch")
    require(all(_read(root / f"graphs-{i}.json") == {"unique": graphs} for i in range(4)),
            "Missing or changed graph record")
    lock = _checksum(Path("uv.lock"))
    require((root.parent / "lock.sha256").read_text().split() == [lock, "uv.lock"], "Dependency drift")
    return dict(root=root, plan=plan, config=cfg, report=report, receipt=_checksum(root / "complete.json"),
                lock=lock, packages=_checksum(root.parent / "packages.txt"),
                run=complete["wandb_id"], url=complete["wandb_url"], wall=int(root.with_suffix(".wall").read_text()))


def recheck(job, source, truth):
    root, plan, cfg = job["root"], job["plan"], job["config"]
    report, keys = job["report"], source["ids"]
    methods = cfg["profile_by_rank"]
    if methods:
        turns(root / "profile-turns", 4, digest([plan, methods]))
        expected = profile_checks(root, plan, cfg, truth, keys, method_for=lambda x: x.split("__")[1])
        profiles = profile_receipt(root, methods)
        require(profiles == _read(root / "profiles.json"), "Changed capture receipt")
        xplanes(root, profiles)
        job["profiles"] = profiles
        expected.update(profiles_sha256=digest(profiles),
                        metrics={"audit/exact": 1, "audit/profile_requests": 32, "audit/active": 20})
        intervals = expected["capture_windows_ns"]
    elif cfg["role"] in ("parity", "LP"):
        expected = score_receipts(root, cfg, keys, list(range(len(keys))), truth)
        intervals = [_read(root / f"rows-{i}.json")["interval"] for i in range(4)]
    else:
        turns(root / "warmup", 4, digest(plan))
        lookup = cfg["role"] in ROLES
        turns(root, 16 if lookup else 32, digest(plan))
        ns, first, hashes = collect(root, plan, keys, truth, lookup=lookup)
        expected = lookup_summary(ns, first) if lookup else timing(ns, first)
        expected.update(blocks=hashes)
        expected["metrics"].update({"audit/exact": 1, "audit/timed": int(ns.size)})
        job.update(ns=ns, first=first)
        # Linux perf_counter_ns and monotonic_ns have the same origin on this host.
        intervals = timing_bounds(root, plan)
        job["windows"] = intervals[1:]
    start, stop = report["span"]
    require(all(start < a < b < stop for a, b in intervals), "Observed work outside job window")
    require({k: v for k, v in report.items() if k not in ("device", "span", "host", "graphs")} == expected,
            "Receipt or recomputed statistics mismatch")


def timing_bounds(root, plan):
    import numpy as np

    intervals = [(_read(root / "warm-0.json")["intervals"][0][0],
                  _read(root / "warm-3.json")["intervals"][-1][-1])]
    for i, block in enumerate(plan["blocks"]):
        for panel in block["panels"]:
            with np.load(root / f"block-{i}-{panel}.npz", allow_pickle=False) as z:
                t = z["intervals"]
                intervals.append((int(t.flat[0]), int(t.flat[-1])))
    return intervals


def cohort(jobs, *, lookup=False):
    """All launches are serialized on one boot. No run or completion may count twice."""
    study = LOOKUP if lookup else STUDY
    require(len(jobs) in (2, 6, len(study)) and
            tuple((j["config"]["seed"], j["config"]["role"]) for j in jobs) == study[:len(jobs)],
            "Expected paired passes, complete timing or the full series")
    for key in ("receipt", "run", "url"):
        require(len({j[key] for j in jobs}) == len(jobs), "Repeated completion or W&B identity")
    first = jobs[0]
    host = first["report"]["host"]
    binding = device_ids(first["report"]["device"]["chips"])
    require(re.fullmatch("[a-f0-9]{64}", host), "Invalid boot marker")
    last = 0
    for j in jobs:
        report = j["report"]
        require(j["wall"] > 0 and valid_interval(report["span"]) and last < report["span"][0],
                "Invalid or overlapping execution")
        last = report["span"][1]
        require(report["host"] == host and device_ids(report["device"]["chips"]) == binding,
                "Changed host or PCI binding")
        require(j["lock"] == first["lock"] and j["packages"] == first["packages"]
                and j["config"]["commit"] == first["config"]["commit"], "Mixed software revisions")
    require(first["config"]["probe_sha256"] != jobs[1]["config"]["probe_sha256"], "Reused readout")


def rotations(jobs, *, lookup=False):
    a42, b42, b43, a43 = jobs[2:6]
    for x, y in ((a42, b42), (a43, b43)):
        runs = {"same": x["report"]["device"], "rotate": y["report"]["device"]}
        require(verify_rotation([x["plan"], y["plan"]], runs) == (16 if lookup else 32), "Incomplete rotation")
    # The seed-43 panel assignments differ by construction. Recipients and Williams rows do not.
    for x, y in ((a42, a43), (b42, b43)):
        require(x["plan"]["warm"] == y["plan"]["warm"], "Warmup changed")
        for a, b in zip(x["plan"]["blocks"], y["plan"]["blocks"], strict=True):
            require(all(a[k] == b[k] for k in ("keys", "rank", "orders")), "Timing population changed")
    if len(jobs) == 6:
        return
    for seed in SEEDS:
        observed = [p["method"] for j in jobs[6:] if j["config"]["seed"] == seed for p in j["profiles"]]
        expected = [v + "__" + m for v in ("mask", "both") for m in METHODS] if lookup else LABELS
        require(sorted(observed) == sorted(expected), "Incomplete profile coverage")
        if lookup:
            ranks = {p["method"]: p["rank"] for j in jobs[6:] if j["config"]["seed"] == seed
                     for p in j["profiles"]}
            require(all(ranks["mask__"+m] == ranks["both__"+m] for m in METHODS), "Unpaired profiles")


def verify(base, tags, commit, *, lookup=False):
    study = LOOKUP if lookup else STUDY
    require(re.fullmatch("[a-f0-9]{40}", commit), "Supply full measurement commit")
    require(len(set(tags)) == len(tags) and len(tags) in (2, 6, len(study))
            and all(re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9_-]*", t) for t in tags),
            "Invalid series, repeated group or unsafe path")
    groups = load_overlap(base / "ade-neighbors", audit=base / "ade-audit")
    jobs, data = [], {}
    for tag, (seed, role) in zip(tags, study[:len(tags)], strict=True):
        if seed not in data:
            roots = tuple(base / f"pr44-r{kind}{seed}" / f"pilot-{seed}" for kind in ("fast", "dense"))
            source = archived(roots, base / "readout44/release/quality.json", groups, seed, include_donors=True)
            data[seed] = source, reference(base, source, seed)
        source, truth = data[seed]
        job = check_job(base / tag / f"mask-{seed}", source, seed, role, commit, jobs[:2])
        recheck(job, source, truth)
        jobs.append(job)
    cohort(jobs, lookup=lookup)
    require(set(data[42][0]["ids"]) == set(data[43][0]["ids"]), "Calibration membership changed")
    if len(jobs) >= 6:
        rotations(jobs, lookup=lookup)
    return jobs, data


def export(base, output, jobs, data):
    from .dense_mask_tables import tables

    require(len(jobs) == len(STUDY), "No partial export")
    output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    with TemporaryDirectory(dir=output.parent, prefix=".mask-") as stage:
        ready = Path(stage) / "verified"
        ready.mkdir(mode=0o700)
        tables(base, ready, jobs, data)
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        ready.rename(output)


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--archives", type=Path, default=Path("personal"))
    p.add_argument("--commit", required=True)
    p.add_argument("--passes", nargs=2, default=["pr52-pass42b", "pr52-pass43"])
    p.add_argument("--sessions", nargs=4, default=["pr52-a42", "pr52-b42", "pr52-b43", "pr52-a43"])
    p.add_argument("--profiles", nargs="+", default=[f"pr52-{r.lower()}s{s}" for s, r in CAPTURES])
    p.add_argument("--lookup", action="store_true", help="Verify the separate compiled packing follow-up")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--parity-only", action="store_true")
    mode.add_argument("--timing-only", action="store_true")
    mode.add_argument("--output", type=Path)
    mode.add_argument("--verify-all", action="store_true")
    args = p.parse_args()
    if args.lookup and args.output:
        p.error("Primary tables do not include the separate lookup follow-up. Use --verify-all.")
    os.umask(0o077)
    tags = list(args.passes)
    if not args.parity_only:
        tags += args.sessions
    if args.output or args.verify_all:
        if len(args.profiles) != (8 if args.lookup else 16):
            p.error("Supply every profile group in launch order")
        tags += args.profiles
    jobs, data = verify(args.archives, tags, args.commit, lookup=args.lookup)
    if args.verify_all:
        print("Verified runs and isolated profiles", len(jobs), sum(len(j.get("profiles", [])) for j in jobs))
    for job in jobs[:2]:
        print("Checked", job["config"]["seed"], job["receipt"], job["report"]["metrics"])
    if args.timing_only:
        print("Checked four timing sessions")
    if args.output:
        export(args.archives, args.output, jobs, data)
        print("Verified four sessions and 64 profiles", args.output)


if __name__ == "__main__":
    main()
