"""Rebuild the PR #53 evidence from the private training calibration archives."""

import argparse
from hashlib import blake2b
import os
from pathlib import Path
import re
import shlex
from tempfile import TemporaryDirectory

import numpy as np

from .dense_audit import digest
from .dense_budget import BUDGETS, METHODS
from .dense_budget_batch import collect_bursts
from .dense_budget_latency import collect, timing
from .dense_budget_probes import PROBES, read_probes
from .dense_budget_proof import design, hardware
from .dense_budget_score import score_report
from .dense_engine import _checksum
from .dense_gap_report import ORDER, require
from .dense_mask_parity import reference
from .dense_mask_report import rotations, turns
from .dense_mask_run import confirmed
from .dense_mask_xprof import xplanes
from .dense_overlap import load_overlap
from .dense_ownership_run import device_ids, profile_receipt
from .dense_parity import _read
from .dense_physical_audit import profile_checks, valid_interval
from .dense_shift_inputs import archived


SEEDS = (42, 43)
STUDY = (tuple((s, "score") for s in SEEDS) + ORDER
         + tuple((s, role) for role in ("probe", "burst") for s in SEEDS)
         + tuple((s, f"P{i}") for s in SEEDS for i in range(4)))
STOPS = {"score": 2, "timing": 6, "probe": 8, "burst": 10, "profiles": len(STUDY)}


def check_job(root, source, seed, role, commit, scores):
    """Rebuild the exact expected invocation and cross-check its evidence."""
    args = ["./tpu/run_tpu_dist.sh", "-m", "lookwhere.dense_budget_run",
            "--seed", str(seed), "--role", role]
    pins = []
    if role != "score":
        require(len(scores) == 2, "Both seed references are required")
        args += ["--passes", *(r["root"].parent.name for r in scores)]
        pins = [r["receipt"] for r in scores]
    plan, cfg = design(source, seed, role, commit, pins)
    args += ["--output", f"personal/{root.parent.name}/budget-{seed}"]
    require(shlex.split(root.with_suffix(".command").read_text()) == args, "Wrong launch command")
    info, report = confirmed(root, device_check=hardware)
    require(info == cfg and _read(root / "schedule.json") == plan, "Changed schedule or configuration")
    complete = _read(root / "complete.json")
    require(complete["profile"] == bool(cfg["profile_by_rank"]), "Profile flag mismatch")
    log = root.with_suffix(".log").read_text(errors="replace")
    require(not re.search(r"SLICE_FAILURE|Traceback|SIGSEGV|core dumped|\[__(?:graph_breaks|recompiles)\]|"
                          r"CPU fallback|falls? back to CPU|falling back to CPU", log, re.I),
            "Failure, graph break, recompile or device fallback")
    lock = _checksum(Path("uv.lock"))
    require((root.parent / "lock.sha256").read_text().split() == [lock, "uv.lock"], "Wrong uv lock")
    return dict(root=root, plan=plan, config=cfg, report=report, receipt=_checksum(root / "complete.json"),
                lock=lock, packages=_checksum(root.parent / "packages.txt"), run=complete["wandb_id"],
                url=complete["wandb_url"], wall=int(root.with_suffix(".wall").read_text()))


def _neighbors(site):
    y, x = divmod(site, 37)
    return {r*37+c for r in range(max(0, y-1), min(37, y+2))
            for c in range(max(0, x-1), min(37, x+2))}


_CELLS = set(range(37**2))
_FOOTPRINTS = tuple(_neighbors(site) for site in range(37**2))


def _choices(path, width, step):
    """Rebuild the eligibility at step and the first fallback, including the unused tail."""
    require(len(path) == len(set(path)) == width
            and all(type(site) is int and site in _CELLS for site in path), "Illegal sites or fallback tail")
    available = _CELLS.copy()
    before = None
    for i, site in enumerate(path):
        if not available:
            return i, before
        require(site in available, "Illegal selection before fallback")
        if i == step:
            before = available.copy()
        available.difference_update(_FOOTPRINTS[site])
    return width, before


def audit_choice(row, width):
    """Validate the geometry and priority of every exclusion, independently of its label."""
    native, t = row["original"], row["step"]
    count, available = _choices(native, width, t)
    require(available and len(available) == row["eligible"], "Wrong eligible count or fallback slot")
    neighbors = (available & _FOOTPRINTS[native[t]]) - {native[t]}
    if count < width or not neighbors:
        expected = "original: fallback" if count < width else "no eligible neighbor"
        require(row["skip"] == expected and "exchange" not in row and "replay" not in row,
                "Incorrect original exclusion")
        return count
    require("exchange" in row and "replay" in row, "Missing neighbor intervention")
    direct, replay = row["exchange"], row["replay"]
    require(len(direct) == width and direct[t] in neighbors and replay[:t+1] == direct[:t+1]
            and direct[:t] == native[:t] and direct[t+1:] == native[t+1:], "Unmatched forced decision")
    a, b = row["original_score"], row["alternative_score"]
    require(np.isfinite([a, b]).all() and (a > b or a == b and native[t] < direct[t]),
            "Incorrect score order or tie")
    replay_count, _ = _choices(replay, width, t)
    conflict = not _FOOTPRINTS[direct[t]].isdisjoint(native[t+1:])
    # The oracle checks exchange legality before it checks replay exhaustion.
    expected = "exchange: illegal" if conflict else "replay: fallback" if replay_count < width else None
    require(row["skip"] == expected, "Incorrect suffix exclusion")
    return count


def decision_slots(keys, seed, probes):
    """Rebuild the registered draw over nonfallback decisions, preserving every attempt."""
    for key, records in zip(keys, probes, strict=True):
        h = blake2b(f"{seed}:0:{key!r}".encode(), digest_size=16)
        draw = int.from_bytes(h.digest(), "big")
        for m, width in PROBES.items():
            row = records[m]
            choices = audit_choice(row, width)
            require(row["step"] == draw % choices, "Decision draw changed")


def check_prefixes(sites):
    """All fresh widths must share the first map's picks up to their own quota."""
    first = sites[:, METHODS.index("soft72")]
    for j, m in enumerate(METHODS):
        if m.startswith("soft"):
            n = BUDGETS[m] // 4
            require(np.array_equal(sites[:, j, :n], first[:, :n]), "Different first-map prefixes")


def recheck(job, data):
    """Re-evaluate the hashed raw observations, including the untimed control paths."""
    root, plan, cfg = job["root"], job["plan"], job["config"]
    role, report = cfg["role"], job["report"]
    keys = data["source"]["ids"]
    intervals = []
    if role == "score":
        data["panel"], expected = score_report(root, cfg, keys, data["previous"])
        check_prefixes(data["panel"]["sites"])
    elif role == "probe":
        data["probes"], expected = read_probes(root, cfg, keys, data["panel"])
        decision_slots(keys, cfg["seed"], data["probes"])
    elif role == "burst":
        expected = collect_bursts(root, plan, keys, data["panel"])
        for r in range(4):
            rows = _read(root / f"bursts-{r}.json")
            intervals.extend(row["interval"] for row in rows)
    elif role in ("A", "B"):
        turns(root / "warmup", 4, digest(plan))
        turns(root, 32, digest(plan))
        expected = timing(root, plan, keys, data["panel"])
        ns, first, pins = collect(root, plan, keys, data["panel"])
        require(pins == expected["blocks"], "Timing changed under recheck")
        job.update(ns=ns, first=first)
        for r in range(4):
            intervals.extend(_read(root / f"warm-{r}.json")["intervals"])
        for i in range(32):
            with np.load(root / f"block-{i}.npz", allow_pickle=False) as z:
                intervals.extend(z["intervals"].reshape(-1, 2).tolist())
    else:
        methods = cfg["profile_by_rank"]
        turns(root / "profile-turns", 4, digest([plan, methods]))
        expected = profile_checks(root, plan, cfg, data["panel"], keys, methods=METHODS, budgets=BUDGETS)
        captures = profile_receipt(root, methods)
        require(captures == _read(root / "profiles.json"), "Changed XProf receipt")
        xplanes(root, captures)
        job["profiles"] = captures
        expected.update(profiles_sha256=digest(captures),
                        metrics={"audit/exact": 1, "audit/profile_requests": 32, "audit/active": 20})
        intervals = expected["capture_windows_ns"]
    a, b = report["span"]
    require(all(a < t < u < b for t, u in intervals), "Observed work outside recorded job")
    require({k: v for k, v in report.items() if k not in ("host", "span", "device")} == expected,
            "Observation or recomputed metrics mismatch")


def cohort(jobs):
    """One revision, physical host, environment and serialized execution."""
    require(len(jobs) in STOPS.values() and
            tuple((j["config"]["seed"], j["config"]["role"]) for j in jobs) == STUDY[:len(jobs)],
            "Wrong count or study order")
    for field in ("receipt", "url", "run"):
        require(len({j[field] for j in jobs}) == len(jobs), "Repeated completion or W&B identity")
    first = jobs[0]
    host = first["report"]["host"]
    binding = device_ids(first["report"]["device"]["chips"])
    require(re.fullmatch("[a-f0-9]{64}", host), "Invalid boot marker")
    last = 0
    for j in jobs:
        report = j["report"]
        require(j["wall"] > 0 and valid_interval(report["span"]) and last < report["span"][0],
                "Overlapping, reversed or empty execution")
        last = report["span"][1]
        require(report["host"] == host and device_ids(report["device"]["chips"]) == binding,
                "Changed host or PCI assignment")
        require(j["lock"] == first["lock"] and j["packages"] == first["packages"]
                and j["config"]["commit"] == first["config"]["commit"], "Mixed software")
    require(first["config"]["probe_sha256"] != jobs[1]["config"]["probe_sha256"], "Reused readout")
    if len(jobs) >= 6:
        rotations(jobs[:6])
    if len(jobs) == len(STUDY):
        for seed in SEEDS:
            methods = [p["method"] for j in jobs if j["config"]["seed"] == seed
                       for p in j.get("profiles", [])]
            require(sorted(methods) == sorted(METHODS), "Incomplete per-seed profile coverage")


# The original group names are reserved for the already published calibration pair.
PUBLISHED = {
    "pr53-score42": "5dea4323ca4984b0d813b8b817e8c32854a179ea5432d78c942b1908ed1bf997",
    "pr53-score43": "3247cea20c1100fe096d281bd1e85344cf4cf6229ed74f2d21136babbdcf876a",
}


def verify(base, tags, commit):
    require(re.fullmatch("[a-f0-9]{40}", commit), "Supply the complete measured revision")
    require(len(set(tags)) == len(tags) and len(tags) in STOPS.values()
            and all(re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9_-]*", t) for t in tags), "Invalid study groups")
    if PUBLISHED.keys() & set(tags):
        require(tuple(tags[:2]) == tuple(PUBLISHED) and
                all(_checksum(base / tag / f"budget-{seed}/complete.json") == PUBLISHED[tag]
                    for seed, tag in zip(SEEDS, tags[:2], strict=True)), "Replaced published score pair")
    groups = load_overlap(base / "ade-neighbors", audit=base / "ade-audit")
    jobs, data = [], {}
    for tag, (seed, role) in zip(tags, STUDY[:len(tags)], strict=True):
        if seed not in data:
            roots = tuple(base / f"pr44-r{kind}{seed}" / f"pilot-{seed}" for kind in ("fast", "dense"))
            source = archived(roots, base / "readout44/release/quality.json", groups, seed, include_donors=True)
            data[seed] = dict(source=source, previous=reference(base, source, seed))
        state = data[seed]
        job = check_job(base / tag / f"budget-{seed}", state["source"], seed, role, commit, jobs[:2])
        recheck(job, state)
        jobs.append(job)
    cohort(jobs)
    require(set(data[42]["source"]["ids"]) == set(data[43]["source"]["ids"]), "Changed population")
    return jobs, data


def export(base, output, jobs, data):
    from .dense_budget_tables import tables

    require(len(jobs) == len(STUDY), "Refuse a partial export")
    output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    with TemporaryDirectory(dir=output.parent, prefix=".budget-") as stage:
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
    p.add_argument("--groups", nargs="+", required=True, help="Group names in measurement order")
    dest = p.add_mutually_exclusive_group(required=True)
    dest.add_argument("--through", choices=STOPS, help="Recheck the specified complete prefix, without export")
    dest.add_argument("--output", type=Path, help="New directory for aggregate tables")
    args = p.parse_args()
    os.umask(0o077)
    if len(args.groups) != STOPS[args.through or "profiles"]:
        p.error("Require all groups through the requested phase")
    jobs, data = verify(args.archives, args.groups, args.commit)
    print("Verified", len(jobs), "jobs and", sum(len(j.get("profiles", [])) for j in jobs), "profiles")
    if args.output:
        export(args.archives, args.output, jobs, data)
        print("Exported", args.output)


if __name__ == "__main__":
    main()
