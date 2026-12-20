"""Authenticate the four physical B1 sessions and export de-identified timings."""

import argparse
import csv
import io
import os
import re
import shlex
from hashlib import sha256
from pathlib import Path

import numpy as np

from .dense_audit import digest, write_json
from .dense_engine import _checksum
from .dense_gap_inputs import COMMIT
from .dense_gap_run import B1, baseline, collect, read_stages
from .dense_gap_timing import METHODS, STAGES, plan_for
from .dense_hybrid_run import confirmed
from .dense_overlap import load_overlap
from .dense_ownership_run import device_ids, profile_receipt
from .dense_ownership_stats import compare_sessions, verify_rotation
from .dense_parity import _read
from .dense_shift_inputs import archived


ORDER = ((42, "A"), (42, "B"), (43, "B"), (43, "A"))
ARMS = tuple(m for m in METHODS if m != "grid")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def paired_deltas(ns):
    """Descriptive unadjusted 95% CIs for changes in the median block time."""
    require(ns.shape == (32, 32, len(METHODS)) and ns.dtype.kind == "i" and ns.min() > 0,
            "Expected 32 complete timing blocks")
    med = np.median(ns, axis=1)
    draws = np.random.default_rng(42).integers(32, size=(20_000, 32))
    result = {}
    for i, j in ((0, 2), (2, 3), (3, 1), (0, 1)):
        d = (med[:, i] - med[:, j]) / 1e6
        ci = np.quantile(np.median(d[draws], axis=1), [.025, .975])
        result[f"{METHODS[i]}_minus_{METHODS[j]}"] = dict(
            median_ms=float(np.median(d)), ci_ms=ci.tolist(), positive_blocks=int((d > 0).sum()))
    return result


def block_values(path, expected):
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == expected, "Timing block SHA-256 mismatch")
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        return int(z["begin_ns"]), int(z["end_ns"]), z["elapsed_ns"]


def session(root, source, truth, seed, role, commit):
    cfg, report = confirmed(root)
    plan = plan_for(source["ids"], source["scenes"], seed, role == "B")
    offset = 2 * (seed - 42) + int(role == "B")
    profiles = list(METHODS[offset:] + METHODS[:offset])
    expected = dict(mode="gap-cost", role=role, seed=seed, commit=commit, preflight=False,
                    k=72, distance=2, inference_batch=1, world_size=4, updates=0,
                    calibrated=2019, timed_scenes=1024, methods=list(METHODS),
                    single_sha256=B1[seed][1], source_commit=COMMIT, profile_by_rank=profiles,
                    fence_stages=list(STAGES), readout="shared", plan_sha256=digest(plan),
                    calibration_order=digest(source["ids"]), checkpoints=source["config"]["checkpoints"],
                    probe_sha256=source["provenance"]["shared"]["receipt"]["readout_sha256"])
    require(cfg == expected and _read(root / "schedule.json") == plan, "Session design mismatch")
    sig = _checksum(root / "complete.json")
    require((root.parent / "confirmed.sha256").read_text().split()[0] == sig
            and root.with_suffix(".status").read_text().strip() == "0", "Unconfirmed teardown")
    command = shlex.split(root.with_suffix(".command").read_text())
    flags = ["--rotate"] if role == "B" else []
    require(command[:-1] == ["./tpu/run_tpu_dist.sh", "-m", "lookwhere.dense_gap_run",
                             "--seed", str(seed), *flags, "--output"]
            and Path(command[-1]).parts[-2:] == root.parts[-2:], "Launch receipt mismatch")
    proof = profile_receipt(root, profiles)
    require(proof == _read(root / "profiles.json")
            and digest(proof) == _read(root / "complete.json")["profiles_sha256"], "Trace mismatch")
    require(report == collect(root, plan, truth, source["ids"]), "Replay mismatch")
    times = [block_values(root / f"block-{i}.npz", h) for i, h in enumerate(report["blocks"])]
    ns = np.stack([row[2] for row in times])
    stages, _ = read_stages(root, plan)
    metrics = _read(root / "metrics.json")
    lock = (root.parent / "lock.sha256").read_text().split()[0]
    audit = dict(seed=seed, role=role, commit=commit, receipt=sig, lock=lock,
                 url=metrics["wandb_url"], run=metrics["wandb_id"], profiles=proof,
                 plan_sha256=digest(plan), commands=command[:-2], **report,
                 deltas=paired_deltas(ns))
    return dict(audit=audit, plan=plan, root=root, times_ns=ns, stages_ns=stages,
                intervals=[row[:2] for row in times])


def series(rows):
    """Reject reordering, changed ownership, population drift and cherry-picking."""
    audits = [r["audit"] for r in rows]
    require(tuple((a["seed"], a["role"]) for a in audits) == ORDER, "Wrong execution order")
    require(len({a["run"] for a in audits}) == 4 and len({a["receipt"] for a in audits}) == 4,
            "Session reused")
    require(len({(a["commit"], a["lock"]) for a in audits}) == 1, "Different code or lock")
    last = 0
    bindings = device_ids(audits[0]["chips"])
    for row in rows:
        require(device_ids(row["audit"]["chips"]) == bindings, "Physical bindings changed")
        require(len(row["intervals"]) == 32, "Missing timing block")
        for begin, end in row["intervals"]:
            require(last < begin < end, "Overlapping or reversed chronology")
            last = end
    for first, second in ((rows[0], rows[3]), (rows[1], rows[2])):
        for field in ("warm", "blocks"):
            require(first["plan"][field] == second["plan"][field], "Timing scenes or order changed")
    checks = {}
    for first, second in ((rows[0], rows[1]), (rows[3], rows[2])):
        plans = [first["plan"], second["plan"]]
        n = verify_rotation(plans, {"same": first["audit"], "rotate": second["audit"]})
        require(n == 32, "Incomplete rotation")
        values = compare_sessions([first["root"], second["root"]], plans, [first, second],
                                  methods=METHODS)
        require(all(v[k] == 0 for v in values.values() for k in ("sites", "stamps", "counts")),
                "Output changed with physical rotation")
        checks[str(first["audit"]["seed"])] = dict(rotated_blocks=n, comparisons=values)
    passed = {m: all(a["comparisons"][m]["screen"] for a in audits) for m in ARMS}
    return dict(order=[str(seed) + role for seed, role in ORDER], sessions=audits,
                cross_session=checks, all_sessions_pass=passed)


def export(rows, output):
    result = series(rows)
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    write_json(output / "timing.json", result)
    # Use only anonymous block/recipient positions, never patch IDs or RGB inputs.
    with (output / "ordinary.csv").open("x", newline="") as f, \
            (output / "fenced.csv").open("x", newline="") as g:
        timed, fenced = csv.writer(f), csv.writer(g)
        key = ["session", "block", "rank", "row", "method"]
        timed.writerow([*key, "position", "elapsed_ns"])
        fenced.writerow([*key, *(s + "_ns" for s in STAGES)])
        for label, row in zip(result["order"], rows, strict=True):
            for i, block in enumerate(row["plan"]["blocks"]):
                for j, order in enumerate(block["orders"]):
                    for k, name in enumerate(METHODS):
                        cols = [label, i, block["rank"], j, name]
                        timed.writerow([*cols, order.index(name), row["times_ns"][i, j, k]])
                        if j < 4 and k < 2:
                            fenced.writerow([*cols, *row["stages_ns"][i, j, k]])


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--archives", type=Path, default=Path("personal"))
    p.add_argument("--groups", nargs=4, default=["a42", "b42", "b43", "a43"])
    p.add_argument("--commit", required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    os.umask(0o077)
    base = args.archives
    require(re.fullmatch("[a-f0-9]{40}", args.commit), "Supply the full timing commit")
    groups = load_overlap(base / "ade-neighbors", audit=base / "ade-audit")
    rows = []
    for tag, (seed, role) in zip(args.groups, ORDER, strict=True):
        require(re.fullmatch("[a-z0-9-]+", tag), "Invalid group")
        if not rows or rows[-1]["audit"]["seed"] != seed:
            roots = (base / f"pr44-rfast{seed}" / f"pilot-{seed}",
                     base / f"pr44-rdense{seed}" / f"pilot-{seed}")
            source = archived(roots, base / "readout44/release/quality.json", groups, seed,
                              include_donors=True)
            truth = baseline(base, source, seed)
        root = base / f"pr50-cost-{tag}" / f"cost-{seed}"
        rows.append(session(root, source, truth, seed, role, args.commit))
    export(rows, args.output)


if __name__ == "__main__":
    main()
