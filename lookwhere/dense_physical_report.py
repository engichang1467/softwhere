"""Recheck the physical B1 experiment from private inputs and export aggregate statistics."""

import argparse
import csv
import os
from pathlib import Path
import re
import shlex
from tempfile import TemporaryDirectory

import numpy as np

from .dense_audit import digest, write_json
from .dense_engine import _checksum
from .dense_gap_inputs import load_inputs
from .dense_gap_report import ORDER, block_values, require
from .dense_hybrid_run import confirmed
from .dense_overlap import load_overlap
from .dense_ownership_run import device_ids, profile_receipt
from .dense_ownership_stats import compare_sessions, verify_rotation
from .dense_parity import _read
from .dense_physical import METHODS
from .dense_physical_audit import configuration, grid_report, profile_checks, valid_interval
from .dense_physical_reference import archived_controls
from .dense_physical_run import collect, design, physical_receipt, score_report
from .dense_physical_stats import CANDIDATES, CONTROLS, component_hits, pooled
from .dense_shift_inputs import archived


AUDIT_ORDER = ((42, "C"), (42, "D"), (43, "D"), (43, "C"))


def receipt(root, source, seed, role, commit, reference=None, *, measured=None):
    """Reconstruct the exact launch, schedule and four distinct labeled profiles."""
    flags = ["--reference"]
    pin = None
    if reference is not None:
        pin = _checksum(reference / "complete.json")
        flags = (["--rotate"] if role == "B" else []) + ["--source", reference.parent.name]
    extra = role in ("C", "D")
    plan, cfg = design(source, seed, "A" if extra else role, commit, ref_sha=pin)
    if extra:
        flags = ["--audit", role, *flags]
        cfg = configuration(cfg, role, measured)
        for rank in range(4):
            expected = dict(plan=digest([plan, cfg["profile_by_rank"]]), rank=rank, block=rank, ok=True)
            require(_read(root / "profile-turns" / f"block-{rank}.done") == expected,
                    "Missing or invalid profile turn")
    info, report = confirmed(root)
    require(info == cfg and _read(root / "schedule.json") == plan, "Physical run or schedule mismatch")
    args = shlex.split(root.with_suffix(".command").read_text())
    require(args[:-1] == ["./tpu/run_tpu_dist.sh", "-m", "lookwhere.dense_physical_run",
                          "--seed", str(seed), *flags, "--output"]
            and Path(args[-1]).parts[-2:] == root.parts[-2:], "Unexpected launch command")
    sig = _checksum(root / "complete.json")
    require((root.parent / "confirmed.sha256").read_text().split()[0] == sig
            and root.with_suffix(".status").read_text().strip() == "0", "Incomplete teardown")
    profiles = profile_receipt(root, cfg["profile_by_rank"])
    require(profiles == _read(root / "profiles.json")
            and digest(profiles) == _read(root / "complete.json")["profiles_sha256"], "Changed XProf trace")
    metrics = _read(root / "metrics.json")
    lock = (root.parent / "lock.sha256").read_text().split()[0]
    require(lock == _checksum(Path("uv.lock")), "Changed dependency lock")
    audit = dict(seed=seed, role=role, commit=commit, receipt=sig, lock=lock,
                 url=metrics["wandb_url"], run=metrics["wandb_id"], profiles=profiles,
                 plan_sha256=digest(plan), reference_sha256=pin, commands=args[:-2],
                 probe_sha256=cfg["probe_sha256"], source_b1_sha256=cfg["single_sha256"],
                 widths=report["device"]["widths"], chips=report["device"]["chips"])
    return plan, cfg, report, audit


def reference_pass(root, base, source, seed, commit):
    _, cfg, report, audit = receipt(root, source, seed, "reference", commit)
    previous = archived_controls(base, source, seed)
    panel, rebuilt = score_report(root, cfg, source["ids"], previous, base.parent)
    require(report == rebuilt, "Changed reference statistics or shards")
    audit.update({k: report[k] for k in ("quality", "metrics", "inputs", "panels")})
    return dict(root=root, panel=panel, audit=audit, keys=source["ids"])


def timing_pass(root, source, reference, seed, role, commit):
    plan, _, report, audit = receipt(root, source, seed, role, commit, reference["root"])
    require(report == collect(root, plan, reference["panel"], source["ids"]), "Changed blocks or outputs")
    times = [block_values(root / f"block-{i}.npz", h) for i, h in enumerate(report["blocks"])]
    audit.update({k: report[k] for k in ("summary", "comparisons", "blocks", "warm_sha256")})
    return dict(root=root, plan=plan, audit=audit, times_ns=np.stack([t[2] for t in times]),
                intervals=[t[:2] for t in times])


def verify_controls(first, second):
    """Only selector geometry is invariant for matched/grid. Probes differ by seed."""
    a, b = (row["audit"]["inputs"] for row in (first, second))
    for key in ("canonical_labels_sha256", "manifest_sha256", "groups_sha256", "backbone_sha256"):
        require(a[key] == b[key], "Changed calibration data or backbone")
    require(a["head_sha256"] != b["head_sha256"], "Expected distinct seed-specific heads")
    require(len(set(first["keys"])) == len(first["keys"]) == len(second["keys"])
            and set(first["keys"]) == set(second["keys"]), "Calibration membership mismatch")
    one, two = (row["panel"]["sites"][np.argsort(row["keys"])] for row in (first, second))
    for key in CONTROLS:
        i = METHODS.index(key)
        require(np.array_equal(one[:, i], two[:, i]), f"Cross-seed control drift in {key}")


def speed_screen(audits):
    """All four comparisons must pass in each of the four timing sessions."""
    require(tuple((a["seed"], a["role"]) for a in audits) == ORDER, "Unexpected session order")
    return {arm: all(a["comparisons"][f"{arm}_vs_{ref}"]["screen"]
                     for a in audits for ref in CONTROLS) for arm in CANDIDATES}


def joint_screen(references, speed):
    require(tuple(r["seed"] for r in references) == (42, 43) and set(speed) == set(CANDIDATES),
            "Missing a seed or physical candidate")
    # Equality of both versions has already been checked per recipient in merge().
    recall = all(r["quality"]["crowded_screen"] for r in references)
    return dict(crowded_pass=recall, all_sessions_pass=speed,
                joint_pass={arm: recall and speed[arm] for arm in CANDIDATES})


def public_record(audit):
    # Preserve evidence that the chip map was checked without publishing its addresses.
    result = {k: v for k, v in audit.items() if k != "chips"}
    if "summary" in audit:
        # Whitelist aggregated metrics. Even unlabeled first-call times describe
        # individual requests. Keep them with the private study records.
        fields = ("p50_ms", "p90_ms", "p95_ms", "rank_p50_ms", "b1_miou_pct",
                  "replay_miou_pct", "count_changes", "mask_changes", "site_changes")
        result["summary"] = {m: {field: stats[field] for field in fields}
                             for m, stats in audit["summary"].items()}
    return result


def series(references, rows):
    require(tuple(r["audit"]["seed"] for r in references) == (42, 43), "Expected both seeds")
    verify_controls(*references)
    timings = [r["audit"] for r in rows]
    speed = speed_screen(timings)
    audits = [ref["audit"] for ref in references] + timings
    require(len({a["receipt"] for a in audits}) == len({a["run"] for a in audits}) == 6,
            "Repeated completion or W&B identity")
    require(len({(a["commit"], a["lock"], digest(a["widths"])) for a in audits}) == 1,
            "Inconsistent executable, dependencies or physical shape")
    require(all(device_ids(a["chips"]) == device_ids(audits[0]["chips"]) for a in audits),
            "Changed physical binding")
    last = 0
    for row in rows:
        require(len(row["intervals"]) == 32, "Incomplete timing blocks")
        for begin, end in row["intervals"]:
            require(last < begin < end, "Reversed or overlapping timing intervals")
            last = end
    for a, b in ((rows[0], rows[3]), (rows[1], rows[2])):
        for field in ("warm", "blocks"):
            require(a["plan"][field] == b["plan"][field], "Cross-seed timing population changed")
    rotation = {}
    for ref, a, b in ((references[0], rows[0], rows[1]), (references[1], rows[3], rows[2])):
        plans = [a["plan"], b["plan"]]
        runs = {"same": a["audit"], "rotate": b["audit"]}
        require(all(run["reference_sha256"] == ref["audit"]["receipt"] for run in runs.values()),
                "Timing used a different full pass")
        require(sorted(p["method"] for run in runs.values() for p in run["profiles"]) == sorted(METHODS),
                "Incomplete method profiles")
        n = verify_rotation(plans, runs)
        require(n == 32, "Incomplete rotation")
        values = compare_sessions([a["root"], b["root"]], plans, [a, b], methods=METHODS)
        require(all(v[k] == 0 for v in values.values() for k in ("sites", "stamps", "counts")),
                "Outputs differ between rotations")
        rotation[str(ref["audit"]["seed"])] = dict(rotated_blocks=n, comparisons=values)
    return dict(order=[str(s) + r for s, r in ORDER], sessions=[public_record(a) for a in timings],
                cross_session=rotation, **joint_screen([r["audit"] for r in references], speed))


def scene_totals(labels, scene, sites):
    """Sufficient paired counts for the primary intervals, without IDs or layouts."""
    sizes, hits = component_hits(labels, sites)
    eligible = sizes >= 6
    covered = (hits > 0).sum(2) * eligible[:, None]
    return pooled(np.column_stack((sizes * eligible, covered)), scene)


def audit_pass(root, source, ref, role, audit_commit):
    pin = ref["audit"]
    plan, cfg, report, record = receipt(root, source, pin["seed"], role, audit_commit,
                                    ref["root"], measured=pin["commit"])
    grid = grid_report(root, cfg, ref["panel"], physical_receipt(root))
    grid.update(profile_checks(root, plan, cfg, ref["panel"], ref["keys"], grid))
    require(report == grid, "Changed grid or capture results")
    require(device_ids(record["chips"]) == device_ids(pin["chips"]) and record["widths"] == pin["widths"]
            and record["reference_sha256"] == pin["receipt"] and record["lock"] == pin["lock"],
            "Changed verification binding")
    return dict(**public_record(record), method=cfg["grid_method"], metrics=report["metrics"],
                grid_receipts=report["grid_receipts"], grid_windows_ns=report["grid_windows_ns"],
                capture_receipts=report["capture_receipts"], capture_windows_ns=report["capture_windows_ns"])


def audit_chronology(last, extra):
    """Validate observed monotonic windows on this host, including the final A/B boundary."""
    require(tuple((r["seed"], r["role"]) for r in extra) == AUDIT_ORDER, "Unexpected verification order")
    for r in extra:
        windows = r["grid_windows_ns"]
        captures = r["capture_windows_ns"]
        require(len(windows) == len(captures) == 4
                and all(valid_interval(w) and w[0] > last for w in windows),
                "Grid precedes the previous job or has invalid timestamps")
        last = max(end for _, end in windows)
        for window in captures:
            require(valid_interval(window) and last < window[0], "Overlapping or mistimed profiles")
            last = window[1]


def export(base, references, rows, output, extra=None):
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    # Stage on the same filesystem. A failed check cannot leave a partial result.
    with TemporaryDirectory(dir=output.parent, prefix=".physical-") as stage:
        ready = Path(stage) / "results"
        ready.mkdir(mode=0o700)
        _write(base, references, rows, ready, extra)
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        ready.rename(output)


def _write(base, references, rows, output, extra):
    timing = series(references, rows)
    write_json(output / "timing.json", timing)
    if extra is not None:
        records = [r["audit"] for r in references + rows] + extra
        require(len({r["run"] for r in records}) == len({r["receipt"] for r in records}) == 10,
                "Repeated audit or W&B identity")
        audit_chronology(rows[-1]["intervals"][-1][1], extra)
        write_json(output / "grid-audit.json", extra)
    for ref in references:
        record = public_record(ref["audit"])
        seed = record["seed"]
        labels, scene, _, pins = load_inputs(base.parent, seed)
        require(pins == record["inputs"], "Different component labels")
        groups = scene_totals(labels, scene, ref["panel"]["sites"])
        require(groups.shape == (2010, 9) and groups.sum(0).tolist() ==
                [8489, *record["quality"]["tables"]["crowded"]["hits"]], "Pooled hit mismatch")
        # Class totals support independent point estimates. Intervals need private scenes.
        record["intersection_union"] = ref["panel"]["counts"].sum(axis=0).tolist()
        write_json(output / f"coverage-{seed}.json", record)
    _review_tables(output / "tables", references, rows, timing)


def _review_tables(output, references, rows, timing):
    """Stage six population-level tables separately from private working receipts."""
    output.mkdir(mode=0o700)
    _aggregate_tables(output, references, rows, timing)
    with ((output / "quality.csv").open("x", newline="") as scores,
          (output / "effects.csv").open("x", newline="") as effects,
          (output / "paired.csv").open("x", newline="") as pairs):
        quality, impact, paired = (csv.writer(f, lineterminator="\n") for f in (scores, effects, pairs))
        quality.writerow("seed method images miou_pct crowded_images crowded_components "
                         "crowded_hits crowded_pct".split())
        impact.writerow("seed endpoint candidate reference delta_pp lo95 hi95 "
                        "lo9875 hi9875 gained lost".split())
        paired.writerow("session candidate reference wins screen pooled_p50_ratio median_block_ratio "
                        "ratio_lo95 ratio_hi95 median_delta_ms delta_lo95_ms delta_hi95_ms joint_required_ms".split())
        for ref in references:
            seed = ref["audit"]["seed"]
            tables = ref["audit"]["quality"]["tables"]
            crowded, dense = tables["crowded"], tables["miou"]
            for i, method in enumerate(METHODS):
                quality.writerow([seed, method, dense["images"], dense["percent"][i], crowded["images"],
                                  crowded["targets"], crowded["hits"][i], crowded["percent"][i]])
            for endpoint in ("crowded", "crowded_two", "eligible", "eligible_two", "miou"):
                for key, c in sorted(tables[endpoint]["contrasts"].items()):
                    left, right = key.split("_vs_")
                    require(left in METHODS and right in METHODS, "Unknown quality contrast")
                    counts = [c["gained"], c["lost"]] if endpoint != "miou" else ["", ""]
                    impact.writerow([seed, endpoint, left, right, c["pp"], *c["ci95"], *c["ci9875"], *counts])
        for label, session in zip(timing["order"], timing["sessions"], strict=True):
            for key, c in sorted(session["comparisons"].items()):
                left, right = key.split("_vs_")
                require(left in METHODS and right in METHODS, "Unknown timing contrast")
                paired.writerow([label, left, right, c["wins"], int(c["screen"]), c["pooled_median_ratio"],
                                 c["median_block_ratio"], *c["block_ci"], c["paired_block_delta_median_ms"],
                                 *c["difference_ci_ms"], c["joint_required_ms"]])
    expected = {"recall.csv", "quality.csv", "effects.csv", "latency.csv", "paired.csv", "block-medians.csv"}
    require({p.name for p in output.iterdir()} == expected
            and all(p.is_file() and not p.is_symlink() for p in output.iterdir()), "Unexpected release entry")


def _aggregate_tables(output, references, rows, timing):
    """Keep each scene and request private. A timing unit pools 32 requests."""
    with (output / "recall.csv").open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["seed", "method", "endpoint", "images", "components", "hits", "recall_pct"])
        for ref in references:
            audit = ref["audit"]
            for endpoint in ("crowded", "crowded_two", "eligible", "eligible_two"):
                totals = audit["quality"]["tables"][endpoint]
                for method, hits, rate in zip(METHODS, totals["hits"], totals["percent"], strict=True):
                    writer.writerow([audit["seed"], method, endpoint, totals["images"],
                                     totals["targets"], hits, rate])
    with ((output / "block-medians.csv").open("x", newline="") as blocks,
          (output / "latency.csv").open("x", newline="") as pooled_file):
        units, quantiles = csv.writer(blocks), csv.writer(pooled_file)
        units.writerow(["session", "slot", "rank", "method", "count", "median_ns"])
        quantiles.writerow(["session", "method", "count", "p50_ms", "p90_ms", "p95_ms"])
        for label, row in zip(timing["order"], rows, strict=True):
            values = row["times_ns"]
            require(values.shape == (32, 32, len(METHODS)) and values.dtype.kind in "iu"
                    and values.min() > 0, "Incomplete timing populations")
            require(len(row["plan"]["blocks"]) == 32, "Incomplete block plan")
            medians = np.median(values, axis=1)
            for slot, block in enumerate(row["plan"]["blocks"]):
                for method, ns in zip(METHODS, medians[slot], strict=True):
                    units.writerow([label, slot, block["rank"], method, values.shape[1], ns])
            for j, method in enumerate(METHODS):
                samples = values[:, :, j].ravel()
                pct = np.percentile(samples / 1e6, [50, 90, 95])
                quantiles.writerow([label, method, samples.size, *pct])


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--archives", type=Path, default=Path("personal"))
    p.add_argument("--references", nargs=2, default=["r42", "r43"])
    p.add_argument("--groups", nargs=4, default=["a42", "b42", "b43", "a43"])
    p.add_argument("--commit", required=True)
    p.add_argument("--audit-commit", help="Include separately measured C/D checks at this revision")
    p.add_argument("--audits", nargs=4, default=["c42", "d42", "d43", "c43"])
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    os.umask(0o077)
    base = args.archives
    require(re.fullmatch("[a-f0-9]{40}", args.commit), "Supply full measurement commit")
    tags = args.references + args.groups
    require(len(set(tags)) == 6 and all(re.fullmatch("[a-z0-9-]+", tag) for tag in tags),
            "Missing, unsafe or repeated group name")
    groups = load_overlap(base / "ade-neighbors", audit=base / "ade-audit")
    if args.audit_commit:
        require(re.fullmatch("[a-f0-9]{40}", args.audit_commit), "Supply full grid audit commit")
        require(len(set(tags + args.audits)) == 10 and all(re.fullmatch("[a-z0-9-]+", t)
                                                           for t in args.audits), "Invalid audit groups")
    references, rows, extra = [], [], []
    for tag, (seed, role) in zip(args.groups, ORDER, strict=True):
        if not rows or rows[-1]["audit"]["seed"] != seed:
            roots = (base / f"pr44-rfast{seed}" / f"pilot-{seed}",
                     base / f"pr44-rdense{seed}" / f"pilot-{seed}")
            source = archived(roots, base / "readout44/release/quality.json", groups, seed,
                              include_donors=True)
            root = base / f"pr51-b1-{args.references[seed - 42]}" / f"physical-{seed}"
            references.append(reference_pass(root, base, source, seed, args.commit))
            if args.audit_commit:
                for audit, (s, phase) in zip(args.audits, AUDIT_ORDER, strict=True):
                    if s == seed:
                        directory = base / f"pr51-b1-{audit}" / f"physical-{s}"
                        extra.append(audit_pass(directory, source, references[-1], phase, args.audit_commit))
        root = base / f"pr51-b1-{tag}" / f"physical-{seed}"
        rows.append(timing_pass(root, source, references[-1], seed, role, args.commit))
    export(base, references, rows, args.output, extra or None)


if __name__ == "__main__":
    main()
