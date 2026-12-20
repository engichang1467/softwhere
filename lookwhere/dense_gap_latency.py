"""PR 50 offline reuse of authenticated PR 49 B1 timings and profile evidence."""

import argparse
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path

import numpy as np


RUNTIME = "22ff7bdeef985d8cdf9d87382c9f1cab04872666"
RELEASE = "9fb993b5564da385df3c3ca9f48aa87e6f4a09b0"
REGISTRATION = "4d54202ba3c6e160fd0283cb0f32b0e60d6b5215"

# Public aggregates, pinned independently of local sidecars.
PINS = {
    "latency_ns.csv":
        "1fea3ae496d71e35bfb0085ab6028c92d1426e099ea8bd4aa6d058a4e7e3af87",
    "quality.json":
        "194ebfa7c88e0e3dcef53b0d21c4fbe4ced56459db24de8983202c4de3a6c615",
    "profiles.csv":
        "c9e16d991141b2f856780b82fbf4db4a9779a9b485ded3b83835c8685bfa192d",
    "host.json":
        "950c1ad8242e8ffd7b475536455664d7980e2f8424a643b946141ba3bebd0d69",
    "measurements.json":
        "7c15c57c1e85d2dc95bfb23e5c087b0681a48259a3959131ec45562d0b653eff",
}

METHODS = (
    "soft_native", "soft_gap8", "soft_cap8",
    "matched_native", "matched_gap8", "matched_cap8",
    "grid", "random_d2", "soft_rank8", "soft_sham8",
    "matched_rank8", "matched_sham8",
)
FOCUS = ("soft_rank8", "soft_cap8", "matched_rank8", "grid")
SESSIONS = (
    ("42", "same", "a42"),
    ("42", "rotate", "r42"),
    ("43", "rotate", "r43"),
    ("43", "same", "a43"),
)
PROFILE_FIELDS = (
    "duty_cycle_pct", "peak_hbm_gib", "hbm_capacity_gib",
    "hbm_bw_gibs", "mem_bw_util_pct", "compute_efficiency_pct",
    "roofline_efficiency_pct", "measured_gflops", "operational_intensity",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def checked_bytes(path, expected):
    require(path.is_file() and not path.is_symlink(), "Missing evidence")
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == expected, "Evidence hash mismatch")
    return raw


def rows(raw):
    return list(csv.DictReader(io.StringIO(raw.decode("utf-8"))))


def read_sessions(records):
    """Keep chronological block order for reproducible block resampling."""
    sessions = {
        (s, r): np.zeros((32, 32, len(METHODS)), dtype=np.int64)
        for s, r, _ in SESSIONS
    }
    orders = {}
    seen = set()
    for row in records:
        key = row["seed"], row["session"]
        require(key in sessions, "Unexpected timing session")
        slot, block, offset, rank = (
            int(row[k]) for k in ("execution_slot", "block", "offset", "rank")
        )
        require(0 <= slot < 32 and 0 <= block < 32 and 0 <= offset < 32,
                "Invalid timing coordinates")
        require(slot == (block + int(key[1] == "rotate")) % 32
                and rank == slot % 4, "Wrong rotation or rank")
        location = key, slot, offset
        require(location not in seen, "Repeated timing recipient")
        seen.add(location)
        sequence = tuple(map(int, row["order"].split()))
        require(sorted(sequence) == list(range(12)), "Invalid policy order")
        require(orders.setdefault((block, offset), sequence) == sequence,
                "Paired request order changed")
        duration = [int(row[m]) for m in METHODS]
        require(min(duration) > 0, "Nonpositive request time")
        sessions[key][slot, offset] = duration

    require(len(seen) == 4096 and len(orders) == 1024,
            "Incomplete timing population")
    for block in range(32):
        for offset in range(0, 32, 2):
            require(orders[block, offset] == orders[block, offset + 1][::-1],
                    "Missing paired order reversal")
    return sessions


def twice_median(x):
    """Exact doubled median of an even-length integer array along its last axis."""
    ordered = np.sort(x, axis=-1)
    k = ordered.shape[-1] // 2
    return ordered[..., k - 1] + ordered[..., k]


def comparison(candidate, control, draws):
    """Required common integer-nanosecond savings with control unchanged.

    These are counterfactual shifts of measured times. They do not estimate
    the cost of any particular device operation or implementation stage.
    """
    a, b = map(np.asarray, (candidate, control))
    require(a.shape == b.shape == (32, 32), "Expected 32 paired 32-row blocks")
    for x in (a, b):
        require(x.dtype.kind in "iu" and x.min() > 0 and x.max() < 2**52,
                "Invalid nanosecond durations")
    a, b = a.astype(np.int64), b.astype(np.int64)
    am, bm = twice_median(a), twice_median(b)
    pooled_a = int(twice_median(a.ravel()))
    pooled_b = int(twice_median(b.ravel()))
    wins = int(np.count_nonzero(am < bm))
    ratios = am / bm
    ci = np.quantile(np.median(ratios[draws], axis=1), [.025, .975])

    # 20 * (pooled_a - 2*d) <= 19 * pooled_b.
    pooled_ns = max(0, (20 * pooled_a - 19 * pooled_b + 39) // 40)

    # The 25th smallest paired difference must be strictly below zero
    # after subtracting d. Preserve half-nanosecond block medians.
    gap25 = int(np.sort(am - bm)[24])
    wins_ns = max(0, gap25 // 2 + 1)
    required_ns = max(pooled_ns, wins_ns)
    passed = 20 * pooled_a <= 19 * pooled_b and wins >= 25

    require((required_ns == 0) == passed, "Inconsistent feasibility threshold")
    require(20 * (pooled_a - 2 * required_ns) <= 19 * pooled_b
            and np.count_nonzero(am - 2 * required_ns < bm) >= 25,
            "Computed reduction does not clear both thresholds")
    if required_ns:
        smaller = required_ns - 1
        require(20 * (pooled_a - 2 * smaller) > 19 * pooled_b
                or np.count_nonzero(am - 2 * smaller < bm) < 25,
                "Computed reduction is not minimal")

    return dict(
        pooled_median_ratio=pooled_a / pooled_b,
        median_block_ratio=float(np.median(ratios)),
        block_ci=ci.tolist(),
        wins=wins,
        blocks=32,
        screen=bool(passed),
        pooled_delta_ms=(pooled_a - pooled_b) / 2e6,
        paired_request_delta_median_ms=float(np.median(a - b) / 1e6),
        paired_block_delta_median_ms=float(np.median(am - bm) / 2e6),
        target_p50_ms=.95 * pooled_b / 2e6,
        pooled_required_ns=pooled_ns,
        pooled_required_pct=100 * pooled_ns / (pooled_a / 2),
        block25_break_even_ms=gap25 / 2e6,
        strict_wins_required_ns=wins_ns,
        joint_required_ns=required_ns,
        joint_required_ms=required_ns / 1e6,
        joint_required_pct=100 * required_ns / (pooled_a / 2),
        positive_after_uniform_shift=bool(a.min() > required_ns),
    )


def timing(records, quality, measurements):
    require(quality["commit"] == RUNTIME and quality["draws"] == 20_000
            and quality["rng"] == 42, "Unexpected source analysis")
    sessions = read_sessions(records)
    draws = np.random.default_rng(42).integers(32, size=(20_000, 32))
    result = {}
    grid_requirements = []
    for seed, role, tag in SESSIONS:
        study = quality["seeds"][seed]
        source = study[role]
        run = measurements[tag]
        cfg = run["config"]
        single = measurements["b42" if seed == "42" else "u43"]
        require(study["checks"]["b1_exact"] and study["rotated_blocks"] == 32
                and source["exact"] and run["status"] == "full"
                and cfg["commit"] == RUNTIME and cfg["role"] == role
                and cfg["seed"] == int(seed) and cfg["inference_batch"] == 1
                and cfg["single_sha256"] == single["receipt"]
                and run["receipt"] == study["runs"][role]["receipt"]
                and tuple(cfg["methods"]) == METHODS,
                "Unverified B1 source or timing role")
        x = sessions[seed, role]
        times = {m: x[:, :, j] for j, m in enumerate(METHODS)}
        percentiles = {}
        for m, arr in times.items():
            p = np.percentile(arr / 1e6, [50, 90, 95])
            old = source["timing"][m]
            require(np.allclose(p, [old[f"p{k}_ms"] for k in (50, 90, 95)],
                                rtol=0, atol=1e-10),
                    "Published request percentiles differ")
            require(old["site_changes"] == old["mask_changes"] ==
                    old["count_changes"] == 0, "B1 parity failed")
            percentiles[m] = dict(zip(("p50_ms", "p90_ms", "p95_ms"),
                                      p.tolist(), strict=True))

        comparisons = {}
        for left in ("soft_rank8", "matched_rank8"):
            for right in METHODS:
                if left == right:
                    continue
                name = f"{left}-{right}"
                v = comparison(times[left], times[right], draws)
                old = source["latency"][name]
                require(v["wins"] == old["wins"] and v["screen"] == old["screen"]
                        and all(math.isclose(v[k], old[k], abs_tol=1e-12, rel_tol=0)
                                for k in ("pooled_median_ratio", "median_block_ratio"))
                        and np.allclose(v["block_ci"], old["block_ci"],
                                        rtol=0, atol=1e-12),
                        "Published paired timing comparison differs")
                comparisons[name] = v

        for left in ("soft_cap8", "matched_cap8", "soft_native", "matched_native"):
            comparisons[f"{left}-grid"] = comparison(times[left], times["grid"], draws)
        grid_requirements.append(comparisons["soft_rank8-grid"]["joint_required_ns"])
        result[tag] = dict(seed=int(seed), role=role, recipients=1024,
                           percentiles=percentiles, comparisons=comparisons)
    return dict(
        sessions=result,
        measured_policy_requests=49_152,
        distinct_scenes=1024,
        paired_draws=20_000,
        bootstrap_seed=42,
        nominal_coverage=.95,
        pooled_ratio_limit=.95,
        strict_wins_required=25,
        uniform_saving_all_sessions_vs_grid_ms=max(grid_requirements) / 1e6,
        all_sessions_pass_grid=all(v == 0 for v in grid_requirements),
    )


def union_duration(intervals):
    """Union on one thread. Nested CPU events must not be added twice."""
    total = 0.0
    end = -math.inf
    for left, right in sorted(intervals):
        require(math.isfinite(left) and math.isfinite(right) and right >= left,
                "Invalid trace interval")
        total += max(0.0, right - max(left, end))
        end = max(end, right)
    return total


def trace_summary(events, method):
    """Kineto Chrome trace times are microseconds. Export no raw event names."""
    spans = []
    for step in range(3, 8):
        found = [e for e in events if e.get("name") == f"{method}#{step}"]
        require(len(found) == 1, "Missing or repeated labeled profile step")
        e = found[0]
        start, duration = float(e["ts"]), float(e["dur"])
        require(math.isfinite(start) and math.isfinite(duration) and duration > 0,
                "Invalid labeled request span")
        require(not spans or start >= spans[-1][1], "Overlapping request spans")
        spans.append((start, start + duration, e.get("pid"), e.get("tid")))

    api = {
        "copy_api": {"aten::copy_", "aten::to", "aten::_to_copy"},
        "argmax_api": {"aten::argmax"},
        "resize_api": {"aten::upsample_bilinear2d", "aten::upsample_bicubic2d"},
        "matrix_api": {"aten::linear", "aten::mm", "aten::bmm",
                       "aten::matmul", "aten::addmm"},
    }
    values = {k: [] for k in ("cpu_op", *api)}
    for start, end, pid, tid in spans:
        intervals = {k: [] for k in values}
        if pid is not None and tid is not None:
            for e in events:
                if (e.get("ph") != "X" or e.get("cat") != "cpu_op"
                        or e.get("pid") != pid or e.get("tid") != tid):
                    continue
                t, d = float(e["ts"]), float(e["dur"])
                left, right = max(start, t), min(end, t + d)
                if right <= left:
                    continue
                intervals["cpu_op"].append((left, right))
                for k, names in api.items():
                    if e.get("name") in names:
                        intervals[k].append((left, right))
        for k, ranges in intervals.items():
            values[k].append(union_duration(ranges) / 1000 if ranges else None)

    output = dict(
        steps=len(spans),
        profiled_span_p50_ms=float(np.median([b-a for a, b, _, _ in spans]) / 1000),
    )
    for k, samples in values.items():
        observed = [v for v in samples if v is not None]
        output[k] = dict(observed_steps=len(observed),
                         union_p50_ms=float(np.median(observed)) if observed else None)
    return output


def profiles(root, records):
    """Use published XProf metrics and verify raw bytes when locally available."""
    require(len(records) == 48, "Expected 48 accepted profiles")
    seen, full_pci = set(), {}
    output = []
    checked_planes = checked_traces = 0
    for row in records:
        tag, rank = row["tag"], int(row["rank"])
        method, state = row["policy"], row["state"]
        require(tag != "b43" and method in METHODS and state in ("full", "preflight")
                and rank in range(4) and (tag, rank) not in seen,
                "Unexpected profile identity")
        seen.add((tag, rank))
        require(int(row["active_steps"]) == 5 and int(row["warnings_for_job"]) == 0,
                "Invalid capture or reported truncation warning")
        if state == "full":
            full_pci.setdefault(method, set()).add(row["pci"])

        record = dict(seed=int(row["seed"]), role=row["role"], state=state,
                      rank=rank, policy=method, active_steps=5,
                      trace_events=int(row["trace_events"]))
        for field in PROFILE_FIELDS:
            if row[field]:
                value = float(row[field])
                require(math.isfinite(value), "Nonfinite profiler metric")
                record[field] = value

        folder = (root / "personal" / f"pr49-k72-{tag}" /
                  f"ranked-{row['seed']}" / "xprof" / f"rank-{rank}")
        planes = list(folder.rglob("*.xplane.pb"))
        traces = list(folder.rglob("*.trace.json"))
        require(len(planes) <= 1 and len(traces) <= 1, "Ambiguous profile files")
        if planes:
            require(not planes[0].is_symlink(), "Unexpected profile symlink")
            with planes[0].open("rb") as f:
                actual = hashlib.file_digest(f, "sha256").hexdigest()
            require(actual == row["xplane_sha256"], "XPlane changed")
            checked_planes += 1
        if traces:
            raw = checked_bytes(traces[0], row["trace_sha256"])
            record["host_trace"] = trace_summary(json.loads(raw)["traceEvents"], method)
            checked_traces += 1
        record["xplane_verified_locally"] = bool(planes)
        record["trace_verified_locally"] = bool(traces)
        output.append(record)

    require(len(seen) == 48 and sum(x["state"] == "full" for x in output) == 32,
            "Unexpected profile coverage")
    require(set(full_pci) == set(METHODS)
            and all(len(v) == (4 if k in FOCUS else 2) for k, v in full_pci.items()),
            "Physical profile coverage differs from PR 49")

    return dict(
        accepted=48, full=32, preflight=16, excluded=4,
        verified_local_xplanes=checked_planes,
        verified_local_host_traces=checked_traces,
        complete_local_archive=checked_planes == checked_traces == 48,
        records=output,
        interpretation=(
            "Concurrent B1 profiles after each job. Published XProf summaries "
            "describe device activity. Optional host trace unions measure visible "
            "CPU API intervals on the labeled thread. API families can overlap. "
            "No stage decomposition or deployable latency is inferred."
        ),
    )


def host_summary(source):
    result = {}
    for seed in (42, 43):
        for method in ("soft", "matched"):
            key = f"{seed}_{method}"
            row = source[key]
            require(row["n"] == 2019 and row["warm"] == 60
                    and row["order_counts"] == [336] * 3 + [337] * 3,
                    "Unexpected host diagnostic population or order")
            result[key] = {}
            for name in ("cap8", "rank8", "sham8", "rank8-cap8",
                         "sham8-cap8", "sham8-rank8"):
                values = row["summary"][name]
                result[key][name] = {
                    k: float(values[k]) for k in ("mean_ms", "p50_ms", "p95_ms")
                }
    return dict(
        recipients_per_seed=2019, measured_calls=24_228, summary=result,
        interpretation=(
            "Cached host completion only. Paired differences are separate "
            "observations and cannot be subtracted from end-to-end quantiles."
        ),
    )


def analyze(root):
    release = root / "personal" / "score49" / "release"
    files = {name: checked_bytes(release / name, pin) for name, pin in PINS.items()}
    return dict(
        provenance=dict(runtime_commit=RUNTIME, release_commit=RELEASE,
                        registration_commit=REGISTRATION, inputs=PINS),
        timing=timing(rows(files["latency_ns.csv"]),
                      json.loads(files["quality.json"]),
                      json.loads(files["measurements.json"])),
        profiles=profiles(root, rows(files["profiles.csv"])),
        host=host_summary(json.loads(files["host.json"])),
        scope="PR 49 cached development evidence only. No new model evaluations.",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    output = args.output if args.output.is_absolute() else root / args.output
    require(output.parent.resolve() == (root / "personal" / "pr50").resolve()
            and output.name.startswith("latency") and output.suffix == ".json",
            "Expected a latency JSON under personal/pr50")
    data = analyze(root)
    body = json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n"
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "x", encoding="utf-8", opener=lambda p, f: os.open(p, f, 0o600)) as f:
        f.write(body)


if __name__ == "__main__":
    main()
