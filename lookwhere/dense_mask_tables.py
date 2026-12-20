"""Allowlisted, aggregate exports for the batch-one mask study. No private paths or rows."""

import csv
import hashlib
import json
import math
from collections import Counter

import numpy as np

from .dense_audit import digest
from .dense_gap_inputs import load_archive_inputs
from .dense_gap_report import require
from .dense_mask_request import CHANGES
from .dense_physical import METHODS
from .dense_physical_stats import DRAWS, component_hits
from .dense_stats import miou


def write(folder, name, fields, rows, count):
    require(len(rows) == count, f"Incomplete {name} table")
    header = fields.split()
    with (folder / f"{name}.csv").open("x", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        for values in rows:
            require(len(values) == len(header)
                    and all(not isinstance(v, (float, np.floating)) or np.isfinite(v) for v in values),
                    f"Invalid {name} row")
            w.writerow(values)


def mask_quality(base, folder, data):
    """Recompute point estimates on the authenticated masks, without supplying any to the model."""
    rows = []
    for seed, (source, truth) in data.items():
        labels, scene, _, pins = load_archive_inputs(base, seed)
        require(digest(source["ids"]) == pins["calibration_order_sha256"]
                and len(np.unique(scene)) == 2010, "Mismatched labels")
        sizes, hits = component_hits(labels, truth["sites"])
        crowded = sizes >= 6
        covered = (hits[crowded] > 0).sum(axis=(0, 2))
        n = int(sizes[crowded].sum())
        require((crowded.sum(), n) == (810, 8489), "Incorrect crowded population")
        for i, m in enumerate(METHODS):
            rows.append([seed, m, len(labels), 100 * miou(truth["counts"][:, i]),
                         int(crowded.sum()), n, int(covered[i]), 100 * covered[i] / n])
    write(folder, "quality", "seed method images miou_pct crowded_images components hits recall_pct", rows, 16)


def robustness(a, b, draws):
    """Descriptive heterogeneity across equal-sized blocks and physical owners."""
    require(a.shape == b.shape == (32,) and min(a.min(), b.min()) > 0, "Incomplete block medians")
    # Inputs are integer or half-integer nanoseconds. Compare before unit conversion.
    margin = (19 * b - 20 * a) / 20e6
    bounds = np.quantile(np.median(margin[draws], axis=1), [.025, .975])
    drop = [np.median((a / b)[np.arange(32) % 4 != r]) for r in range(4)]
    return [int((margin >= 0).sum()), np.median(margin), *bounds, *drop]


def paired_fields(stat):
    s = stat["sensitivity"]
    return [stat["pooled_median_ratio"], stat["wins"], int(stat["screen"]),
            stat["median_block_ratio"], *stat["block_ci"], stat["paired_block_delta_median_ms"],
            *stat["difference_ci_ms"], stat["joint_required_ms"], s["n"], s["pooled_ratio"],
            s["wins"], s["median_block_ratio"], *s["block_ci"], s["delta_ms"], *s["difference_ci_ms"]]


def carryover_rows(tag, panel, a, b, ns, first):
    """Publish only 28-pair block medians after excluding either arm in first position."""
    i, j = 8 + METHODS.index(a), METHODS.index(b) + (8 if a != b else 0)
    keep = (first != i) & (first != j)
    require(keep.shape == (32, 32) and np.all(keep.sum(axis=1) == 28), "Unbalanced carryover subset")
    x = ns[..., i][keep].reshape(32, 28)
    y = ns[..., j][keep].reshape(32, 28)
    am, bm = np.median(x, axis=1), np.median(y, axis=1)
    return [[tag, panel, a, b, n, 28, am[n], bm[n]] for n in range(32)]


def timing_tables(folder, sessions):
    latency, blocks, interaction, contrasts, sensitivity = [], [], [], [], []
    decisions, carryover = Counter(), []
    draws = np.random.default_rng(42).integers(32, size=(DRAWS, 32))
    for job in sessions:
        config, plan, report = job["config"], job["plan"], job["report"]
        tag = str(config["seed"]) + config["role"]
        for p, panel in enumerate(CHANGES):
            med = np.median(job["ns"][p], axis=1)
            for i, m in enumerate(METHODS):
                for v, index in (("base", i), (panel, i + 8)):
                    q = report["summary"][panel][f"{v}__{m}"]
                    latency.append([tag, panel, m, v, 1024, q["p50_ms"], q["p90_ms"], q["p95_ms"]])
                    for slot, block in enumerate(plan["blocks"]):
                        blocks.append([tag, panel, m, v, slot, block["rank"], block["panels"].index(panel),
                                       32, med[slot, index]])
                stat = report["primary"][panel][m]
                decisions[panel, m] += int(stat["screen"])
                contrasts.append([tag, panel, "primary", m, m, *paired_fields(stat)])
                carryover.extend(carryover_rows(tag, panel, m, m, job["ns"][p], job["first"][p]))
                sensitivity.append([tag, panel, m, *robustness(med[:, i+8], med[:, i], draws)])
            for key, stat in sorted(report["fair"][panel].items()):
                a, b = key.split("_vs_")
                contrasts.append([tag, panel, "equal_implementation", a, b, *paired_fields(stat)])
                carryover.extend(carryover_rows(tag, panel, a, b, job["ns"][p], job["first"][p]))
        for m in METHODS:
            delta = report["interactions"][m]
            interaction.append([tag, m, delta["extra_savings_ms"], *delta["ci_ms"]])
    write(folder, "latency", "session panel method variant n p50_ms p90_ms p95_ms", latency, 192)
    write(folder, "blocks", "session panel method variant slot rank panel_position n median_ns", blocks, 6144)
    write(folder, "paired", "session panel kind candidate reference pooled_ratio wins screen "
          "median_block_ratio ratio_lo ratio_hi median_delta_ms delta_lo_ms delta_hi_ms extra_needed_ms "
          "restricted_n restricted_ratio restricted_wins restricted_median_block_ratio "
          "restricted_lo restricted_hi restricted_delta_ms restricted_delta_lo_ms restricted_delta_hi_ms",
          contrasts, 288)
    write(folder, "carryover", "session panel candidate reference slot n candidate_ns reference_ns",
          carryover, 9216)
    write(folder, "robustness", "session panel method blocks_at_5pct median_margin_ms lo_ms hi_ms "
          "omit_rank_0 omit_rank_1 omit_rank_2 omit_rank_3", sensitivity, 96)
    write(folder, "interaction", "session method extra_savings_ms lo_ms hi_ms", interaction, 32)
    summary = [[p, m, decisions[p, m], int(decisions[p, m] == 4)] for p in CHANGES for m in METHODS]
    write(folder, "screen", "panel method passed_sessions qualified", summary, 24)


def trace_activity(events, name):
    """Check for TPU work overlapping every labeled host step, not just a valid trace file."""
    pids = {e["pid"] for e in events if e.get("name") == "process_name"
            and e.get("args", {}).get("name", "").startswith("/device:TPU:")}
    labels = [f"{name}#{i}" for i in range(3, 8)]
    steps = sorted((x["ts"], x["ts"] + x["dur"], x["name"]) for x in events if x.get("name") in labels)
    require([x[2] for x in steps] == labels and all(math.isfinite(a) and a < b and math.isfinite(b)
            for a, b, _ in steps) and all(a[1] <= b[0] for a, b in zip(steps, steps[1:])),
            "Missing, reordered or overlapping host steps")
    work = [(x["ts"], x["ts"] + x["dur"]) for x in events
            if x.get("pid") in pids and x.get("ph") == "X" and 0 < x.get("dur", 0) < math.inf]
    per_step = [sum(left < b and right > a for left, right in work) for a, b, _ in steps]
    require(min(per_step) > 0, "Missing TPU activity")
    return [len(events), len(work), min(per_step), np.median([b - a for a, b, _ in steps]) / 1000]


def outer_aten(events, step):
    """Ordered outer ATen operators on the labeled host thread, in microseconds."""
    start, end = step["ts"], step["ts"] + step["dur"]
    operators = [(e["ts"], e["ts"] + e["dur"], e["name"][6:]) for e in events
                 if e.get("name", "").startswith("aten::") and e.get("ph") == "X"
                 and e["pid"] == step["pid"] and e["tid"] == step["tid"]
                 and start <= e["ts"] < end and e["dur"] > 0]
    outer = []
    for a, b, name in sorted(operators, key=lambda x: (x[0], -x[1])):
        require(b <= end + .002, "Host operator crosses step boundary")
        if outer and a < outer[-1][1] - .002:
            require(b <= outer[-1][1] + .002, "Overlapping host operator boundaries")
        else:
            outer.append((a, b, name))
    return outer


def host_regions(ops, end, variant):
    """Identify measured eager code by its operator sequence. No attribution by device ID."""
    names = [op[2] for op in ops]
    require(variant in ("base", "mask", "project", "both"), "Unknown trace variant")

    def last(key):
        require(key in names, f"Missing host operation {key}")
        return len(names) - 1 - names[::-1].index(key)

    compact = variant in ("project", "both")
    bounded = variant in ("mask", "both")
    if compact:
        matches = []
        for i in range(len(names) - 1):
            if names[i:i+2] != ["reshape", "floor_divide"]:
                continue
            try:
                r = names.index("remainder", i)
                select = names.index("index_select", r)
                pad = names.index("pad", select)
                linear = names.index("linear", pad)
                add = names.index("add", names.index("index", linear))
                if add < names.index("cat", i):
                    matches.append((i, linear))
            except ValueError:
                continue
        require(len(matches) == 1, "Ambiguous gather or packing")
        start, linear = matches[0]
        pack = ops[linear][0] - ops[start][0]
        active = sum(b-a for a, b, _ in ops[start:linear])
    else:
        start, pack, active = last("conv2d"), 0, 0
    # The prefix concat is shared by both paths. Stop just before it.
    stop = names.index("cat", start)
    require("index" in names[start:stop] and "add" in names[start:stop]
            and "layer_norm" not in names[start:stop], "Unexpected patch embedding boundary")
    resize, arg = last("upsample_bilinear2d"), last("argmax")
    guard = last("abs") if bounded else resize
    require(stop < guard <= resize < arg and "to" in names[arg+1:], "Missing mask return")
    if bounded:
        require("le" in names[guard:resize] and "masked_fill" in names[guard:resize],
                "Missing pre-resize guard")
    else:
        require("isfinite" in names[resize:arg], "Missing post-resize check")
    return [ops[stop][0] - ops[start][0], stop - start, pack, active,
            names.count("index_select"), names.count("pad"), end - ops[guard][0]]


def host_profile(events, name):
    """Medians of five annotated calls. Enqueues overlap TPU work and include host waits."""
    markers = {f"{name}#{i}" for i in range(3, 8)}
    steps = [e for e in events if e.get("name") in markers]
    require(len(steps) == 5 and {e["name"] for e in steps} == markers, "Incomplete host spans")
    prior = -math.inf
    for step in sorted(steps, key=lambda e: e["ts"]):
        require(step.get("ph") == "X" and 0 < step["dur"] < math.inf and step["ts"] >= prior,
                "Invalid host step")
        prior = step["ts"] + step["dur"]
    results = [host_regions(outer_aten(events, s), s["ts"] + s["dur"], name.split("__")[0])
               for s in steps]
    require(len({(v[4], v[5]) for v in results}) == 1, "Inconsistent packing marker counts")
    return np.median(results, axis=0).tolist()


def capture_events(trace, sha256):
    """The digest must describe the exact bytes used for event attribution."""
    payload = trace.read_bytes()
    require(hashlib.sha256(payload).hexdigest() == sha256, "Trace changed after verification")
    return json.loads(payload)["traceEvents"]


def tables(base, folder, jobs, data):
    timing_tables(folder, jobs[2:6])
    mask_quality(base, folder, data)
    runs, traces = [], []
    for job in jobs:
        config = job["config"]
        seed, role = config["seed"], config["role"]
        runs.append([seed, role, config["commit"], job["lock"], job["packages"], job["receipt"],
                     config["reference_sha256"], config["probe_sha256"], config["plan_sha256"],
                     job["wall"], job["url"]])
        for proof in job.get("profiles", []):
            rank, label = proof["rank"], proof["method"]
            trace, = (job["root"] / "xprof" / f"rank-{rank}").rglob("*.trace.json")
            events = capture_events(trace, proof["trace_sha256"])
            activity = trace_activity(events, label) + host_profile(events, label)
            traces.append([seed, role, rank, *label.split("__"), proof["active"], *activity,
                           proof["xplane_sha256"], proof["trace_sha256"]])
    write(folder, "runs", "seed role commit lock_sha256 packages_sha256 receipt_sha256 reference_sha256 "
          "readout_sha256 plan_sha256 wall_s wandb_url", runs, 22)
    write(folder, "captures", "seed role rank variant method active events tpu_events min_step_events "
          "profiled_p50_ms host_projection_us host_projection_ops host_pack_us host_pack_active_us host_select_n host_pad_n "
          "host_mask_tail_us xplane_sha256 trace_sha256", traces, 64)
