"""Offline analysis of PR 115. All model inputs and decisions remain private."""

import argparse
import os
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np

from tools.false_approval import (
    CAUSES,
    DRAWS,
    FLAGS,
    PROBES,
    SEED,
    TYPES,
    MatchDraws,
    decide,
    flags,
    intervals,
    matched,
)
from tools.oi_fresh_score import verification
from tools.oi_replay import mask_for
from tools.scale_queue import committed, evidence, ticket
from tools.scale_score import analyze
from tools.scale_verification import ORDERS, selected
from tools.synthetic_panel import hash_value, read
from tools.vg_blind_locate import digest, require
from tools.vg_retired_draw import write

N = 654
GENERATION = "3b7577519f81ae37280a0368dd9e713425ad04b8"
MODELS = ("dino", "owl")
PARENT = {
    "audit": "ed63c7b375ba8af56a321aecf4961abe0a137e3f1fc4cd86582d516c23dd6701",
    "power": "3be213d15d51c1f21f55a72016e3b759859c325afeaf8b2f28d3c43bf342df02",
}


def check(root, stamp):
    require(
        read(stamp)
        == {
            **committed(root),
            "frozen": digest(root / "frozen.json"),
            "lock": digest(root / "lock.json"),
        },
        "parent inputs changed",
    )


def reproduce(root, ram, source, models, saved, out):
    analyze(root, ram, source, models, GENERATION, out)
    for name, sha in PARENT.items():
        require(digest(out / (name + ".json")) == sha, "published baseline mismatch")
    require(digest(out / "decisions.json") == digest(saved), "parent decision commitment")
    return read(out / "audit.json")


def blind(receipts):
    """Build all six independent global matches without access to truth."""
    geometry = {(m, o): [] for m in MODELS for o in ORDERS}
    pointers = []
    for i in range(N):
        ptr = [receipts["clip"][ticket("clip", i, q)] for q in (0, 1)]
        pointers.append(ptr)
        for m in MODELS:
            proposals = [receipts[m][ticket(m, i, q)] for q in (0, 1)]
            for o, boxes in zip(ORDERS, selected(proposals), strict=True):
                geometry[m, o].append(decide(boxes, ptr))
    references = {}
    for cell, v in geometry.items():
        references[cell] = matched(
            [x.distance for x in v], [x.eligible for x in v], sum(x.scale for x in v)
        )
    return geometry, references, pointers


def snapshots(y, a):
    return {"tp": int(sum(y & a)), "fp": int(sum(~y & a))}


def diagnose(v, ref, y, parent):
    fixed = np.array([x.fixed for x in v], bool)
    scaled = np.array([x.scale for x in v], bool)
    eligible = np.array([x.eligible for x in v], bool)
    require(len(y) == len(v) == len(ref) == N, "panel")
    result = {
        "valid": int(sum(y)),
        "eligible": int(sum(eligible)),
        "eligible_correct": int(sum(y & eligible)),
    }
    require(result["valid"] == parent["valid"], "truth drift")
    for name, picks in (("fixed", fixed), ("scale", scaled)):
        result[name] = snapshots(y, picks)
        require(all(parent[name][t] == val for t, val in result[name].items()), "control mismatch")
    shifts = {
        "correct_added": int(sum(y & scaled & ~fixed)),
        "correct_lost": int(sum(y & ~scaled & fixed)),
        "errors_added": int(sum(~y & scaled & ~fixed)),
        "errors_removed": int(sum(~y & ~scaled & fixed)),
        "errors_retained": int(sum(~y & scaled & fixed)),
    }
    require(
        all(parent["change"][k] == val for k, val in shifts.items() if k != "errors_retained"),
        "shift drift",
    )
    result["movement"] = shifts
    k = int(sum(scaled))
    require(abs(sum(ref) - k) < 1e-9 and not np.any(ref[~eligible]), "unequal admissions")
    g = float(y @ ref)
    delta = result["scale"]["tp"] - g
    result["equal"] = {
        "tp": g,
        "fp": k - g,
        "tp_ceiling": min(k, result["eligible_correct"]),
        "scale_only_correct": float((scaled & y) @ (1 - ref)),
        "scale_only_error": float((scaled & ~y) @ (1 - ref)),
        "global_only_correct": float((~scaled & y) @ ref),
        "global_only_error": float((~scaled & ~y) @ ref),
        "common": float(scaled @ ref),
        "yield_pp": 100 * delta / N,
        "precision_pp": 100 * delta / k if k else None,
        "fractional": bool(np.any((ref > 0) & (ref < 1))),
        "sparse": bool(np.count_nonzero(scaled != ref) < 10),
    }
    result["probes"] = {}
    for key in PROBES:
        z = np.asarray([getattr(x, key) for x in v], bool)
        require(not np.any(z & ~scaled), "not a veto")
        stats = snapshots(y, z)
        if key == "cap":
            bounds = verification(y, z, 0.05 / 8)
            stats.update(precision_lb=bounds["precision_lb"], coverage_lb=bounds["coverage_lb"])
        result["probes"][key] = stats
    return result, MatchDraws([x.distance for x in v], eligible, scaled, y)


def band(k, total):
    """Bin pooled descriptive rates. No partitions of individual cells are released."""
    require(0 <= k <= total and total >= 30, "pool")
    if k < 10:
        return "low"
    if total - k < 10:
        return "high"
    return int(5 * ((40 * k + total) // (2 * total)))


def describe(total, counts, bad):
    result = {name: band(counts[name], total) for name in FLAGS}
    if bad:
        for label, group in (("detector", TYPES), ("attribution", CAUSES)):
            require(sum(counts[k] for k in group) == total, "partition error")
            ok = all(min(counts[k], total - counts[k]) >= 10 for k in group)
            result[label] = {k: band(counts[k], total) for k in group} if ok else None
        if result["attribution"] is None:
            result["pointer_correct"] = None
    return result


def protect(cells, patterns):
    """Keep repaired elongation removals interval-valued, including all derived summaries."""
    import copy

    public = copy.deepcopy(cells)
    group = [public[m][o] for m in MODELS for o in ORDERS[1:]]
    for key, arm, event, n in (
        ("tp", "correct", "correct_added", 220),
        ("fp", "wrong", "errors_added", 97),
    ):
        limits = [t["movement"][event] for t in group]
        exact = [t["scale"][key] - t["probes"]["long_box"][key] for t in group]
        tag = patterns[arm]["elongated"]
        require(band(sum(exact), n) == tag, "inconsistent elongation")

        def ambiguous(bounds, n=n, tag=tag):
            total_low = sum(z[0] for z in bounds)
            total_high = sum(z[1] for z in bounds)
            totals = [j for j in range(total_low, total_high + 1) if band(j, n) == tag]
            if len(totals) < 2:
                return False
            return all(
                max(lo, min(totals) - total_high + hi) < min(hi, max(totals) - total_low + lo)
                for lo, hi in bounds
            )

        intervals = [
            [10 * (z // 10), min(limit, 10 * (z // 10) + 9)]
            for limit, z in zip(limits, exact, strict=True)
        ]
        if not ambiguous(intervals):
            intervals = [[0, u] for u in limits]
        require(ambiguous(intervals), "disclosure review required")
        for cell, span, v in zip(group, intervals, exact, strict=True):
            require(span[0] <= v <= span[1], "bad bound")
            item = cell["probes"]["long_box"]
            item.pop(key)
            item[key + "_removed"] = span
    return public


def criteria(b):
    p = b["probes"]["cap"]
    a = b["scale"]
    kept = p["tp"] + p["fp"]
    return {
        "ranking": b["equal"]["adjusted"][0] > 0,
        "preferential": p["fp"] * a["tp"] < p["tp"] * a["fp"],
        "rates": kept > 0 and 10 * p["tp"] >= 9 * kept and 5 * kept >= N,
    }


def run(root, ram, source, models, stamp, saved, out):
    out.mkdir(mode=0o700)
    check(root, stamp)
    parent = reproduce(root, ram, source, models, saved, out / "parent")
    deck, data = evidence(root, ram, source, models)
    require(
        len(deck) == N and parent["repeats"] == 48 and sum(map(len, data.values())) == 3972,
        "receipt drift",
    )
    for m in (*MODELS, "clip"):
        items = read(root / m / "jobs.json")
        require(
            len(data[m]) == len(items) == 1324 and len({(r["rgb"], r["text"]) for r in items}) == 1308,
            "repeat count",
        )
    geom, ref, ptr = blind(data)
    write(
        out / "blind.json",
        {"digest": hash_value([[[asdict(g) for g in geom[k]], ref[k].tolist()] for k in geom])},
    )
    masks = [mask_for(ram / "masks", r) for r in deck]
    cells = {m: {} for m in MODELS}
    pools = {"correct": Counter(), "wrong": Counter()}
    tasks = []
    targets = []
    for (m, o), v in geom.items():
        truth = []
        for i, x in enumerate(v):
            ok, z = flags(x, ptr[i], masks[i], deck[i]["order"])
            truth.append(ok)
            if z and o != "original":
                bucket = pools["correct" if ok else "wrong"]
                bucket["events"] += 1
                bucket.update(z)
        row, task = diagnose(v, ref[m, o], np.array(truth, bool), parent["cells"][m][o])
        cells[m][o] = row
        tasks.append(task)
        targets.append(row["equal"])
    for (_, order), r, z in zip(geom, targets, intervals(tasks, N), strict=True):
        if order == "original":
            z.pop("adjusted")
        r.update(z)
    require(pools["wrong"]["events"] == 97 and pools["correct"]["events"] == 220, "mechanism totals")
    primary = [criteria(cells[m][o]) for m in MODELS for o in ORDERS[1:]]
    summary = {k: all(c[k] for c in primary) for k in primary[0]}
    result = {
        "n": N,
        "receipts": 3972,
        "repeats": 48,
        "seed": SEED,
        "draws": DRAWS,
        "cells": cells,
        "patterns": {k: describe(v["events"], v, k == "wrong") for k, v in pools.items()},
        "criteria": summary,
        "advance": all(summary.values()),
        "training": False,
        "release": False,
    }
    check(root, stamp)
    write(out / "internal.json", result)
    result["cells"] = protect(cells, result["patterns"])
    write(out / "audit.json", result)
    print("Parent intact, 6 comparisons and 18 vetoes audited. No policy change.")


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "ram", "source", "models", "stamp", "saved", "out"):
        p.add_argument(arg, type=Path)
    run(**vars(p.parse_args()))
