"""Exact density allocations and independent grouped checks from sealed counts."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np

import density_check
import density_intervals
import density_overlap
from panel import FIT_COMMIT, REPORTER, STUDY_SHA256, align, load, receipt, require

PROTOCOL = "3f7f95ad773f5cef79a194e050f061c6a52f45d49b1f40736458b7217d89a0c8"
PAIRS = dict(live=("live_replay", "live_exchange"), frozen=("replay", "exchange"),
             initial=("live_replay", "frozen"), task=("live_replay", "control"),
             grid=("live_replay", "grid"), d2=("live_replay", "lookwhere"))
GROUPS = dict(more="more", less="fewer", swapped="same_count_changed", unchanged="identical")


def close(x, y, label):
    require(np.shape(x) == np.shape(y) and np.allclose(x, y, atol=1e-10, rtol=0),
            "Different " + label)


def verify_summary(summary, published, key):
    """Demand the original PR55 endpoint, including all four interval limits."""
    name = "interaction" if key == "interaction" else "-".join(PAIRS[key])
    ref = published["contrasts"][name]["miou"]
    gap = summary["gap"]
    close(gap["estimate"], ref["delta"], "overall estimate")
    for field in ("low", "high", "adj_low", "adj_high"):
        close(gap[field], ref[field], "bootstrap limit at " + field)
    close(sum(x["estimate"] for x in summary["effects"]), ref["delta"], "sum of effects")


def bounds(row):
    return {field: row[field] for field in ("estimate", "low", "high")}


def detail(ref, delta):
    require(delta["n"] == 2019 and delta["active_classes"] == 150, "Incomplete paired panel")
    close([delta["gap_pp"], delta["sum_pp"]], [ref["gap"]]*2, "ratio decomposition")
    close([delta["miou_b_pct"], delta["miou_a_pct"]], ref["values"][::7], "endpoints")
    groups = delta["groups"]
    bins = []
    for g, item in enumerate(ref["groups"]):
        t = delta["crowded"] if g == 2 else groups["g"+str(g)]
        require(t["n"] == item["images"] == (663, 546, 810)[g]
                and t["valid_pixels"] == item["pixels"] and t["components"] == item["targets"],
                "Different subgroup support")
        bins.append(dict(n=item["images"], pixels=item["pixels"], targets=item["targets"],
                         candidate=item["a"]["miou_pct"], base=item["b"]["miou_pct"],
                         ratio=t["contribution_pp"]))
    require(sum(t["pixels"] for t in bins) == 488668796 and bins[2]["targets"] == 8489,
            "Wrong total support")
    turnover = {}
    for key, k in GROUPS.items():
        t = groups[k]
        turnover[key] = dict(n=t["n"], up=t["improved"], down=t["worse"], flat=t["flat"],
                             gained=t["gained"], lost=t["lost"], ratio=t["contribution_pp"],
                             net_pixels=t["net_correct"], pixels=t["valid_pixels"])
    for field in delta["crowded"]:
        close(sum(groups[k][field] for k in GROUPS.values()), delta["crowded"][field],
              "crowded decomposition for " + field)
    return dict(turnover=turnover, bins=bins)


def analyze(panel):
    exact, overlap, view = {}, {}, {}
    for key, (first, second) in PAIRS.items():
        a, b = panel.arms[first], panel.arms[second]
        exact[key] = density_check.check(a, b)
        overlap[key] = density_overlap.compare(a, b, panel.labels)
        view[key] = detail(exact[key], overlap[key])
    for k in ("values", "effects", "gap"):
        require(np.isfinite([r[k] for r in exact.values()]).all(), "Nonfinite reference")
    exact["interaction"] = {
        k: (np.asarray(exact["live"][k])-np.asarray(exact["frozen"][k])).tolist()
        for k in ("values", "effects", "gap")
    }
    view["interaction"] = {}
    print("Independent reference endpoints accepted", panel.seed, flush=True)
    results = density_intervals.infer(panel.arms, panel.scenes, PAIRS, draws=20000, seed=42)
    require(set(results) == set(exact), "Incomplete comparison set")
    for key, r in results.items():
        close(r["values"], exact[key]["values"], "mixtures")
        close([entry["estimate"] for entry in r["effects"]], exact[key]["effects"], "group effects")
        verify_summary(r, panel.published, key)
        view[key].update(values=r["values"], effects=[bounds(x) for x in r["effects"]],
                         gap=bounds(r["gap"]))
    print("All seven paired endpoints reproduced", panel.seed, flush=True)
    return dict(exact=exact, overlap=overlap, summaries=results, view=view)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("release", type=Path)
    p.add_argument("receipts", type=Path)
    p.add_argument("destination", type=Path)
    args = p.parse_args()
    require(os.environ.get("SOFTWHERE_BACKEND") == "cpu" and not args.destination.exists(),
            "Use offline CPU with a new location")
    require(sha256(Path(__file__).with_name("density_protocol.md").read_bytes()).hexdigest()
            == PROTOCOL, "Wrong protocol")
    record = receipt(args.release)
    panels = [load(seed, record, args.receipts) for seed in (42, 43)]
    align(*panels)
    out = dict(study_sha256=STUDY_SHA256, fit=FIT_COMMIT, reporter=REPORTER, pairs=PAIRS,
               protocol_sha256=PROTOCOL, draws=20000, bootstrap_seed=42,
               seeds={str(panel.seed): analyze(panel) for panel in panels})
    content = (json.dumps(out, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n").encode()
    with args.destination.open("xb") as fh:
        fh.write(content)
    print("Verified PR55 density decomposition", sha256(content).hexdigest(), flush=True)


if __name__ == "__main__":
    main()
