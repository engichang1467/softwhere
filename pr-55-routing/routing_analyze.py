"""Conditional envelopes for the fixed K72 predictions on the PR55 panel."""
import argparse
from fractions import Fraction as F
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np

from panel import ARMS, FIT_COMMIT, REPORTER, STUDY_SHA256, align, load, receipt, require
from routing_bound import construct
from routing_verify import verify
from routing_cohorts import cohort, measure
from routing_frontier import constrained, frontier


PROTOCOL = "a1e64127a9facf234a6e17679c16f56c62032873b59fe1baba2d6a15f5fff991"
SCALE = 10**12
PLACES = 10**8
LIVE = ("live_exchange", "live_replay")
REFS = ("grid", "lookwhere", "frozen") + LIVE


def floor_pp(value):
    return (value*PLACES // 1) / PLACES


def ceil_pp(value):
    return -floor_pp(-value)


def exact(batch, route):
    row = np.arange(len(route))
    i, u = (batch[k][row, route].sum(0) for k in ("I", "U"))
    require(np.all(u > 0), "Missing class")
    return sum((F(int(x), int(y)) for x, y in zip(i, u, strict=True)), F()) * 100 / len(i)


def choose(cost, hits):
    eligible = np.where(cost == cost.min(axis=1, keepdims=True), hits, -1)
    return eligible.argmax(axis=1)


def dual(cost, hits, need, limit):
    """Check a supported optimum by the two neighboring linear penalties."""
    result = constrained(cost, hits, need)
    if need > limit:
        require(result is None, "Infeasible coverage accepted")
        return None
    require(result is not None, "Lost feasible route")
    bound, price = result
    require(isinstance(bound, F) and isinstance(price, F) and price >= 0, "Invalid dual fields")
    n, d = price.as_integer_ratio()
    total = n * need
    low, high = 0, 0
    for costs, counts in zip(cost.tolist(), hits.tolist(), strict=True):
        row = [(d*v-n*h, h) for v, h in zip(costs, counts, strict=True)]
        val, lo = min(row)
        hi = max(h for x, h in row if x == val)
        low += lo
        high += hi
        total += val
    require(bound == F(total, d) and high >= need and (price == 0 or low <= need),
            "Incorrect dual value or unsupported optimum")
    return bound, price


def witnesses(batch, certificate):
    """Compute pooled ratios on candidate assignments, preserving unit pairing."""
    hits = batch["hits"]
    cost = certificate["cost"]
    n, a, classes = batch["I"].shape
    idx = np.arange(n)
    supported = frontier(cost, hits)
    routes = [("constant_"+str(k), np.full(n, k, dtype=np.int64)) for k in range(a)]
    routes += [("min_"+key, choose(certificate[key], hits)) for key in ("cost", "lower_cost")]
    routes += [("supported_"+str(k), route) for k, route in enumerate(supported["routes"])]
    require(len(supported["routes"]) == len(supported["penalties"]) > 0
            and np.array_equal(supported["routes"][0], routes[a][1]),
            "Missing zero-price optimizer")
    prev = -1
    results = []
    for key, z in routes:
        require(z.shape == (n,) and z.dtype.kind in "iu" and z.min() >= 0 and z.max() < a,
                "Invalid assignment")
        covered = int(hits[idx, z].sum())
        if key.startswith("supported_"):
            require(covered > prev, "Nonincreasing hit frontier")
            prev = covered
        achieved = exact(batch, z)
        penalty = sum(map(int, cost[idx, z]))
        require(achieved <= certificate["independent"] - F(100*penalty, classes*SCALE)
                <= certificate["upper"], "Witness exceeds bound")
        results.append((achieved, covered, key, z))
    require(prev == int(hits.max(1).sum()), "Missed maximum coverage")
    return results, len(supported["routes"])


def choose_best(batch, results, minimum):
    score, count, name, route = max((t for t in results if t[1] >= minimum), key=lambda v: v[:2])
    details = measure(batch, route)
    require(details["miou"] == float(score) and details["covered"] == count, "Witness score mismatch")
    details.update(method=name, miou=floor_pp(score))
    return score, details


def assess(batch, thresholds):
    i, u, hits = batch["I"], batch["U"], batch["hits"]
    n, a, c = i.shape
    certificate = construct(i, u)
    verify(i, u, certificate)
    maximum = int(hits.max(axis=1).sum())
    options, count = witnesses(batch, certificate)
    best, details = choose_best(batch, options, 0)
    components = int(batch["targets"].sum())
    require(best <= certificate["upper"] <= certificate["independent"], "Inconsistent endpoints")
    cell = dict(units=n, components=components, constant_hits=max(t[1] for t in options[:a]),
                max_hits=maximum, best=float(max(t[0] for t in options[:a])),
                independent=ceil_pp(certificate["independent"]),
                upper=ceil_pp(certificate["upper"]), witness=floor_pp(best), constraints={})
    audit = dict(supported=count, unconstrained=details, constrained={})
    for name, min_hits in dict(thresholds, maximum=maximum).items():
        proof = dual(certificate["cost"], hits, min_hits, maximum)
        slot = dict(minimum=min_hits, upper=None, witness=None)
        result = None
        if proof is not None:
            penalty, price = proof
            bound = certificate["independent"] - penalty * F(100, c*SCALE)
            score, result = choose_best(batch, options, min_hits)
            require(score <= bound <= certificate["upper"], "Inconsistent constrained endpoints")
            slot.update(upper=ceil_pp(bound), witness=floor_pp(score))
            result.update(price_num=price.numerator, price_den=price.denominator,
                          dual_num=penalty.numerator, dual_den=penalty.denominator)
        cell["constraints"][name] = slot
        audit["constrained"][name] = result
    return cell, audit


def analyze(panel):
    reference = cohort(panel.arms, REFS, panel.scenes, grouped=True)
    refs = {}
    for j, name in enumerate(REFS):
        stats = measure(reference, np.full(len(reference["I"]), j, dtype=np.int64))
        published = panel.published["score"][name]
        require(abs(stats["miou"] - published["miou"]) < 1e-10
                and abs(stats["crowded"] - published["crowded_recall"]) < 1e-10,
                "Reference inconsistency")
        refs[name] = {k:stats[k] for k in ("miou", "covered", "crowded")}
    require(np.count_nonzero(panel.arms["frozen"]["targets"] >= 6) == 810,
            "Crowded panel changed")
    thresholds = dict(live=refs["live_exchange"]["covered"], initial=refs["frozen"]["covered"],
                      within=refs["frozen"]["covered"]-8489//200)
    view, evidence = dict(refs=refs), {}
    for scale, units in (("scene", 2010), ("image", 2019)):
        view[scale], evidence[scale] = {}, {}
        for pool, names in (("live", LIVE), ("five", ARMS)):
            batch = cohort(panel.arms, names, panel.scenes, grouped=scale == "scene")
            require(batch["I"].shape == (units, len(names), 150)
                    and int(batch["targets"].sum()) == 8489, "Unit or support mismatch")
            cell, proof = assess(batch, thresholds)
            for key in ("max_hits", "constant_hits"):
                if scale == "image":
                    require(cell[key] >= view["scene"][pool][key], "Grouping contradiction")
                if pool == "five":
                    require(cell[key] >= view[scale]["live"][key], "Subset contradiction")
            view[scale][pool] = cell
            evidence[scale][pool] = proof
            print("Verified routing bounds", panel.seed, pool, scale, flush=True)
    return dict(view=view, evidence=evidence)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("release", type=Path)
    p.add_argument("receipts", type=Path)
    p.add_argument("destination", type=Path)
    args = p.parse_args()
    require(os.environ.get("SOFTWHERE_BACKEND") == "cpu" and not args.destination.exists(),
            "Use offline CPU with a new destination")
    require(sha256(Path(__file__).with_name("routing_protocol.md").read_bytes()).hexdigest()
            == PROTOCOL, "Wrong protocol")
    record = receipt(args.release)
    panels = [load(seed, record, args.receipts) for seed in (42, 43)]
    align(*panels)
    out = dict(study_sha256=STUDY_SHA256, fit=FIT_COMMIT, reporter=REPORTER,
               pools=dict(live=LIVE, five=ARMS), scale=SCALE, decimal_places=8,
               protocol_sha256=PROTOCOL,
               seeds={str(panel.seed): analyze(panel) for panel in panels})
    content = (json.dumps(out, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n").encode()
    with args.destination.open("xb") as fh:
        fh.write(content)
    print("Verified PR55 routing study", sha256(content).hexdigest(), flush=True)


if __name__ == "__main__":
    main()
