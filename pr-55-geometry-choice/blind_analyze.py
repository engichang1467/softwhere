"""Measure fixed position-only choices on the existing PR55 calibration evidence."""
import argparse
from fractions import Fraction as F
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np

import blind_bootstrap
import blind_review
import blind_rules
import blind_ties
from panel import ARMS, FIT_COMMIT, STUDY_SHA256, align, load, receipt, require
from routing_cohorts import cohort, measure

PROTOCOL = "4791aab176d4d43fcea98c7b6dce6553675e5dbb22eef33ff7db69b468f8ba43"
REPORTER = "5320a9d8f9d773bd80dafbf435dd34d1c1d4a071"
RULES = ("retain", "medoid", "spread")
BASES = ("frozen", "grid", "lookwhere")
METRICS = ("miou", "crowded")
DRAWS = 20_000
BOOTSTRAP_SEED = 42


def decide(sites, ref):
    """No target, prediction, score field, fitted weight or scene membership input."""
    original = [a.copy() for a in (sites, ref)]
    sites.setflags(write=False)
    ref.setflags(write=False)
    scores = blind_rules.scores(sites, ref)
    require(set(scores) == set(RULES), "Missing scores")
    result = {}
    for name in RULES:
        require(scores[name].dtype == np.int64 and scores[name].shape == (len(ref), 5),
                "Bad score panel")
        result[name] = np.argmax(scores[name], axis=1).astype(np.int64)
        result[name].setflags(write=False)
        scores[name].setflags(write=False)
    blind_review.verify(sites, ref, scores, result)
    require(all(np.array_equal(a,b) for a,b in zip(original, (sites, ref), strict=True)),
            "Unexpected position mutation")
    return scores, result


def digests(result):
    return {rule:sha256(result[rule].astype("u1").tobytes()).hexdigest() for rule in RULES}


def layouts(arms, order):
    """Read only the integer site IDs necessary for deciding between the alternatives."""
    def one(name):
        a = arms[name]["sites"]
        require(a.dtype.kind in "iu" and a.shape == (len(order), 72)
                and int(a.min()) >= 0 and int(a.max()) < 37**2, "Invalid integer positions")
        return a[order].astype(np.int64)
    require(np.array_equal(np.sort(order), np.arange(len(order))), "Bad row permutation")
    return np.stack([one(name) for name in ARMS], 1), one("frozen")


def ordered_counts(arms, names, order, scenes):
    fields = ("intersection", "union", "pixels", "correct", "hits", "targets")
    take = {k:{j:arms[k][j][order] for j in fields} for k in names}
    return cohort(take, names, scenes, grouped=False)


def frequency_reference(batch, route):
    """Independent calculation using exact integer sums and ratios."""
    chosen = np.bincount(route, minlength=5)
    n = len(route)
    inter, union, hits = (chosen @ batch[k].sum(axis=0) for k in ("I", "U", "hits"))
    require(int(union.min()) > 0 and int(batch["targets"].sum()) > 0,
            "Incomplete original support")
    total = sum((F(int(x), int(y)) for x,y in zip(inter, union, strict=True)), F())
    return dict(neutral_miou=float(total * 100 / len(union)),
                neutral_crowded=float(F(100*int(hits), n*int(batch["targets"].sum()))))


def validate_point(batch, route, result, interval, scores):
    point = measure(batch, route)
    neutral = frequency_reference(batch, route)
    tied = int(((scores == scores.max(1, keepdims=True)).sum(1) > 1).sum())
    require(tied == result["ties"] and result["counts"] == point["images"]
            and result["covered"] == point["covered"], "Choice count mismatch")
    for metric in METRICS:
        ref = "neutral_" + metric
        delta = point[metric] - neutral[ref]
        for x,y in ((point[metric], result[metric]), (neutral[ref], result[ref]),
                    (result["delta_"+metric], delta), (interval["delta_"+metric], delta)):
            require(abs(x-y) < 1.e-10, "Inconsistent paired contrast")
        low, high = result["range_"+metric]
        require(low - 1.e-10 <= delta <= high + 1.e-10, "Default tie order missing")
        lo, hi = interval["ci_"+metric]
        a, b = interval["adj_"+metric]
        require(-100 <= a <= lo <= hi <= b <= 100, "Invalid intervals")
    return dict(result, **{k:v for k,v in interval.items() if k not in result})


def analyze(panel, order, scenes, unit, scores, routes, pins):
    require(digests(routes) == pins, "Unpinned decision")
    refs = {}
    for names in (BASES, ARMS):
        batch = ordered_counts(panel.arms, names, order, scenes)
        require(batch["I"].shape == (2019, len(names), 150)
                and int(batch["targets"].sum()) == 8489
                and np.count_nonzero(batch["targets"]) == 810, "Panel mismatch")
        for a,name in enumerate(names):
            observed = measure(batch, np.full(2019, a, dtype=np.int64))
            pub = panel.published["score"][name]
            require(abs(observed["miou"]-pub["miou"]) < 1.e-10
                    and abs(observed["crowded"]-pub["crowded_recall"]) < 1.e-10,
                    "Earlier totals changed")
            refs[name] = {k:observed[k] for k in ("miou","crowded","covered")}
    # The last batch contains only the five fitted arms.
    point = blind_ties.sensitivity(batch, scores)
    print("Checked all global orderings", panel.seed, flush=True)
    bounds = blind_bootstrap.bootstrap(batch, routes, unit, draws=DRAWS, seed=BOOTSTRAP_SEED)
    require(set(bounds) == set(point) == set(RULES), "Wrong inference family")
    rules = {}
    for rule in RULES:
        cell = validate_point(batch, routes[rule], point[rule], bounds[rule], scores[rule])
        cell["vs_initial_hits"] = cell["covered"] - refs["frozen"]["covered"]
        cell["vs_grid_miou"] = cell["miou"] - refs["grid"]["miou"]
        cell["floor_pass"] = bool(200*cell["vs_initial_hits"] >= -8489)
        cell["grid_pass"] = bool(cell["vs_grid_miou"] > 0)
        rules[rule] = cell
    require(digests(routes) == pins, "Changed routing")
    return dict(refs=refs, rules=rules, decisions_sha256=pins)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("release", "receipts", "destination"):
        parser.add_argument(name, type=Path)
    a = parser.parse_args()
    require(os.environ.get("SOFTWHERE_BACKEND") == "cpu" and not a.destination.exists(),
            "Use offline CPU with a new destination")
    require(sha256(Path(__file__).with_name("blind_protocol.md").read_bytes()).hexdigest()
            == PROTOCOL, "Protocol digest")
    record = receipt(a.release)
    panels = [load(seed, record, a.receipts) for seed in (42,43)]
    orders = [np.arange(2019), align(*panels)]
    scenes = panels[0].scenes
    lut = {}
    unit = np.array([lut.setdefault(v, len(lut)) for v in scenes], dtype=np.int64)
    require(len(lut) == 2010, "Wrong number of scene groups")
    sealed = []
    for panel,order in zip(panels, orders, strict=True):
        scores, routes = decide(*layouts(panel.arms, order))
        pins = digests(routes)
        print("Checked positions and sealed choices", panel.seed, pins, flush=True)
        sealed.append((scores,routes,pins))
    agree = {r:int(np.sum(sealed[0][1][r] == sealed[1][1][r])) for r in RULES}
    results = {}
    for panel,order,values in zip(panels, orders, sealed, strict=True):
        results[str(panel.seed)] = analyze(panel, order, scenes, unit, *values)
        print("Checked paired contrasts", panel.seed, flush=True)
    out = dict(study_sha256=STUDY_SHA256, fit=FIT_COMMIT, reporter=REPORTER,
               protocol_sha256=PROTOCOL, arms=ARMS, agreement=agree, study=results,
               draws=DRAWS, bootstrap_seed=BOOTSTRAP_SEED, family=12, images=2019,
               scenes=2010, crowded_images=810, components=8489, budget=72)
    raw = (json.dumps(out, sort_keys=True, separators=(",", ":"), allow_nan=False)+"\n").encode()
    with a.destination.open("xb") as f:
        f.write(raw)
    print("Verified geometry choices", sha256(raw).hexdigest(), flush=True)


if __name__ == "__main__":
    main()
