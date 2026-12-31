"""Score only after locking both synthetic queues. No image or weight downloads."""

import argparse
import math
from pathlib import Path

from scipy.stats import binomtest

from tools.synthetic_blind import PIN, collect, require, validate
from tools.synthetic_panel import (
    CONDITIONS,
    COUNT,
    REVISIONS,
    SIZE,
    hash_value,
    manifest,
    queue,
    read,
    render,
    ticket,
)
from tools.vg_blind_locate import TENSORS
from tools.vg_retired_draw import write

ARMS = (*CONDITIONS, "sorted", "duplicate", "fixed")
COMPARISONS = ("noun", "blind", "sorted")


def point(p):
    if p is None:
        return None
    x, y, r, b = p["box"]
    return [(x + r) / 2, (y + b) / 2]


def label(pt, mask):
    if pt is None:
        return -1
    if len(pt) != 2 or not all(math.isfinite(v) and 0 <= v < SIZE for v in pt):
        return -1
    return int(mask[math.floor(pt[1]), math.floor(pt[0])])


def points_for(rows):
    """No reference identities are used to select or reorder model points."""
    require(
        set(rows) == set(CONDITIONS) and all(len(x) == 2 for x in rows.values()), "missing request"
    )
    for name in ("noun", "blind"):
        require(rows[name][0] == rows[name][1], "repeatability failure")
    full = [point(r[0]) for r in rows["full"]]
    return {
        "full": full,
        "noun": [point(r[0]) for r in rows["noun"]],
        "blind": [point(rows["blind"][k][k]) for k in range(2)],
        "sorted": sorted(full, key=lambda v: (math.inf, math.inf) if v is None else tuple(v)),
        "duplicate": [point(r[0]) for r in rows["blind"]],
        "fixed": [[SIZE / 2, SIZE / 2]] * 2,
    }


def classify(points, mask, targets):
    require(sorted(targets) == [0, 1] and len(points) == 2, "bad paired assignment")
    ids = [label(pt, mask) for pt in points]
    codes = [
        ("missing" if v == -1 else "outside" if v == 0 else "hit" if v == k + 1 else "other")
        for v, k in zip(ids, targets, strict=True)
    ]
    if codes == ["hit", "hit"]:
        group = "both"
    elif codes == ["other", "other"]:
        group = "reversed"
    elif ids[0] > 0 and ids[0] == ids[1]:
        group = "collapsed"
    else:
        group = "residual"
    return {"slots": codes, "pair": group}


def gate(counts):
    require(
        set(counts) == set(ARMS) and all(type(x) is int and 0 <= x <= COUNT for x in counts.values()),
        "invalid arm counts",
    )
    return counts["full"] >= 24 and all(counts[a] < 24 for a in ARMS if a != "full")


def count(values):
    n = len(values)
    y = sum(r["pair"] == "both" for r in values)
    interval = binomtest(y, n).proportion_ci(confidence_level=0.95, method="exact")
    return {
        "scenes": n,
        "interval": [float(x) for x in interval],
        **{
            k: sum(r["pair"] == k for r in values)
            for k in ("both", "collapsed", "reversed", "residual")
        },
        **{
            k: sum(r["slots"].count(k) for r in values) for k in ("hit", "other", "outside", "missing")
        },
    }


def compare(full, base):
    wins = sum(x and not y for x, y in zip(full, base, strict=True))
    losses = sum(y and not x for x, y in zip(full, base, strict=True))
    n = wins + losses
    p = float(binomtest(wins, n, alternative="greater").pvalue) if n else 1.0
    return {
        "wins": wins,
        "losses": losses,
        "ties": len(full) - n,
        "pp": 100 * (wins - losses) / len(full),
        "p": p,
    }


def holm(tests):
    last = 0.0
    for rank, t in enumerate(sorted(tests, key=lambda r: r["p"])):
        last = min(1.0, max(last, t["p"] * (len(tests) - rank)))
        t["adjusted"] = last


def evaluate(scenes, answers, seal):
    require(scenes == manifest() and set(answers) == set(REVISIONS), "panel drift")
    freeze = {"manifest": hash_value(scenes)}
    for name, results in answers.items():
        jobs = queue(scenes, name)
        freeze[name] = hash_value(jobs)
        require(set(results) == {r["id"] for r in jobs}, "wrong membership")
        for result in results.values():
            validate(result)
    require(
        seal == {"pins": PIN, "freeze": hash_value(freeze), "records": hash_value(answers)},
        "outcome or assignment changed",
    )
    report = {
        "models": {},
        "comparisons": [],
        "blind_tail": float(binomtest(24, 32, alternative="greater").pvalue),
    }
    outcomes = []
    for name in REVISIONS:
        values = {a: [] for a in ARMS}
        for s in scenes:
            i = s["index"]
            _, mask = render(s)
            pairs = {
                c: [answers[name][ticket(name, i, c, slot)] for slot in range(2)] for c in CONDITIONS
            }
            points = points_for(pairs)
            for arm, pts in points.items():
                row = classify(pts, mask, s["targets"])
                values[arm].append(row)
                outcomes.append({"model": name, "scene": i, "arm": arm, "points": pts, **row})
        scores = {k: count(v) for k, v in values.items()}
        counts = {key: v["both"] for key, v in scores.items()}
        require(
            all(counts[a] == 0 for a in ("noun", "duplicate", "fixed")), "identical outputs cannot win"
        )

        def success(k, panel=values):
            return [r["pair"] == "both" for r in panel[k]]

        for control in COMPARISONS:
            report["comparisons"].append(
                {"model": name, "control": control, **compare(success("full"), success(control))}
            )
        available = sum(
            None not in r["points"] for r in outcomes if r["model"] == name and r["arm"] == "blind"
        )
        strata = {}
        for field in ("shape", "axis"):
            for value in sorted({s[field] for s in scenes}):
                idx = [s["index"] for s in scenes if s[field] == value]
                strata[value] = {"n": len(idx), **{a: sum(success(a)[j] for j in idx) for a in ARMS}}
        report["models"][name] = {
            "scores": scores,
            "strata": strata,
            "pass": gate(counts),
            "distinct_available": available,
        }
    holm(report["comparisons"])
    report["pass"] = all(t["pass"] for t in report["models"].values())
    return report, outcomes


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    lock = read(args.root / "lock.json")
    answers, pins = collect(args.root)
    require(pins == lock, "lock mismatch")
    scenes = read(args.root / "scenes.json")
    report, outcomes = evaluate(scenes, answers, lock)
    args.out.mkdir(exist_ok=True)
    write(args.out / "panel.json", scenes)
    write(args.out / "results.json", report)
    write(args.out / "decisions.json", outcomes)
    write(args.out / "lock.json", {"revisions": REVISIONS, "weights": TENSORS, **lock})
    for name in REVISIONS:
        write(args.out / (name + "-requests.json"), queue(scenes, name))
        write(args.out / (name + "-predictions.json"), answers[name])


if __name__ == "__main__":
    main()
