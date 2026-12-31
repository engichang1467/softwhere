"""Offline analysis of the locked PR 108 pilot. No image access or network."""

import argparse
import os
from hashlib import sha256
from pathlib import Path

import numpy as np

from tools import vg_machine_pilot as pilot
from tools.grounding_source_screen import normalized
from tools.vg_localization import (
    NAMES,
    area,
    contrast_checks,
    decision_costs,
    endpoints,
    score,
)
from tools.vg_retired_draw import canonical, require, write

DEICTIC = {"this", "that", "these", "those", "here", "there", "he", "she", "it", "them", "they"}
BINS = {"native": 2, "relative": 3, "deictic": 2}
# All secondary percentages are rounded. Never export raw answers or fine strata.
FIELDS = (
    "win",
    "loss",
    "tie",
    "half_margin",
    "dual_preference",
    "center",
    "foil_center",
    "center_only",
    "strict_only",
    "preference",
    "tie_iou",
    "zero_tie",
    "overlap",
    "foil_overlap",
    "incompatible",
    "translatable",
    "near_miss",
    "high_overlap_blocked",
    "area_below_half",
    "area_middle",
    "area_above_double",
)


def bind(root):
    """Replay the locked verification against the independent inputs, without reopening pixels."""
    rows, queue = pilot.inputs(root)
    answers, pins = pilot.readback(root)
    require(pins == pilot.read(root / "blind" / "lock.json"), "altered lock")
    prior = pilot.read(root / "va" / "qualification.json")
    require(prior == pilot.read(root / "vb" / "qualification.json"), "prior reports differ")
    keep = pilot.read(root / "private" / "retire.json")
    for field, kind in (("key", "vg"), ("original", "flickr")):
        ids = sorted(
            sha256(canonical(["vg108-exclude", kind, str(r[field])])).hexdigest() for r in rows
        )
        require(len(set(ids)) == 800 and ids == keep[kind], "exclusion ledger mismatch")
    require(set(keep["deny"]) == {"training", "confirmation", "80", "76", "transfer"}, "invalid scope")
    expected = {}
    for row, (state, pin) in zip(rows, queue, strict=True):
        require(state == ("ready" if row["unique_source"] else "identity_quarantine"), "state drift")
        for t in row["targets"]:
            key = t["ticket"]
            require(key not in expected, "duplicate ticket")
            expected[key] = {
                "ticket": key,
                "image": row["targets"][0]["ticket"] + ".jpg",
                "state": state,
                "text": t["text"],
                "sha": pin,
            }
    for name in NAMES:
        tasks = pilot.read(root / "blind" / name / "tasks.json")
        require({t["ticket"]: t for t in tasks} == expected, "altered queue association")
        require(
            prior["detectors"][name] == list(pilot.REVISIONS[name])
            and prior["weights"][name] == pilot.TENSORS[name],
            "detector drift",
        )
    history = pilot.read(root / "private" / "identity.json")
    require(
        history["checked"] == 796
        and history["history_size"] == 3888
        and not history["duplicates"]
        and not history["historical_matches"],
        "history drift",
    )
    check = pilot.adjudicate(rows, queue, answers, set())
    require(all(prior[k] == val for k, val in check.items()), "prior adjudication mismatch")
    return rows, answers


def inputs(rows):
    refs = np.array([[t["box"] for t in r["targets"]] for r in rows], float).reshape(-1, 2, 2, 4)
    sizes = np.array([[r["width"], r["height"]] for r in rows], float).reshape(-1, 2, 2)
    flags = np.array(
        [
            bool(DEICTIC.intersection(normalized(t["text"]).split()))
            for row in rows
            for t in row["targets"]
        ]
    ).reshape(-1, 2, 2)
    # Use the original tokenization of the language flag in the archived draw.
    return refs, sizes, flags


def detector(rows, answers, ref, size):
    ordered = [answers[t["ticket"]] for row in rows for t in row["targets"]]
    obs = np.array([r["state"] == "located" for r in ordered]).reshape(-1, 2, 2)
    p = np.array([r.get("box", [0] * 4) for r in ordered], float).reshape(-1, 2, 2, 4)
    result = score(p, ref, size, obs)
    contrast_checks(p, ref, size, obs, result)
    return result


def rate(x):
    return round(100 * float(np.mean(x)), 1)


def breakdown(s):
    """All scheduled slots except area bins (located) and miss causes (located misses)."""
    seen = s.available
    misses = seen & ~s.hit
    extent = misses & (s.ceiling < 0.5)
    move = misses & (s.ceiling >= 0.5) & (s.own < 0.5)
    blocked = misses & (s.own >= 0.5)
    require(np.array_equal(extent.astype(int) + move + blocked, misses.astype(int)), "miss accounting")
    # Pool any rare threshold obstruction with the residual instead of exposing it.
    a = s.area_ratio[seen]
    require(len(a) > 0 and misses.any(), "empty group")

    def whole(pred):
        n = int(pred.sum())
        if min(n, int(pred.size) - n) < 10:
            return None
        return rate(pred)

    vals = {
        "win": whole(s.assignment > 0),
        "loss": whole(s.assignment < 0),
        "tie": whole(s.complete & (s.assignment == 0)),
        "half_margin": rate(s.margin),
        "dual_preference": whole((s.own > s.other).all(-1)),
        "center": whole(s.center),
        "foil_center": whole(s.foil_center),
        "center_only": whole(s.center & ~s.hit),
        "strict_only": whole(s.hit & ~s.center),
        "preference": whole(s.own > s.other),
        "tie_iou": whole(seen & (s.own == s.other)),
        "zero_tie": whole(seen & (s.own == 0) & (s.other == 0)),
        "overlap": rate(s.own),
        "foil_overlap": rate(s.other),
        "incompatible": whole(extent[misses]),
        "translatable": whole(move[misses]),
        "near_miss": whole((misses & s.center)[misses]),
        "high_overlap_blocked": whole(blocked[misses]),
        "area_below_half": whole(a < 0.5),
        "area_middle": whole((a >= 0.5) & (a <= 2)),
        "area_above_double": whole(a > 2),
    }
    if vals["high_overlap_blocked"] is None and blocked.any():
        vals["translatable"] = None
    if 0 < int((seen & (s.own == s.other) & (s.own != 0)).sum()) < 10:
        vals["tie_iou"] = None
    if vals["strict_only"] is None or vals["center_only"] is None:
        # A published strict-hit marginal plus center count can reveal a rare intersection.
        vals["strict_only"] = vals["center_only"] = vals["near_miss"] = None
    # Publishing both tie rates would expose the rare difference by subtraction.
    # Only the combined tie rate can leave the host.
    vals["zero_tie"] = None
    # The complete-photo marginal is already public. Any two cells would
    # recover the third. Hide the entire partition if one cell is unsafe.
    for fields in (("win", "loss", "tie"), ("area_below_half", "area_middle", "area_above_double")):
        if any(vals[k] is None for k in fields):
            for key in fields:
                vals[key] = None
    return vals


def strata(values, groups, count):
    """All rates in one partition, or none. Never publish subgroup membership."""
    out = []
    for i in range(count):
        group = groups == i
        if group.any(axis=(1, 2)).sum() < 30:
            return None
        for name in NAMES:
            for attr in ("center", "hit"):
                events = getattr(values[name], attr)[group]
                if min(int(events.sum()), int((~events).sum())) < 10:
                    return None
                out.append(5 * round(float(events.mean()) * 20))
    return out


def analyze(root):
    rows, answers = bind(root)
    ref, size, flags = inputs(rows)
    require(int(flags.sum()) == 72 and (area(ref) < 9216).sum() == 1037, "stratum drift")
    scores = {name: detector(rows, answers[name], ref, size) for name in NAMES}
    for name, anchors in (("dino", (1592, 565, 15, 1219, 10)), ("owl", (1588, 530, 12, 1233, 8))):
        s = scores[name]
        require(
            (
                s.available.sum(),
                s.hit.sum(),
                s.foil_hit.sum(),
                (s.own > s.other).sum(),
                s.hit.all((1, 2)).sum(),
            )
            == anchors,
            "PR 108 mismatch",
        )
    hit = np.stack([scores[n].hit.reshape(400, 4) for n in NAMES], axis=1)
    seen = np.stack([scores[n].available.reshape(400, 4) for n in NAMES], axis=1)
    excluded = np.array([not r["unique_source"] for r in rows]).reshape(400, 2).any(1)
    decision, work = decision_costs(hit, seen, excluded)
    common = seen.all(axis=1)
    require(
        common.sum() == 1588
        and common.all(1).sum() == 392
        and hit.all(1).sum() == 344
        and np.bincount(decision + 1, minlength=3).tolist() == [397, 0, 3],
        "original decision drift",
    )
    any_hit = hit.any(axis=1)
    best = int((any_hit.all(1) & ~excluded).sum())
    ceiling = (int(any_hit.sum()) + int((~common).sum())) // 4
    require(ceiling == 190 and 15 <= best <= ceiling, "invalid oracle")
    relative = area(ref) / size.prod(-1)[..., None]
    groups = {
        "native": area(ref) >= 9216,
        "relative": np.digitize(relative, [0.01, 0.1]),
        "deictic": flags,
    }
    result = {
        "primary": endpoints(scores),
        "secondary": {n: breakdown(scores[n]) for n in NAMES},
        "strata": {key: strata(scores, groups[key], count) for key, count in BINS.items()},
        "evaluations": work,
        "routing_bin_low": 15 + 10 * ((best - 15) // 10),
        "repacking_bound": ceiling,
    }
    validate(result)
    return result


def validate(r):
    """Fail closed on schema drift before writing any reportable bytes."""

    def number(x, lo, hi):
        return type(x) in (float, int) and lo <= x <= hi and round(x, 1) == x

    require(
        set(r)
        == {"primary", "secondary", "strata", "evaluations", "routing_bin_low", "repacking_bound"},
        "unexpected field",
    )
    require(set(r["primary"]) == {"dino_D", "dino_G", "owl_D", "owl_G"}, "endpoints")
    for line in r["primary"].values():
        require(
            type(line) is list
            and len(line) == 9
            and type(line[-1]) is bool
            and all(number(x, -200, 200) for x in line[:-1]),
            "estimate",
        )
    require(set(r["secondary"]) == set(NAMES), "detectors")
    for entry in r["secondary"].values():
        require(entry.get("zero_tie") is None, "nested tie disclosure")
        for fields in (
            ("win", "loss", "tie"),
            ("area_below_half", "area_middle", "area_above_double"),
        ):
            require(sum(entry.get(k) is None for k in fields) in (0, 3), "partial disclosure")
        require(
            set(entry) == set(FIELDS)
            and all(x is None or number(x, -100, 100) for x in entry.values()),
            "breakdown",
        )
    require(set(r["strata"]) == set(BINS), "unexpected partition")
    for key, v in r["strata"].items():
        require(
            v is None
            or (
                type(v) is list
                and len(v) == BINS[key] * 4
                and all(type(t) is int and 0 <= t <= 100 and t % 5 == 0 for t in v)
            ),
            "invalid strata",
        )
    jobs = r["evaluations"]
    require(
        type(jobs) is list
        and len(jobs) == 3
        and jobs[0] == 3180
        and all(type(t) is int and 0 < t <= 3180 for t in jobs),
        "bad costs",
    )
    b = r["routing_bin_low"]
    require(
        type(b) is int
        and b % 10 == 5
        and 15 <= b <= 190
        and type(r["repacking_bound"]) is int
        and r["repacking_bound"] == 190,
        "bad routing bound",
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    os.umask(0o077)
    write(args.out, analyze(args.root))


if __name__ == "__main__":
    main()
