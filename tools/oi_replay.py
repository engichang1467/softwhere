"""PR 112. Reconstruct the frozen panel from archived masks and receipts only.

The detector and pointer outputs are read-only. No model, RGB file or loader is
needed. Any drift must fail before computing new contrasts.
"""

import argparse
import math
import os
from hashlib import sha256
from pathlib import Path

import numpy as np
from PIL import Image

from tools import oi_mask_audit as prior
from tools.oi_blind import collect
from tools.oi_failure import CONTRASTS, PRIMARY, SOURCES, N, decide, intervals, photo
from tools.oi_natural_panel import tasks, trial_task
from tools.synthetic_panel import SIZE, hash_value, read
from tools.vg_blind_locate import digest
from tools.vg_retired_draw import require, write

PUBLISHED = "a98c5ca987c0f1e899ebeddf9e4fc960367e7f39a8468dee1c8b942df26e9b7e"
MODELS = ("dino", "owl")
BINDINGS = (
    "lock.json",
    "frozen.json",
    "sealed.json",
    "retire.json",
    "dino/jobs.json",
    "owl/jobs.json",
    "clip/jobs.json",
)
COUNTS = {"dino": 3236, "owl": 3236, "clip": 916}
GROUPS = ("small", "medium", "large", "other_labels", "pair_label_only")
RATES = ("collapse", "room", "fn", "fn_given_valid")
REACH = (
    "top",
    "reversed",
    "collapsed",
    "residual",
    "order_mean",
    "assigned",
    "matching",
    "union",
    "first_alt",
    "second_alt",
    "two_alt",
    "collapsed_saved",
    "collapsed_extra",
    "wrong_only",
    "right_only",
    "both_alt",
    "neither",
    "available",
)
VERIFY = (
    "tp",
    "fp",
    "fn",
    "tn",
    "distance",
    "separation",
    "joint",
    "missing",
    "detector_close",
    "pointer_close",
    "pointer_correct",
    "extra_fp_without_distance",
    "extra_fp_without_separation",
)
POLICY = (
    "offered",
    "changed",
    "success",
    "rescues",
    "harms",
    "rescued_collapse",
    "unchanged_failure",
    "other_points",
)


def check_bindings(root, pins):
    """Compare to a private, separately retained pre-audit snapshot."""
    require(set(pins) == set(BINDINGS), "invalid manifest")
    for key in BINDINGS:
        p = root / key
        require(p.is_file() and not p.is_symlink() and digest(p) == pins[key], "changed commitment")


def mask_for(folder, row):
    token = row["rgb"]
    require(len(token) == 64 and all(c in "0123456789abcdef" for c in token), "bad raster key")
    file = folder / (token + ".png")
    require(not file.is_symlink(), "mask link")
    with Image.open(file, formats=["PNG"]) as im:
        require(im.size == (SIZE, SIZE) and im.mode == "L", "mask format")
        m = np.asarray(im)
    require(
        sha256(m.tobytes()).hexdigest() == row["mask"]
        and m.max() == 2
        and [int((m == v).sum()) for v in (1, 2)] == row["areas"]
        and min(row["areas"]) > 0,
        "mask integrity failure",
    )
    return m


def panel(root, folder, pins):
    check_bindings(root, pins)
    frozen = read(root / "frozen.json")
    rows = read(root / "sealed.json")
    require(
        len(rows) == 450
        and hash_value(rows) == frozen["roster"]
        and digest(root / "retire.json") == frozen["retired"],
        "roster drift",
    )
    require(
        all(len({r[k] for r in rows}) == 450 for k in ("key", "id", "author", "md", "rgb")),
        "repeated identity",
    )
    require(
        all(sorted(r["order"]) == [0, 1] and len(set(r["colors"])) == 2 for r in rows),
        "unbound target order",
    )
    held = read(root / "retire.json")
    require(
        set(held["exclude"]) == {"training", "transfer", "confirmation", "80", "76"}
        and held["normalized"] == [r["rgb"] for r in rows],
        "unprotected panel",
    )
    values, lock = collect(root)
    require(lock == read(root / "lock.json"), "receipt drift")
    for key, n in COUNTS.items():
        require(n == len(values[key]) and hash_value(tasks(rows, key)) == frozen[key], "queue drift")
    for xy in values["clip"].values():
        require(
            all(abs(352 * v / SIZE - 0.5 - round(352 * v / SIZE - 0.5)) < 1e-8 for v in xy),
            "pointer drift",
        )
    masks = [mask_for(folder, r) for r in rows]
    check_bindings(root, pins)
    return rows, masks, values


def check_prior(rows, masks, values, file):
    require(digest(file) == PUBLISHED, "incorrect PR 111 baseline")
    expected = read(file)
    require(
        expected["calls"] == COUNTS
        and not expected["verifier"]
        and expected["discrimination"]
        and not expected["training"]
        and not expected["release"],
        "study state changed",
    )
    arms = {k: {arm: [] for arm in prior.ARMS} for k in MODELS}
    clip = {"color": [], "sorted": []}
    accepted = {k: [] for k in MODELS}
    inp = []
    for i, (row, m) in enumerate(zip(rows, masks, strict=True)):
        ptr = [values["clip"][trial_task("clip", i, "color", j)] for j in (0, 1)]
        inp.append(ptr)
        for k, p in (("color", ptr), ("sorted", prior.strip(ptr))):
            clip[k].append(prior.classify(p, m, row["order"]))
        for name in MODELS:
            opts = prior.proposals_for(row, i, values[name], name)
            for k, p in opts.items():
                arms[name][k].append(prior.classify(p, m, row["order"]))
            accepted[name].append(prior.agrees(opts["color"], ptr))
    for k, out in clip.items():
        require(prior.summary(out) == expected["pointer"][k], "pointer baseline drift")
    for key, by_arm in arms.items():
        old = expected["models"][key]
        for arm, out in by_arm.items():
            require(prior.summary(out) == old["counts"][arm], "control baseline drift")
        ok = [v[0] == "both" for v in by_arm["color"]]
        scores = prior.signed_test(ok, [v[0] == "both" for v in by_arm["sorted"]])
        require(all(old["primary"][k] == v for k, v in scores.items()), "paired decision drift")
        require(prior.screen(ok, accepted[key]) == old["proxy"], "verification baseline drift")
    return inp


def bounded_rate(n, x):
    return None if n < 30 or min(x, n - x) < 10 else 5 * round(20 * x / n)


def ambiguous(cells, total):
    """Require multiple possible counts even if all denominators are known.

    Each row gives a cap and (denominator, rounded rate) constraints. Allow
    complementary reconstruction using the exact population total. The allowed
    counts are integer intervals, so intersect with the sum constraints exactly.
    """
    bounds = []
    for maximum, limits in cells:
        possible = [
            x for x in range(maximum + 1) if all(bounded_rate(n, x) == rate for n, rate in limits)
        ]
        if not possible:
            return False
        bounds.append((possible[0], possible[-1]))
    lower = sum(x for x, _ in bounds)
    upper = sum(y for _, y in bounds)
    return all(max(x, total - upper + y) < min(y, total - lower + x) for x, y in bounds)


def protect(groups, levels, part):
    sizes = [len(levels[k]) for k in part]
    valid = [sum(v["reach"]["top"] for v in levels[k]) for k in part]

    def omit(key):
        for k in part:
            groups[k][key] = None

    for key in RATES:
        if any(groups[k][key] is None for k in part):
            omit(key)
    for key in ("collapse", "room"):
        if groups[part[0]][key] is None:
            continue
        total = sum(
            v["reach"]["collapsed"]
            if key == "collapse"
            else v["reach"]["assigned"] - v["reach"]["top"]
            for k in part
            for v in levels[k]
        )
        cells = [(n - a, [(n, groups[k][key])]) for k, n, a in zip(part, sizes, valid, strict=True)]
        if not ambiguous(cells, total):
            omit(key)
    total = sum(v["verification"]["fn"] for k in part for v in levels[k])
    for candidate in ("fn_given_valid", "fn"):
        cells = []
        for k, n, a in zip(part, sizes, valid, strict=True):
            limits = [
                (den, groups[k][key])
                for key, den in (("fn", n), ("fn_given_valid", a))
                if groups[k][key] is not None
            ]
            cells.append((a, limits))
        if not cells[0][1] or ambiguous(cells, total):
            break
        omit(candidate)


def grouped(rows, observed):
    """One partition and one rate at a time. Never release subgroup numerators."""
    levels = {k: [] for k in GROUPS}
    for row, entry in zip(rows, observed, strict=True):
        a = min(row["areas"]) / (SIZE * SIZE)
        levels["small" if a < 0.05 else "medium" if a < 0.1 else "large"].append(entry)
        levels["other_labels" if row["clutter"] else "pair_label_only"].append(entry)
    result = {}
    for k, v in levels.items():
        size = len(v)
        valid = sum(t["reach"]["top"] for t in v)
        fn = sum(t["verification"]["fn"] for t in v)
        result[k] = {
            "n": size,
            "collapse": bounded_rate(size, sum(t["reach"]["collapsed"] for t in v)),
            "room": bounded_rate(size, sum(t["reach"]["assigned"] - t["reach"]["top"] for t in v)),
            "fn": bounded_rate(size, fn),
            "fn_given_valid": bounded_rate(valid, fn),
        }
    for partition in (GROUPS[:3], GROUPS[3:]):
        protect(result, levels, partition)
    return result


def totals(items, keys):
    return {k: sum(v[k] for v in items) for k in keys}


def summarize(rows, obs, effects):
    return {
        "reach": totals([t["reach"] for t in obs], REACH),
        "verification": totals([t["verification"] for t in obs], VERIFY),
        "trigger": totals([t["trigger"] for t in obs], ("fired", "collapsed")),
        "policies": {key: totals([t["repairs"][key] for t in obs], POLICY) for key in SOURCES},
        "estimates": effects,
        "groups": grouped(rows, obs),
    }


def validate(report):
    def numeric(row, keys):
        require(
            set(row) == set(keys)
            and all(
                type(v) in (float, int) and 0 <= v <= 900 and v * 2 == round(v * 2)
                for v in row.values()
            ),
            "unsafe counts",
        )

    require(
        set(report) == {"n", "priority", "advance", "models", "training", "release"}
        and report["n"] == 450
        and set(report["models"]) == set(MODELS)
        and report["release"] is False
        and report["training"] is False
        and type(report["advance"]) is bool,
        "unsafe release",
    )
    for v in report["models"].values():
        require(
            set(v) == {"reach", "verification", "trigger", "policies", "estimates", "groups"}, "fields"
        )
        r, f = v["reach"], v["verification"]
        numeric(r, REACH)
        numeric(f, VERIFY)
        numeric(v["trigger"], ("fired", "collapsed"))
        require(set(v["policies"]) == set(SOURCES), "unexpected arm")
        for p in v["policies"].values():
            numeric(p, POLICY)
            require(
                p["success"] == r["top"] + p["rescues"] - p["harms"]
                and p["changed"] <= p["offered"] <= v["trigger"]["fired"],
                "repair drift",
            )
        require(
            r["top"] <= r["assigned"] <= r["matching"] <= r["union"] <= 450
            and r["collapsed"] == r["wrong_only"] + r["right_only"] + r["both_alt"] + r["neither"]
            and r["collapsed_saved"] == r["wrong_only"] + r["both_alt"]
            and r["collapsed_extra"] == r["right_only"]
            and r["top"] + r["reversed"] + r["collapsed"] + r["residual"] == 450,
            "reach accounting",
        )
        require(
            f["tp"] + f["fn"] == r["top"]
            and f["tn"] + f["fp"] + r["top"] == 450
            and f["fn"] == f["distance"] + f["separation"] + f["joint"] + f["missing"],
            "verifier accounting",
        )
        require(set(v["estimates"]) == set(CONTRASTS), "unknown contrast")
        for k, vals in v["estimates"].items():
            require(
                type(vals) is list
                and len(vals) == (5 if k in PRIMARY else 3)
                and all(type(x) is float and math.isfinite(x) and -100 <= x <= 100 for x in vals),
                "bad limits",
            )
        require(set(v["groups"]) == set(GROUPS), "strata")
        for p in (GROUPS[:3], GROUPS[3:]):
            for k in RATES:
                require(
                    sum(v["groups"][g][k] is None for g in p) in (0, len(p)), "partial suppression"
                )
            for g in p:
                x = v["groups"][g]
                require(
                    set(x) == {"n", *RATES}
                    and type(x["n"]) is int
                    and 30 <= x["n"] <= 450
                    and all(
                        x[k] is None or (type(x[k]) is int and 0 <= x[k] <= 100 and x[k] % 5 == 0)
                        for k in RATES
                    ),
                    "unsafe stratum",
                )
    require(
        decide([v["estimates"] for v in report["models"].values()])
        == (report["priority"], report["advance"]),
        "decision drift",
    )


def run(root, mask_dir, prior_file, commitment):
    rows, masks, values = panel(root, mask_dir, read(commitment))
    pointers = check_prior(rows, masks, values, prior_file)
    print("Parent outcomes verified. Starting additional diagnostics.", flush=True)
    obs = {name: [] for name in MODELS}
    for name in MODELS:
        v = values[name]
        for i, (row, mask, ptr) in enumerate(zip(rows, masks, pointers, strict=True)):
            proposals = [v[trial_task(name, i, "color", k)] for k in (0, 1)]
            obs[name].append(
                photo(
                    proposals,
                    v[trial_task(name, i, "noun", 0)],
                    v[trial_task(name, i, "blind", 0)],
                    ptr,
                    mask,
                    row["order"],
                )
            )
    ci = intervals([[obs[name][i]["contrasts"] for name in MODELS] for i in range(N)])
    priority, advance = decide(ci)
    result = {
        "n": N,
        "priority": priority,
        "advance": advance,
        "training": False,
        "release": False,
        "models": {name: summarize(rows, obs[name], e) for name, e in zip(MODELS, ci, strict=True)},
    }
    validate(result)
    return result


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("archive", "masks", "baseline", "commitment", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    write(args.output, run(args.archive, args.masks, args.baseline, args.commitment))
