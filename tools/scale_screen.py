"""Metadata commitment and blinded volatile screening for the PR 115 pilot."""

import argparse
import hashlib
import os
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

from tools.oi_fresh import history, independent, inspect_one, stamp
from tools.oi_train_frame import LICENSE
from tools.scale_frame import TARGET, TOTAL, TYPES, conflicts, key, metadata, select
from tools.synthetic_panel import hash_value, read
from tools.vg_blind_locate import digest, require
from tools.vg_retired_draw import write


def recovered(source, oldram, prior, priorram):
    sig = history(source, oldram)
    deck = read(prior / "sealed.json")
    hold = read(prior / "retire.json")
    require(len(deck) == 344 and [z["rgb"] for z in deck] == hold["normalized"], "retirement mismatch")
    for r in deck:
        with Image.open(priorram / "pixels" / (r["rgb"] + ".png"), formats=["PNG"]) as im:
            x = stamp(np.asarray(im), r["sha"])
        require(x["decoded"] == r["rgb"], "previous digest")
        sig.append(x)
    return sig


def audit(root, source):
    cohort = read(root / "frame.json")
    rows = cohort["rows"]
    old = read(source / "frame.json")["rows"]
    held = set(read(source / "exclude.json"))
    require(
        cohort["previous"] == hash_value(old) and len(old) == 3314 and len(held) == 203315,
        "wrong study",
    )
    deny = {p for z in old for p in conflicts(z)}
    require(
        len(rows) == TOTAL and sorted(rows, key=lambda z: key("draw", z["key"])) == rows, "draw drift"
    )
    for z in rows:
        require(not deny.intersection(conflicts(z)) and z["id"] not in held, "historical overlap")
        require(z["credit"][1] == LICENSE and z["credit"][0] and z["credit"][2], "attribution")
        deny.update(conflicts(z))
    return rows


def select_representatives(candidates, prior):
    keep = independent(prior, [z[1][-1] for z in candidates])
    return keep[:TARGET], len(candidates) - len(keep), max(0, len(keep) - TARGET)


def check_frame(source, rows):
    require(select(metadata(source), TYPES) == rows, "candidate frame reconstruction mismatch")


def build(source, oldram, prior, priorram, vg, root, ram):
    require(
        not (root / "exclusions.json").exists()
        and not ram.exists()
        and ram.parent.resolve() == Path("/dev/shm"),
        "touched or unsafe",
    )
    require(not root.is_symlink() and not root.stat().st_mode & 0o077, "private permissions")
    rows = audit(root, source)
    expected = read(Path(__file__).resolve().parents[1] / "docs/research/pr111-pins.json")
    for file, pin in expected.items():
        require(digest(source / file) == pin, "source drift")
    check_frame(source, rows)
    arc_pins = read(source / "archives.json")
    require(set(arc_pins) == set("0123456789abcdef"), "mask index")
    archives = {}
    for k, pin in arc_pins.items():
        path = source / ("masks-" + k + ".zip")
        require(digest(path) == pin, "archive pin")
        archives[k] = ZipFile(path)
    fingerprints = recovered(source, oldram, prior, priorram)
    v = read(vg / "components.json")
    require(len(v["encoded"]) == 796 and len(fingerprints) == 794, "missing history")
    excluded = (set(v["encoded"]) | {z["jpeg"] for z in fingerprints}, set(v["pixels"]))
    ram.mkdir(mode=0o700)
    for sub in ("pixels", "masks"):
        (ram / sub).mkdir(mode=0o700)
    write(
        root / "exclusions.json",
        {
            "permanent": TOTAL,
            "previous": 3314,
            "frame": hash_value(rows),
            "deny": ["training", "transfer", "confirmation", "80", "76"],
        },
    )
    start = time.perf_counter()
    rejects = Counter()
    candidates = []
    with ThreadPoolExecutor(20) as pool:
        for pos in range(0, TOTAL, 100):
            batch = rows[pos : pos + 100]
            results = pool.map(lambda z: inspect_one(z, archives, excluded), batch)
            for z, x in zip(batch, results, strict=True):
                if isinstance(x, str):
                    rejects[x] += 1
                else:
                    candidates.append((z, x))
            print("screened", pos + len(batch), "technical", len(candidates), flush=True)
    for f in archives.values():
        f.close()
    kept, rejects["duplicate"], rejects["surplus"] = select_representatives(candidates, fingerprints)
    deck = []
    for j in kept:
        z, (rgb, mask, colors, fp) = candidates[j]
        token = fp["decoded"]
        bit = int(key("order", z["key"]), 16) % 2
        record = {
            **z,
            "rgb": token,
            "sha": fp["jpeg"],
            "order": [bit, 1 - bit],
            "colors": colors,
            "mask": hashlib.sha256(mask.tobytes()).hexdigest(),
            "areas": [int((mask == v).sum()) for v in (1, 2)],
        }
        for name, array in (("pixels", rgb), ("masks", mask)):
            with (ram / name / (token + ".png")).open("xb") as out:
                Image.fromarray(array).save(out, format="PNG")
        deck.append(record)
    require(sum(rejects.values()) + len(deck) == TOTAL, "incomplete partition")
    write(
        root / "retire.json",
        {
            "deny": digest(root / "exclusions.json"),
            "normalized": [z["rgb"] for z in deck],
            "source": [z["id"] for z in deck],
        },
    )
    summary = {
        "scanned": TOTAL,
        "n": len(deck),
        "rejected": dict(rejects),
        "seconds": round(time.perf_counter() - start),
        "nouns": len({z["noun"] for z in deck}),
        "max_noun": max(Counter(z["noun"] for z in deck).values(), default=0),
    }
    write(root / "screen.json", summary)
    write(root / "sealed.json", deck)
    print("enrollment locked", summary, flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "oldram", "prior", "priorram", "vg", "root", "ram"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    build(args.source, args.oldram, args.prior, args.priorram, args.vg, args.root, args.ram)
