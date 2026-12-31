"""Disjoint extension of the PR 111 Open Images training cohort, before inference."""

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

from lookwhere.dense_overlap import _fingerprint
from tools.oi_natural_panel import inspect
from tools.oi_train_frame import LICENSE, frame, rank
from tools.synthetic_panel import hash_value, read
from tools.vg_blind_locate import digest
from tools.vg_exposure_audit import closure
from tools.vg_retired_draw import require, write

TOUCHED = 1984
FRAME = 3314
MASTER = "58e5835dd882e97f9aaca178e793f9a49458c9da"


def key(purpose, *fields):
    return hash_value(["SW113", MASTER, purpose, *fields])


def suffix(rows, screen):
    require(
        screen["attempted"] == 1971
        and screen["prefetch"] == 13
        and sum(screen["rejected"].values()) == 1521,
        "previous screen mismatch",
    )
    require(len(rows) == FRAME and TOUCHED == screen["attempted"] + screen["prefetch"], "frame extent")
    for field in ("key", "author", "id", "md"):
        require(len({r[field] for r in rows}) == FRAME, "identity or author repeated")
    ranks = [rank("draw", r["key"]) for r in rows]
    require(ranks == sorted(ranks), "changed source order")
    return rows[TOUCHED:]


def stamp(rgb, jpeg):
    """Form both perceptual features in the same normalized frame."""
    image = Image.fromarray(rgb)
    p, colors = _fingerprint(image)
    gray = image.convert("L")
    bits = gray.resize((9, 8)).tobytes()
    d = sum((bits[i] > bits[i + 1]) << (i - i // 9) for i in range(72) if i % 9 != 8)
    return {
        "jpeg": jpeg,
        "decoded": hashlib.sha256(rgb.tobytes()).hexdigest(),
        "p": int(p, 16),
        "d": d,
        "colors": bytes.fromhex(colors),
        "gray": gray.resize((16, 16)).tobytes(),
    }


def history(source, ram):
    old = read(source / "sealed.json")
    held = read(source / "retire.json")
    require(len(old) == 450 and held["normalized"] == [r["rgb"] for r in old], "retirement changed")
    sig = []
    for r in old:
        with Image.open(ram / "pixels" / (r["rgb"] + ".png"), formats=["PNG"]) as pic:
            a = stamp(np.asarray(pic), r["sha"])
        require(a["decoded"] == r["rgb"], "old normalized digest")
        sig.append(a)
    return sig


def independent(prior, new):
    graph, _ = closure(prior + new)
    # The first member of a component is the earliest recorded exposure.
    return [i for i in range(len(new)) if min(graph.subset(len(prior) + i)) == len(prior) + i]


def inspect_one(row, archives, restricted):
    checked = inspect(row, archives, restricted)
    if isinstance(checked, str):
        return checked
    rgb, masks, colors, fp = checked
    index = masks[0].astype(np.uint8) + 2 * masks[1].astype(np.uint8)
    return rgb, index, colors, stamp(rgb, fp["jpeg"])


def check_frame(source, rows):
    rebuilt, _ = frame(source)
    require(rebuilt == rows, "historical frame reconstruction mismatch")


def build(source, oldram, history_dir, root, ram):
    require(
        not (root / "sealed.json").exists()
        and not ram.exists()
        and ram.parent.resolve() == Path("/dev/shm"),
        "closed or unsafe study",
    )
    require(not root.is_symlink() and not root.stat().st_mode & 0o077, "permissions")
    rows = read(source / "frame.json")["rows"]
    fresh = suffix(rows, read(source / "screen.json"))
    exclusions = set(read(source / "exclude.json"))
    require(
        len(exclusions) == 203315 and not exclusions.intersection(r["id"] for r in rows),
        "prior identity collision",
    )
    require(
        all(r["credit"][1] == LICENSE and r["credit"][0] and r["credit"][2] for r in fresh),
        "attribution drift",
    )
    require(
        {r["key"] for r in read(source / "sealed.json")} <= {r["key"] for r in rows[:TOUCHED]},
        "wrong parent cohort",
    )
    expected = read(Path(__file__).resolve().parents[1] / "docs/research/pr111-pins.json")
    for file, pin in expected.items():
        require(digest(source / file) == pin, "public source drift")
    check_frame(source, rows)
    archive_pins = read(source / "archives.json")
    require(set(archive_pins) == set("0123456789abcdef"), "incomplete mask index")
    archives = {}
    for k, pin in archive_pins.items():
        p = source / ("masks-" + k + ".zip")
        require(digest(p) == pin, "mask archive changed")
        archives[k] = ZipFile(p)
    prior = history(source, oldram)
    retired = read(history_dir / "components.json")
    excluded = (set(retired["encoded"]) | {p["jpeg"] for p in prior}, set(retired["pixels"]))
    require(len(retired["encoded"]) == 796, "missing VG exclusions")
    write(
        root / "exclusions.json",
        {
            "prefix": TOUCHED,
            "permanent": FRAME,
            "deny": ["training", "transfer", "confirmation", "80", "76"],
            "frame": hash_value(rows),
            "identities": [key("deny", r["id"], r["key"], r["md"], r["author"]) for r in rows],
        },
    )
    ram.mkdir(mode=0o700)
    for sub in ("pixels", "masks"):
        (ram / sub).mkdir(mode=0o700)
    rejects = Counter()
    temp = []
    t0 = time.perf_counter()
    with ThreadPoolExecutor(12) as workers:
        for pos in range(0, len(fresh), 64):
            batch = fresh[pos : pos + 64]
            results = workers.map(lambda r: inspect_one(r, archives, excluded), batch)
            for r, z in zip(batch, results, strict=True):
                if isinstance(z, str):
                    rejects[z] += 1
                else:
                    temp.append((r, z))
            print("screened", pos + len(batch), "technical", len(temp), flush=True)
    for z in archives.values():
        z.close()
    allowed = independent(prior, [d[-1] for _, d in temp])
    rejects["duplicate"] = len(temp) - len(allowed)
    deck = []
    for j in allowed:
        r, (rgb, mask, colors, fp) = temp[j]
        token = fp["decoded"]
        side = int(key("order", r["key"]), 16) % 2
        row = {
            **r,
            "order": [side, 1 - side],
            "sha": fp["jpeg"],
            "rgb": token,
            "mask": hashlib.sha256(mask.tobytes()).hexdigest(),
            "areas": [int((mask == i).sum()) for i in (1, 2)],
            "colors": colors,
        }
        for sub, img in (("pixels", rgb), ("masks", mask)):
            with (ram / sub / (token + ".png")).open("xb") as out:
                Image.fromarray(img).save(out, format="PNG")
        deck.append(row)
    require(sum(rejects.values()) + len(deck) == len(fresh), "accounting")
    write(
        root / "screen.json",
        {
            "rejected": dict(rejects),
            "n": len(deck),
            "scanned": len(fresh),
            "screen_seconds": round(time.perf_counter() - t0),
        },
    )
    write(
        root / "retire.json",
        {
            "deny": digest(root / "exclusions.json"),
            "normalized": [r["rgb"] for r in deck],
            "source": [r["id"] for r in deck],
        },
    )
    write(root / "sealed.json", deck)
    print("Locked eligible", len(deck), "screen totals", dict(rejects), flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "oldram", "history", "root", "ram"):
        p.add_argument(arg, type=Path)
    args = p.parse_args()
    build(args.source, args.oldram, args.history, args.root, args.ram)
