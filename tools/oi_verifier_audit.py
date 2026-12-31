"""Offline replay of PR 113. No detector, application defaults or new annotations."""

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from tools.oi_fresh_queue import evidence, ticket
from tools.oi_fresh_score import plan
from tools.oi_fresh_score import run as reproduce
from tools.oi_mask_audit import MODELS, point
from tools.oi_verifier import PANEL, geometry, summarize
from tools.synthetic_panel import read
from tools.vg_blind_locate import digest, require
from tools.vg_retired_draw import write

# Commit 05792abcb254368d67790f24caafb296b0227d35 on artifacts/pr-figures.
ANCHORS = {
    "audit": "c3a4d4aa470aabfb093cf165745b77eb7a353c6920d993f805572193fa1df6fc",
    "power": "e0ec7e9cb9cd8e87643b74117d482787f5d247c753d8e2823109ea89ec97036c",
}
PINS = ("lock", "screen", "exclusions", "retire", "sealed", "frozen")
COUNTS = {"dino": 1408, "owl": 1408, "clip": 704}
WORKER = "ead72fdbc860defc7973063321b0f4a0a3ced638"


def check_pins(root, pins):
    require(set(pins) == set(PINS), "missing private commitments")
    for key in PINS:
        p = root / (key + ".json")
        require(not p.is_symlink() and digest(p) == pins[key], "changed parent input")
    require(read(root / "frozen.json")["revision"] == WORKER, "unexpected generation revision")


def confirm(root, ram, detectors):
    with TemporaryDirectory() as d:
        folder = Path(d)
        reproduce(root, ram, detectors, folder)
        require(all(digest(folder / (k + ".json")) == v for k, v in ANCHORS.items()), "baseline drift")
        return read(folder / "audit.json")


def freeze(receipts):
    """Return the three ordered sets of geometric decisions per detector, without truth."""
    ptr = [[receipts["clip"][ticket("clip", i, "color", j)] for j in range(2)] for i in range(PANEL)]
    answers = {}
    for m in MODELS:
        proposals = [plan(receipts, m, i) for i in range(PANEL)]
        views = []
        for choice in (None, 0, 1):
            pairs = [
                [point(p) for p in (tops if choice is None else arms["displaced"][choice][0])]
                for tops, arms in proposals
            ]
            views.append((pairs, ptr, [geometry(a, b) for a, b in zip(pairs, ptr, strict=True)]))
        answers[m] = views
    return answers


def run(root, ram, detectors, stamp, out):
    pins = read(stamp)
    check_pins(root, pins)
    deck, masks, data = evidence(root, ram, detectors)
    require(len(deck) == PANEL and {m: len(x) for m, x in data.items()} == COUNTS, "wrong roster")
    for m, reps in (("dino", 32), ("owl", 32), ("clip", 16)):
        items = read(root / m / "jobs.json")
        require(len(items) - len({(a["rgb"], a["text"]) for a in items}) == reps, "repeat drift")
    previous = confirm(root, ram, detectors)
    check_pins(root, pins)
    decisions = freeze(data)
    labels = [(mask, row["order"]) for mask, row in zip(masks, deck, strict=True)]
    result = summarize(decisions, labels, MODELS, previous["models"])
    check_pins(root, pins)
    write(out, dict(result, requests=COUNTS, repeats=80))
    print("Parent exact, 344 photos, 3520 receipts, 80 repeats, 28 paired contrasts")


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "ram", "detectors", "stamp", "out"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    run(args.root, args.ram, args.detectors, args.stamp, args.out)
