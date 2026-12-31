"""Score both frozen screens only after a complete three-queue lock."""

import argparse
import os
from pathlib import Path

from tools.oi_mask_audit import MODELS
from tools.oi_replay import mask_for
from tools.scale_power import planning
from tools.scale_queue import evidence, ticket
from tools.scale_verification import DRAWS, labels, report, screen, selected
from tools.synthetic_panel import hash_value, read
from tools.vg_blind_locate import digest, require
from tools.vg_retired_draw import write

REASONS = (
    "geometry",
    "mask_size",
    "invalid_mask",
    "known",
    "invalid",
    "overlap",
    "unavailable",
    "alignment",
    "same_color",
    "unstable_color",
    "duplicate",
    "surplus",
)


def blind(data, n):
    pointers = [[data["clip"][ticket("clip", i, j)] for j in (0, 1)] for i in range(n)]
    docs = {}
    for name in MODELS:
        docs[name] = []
        for i, ptr in enumerate(pointers):
            proposals = [data[name][ticket(name, i, j)] for j in (0, 1)]
            docs[name].append(tuple(screen(pair, ptr) for pair in selected(proposals)))
    return docs, pointers


def analyze(root, ram, source, detectors, revision, out):
    lock = digest(root / "lock.json")
    roster, values = evidence(root, ram, source, detectors)
    require(lock == digest(root / "lock.json"), "lock drift")
    require(read(root / "frozen.json")["revision"] == revision, "worker revision mismatch")
    size = len(roster)
    frame = read(root / "screen.json")
    require(
        30 <= size <= 1000
        and frame["n"] == size
        and frame["scanned"] == size + sum(frame["rejected"].values()) == 5740,
        "wrong frame",
    )
    require(
        all(len(r) == 2 * size + 16 for r in values.values()) and len(values) == 3,
        "wrong receipt count",
    )
    docs, pointers = blind(values, size)
    # Commit the complete, mask-free decisions before any audit mask lookup.
    flags = {m: [[[x.fixed, x.scale] for x in bundle] for bundle in docs[m]] for m in MODELS}
    out.mkdir(mode=0o700, exist_ok=False)
    write(out / "decisions.json", {"lock": lock, "decisions": hash_value(flags)})
    results = {m: [[], [], []] for m in MODELS}
    for i, row in enumerate(roster):
        mask = mask_for(ram / "masks", row)
        for m in MODELS:
            for bucket, item in zip(results[m], docs[m][i], strict=True):
                bucket.append(labels(item, pointers[i], mask, row["order"]))
    summary = report(results)
    require(
        set(frame) == {"n", "scanned", "seconds", "nouns", "max_noun", "rejected"}
        and set(frame["rejected"]) <= set(REASONS),
        "unexpected counts",
    )
    require(digest(root / "lock.json") == lock, "lock modified")
    summary.update(
        n=size,
        enrollment=frame,
        counts={k: len(v) for k, v in values.items()},
        repeats=sum(map(len, values.values())) - 6 * size,
        limited=size < 1000,
        seed=115,
        draws=DRAWS,
        training=False,
        release=False,
    )
    write(out / "audit.json", summary)
    write(out / "power.json", planning(size))
    print("Scored", size, "photos with frozen comparisons")


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "ram", "source", "detectors"):
        p.add_argument(k, type=Path)
    p.add_argument("revision")
    p.add_argument("out", type=Path)
    analyze(**vars(p.parse_args()))
