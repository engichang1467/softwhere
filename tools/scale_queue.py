"""Blind queues and lock validation. Predictions are shared between verification rules."""

import argparse
import os
from pathlib import Path

from tools.oi_blind import WORKERS, collect, pins
from tools.oi_fresh import independent, stamp
from tools.oi_natural_panel import language
from tools.oi_replay import mask_for
from tools.scale_frame import TARGET, TOTAL, key
from tools.scale_screen import audit, recovered
from tools.synthetic_panel import hash_value, raster, read
from tools.vg_blind_locate import digest, require
from tools.vg_retired_draw import write

COMMITTED = ("screen", "frame", "exclusions", "retire", "sealed")


def ticket(name, i, j):
    return key("job", name, i, j)


def jobs(deck, name):
    require(name in WORKERS, "invalid worker")
    q = []
    for i, row in enumerate(deck):
        pair = language(row)["color"]
        for j in range(3 if i < 16 else 2):
            q.append({"id": ticket(name, i, j), "text": pair[j % 2], "rgb": row["rgb"]})
    require(len({r["id"] for r in q}) == len(q), "ticket collision")
    return sorted(q, key=lambda r: key("queue", name, r["id"]))


def committed(root):
    return {tag: digest(root / (tag + ".json")) for tag in COMMITTED}


def check_panel(root, source):
    deck = read(root / "sealed.json")
    summary = read(root / "screen.json")
    require(
        30 <= len(deck) <= TARGET
        and summary["n"] == len(deck)
        and len(deck) + sum(summary["rejected"].values()) == summary["scanned"] == TOTAL,
        "supply failure",
    )
    require(
        all(
            len({r[k] for r in deck}) == len(deck) for k in ("key", "author", "id", "md", "sha", "rgb")
        ),
        "duplicate cohort identity",
    )
    frame = audit(root, source)
    banned = read(root / "exclusions.json")
    require(
        banned
        == {
            "permanent": TOTAL,
            "previous": 3314,
            "frame": hash_value(frame),
            "deny": ["training", "transfer", "confirmation", "80", "76"],
        },
        "exclusion drift",
    )
    require(
        read(root / "retire.json")
        == {
            "deny": digest(root / "exclusions.json"),
            "normalized": [r["rgb"] for r in deck],
            "source": [r["id"] for r in deck],
        },
        "hold failed",
    )
    index = {r["key"]: i for i, r in enumerate(frame)}
    last = -1
    for row in deck:
        pos = index[row["key"]]
        require(last < pos and all(row[k] == v for k, v in frame[pos].items()), "metadata drift")
        last = pos
        b = int(key("order", row["key"]), 16) % 2
        require(row["order"] == [b, 1 - b] and len(set(row["colors"])) == 2, "target drift")
    return deck


def prepare(root, ram, source, oldram, prior, priorram, detectors, revision):
    from transformers import AutoProcessor

    from tools.synthetic_blind import check_job, tokenize

    require(
        not (root / "frozen.json").exists() and not (root / "lock.json").exists(), "already sealed"
    )
    deck = check_panel(root, source)
    old = recovered(source, oldram, prior, priorram)
    seen = []
    for r in deck:
        pic = raster(ram / "pixels" / (r["rgb"] + ".png"))
        x = stamp(pic, r["sha"])
        require(x["decoded"] == r["rgb"], "image drift")
        seen.append(x)
        mask_for(ram / "masks", r)
    require(independent(old, seen) == list(range(len(deck))), "duplicate leak")
    require(len(revision) == 40 and all(t in "0123456789abcdef" for t in revision), "commit format")
    f = {"revision": revision, "inputs": committed(root), "weights": {}}
    for name in WORKERS:
        model = pins(root, detectors, name)
        f["weights"][name] = digest(model / "model.safetensors")
        proc = AutoProcessor.from_pretrained(model, local_files_only=True, trust_remote_code=False)
        q = jobs(deck, name)
        for item in q:
            check_job(item)
        for text in {item["text"] for item in q}:
            if name == "clip":
                require(len(proc.tokenizer(text, truncation=False)["input_ids"]) <= 77, "length")
            else:
                tokenize(proc, name, text)
        dest = root / name / "answers"
        dest.mkdir(mode=0o700, parents=True, exist_ok=True)
        require(not any(dest.iterdir()), "premature outcomes")
        write(root / name / "jobs.json", q)
        f[name] = hash_value(q)
        print(name, len(q), "blind tasks")
    write(root / "frozen.json", f)


def evidence(root, ram, source, detectors):
    deck = check_panel(root, source)
    f = read(root / "frozen.json")
    require(committed(root) == f["inputs"], "input lock failed")
    for name in WORKERS:
        require(hash_value(jobs(deck, name)) == f[name], "unexpected request")
        require(
            digest(pins(root, detectors, name) / "model.safetensors") == f["weights"][name],
            "weight drift",
        )
    data, lock = collect(root)
    require(
        lock == read(root / "lock.json") and all(len(x) == 2 * len(deck) + 16 for x in data.values()),
        "receipt lock failed",
    )
    for xy in data["clip"].values():
        require(
            all(abs(352 * t / 518 - 0.5 - round(352 * t / 518 - 0.5)) < 1.0e-8 for t in xy),
            "pointer grid",
        )
    return deck, data


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "ram", "source", "oldram", "prior", "priorram", "detectors"):
        p.add_argument(k, type=Path)
    p.add_argument("revision")
    prepare(**vars(p.parse_args()))
