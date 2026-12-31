"""Private PR 113 queue construction and complete outcome lock. Uses PR 111 workers."""

import argparse
import os
from pathlib import Path

from tools.oi_blind import WORKERS, collect, pins
from tools.oi_fresh import FRAME, TOUCHED, history, independent, key, stamp, suffix
from tools.oi_natural_panel import language
from tools.oi_replay import mask_for
from tools.synthetic_panel import hash_value, raster, read
from tools.vg_blind_locate import digest, require
from tools.vg_retired_draw import write


def ticket(model, i, arm, j=0):
    return key("job", model, i, arm, j)


def jobs(rows, model):
    result = []
    for i, row in enumerate(rows):
        requests = language(row)
        for condition in ("color",) if model == "clip" else ("color", "noun", "blind"):
            for j, text in enumerate(requests[condition]):
                result.append({"rgb": row["rgb"], "id": ticket(model, i, condition, j), "text": text})
            if i < 16 and (condition != "color" or model == "clip"):
                result.append(
                    {
                        "rgb": row["rgb"],
                        "id": ticket(model, i, "repeat-" + condition),
                        "text": requests[condition][0],
                    }
                )
    require(len({r["id"] for r in result}) == len(result), "duplicate task")
    return sorted(result, key=lambda j: key("queue", model, j["id"]))


def validate_deck(root):
    deck = read(root / "sealed.json")
    screen = read(root / "screen.json")
    retired = read(root / "retire.json")
    require(
        len(deck) == screen["n"] >= 30
        and sum(screen["rejected"].values()) + len(deck) == screen["scanned"] == FRAME - TOUCHED,
        "invalid inventory",
    )
    require(
        all(
            len({row[k] for row in deck}) == len(deck)
            for k in ("key", "author", "id", "md", "rgb", "sha")
        ),
        "duplicate identity",
    )
    require(
        retired
        == {
            "deny": digest(root / "exclusions.json"),
            "normalized": [r["rgb"] for r in deck],
            "source": [r["id"] for r in deck],
        },
        "bad exclusion ledger",
    )
    require(
        all(
            r["order"] == [s, 1 - s] and len(set(r["colors"])) == 2
            for r in deck
            for s in [int(key("order", r["key"]), 16) % 2]
        ),
        "bad assignments",
    )
    return deck


def prepare(root, ram, source, archive_ram, detectors, version):
    from transformers import AutoProcessor

    from tools.synthetic_blind import check_job, tokenize

    require(not (root / "lock.json").exists(), "closed")
    deck = validate_deck(root)
    frame = read(source / "frame.json")["rows"]
    fresh = suffix(frame, read(source / "screen.json"))
    exclusion = read(root / "exclusions.json")
    require(
        exclusion["frame"] == hash_value(frame)
        and exclusion["prefix"] == 1984
        and exclusion["permanent"] == len(frame)
        and exclusion["identities"]
        == [key("deny", r["id"], r["key"], r["md"], r["author"]) for r in frame],
        "bad historical exclusion",
    )
    indexed = {r["key"]: (i, r) for i, r in enumerate(fresh)}
    require(
        sorted(indexed[r["key"]][0] for r in deck) == [indexed[r["key"]][0] for r in deck],
        "incorrect frame order",
    )
    original = history(source, archive_ram)
    present = []
    for row in deck:
        require(all(row[k] == v for k, v in indexed[row["key"]][1].items()), "candidate drift")
        pic = raster(ram / "pixels" / (row["rgb"] + ".png"))
        sig = stamp(pic, row["sha"])
        require(sig["decoded"] == row["rgb"], "pixel drift")
        present.append(sig)
        mask_for(ram / "masks", row)
    require(independent(original, present) == list(range(len(deck))), "duplicate component")
    require(len(version) == 40 and all(t in "0123456789abcdef" for t in version), "code revision")
    frozen = {
        "revision": version,
        "roster": hash_value(deck),
        "screen": digest(root / "screen.json"),
        "hold": digest(root / "retire.json"),
        "weights": {},
    }
    for name in WORKERS:
        model = pins(root, detectors, name)
        frozen["weights"][name] = digest(model / "model.safetensors")
        proc = AutoProcessor.from_pretrained(model, local_files_only=True, trust_remote_code=False)
        q = jobs(deck, name)
        for item in q:
            check_job(item)
        for text in {a["text"] for a in q}:
            if name == "clip":
                require(len(proc.tokenizer(text, truncation=False)["input_ids"]) <= 77, "length")
            else:
                tokenize(proc, name, text)
        (root / name / "answers").mkdir(mode=0o700, parents=True, exist_ok=True)
        write(root / name / "jobs.json", q)
        frozen[name] = hash_value(q)
        print(name, len(q), "sealed inputs")
    write(root / "frozen.json", frozen)
    return frozen


def evidence(root, ram, detectors):
    deck = validate_deck(root)
    frozen = read(root / "frozen.json")
    require(
        frozen["roster"] == hash_value(deck)
        and frozen["screen"] == digest(root / "screen.json")
        and frozen["hold"] == digest(root / "retire.json"),
        "roster changed",
    )
    for name in WORKERS:
        q = jobs(deck, name)
        require(
            frozen[name] == hash_value(q)
            and len(q) == (2 * len(deck) + 16) * (1 if name == "clip" else 2),
            "queue changed",
        )
        require(
            frozen["weights"][name] == digest(pins(root, detectors, name) / "model.safetensors"),
            "model changed",
        )
    data, lock = collect(root)
    require(lock == read(root / "lock.json"), "global receipt lock changed")
    for xy in data["clip"].values():
        require(
            all(abs(352 * t / 518 - 0.5 - round(352 * t / 518 - 0.5)) < 1e-8 for t in xy),
            "pointer grid drift",
        )
    masks = [mask_for(ram / "masks", r) for r in deck]
    return deck, masks, data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "ram", "source", "oldram", "detectors"):
        p.add_argument(name, type=Path)
    p.add_argument("revision")
    args = p.parse_args()
    os.umask(0o077)
    prepare(args.root, args.ram, args.source, args.oldram, args.detectors, args.revision)
