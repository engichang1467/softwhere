"""Inventory the sealed study bundle. No image decoder, masks, inference or correctness scoring."""

import argparse
import math
import os
from pathlib import Path

from tools.false_approval_audit import check
from tools.scale_queue import evidence, ticket
from tools.scale_verification import ORDERS, selected
from tools.synthetic_panel import read
from tools.vg_blind_locate import digest, require
from tools.vg_retired_draw import write

N = 654
SOURCE = "3b7577519f81ae37280a0368dd9e713425ad04b8"
MODELS = ("dino", "owl", "clip")


def band(k, n):
    """Only ordinary totals or structural extremes. No small one-sided counts."""
    require(0 <= k <= n, "bad count")
    if k < 10:
        return "low"
    if k >= n - 10:
        return "high"
    return k


def coverage(pair):
    """Two fixed requests must have both distinct selected coordinates, exactly."""
    boxes = [{tuple(v["box"]) for v in query if v is not None} for query in pair]
    common = boxes[0] & boxes[1]
    ids = [{v["candidate"] for v in query if v is not None} for query in pair]
    result = {"shared_index": bool(ids[0] & ids[1]), "shared_geometry": bool(common)}
    for order, choice in zip(ORDERS, selected(pair), strict=True):
        selection = {tuple(v["box"]) for v in choice if v is not None}
        result[order] = len(selection) == 2 and selection <= common
    return result


def summarize(values, name):
    originals = [values[ticket(name, i, j)] for i in range(N) for j in range(2)]
    require(
        len(values) == 2 * N + 16
        and all(values[ticket(name, i, 2)] == originals[2 * i] for i in range(16)),
        "receipt count or repeat",
    )
    totals = {"receipts": len(values), "unique": len(originals), "repeats": 16}
    if name == "clip":
        require(
            all(
                type(x) is list
                and len(x) == 2
                and all(
                    type(t) in (int, float)
                    and 0 <= t < 518
                    and math.isfinite(t)
                    and abs(t * 352 / 518 - 0.5 - round(t * 352 / 518 - 0.5)) < 1e-8
                    for t in x
                )
                for x in values.values()
            ),
            "invalid peak coordinates",
        )
        # The validated two-scalar schema cannot encode any of these fields.
        totals.update(
            points=len(originals),
            dense=sum(isinstance(x[0], list) for x in originals),
            peak_score=sum(len(x) > 2 for x in originals),
            secondary=sum(len(x) > 3 for x in originals),
        )
    else:
        require(
            all(
                type(x) is list
                and len(x) == 2
                and all(
                    t is None
                    or set(t) == {"candidate", "box", "score"}
                    and type(t["score"]) in (int, float)
                    for t in x
                )
                for x in values.values()
            ),
            "unexpected detector evidence",
        )
        for name2, j in (("top", 0), ("alternate", 1)):
            totals[name2] = band(sum(v[j] is not None for v in originals), 2 * N)
        entries = [coverage(originals[i : i + 2]) for i in range(0, len(originals), 2)]
        totals["paired"] = {k: band(sum(r[k] for r in entries), N) for k in entries[0]}
        totals["explicit_matrix"] = sum(
            any(t is not None and isinstance(t["score"], list) for t in x) for x in originals
        )
    return totals


def directory(root):
    # Fail closed if any unmanaged evidence or auxiliary representation is present.
    expected = {
        "sealed.json",
        "screen.json",
        "frame.json",
        "retire.json",
        "exclusions.json",
        "frozen.json",
        "lock.json",
        "models",
        *MODELS,
    }
    require({v.name for v in root.iterdir()} == expected, "inspect an additional artifact manually")
    pins = read(Path(__file__).resolve().parents[1] / "docs/research/pr111-pins.json")
    files = {k for k in pins if k.startswith("models/")}
    require(
        len(files) == 7
        and {"models/" + x.name for x in (root / "models").iterdir()} == files
        and all((root / f).is_file() and digest(root / f) == pins[f] for f in files),
        "unexpected companion",
    )
    require(
        all(
            (root / k).is_file() and not (root / k).is_symlink()
            for k in expected
            if k.endswith(".json")
        ),
        "root",
    )
    for name in MODELS:
        path = root / name
        require(
            not (path / "jobs.json").is_symlink()
            and not path.is_symlink()
            and not (path / "answers").is_symlink()
            and {x.name for x in path.iterdir()} == {"answers", "jobs.json"},
            "unexpected evidence files",
        )
        require(
            all(x.is_file() and not x.is_symlink() for x in (path / "answers").iterdir()),
            "unexpected item",
        )


def inventory(root, source, models, pins, stamp, out):
    directory(root)
    anchor = read(stamp)
    require(
        digest(pins) == anchor["pins"] and digest(root / "lock.json") == anchor["lock"], "pin mismatch"
    )
    check(root, pins)
    deck, data = evidence(root, None, source, models)
    require(len(deck) == N and read(root / "frozen.json")["revision"] == SOURCE, "unexpected cohort")
    for name in MODELS:
        q = read(root / name / "jobs.json")
        require(
            len(q) == 1324 and len({(j["rgb"], j["text"]) for j in q}) == 1308, "unique request count"
        )
    results = {m: summarize(data[m], m) for m in MODELS}
    model = root / "models"
    require(
        read(model / "preprocessor_config.json")["size"] == {"width": 352, "height": 352}
        and read(model / "config.json")["vision_config"]["patch_size"] == 16,
        "unexpected processor",
    )
    check(root, pins)
    directory(root)
    write(
        out,
        {
            "photos": N,
            "models": results,
            "native_side": 352,
            "patch": 16,
            "detector_side": 518,
            "extra_evidence_files": 0,
            "release": False,
            "training": False,
            "new_calls": 0,
        },
    )
    print("Archive census complete. No outcome measurement.")


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "source", "models", "pins", "stamp", "out"):
        p.add_argument(k, type=Path)
    inventory(**vars(p.parse_args()))
