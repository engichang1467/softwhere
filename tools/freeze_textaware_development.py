"""Freeze private development and fit panels before examining model outcomes.

Input pair files are sorted by sha256("ta60-v1|" + training stem). Review
IDs are zero-based offsets in those files. Each review JSON maps a task
(cc, fc, cr, fr) to {"accepted": [...], "excluded": {"index": "why"}}.
Exactly two independent automated judgements are required per candidate.
"""

from argparse import ArgumentParser
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

from PIL import Image

from lookwhere.dense_audit import digest
from lookwhere.dense_protocol import ADE_GROUPS_SHA256
from textaware.localized import fingerprint, validate_pair
from textaware.region_pairs import _crop, InterpolationMode

LIMITS = {"cc": 81, "fc": 810, "cr": 37, "fr": 252}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _read(path):
    return json.loads(path.read_text())


def _rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def accepted(paths):
    votes = {key: {i: {} for i in range(n)} for key, n in LIMITS.items()}
    for path in paths:
        for key, task in _read(path).items():
            _require(key in votes, "Unknown review task")
            _require(isinstance(task["accepted"], list) and isinstance(task["excluded"], dict)
                     and all(re.fullmatch("0|[1-9][0-9]*", k) and isinstance(v, str) and v.strip()
                             for k, v in task["excluded"].items()), "Invalid decision format or reason")
            yes, no = task["accepted"], [int(k) for k in task["excluded"]]
            _require(len(set(yes + no)) == len(yes) + len(no), "Duplicate decision")
            for i in yes + no:
                _require(type(i) is int and i in votes[key] and path.stem not in votes[key][i],
                         "Invalid or repeated review")
                votes[key][i][path.stem] = i in yes
    kept, counts = {}, {}
    for key, tasks in votes.items():
        _require(all(len(v) == 2 for v in tasks.values()), "Incomplete independent review")
        kept[key] = [i for i, v in tasks.items() if all(v.values())]
        counts[key] = {str(n): sum(sum(v.values()) == n for v in tasks.values()) for n in range(3)}
    return kept, counts


def _ordering(row):
    return hashlib.sha256(("ta60-v1|" + row["id"]).encode()).hexdigest()


def _write(path, rows):
    raw = "".join(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n" for row in rows).encode()
    with path.open("xb") as stream:
        stream.write(raw)
    return {"images": len(rows), "sha256": hashlib.sha256(raw).hexdigest()}


def _block(rows, limit):
    n = min(len(rows), limit)
    return rows[:n - n % 4]


def freeze(folder, output):
    """Honor both the original vision split and cross-corpus quarantine."""
    _require(not output.exists(), "Choose a new private directory")
    split = _read(folder / "ade-neighbors.json")
    overlap = _read(folder / "caption-excluded.json")
    _require(digest(split) == overlap["ade_groups_sha256"] == ADE_GROUPS_SHA256
             and overlap["scanned"] == 558115 and overlap["excluded_ade"] == 3
             and len(set(overlap["excluded_groups"])) == 3, "Wrong overlap evidence")
    ids = {r["id"]: r for r in split["train"]}
    used_groups = set(overlap["excluded_groups"])
    used_groups.update(ids[r["id"]]["group_id"] for r in _rows(folder / "smoke.jsonl"))
    review = folder / "review"
    extra = folder / "more-review"
    receipts = sorted(p for parent in (review, extra) for p in parent.glob("*.json"))
    kept, counts = accepted(receipts)
    used_images, used_crops = set(), set()
    candidates = {}
    for task, length in LIMITS.items():
        data = _rows((extra if task[0] == "f" else review) / (task + ".jsonl"))
        _require(len(data) == length and data == sorted(data, key=_ordering)
                 and len({r["id"] for r in data}) == length, "Wrong order or candidate count")
        if task == "fc":
            _require(_rows(review / "fc.jsonl") == data[:144], "Review identity mismatch")
        candidates[task] = [data[i] for i in kept[task]]

    def pick(key, limit):
        out = []
        for task, row in key:
            if len(out) >= limit:
                break
            name = row["id"]
            original = ids[name]
            group = original["group_id"]
            partition = "calibration" if task[0] == "c" else "fit"
            _require(original["partition"] == partition and not original["flags"]
                     and re.fullmatch(r"ADE_train_[0-9]{8}", name)
                     and row["image"] == f"images/training/{name}.jpg"
                     and row["reviewed"] is False and row["fresh"] is False,
                     "Unqualified candidate")
            if group in used_groups or row["sha256"] in used_images:
                continue
            path = folder / "ade" / row["image"]
            _require(hashlib.sha256(path.read_bytes()).hexdigest() == original["image_sha256"],
                     "Image checksum changed")
            with Image.open(path) as im:
                _require(fingerprint(im) == row["sha256"], "Image fingerprint changed")
                crop = hashlib.sha256(_crop(im.convert("RGB"), InterpolationMode.BICUBIC).tobytes()).hexdigest()
            if crop in used_crops:
                continue
            validate_pair(row["questions"])
            _require(row["questions"][0]["answer"] != row["questions"][1]["answer"], "Same answer")
            out.append(dict(row, visual_checks=2, origin=partition))
            used_groups.add(group)
            used_images.add(row["sha256"])
            used_crops.add(crop)
        return out

    primary = _block(pick([("cc", r) for r in candidates["cc"]]
                          + [("fc", r) for r in reversed(candidates["fc"])], 64), 64)
    relation = _block(pick([("cr", r) for r in candidates["cr"]], 16), 16)
    train_color = pick([("fc", r) for r in candidates["fc"]], LIMITS["fc"])
    train_relation = pick([("fr", r) for r in candidates["fr"]], LIMITS["fr"])
    _require(primary, "No usable development block")
    output.mkdir(mode=0o700)
    summary = dict(confirmation_eligible=False, review="two automated checks, neither human nor fresh",
                   votes=counts, reviewer_count=len({p.stem for p in receipts}),
                   original_ade_groups_sha256=ADE_GROUPS_SHA256, caption_matches=overlap["excluded_ade"],
                   panel_order="ta60-v1", panels={})
    for name, rows in [("color", primary), ("relation", relation), ("fit-color", train_color),
                       ("fit-relation", train_relation)]:
        info = _write(output / (name + ".jsonl"), rows)
        info["origin"] = dict(Counter(row["origin"] for row in rows))
        info["questions"] = len(rows) * 2
        summary["panels"][name] = info
    with (output / "summary.json").open("x") as f:
        json.dump(summary, f, indent=2, sort_keys=True)
    return summary


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(freeze(args.folder, args.output), sort_keys=True))
