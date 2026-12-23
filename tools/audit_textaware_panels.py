"""Post-launch PR60 enrollment audit. This is not a preregistration.

Read the private freeze in memory. Canonical SHA-256 uses dense_audit.digest
on JSON objects or ordered JSONL lists. The anonymous vote pin hashes the
sorted multiset of canonical reviewer bundles keyed by review round. Names
are used privately to enforce two distinct votes, never in the digest.
Panel byte hashes additionally bind the exact manifests consumed by replay.
The caption control relies on the pinned screen, not a new corpus scan.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re

from PIL import Image

from lookwhere.dense_audit import digest
from lookwhere.dense_protocol import ADE_GROUPS_SHA256
from textaware.caption_overlap import CAPTION_SHA256, INDEX_SHA256, VALID, _METHOD
from textaware.localized import fingerprint, normalize, validate_pair
from textaware.region_pairs import _crop, _source, InterpolationMode
from tools.freeze_textaware_development import LIMITS

_PREFIX = 144
_PANELS = ("color", "relation", "fit-color", "fit-relation")
_PINS = {
    "split": ADE_GROUPS_SHA256,
    "overlap": "cac0db78a81589fe88f161280656566e9480bc40880daf871dff5a893b3b99b2",
    "smoke": "08aeb28f03b6947b29f40d81ff621c721890cfe8f70dee230b083ee0757bc5e6",
    "cc": "fc4f3d38f4fce5930dcf9366f457d312b6a21a201e10383501a05f7c4fbedaa1",
    "cr": "d5be78176fbc0f685b8b3921a07b1cb5ccb28c7440d97c3ae6c22e34dadeba4e",
    "fc_prefix": "46bb6721543a63f0a34ddcd83038784b2f8931dbfd4f0d6c2e548216d9176550",
    "fc": "2e12990af8c60e788f1c548e5e23eee6f734e639c3ce196049c93873bfc76e94",
    "fr": "c36e81a95fbc05a04c191adec48c161ea66fb94b6e58cc3e7cd30128f64876aa",
    "votes": "6d3bb054f6f00a7fb65261f9d4aac3f7291fde0a53941c76453fef5b814a0109",
    "summary": "43bc66271edebe80f9c93f2bf54ad81825ddbe7ff02161239a095c701bf2c546",
    "color": "d59af798151a821d5b8316654d047a32450671496e0e9c3a2a0c1a1413ef89e5",
    "relation": "4ac6523d573afaa8dbc809c4abb37890129de03fc06e00ce63b5208bf57aa079",
    "fit-color": "c33974c2976cafdd9d3145125727b93d6c533702d842eef38fcc03ea54def27f",
    "fit-relation": "982c887ba0a4106a9912b6f3288dc3150ee4c7fced5db3f6e8edf182f3a03fc4",
}


def _check(ok, reason):
    if not ok:
        raise ValueError(reason)


def _unique(pairs):
    obj = dict(pairs)
    _check(len(obj) == len(pairs), "Duplicate JSON field")
    return obj


def _parse(raw):
    return json.loads(raw, object_pairs_hook=_unique)


def _pinned(key, obj):
    _check(digest(obj) == _PINS[key], "Canonical pin mismatch: " + key)
    return obj


def _ballots(root, summary):
    bundles = defaultdict(dict)
    votes = {t: [dict() for _ in range(n)] for t, n in LIMITS.items()}
    for turn, folder in enumerate(("review", "more-review")):
        directory = root / folder
        _check(directory.is_dir() and not directory.is_symlink(), "Invalid review directory")
        for path in directory.glob("*.json"):
            bundle = _parse(_source(directory, path.name).read_bytes())
            bundles[path.stem][str(turn)] = bundle
            for task, ballot in bundle.items():
                _check(task in votes and set(ballot) == {"accepted", "excluded"}, "Invalid ballot")
                yes, no = ballot["accepted"], ballot["excluded"]
                _check(isinstance(yes, list) and isinstance(no, dict)
                       and all(re.fullmatch("0|[1-9][0-9]*", k) and isinstance(v, str) and v.strip()
                               for k, v in no.items()), "Invalid exclusion")
                for i in yes + list(map(int, no)):
                    _check(type(i) is int and 0 <= i < LIMITS[task], "Invalid vote index")
                    later = task == "fr" or (task == "fc" and i >= _PREFIX)
                    _check(later == bool(turn) and path.stem not in votes[task][i], "Wrong or repeated vote")
                    votes[task][i][path.stem] = i in yes
    _pinned("votes", sorted(digest(bundle) for bundle in bundles.values()))
    _check(len(bundles) == summary["reviewer_count"], "Reviewer count mismatch")
    kept, counts = {}, {}
    for task, rows in votes.items():
        _check(all(len(row) == 2 for row in rows), "Missing second vote")
        totals = [sum(row.values()) for row in rows]
        counts[task] = {str(i): totals.count(i) for i in range(3)}
        kept[task] = [i for i, v in enumerate(totals) if v == 2]
    _check(counts == summary["votes"], "Vote tally mismatch")
    return kept, counts


def _image(root, row):
    name = row["id"]
    _check(re.fullmatch(r"ADE_train_[0-9]{8}", name), "Training images only")
    raw = _source(root, "ade", "images", "training", name + ".jpg").read_bytes()
    _check(sha256(raw).hexdigest() == row["image_sha256"], "Changed training image")
    with Image.open(BytesIO(raw)) as im:
        rgb = im.convert("RGB")
        crop = _crop(rgb, InterpolationMode.BICUBIC)
        return fingerprint(rgb), sha256(crop.tobytes()).digest()


def audit(folder: Path) -> dict:
    """Verify the locked panel bytes and independently replay the enrollment order."""
    _check(folder.is_dir() and not folder.is_symlink(), "Invalid private directory")

    def read(key, *parts):
        raw = _source(folder, *parts).read_bytes()
        obj = [_parse(line) for line in raw.splitlines()] if parts[-1].endswith(".jsonl") else _parse(raw)
        return _pinned(key, obj)

    split = read("split", "ade-neighbors.json")
    overlap = read("overlap", "caption-excluded.json")
    summary = read("summary", "locked", "summary.json")
    smoke = read("smoke", "smoke.jsonl")
    train = {row["id"]: row for row in split["train"]}
    excluded = set(overlap["excluded_groups"])
    blocked = [r for r in train.values() if r["group_id"] in excluded]
    _check(len(train) == len(split["train"]) == overlap["ade_train"]
           and overlap["ade_groups_sha256"] == summary["original_ade_groups_sha256"] == _PINS["split"]
           and overlap["scanned"] == VALID and overlap["caption_sha256"] == CAPTION_SHA256
           and overlap["index_sha256"] == INDEX_SHA256 and overlap["method"] == _METHOD
           and {r["group_id"] for r in blocked} == excluded
           and len(blocked) == summary["caption_matches"] == overlap["excluded_ade"], "Invalid overlap screen")
    _check(summary["confirmation_eligible"] is False and summary["panel_order"] == "ta60-v1"
           and set(summary["panels"]) == set(_PANELS), "Wrong freeze scope")
    kept, votes = _ballots(folder, summary)
    first = read("fc_prefix", "review", "fc.jsonl")
    candidates = {}
    for task, n in LIMITS.items():
        data = read(task, "review" if task[0] == "c" else "more-review", task + ".jsonl")
        order = [sha256(("ta60-v1|" + r["id"]).encode()).digest() for r in data]
        _check(len(order) == n and order == sorted(set(order)), "Candidate order mismatch")
        if task == "fc":
            _check(len(first) == _PREFIX and first == data[:_PREFIX], "Changed first review")
        candidates[task] = [(task, data[i]) for i in kept[task]]

    # Guard against identical image/crop bytes even across different scene groups.
    smoke_groups = {train[r["id"]]["group_id"] for r in smoke}
    used = set(excluded | smoke_groups)
    photos, crops = set(), set()
    for item in blocked + smoke:
        photo, crop = _image(folder, train[item["id"]])
        if "sha256" in item:
            _check(photo == item["sha256"], "Changed smoke image")
        photos.add(photo)
        crops.add(crop)
    reserved_photos, reserved_crops = photos.copy(), crops.copy()
    enrolled = Counter()
    panels, members = {}, []

    def replay(name, source, limit):
        rows, tasks, identities = [], [], []
        for task, row in source:
            if len(rows) == limit:
                break
            original = train[row["id"]]
            group = original["group_id"]
            partition = "calibration" if task[0] == "c" else "fit"
            _check(original["partition"] == partition and not original["flags"]
                   and row["image"] == f'images/training/{row["id"]}.jpg'
                   and row["reviewed"] is False and row["fresh"] is False, "Invalid training row")
            if group in used or row["sha256"] in photos:
                continue
            photo, crop = _image(folder, original)
            _check(row["sha256"] == photo, "Photo fingerprint mismatch")
            if crop in crops:
                continue
            validate_pair(row["questions"])
            _check(len({normalize(q["answer"]) for q in row["questions"]}) == 2, "Repeated answer")
            used.add(group)
            photos.add(photo)
            crops.add(crop)
            rows.append(dict(row, origin=partition, visual_checks=2))
            tasks.append(task)
            identities.append((group, photo, crop))
        # The original freeze reserves even the final discarded partial block.
        if not name.startswith("fit-"):
            rows = rows[:len(rows) // 4 * 4]
        enrolled.update(tasks[:len(rows)])
        _pinned(name, rows)
        actual = _source(folder, "locked", name + ".jsonl").read_bytes()
        expected = b"".join((json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n").encode() for r in rows)
        _check(actual == expected, "Locked bytes differ from enrollment replay")
        info = dict(images=len(rows), questions=2 * len(rows), sha256=sha256(actual).hexdigest(),
                    origin=dict(Counter(r["origin"] for r in rows)))
        _check(info == summary["panels"][name], "Incorrect locked panel summary")
        panels[name] = info
        members.extend(identities[:len(rows)])

    replay("color", candidates["cc"] + candidates["fc"][::-1], 64)
    replay("relation", candidates["cr"], 16)
    replay("fit-color", candidates["fc"], LIMITS["fc"])
    replay("fit-relation", candidates["fr"], LIMITS["fr"])
    # Count actual locked members only, excluding reservations and discarded rows.
    n = len(members)
    _check(n == sum(enrolled.values()) and n > 0, "Enrollment count mismatch")
    groups, images, views = (set(column) for column in zip(*members, strict=True))
    collisions = dict(repeated_groups=n - len(groups), repeated_images=n - len(images),
                      repeated_crops=n - len(views), smoke_groups=len(groups & smoke_groups),
                      screened_caption_groups=len(groups & excluded),
                      reserved_images=len(images & reserved_photos), reserved_crops=len(views & reserved_crops))
    _check(not any(collisions.values()), "Enrolled overlap")
    counts = {t: dict(candidates=n, yes_votes=votes[t], enrolled=enrolled[t],
                      review_excluded=n - len(kept[t]), unanimous_not_enrolled=len(kept[t]) - enrolled[t])
              for t, n in LIMITS.items()}
    report = dict(timing="after scoring launched", preregistered=False, human_reviewed=False,
                  fresh=False, confirmation_eligible=False, canonical_sha256=dict(_PINS),
                  caption_screen=dict(source="pinned overlap receipt", scanned=VALID, excluded_groups=len(excluded),
                                      exact_groups=overlap["exact_groups"], near_groups=overlap["near_groups"]),
                  smoke_groups=len(smoke_groups), enrollment=counts, panels=panels,
                  distinct_enrolled_groups=len(groups), distinct_enrolled_crops=len(views),
                  collisions=collisions)
    return {"audit": report, "sha256": digest(report)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--folder", required=True)
    args = parser.parse_args(argv)
    try:
        _check(args.folder.strip(), "Empty folder")
        result = audit(Path(args.folder))
    except Exception:
        parser.error("Private enrollment audit failed")
    print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
