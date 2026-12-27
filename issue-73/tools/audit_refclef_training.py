"""RefCLEF training metadata screen. Only the pinned training export is admitted."""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import re
from collections import Counter, defaultdict
from pathlib import Path


SHA = "0e58b79cdc2a557b713e934fb8d16c9671774c55f56764ac229129ce23d73756"


def separate(a, b):
    x, y, w, h = a
    u, v, s, t = b
    return x + w <= u or u + s <= x or y + h <= v or v + t <= y


def checked_box(box, width, height):
    if len(box) != 4 or not all(type(t) in (int, float) and float(t).is_integer() for t in box):
        raise ValueError("Expected integer-valued pixel boxes")
    x, y, w, h = map(int, box)
    if min(x, y) < 0 or min(w, h) <= 0 or x+w > width or y+h > height:
        raise ValueError("Invalid rectangle")
    return x, y, w, h


def mask_box(row):
    from pycocotools import mask
    item, = row["segmentation"]
    if (item["size"] != [row["height"], row["width"]]
            or not re.fullmatch("[0-o]+", item["counts"])):
        raise ValueError("Unexpected training mask")
    return tuple(map(int, mask.toBbox(dict(size=item["size"], counts=item["counts"].encode("ascii")))))


def screen(rows, box_from_mask=mask_box):
    """Report both geometries and a conservative sensitivity subset, without scoring."""
    by_image = defaultdict(list)
    paths = {}
    reverse = {}
    shape = {}
    delta = Counter()
    k = Counter()
    for row in rows:
        if row.get("split", "train") != "train":
            raise ValueError("Non-training metadata")
        image = row["image_id"]
        path = row["image_path"]
        w, h = row["width"], row["height"]
        if (paths.setdefault(image, path) != path or reverse.setdefault(path, image) != image
                or shape.setdefault(image, (w, h)) != (w, h)):
            raise ValueError("Ambiguous training image")
        box = checked_box(row["bbox"], w, h)
        mb = checked_box(box_from_mask(row), w, h)
        delta[max(abs(x-y) for x, y in zip(box, mb))] += 1
        labels = set()
        for sentence in row["sentences"]:
            k["expression_occurrences"] += 1
            if not isinstance(sentence, str) or not sentence.strip() or "<image>" in sentence.casefold():
                k["malformed_occurrences"] += 1
                continue
            labels.add(" ".join(sentence.casefold().split()))
        by_image[image].append((box, mb, labels))
        k["target_records"] += 1
    k["photo_count"] = len(by_image)
    k["exact_box_matches"] = delta[0]
    k["box_mismatches"] = k["target_records"] - delta[0]
    for records in by_image.values():
        if len(records) >= 2:
            k["multi_record_photos"] += 1
        if any(b != mb for b, mb, _ in records):
            k["photos_with_mismatch"] += 1
        counts = Counter(s for _, _, strings in records for s in strings)
        flags = set()
        if any(c > 1 for c in counts.values()):
            flags.add("photos_with_repeated_text_across_targets")
        for (a, am, left), (b, bm, right) in itertools.combinations(records, 2):
            if not left or not right or len(left | right) == 1:
                continue
            if separate(a, b):
                flags.add("annotation_pair_photos")
            if separate(am, bm):
                flags.add("mask_pair_photos")
            if not (a == am and b == bm and separate(a, b)):
                continue
            flags.add("matching_pair_photos")
            if not all(any(counts[s] == 1 for s in ls) for ls in (left, right)):
                continue
            flags.add("distinct_normalized_text_pair_photos")
            if all(r[2] * r[3] < 96**2 for r in (a, b)):
                flags.add("two_smaller_targets_with_distinct_text")
        k.update(flags)
    return dict(counts=dict(k), max_abs_xywh_delta_pixels=dict(sorted(delta.items())))


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--train-json", required=True, type=Path)
    a.add_argument("--output", required=True, type=Path)
    opts = a.parse_args()
    raw = opts.train_json.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA:
        raise ValueError("Use the pinned u-LLaVA training file only")
    data = json.loads(raw)
    result = screen(data)
    if result["counts"]["photo_count"] != 17978 or result["counts"]["expression_occurrences"] != 108652:
        raise ValueError("Unexpected source totals")
    result.update(source="jinxu95/ullava", revision="d0545ae0f6a92edeb4746047497888f50f22a497",
                  file="refclef_train.json", sha256=SHA, scoring_cleared=False, training_cleared=False,
                  status="Training projection. Original split membership and photo independence unverified.",
                  pending=["independent UNC train identity", "pixel duplicates and held-out exclusions",
                           "mask discrepancy review", "blind expression adjudication", "independent reservations"])
    with opts.output.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
