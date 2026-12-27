"""Blinded training-source inventory for the TextAware K72 follow-up (#73).

This is a necessary-condition screen. IDs previously assigned to an UNC
partition and quarantined copies are excluded conservatively. Missing overlap
certificates, pixel checks and semantic review prevent any scoring clearance.
No image bytes, official evaluation records or model outputs are required.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import re
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path

PREVIOUS = "363db62b2077d500db8fd3f08950192fd0b721093b03ddeff7c42e40fdd5b08d"
PLUS = "96f3874c88d9eee85b5daa5b476d9a6eddc6b4557802d450015a6e3ac3dca1d9"
SMALL = "94c703b104154542008b7dadbc72c88b958af6b87d0cdfd401f43abaaf11d250"
TRAIN_NAME = re.compile(r"COCO_train2014_([0-9]{12})\.jpg")
SPLITS = ("fit", "engineering", "development")
PILOT = 256


def verified(path: Path, expected: str) -> Path:
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Unexpected digest for {path.name}")
    return path


def previous(root: Path) -> dict[int, str]:
    receipt = json.loads(verified(root / "audit.json", PREVIOUS).read_bytes())
    assigned = {}
    for name in SPLITS:
        manifest = receipt["splits"][name]
        with verified(root / f"{name}.jsonl", manifest["sha256"]).open() as stream:
            for line in stream:
                row = json.loads(line)
                key = row["image_id"]
                if row["split"] != name or key in assigned:
                    raise ValueError("Historical group mismatch")
                assigned[key] = name
        if Counter(assigned.values())[name] != manifest["images"]:
            raise ValueError("Historical count mismatch")
    for row in receipt.get("quarantine", []):
        if row["split"] in SPLITS:
            if row["excluded"] in assigned:
                raise ValueError("Quarantine collision")
            assigned[row["excluded"]] = "quarantine"
    return assigned


def corners(box):
    if len(box) != 4 or any(
        type(x) not in (float, int) or not math.isfinite(x) for x in box
    ):
        raise ValueError("Invalid box")
    x, y, w, h = box
    if min(x, y) < 0 or min(w, h) <= 0 or not math.isfinite(x + w + y + h):
        raise ValueError("Invalid box extent")
    # Preserve decimal edge contact (0.1 + 0.2 against 0.3) without an overlap epsilon.
    x, y, w, h = (Decimal(str(value)) for value in box)
    return x, y, x + w, y + h


def disjoint(a, b):
    """Allow edge contact, never positive intersection area."""
    return a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1]


def plus_rows(path: Path):
    import pyarrow.parquet as pq

    keys = ("image_id", "ann_id", "ref_id", "split", "category_id", "raw_anns",
            "raw_image_info", "bbox", "captions")
    seen = set()
    for batch in pq.ParquetFile(verified(path, PLUS)).iter_batches(
        columns=list(keys), batch_size=1024
    ):
        for r in batch.to_pylist():
            if r["split"] != "train" or r["ref_id"] in seen:
                raise ValueError("Unexpected split or repeated reference")
            seen.add(r["ref_id"])
            raw, meta = json.loads(r["raw_anns"]), json.loads(r["raw_image_info"])
            image = r["image_id"]
            box = corners(raw["bbox"])
            if (raw["id"] != r["ann_id"] or raw["category_id"] != r["category_id"]
                    or raw["image_id"] != image or meta["id"] != image
                    or meta["file_name"] != f"COCO_train2014_{image:012d}.jpg"
                    or box[2] > meta["width"] + 1e-5 or box[3] > meta["height"] + 1e-5
                    or len(r["bbox"]) != 4
                    or any(not math.isfinite(t) or abs(float(v) - t) > 1e-4
                           for v, t in zip(box, r["bbox"]))):
                raise ValueError("RefCOCO+ identity or box convention mismatch")
            yield image, box, r["captions"]


def small_rows(path: Path):
    for r in json.loads(verified(path, SMALL).read_bytes()):
        m = TRAIN_NAME.fullmatch(r["original_file_name"])
        if m is None:
            raise ValueError("Expected COCO train2014")
        yield int(m[1]), corners(r["bbox"]), r["captions"]


def summarize(records, assigned):
    # Captions that describe the same rectangle are alternatives, not pairs.
    # Distinct raw boxes are a geometry ceiling, not adjudicated object IDs.
    photos = defaultdict(lambda: defaultdict(set))
    n_rows = n_expr = invalid = 0
    for image, box, strings in records:
        n_rows += 1
        if not isinstance(strings, list) or not strings:
            raise ValueError("Missing caption array")
        target = photos[image][box]
        for s in strings:
            n_expr += 1
            if not isinstance(s, str) or not s.strip() or "<image>" in s.casefold():
                invalid += 1
                continue
            target.add(" ".join(s.casefold().split()))

    def stats(keys):
        out = Counter(photos=len(keys), distinct_boxes=0, multi_box_photos=0,
                      nonoverlap_pair_photos=0, smaller_box_pair_photos=0,
                      two_smaller_box_pair_photos=0)
        for im in keys:
            groups = photos[im]
            out["distinct_boxes"] += len(groups)
            out["multi_box_photos"] += int(len(groups) > 1)
            most_small = -1
            for a, b in itertools.combinations(groups, 2):
                if not disjoint(a, b) or not groups[a] or not groups[b]:
                    continue
                if len(groups[a]) == len(groups[b]) == 1 and groups[a] == groups[b]:
                    continue
                small = sum((r[2] - r[0]) * (r[3] - r[1]) < 96**2 for r in (a, b))
                most_small = max(most_small, small)
                if most_small == 2:
                    break
            out["nonoverlap_pair_photos"] += int(most_small >= 0)
            out["smaller_box_pair_photos"] += int(most_small >= 1)
            out["two_smaller_box_pair_photos"] += int(most_small == 2)
        return dict(out)

    overlap = Counter(assigned[i] for i in photos if i in assigned)
    remaining = photos.keys() - assigned.keys()
    return {
        "source_rows": n_rows, "expressions": n_expr, "invalid_expressions": invalid,
        "all": stats(photos), "prior": {n: overlap[n] for n in (*SPLITS, "quarantine")},
        "after_unc_exclusions": stats(remaining),
    }, remaining


def inventory(unc: Path, plus: Path, small: Path):
    assigned = previous(unc)
    p, plus_ids = summarize(plus_rows(plus), assigned)
    s, small_ids = summarize(small_rows(small), assigned)
    shortage = p["after_unc_exclusions"]["nonoverlap_pair_photos"] < PILOT
    return {
        "version": "textaware-source-ceilings-v2",
        "inputs_sha256": {"unc_audit": PREVIOUS, "plus_train": PLUS, "small_train": SMALL},
        "refcoco_plus": p, "refcocos": s,
        "shared_candidate_photo_ids_count": len(plus_ids & small_ids),
        "pilot_photos_required": PILOT, "primary_inventory_shortfall": shortage,
        "next": "audit_refclef_unc_training" if shortage else "verify_remaining_exclusions",
        "scoring_cleared": False, "training_cleared": False,
        "pending": ["independent protected-image exclusions", "byte and near-duplicate audit",
                    "blinded semantic review", "split reservations and registration"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("unc", "plus", "small", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    result = inventory(args.unc, args.plus, args.small)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
