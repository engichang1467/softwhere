"""Subject-independent donor sidecars. Never create a scoring manifest or load a model."""
from __future__ import annotations

import argparse
from collections import Counter
from functools import cache
from pathlib import Path
import io
import json
import os

from PIL import Image
from reserve import donors, pinned, raw, require, sha
from textaware.refcoco import Frame
from textaware.refcoco_menu import check_pair, valid_sites

SEAL = "b72d1e8632b2b0f22f53cbaa0e4182ed09d7f3df017dfedddeae3a1a5475a293"
EXPECTED = {"80": 3200, "76": 256, "80-alternates": 400, "76-alternates": 32}


@cache
def sites(width, height):
    return frozenset(valid_sites(Frame(width, height)))


def support(frame, box):
    """Positive area and half-open patch-center tests in the rounded frame."""
    x0, y0, x1, y1 = frame.project(box)
    overlap, center = set(), set()
    for i in sites(frame.width, frame.height):
        x, y = 14*(i % 37), 14*(i // 37)
        if x < x1 and x+14 > x0 and y < y1 and y+14 > y0:
            overlap.add(i)
        if x0 <= x+7 < x1 and y0 <= y+7 < y1:
            center.add(i)
    return overlap, center


def sidecar(rows, path, expected=None):
    paired = donors(rows)
    require(expected is None or expected == paired, "Donors disagree with the seal")
    layout, support_shift = [], []
    counts = Counter({k: 0 for k in (
        "different_orientations", "different_site_support", "targets_losing_any_site",
        "targets_losing_all_sites", "targets_below_four", "targets_without_center",
        "targets_without_overlap", "exif_axis_swap", "other_exif_transform"
    )})
    frames = [Frame(*r["size"]) for r in rows]
    for i, (r, frame) in enumerate(zip(rows, frames, strict=True)):
        require(r["image"] == str(r["image_id"])+".jpg" and type(r["image_id"]) is int, "Unexpected image")
        data = pinned(path/r["image"], r["sha256"])
        with Image.open(io.BytesIO(data)) as im:
            require(list(im.size) == r["size"] and im.format == "JPEG", "Unrotated geometry drift")
            exif = im.getexif().get(274, 1)
            counts["exif_axis_swap"] += exif in (5,6,7,8)
            counts["other_exif_transform"] += exif in (2,3,4)
        j = paired[i]
        other = frames[j]
        own, donor = sites(*r["size"]), sites(*rows[j]["size"])
        check_pair(frame, r["expressions"])
        require(min(len(own), len(donor)) >= 84, "Insufficient menu support")
        if i < j:
            if frame.layout != other.layout:
                layout.append([i, j])
            if own != donor:
                support_shift.append([i, j])
            counts["different_orientations"] += ((frame.width-frame.height)*(other.width-other.height) < 0)
        for ref in r["expressions"]:
            overlap, centers = support(frame, ref["box"])
            counts["targets_below_four"] += len(overlap) < 4
            counts["targets_without_center"] += not centers
            counts["targets_without_overlap"] += not overlap
            counts["targets_losing_any_site"] += bool(overlap-donor)
            counts["targets_losing_all_sites"] += bool(overlap) and not overlap.intersection(donor)
    counts["different_site_support"] = len(support_shift)
    counts["different_letterbox"] = len(layout)
    counts["groups"] = len(rows)//2
    counts["same_letterbox_groups"] = len(rows)//2-len(layout)
    counts["directions"] = 2*len(rows)
    return dict(donors=paired, shape_mismatches=layout, support_mismatches=support_shift), dict(counts)


def compute(root, images):
    registered = json.loads(pinned(root/"aggregate.json", SEAL))
    require(registered["scoring_cleared"] is False and registered["training_cleared"] is False
            and set(registered["allocation"]) == set(EXPECTED), "Wrong status")
    files, summary = {}, {}
    seen = {k: set() for k in ("image_id","group_id","sha256")}
    for role, count in EXPECTED.items():
        digest = registered["allocation"][role]["sha256"]
        doc = json.loads(pinned(root/(role+".json"), digest))
        require(doc["scoring_cleared"] is False and doc["study"] == role and
                doc["readers"] == ["42-B","43-B"] and doc["source_split"] == "unc/train"
                and len(doc["photos"]) == count and ("donors" in doc) == role.startswith("80"),
                "Unexpected study design")
        for k, previous in seen.items():
            values = {r[k] for r in doc["photos"]}
            require(len(values) == count and not values & previous, "Contaminated roster")
            previous.update(values)
        extra, result = sidecar(doc["photos"],images,doc.get("donors"))
        extra.update(schema="refclef-reciprocal-donors-v1", study=role, roster_sha256=digest,
                     scoring_cleared=False, training_cleared=False)
        files[role+".json"] = raw(extra)
        summary[role] = dict(result, roster_sha256=digest, donors_sha256=sha(files[role+".json"]))
    files["geometry.json"] = raw(dict(reservation_sha256=SEAL, allocation=summary,
        scoring_cleared=False, training_cleared=False, coordinate_convention="unrotated-half-open-xyxy"))
    return files


def main():
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("reservations","images","output"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--verify",action="store_true")
    a=p.parse_args()
    for folder in (a.reservations,a.images,a.output):
        require(".." not in folder.parts and not any(x.is_symlink() for x in [folder,*folder.parents]),
                "Unsafe path")
    files=compute(a.reservations,a.images)
    if a.verify:
        require(set(f.name for f in a.output.iterdir()) == set(files), "Output inventory drift")
        for n,data in files.items():
            require(pinned(a.output/n,sha(data)) == data, "Output drift")
    else:
        a.output.mkdir(mode=0o700, exist_ok=False)
        for n,data in files.items():
            with (a.output/n).open("xb") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
    print(files["geometry.json"].decode(),end="")
    print("GEOMETRY_RECEIPT",sha(files["geometry.json"]))


if __name__ == "__main__":
    main()
