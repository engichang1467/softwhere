"""Candidate frame from Open Images training labels. No outcomes involved."""

import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from tools.vg_retired_draw import canonical, require, write

LICENSE = "https://creativecommons.org/licenses/by/2.0/"
MASTER = "24416e6ff0fd16b4f84da9809d159b6bcacdf8e6"
NOUNS = set(
    "Car Truck Bus Van Train Taxi Motorcycle Bicycle Boat Airplane Flag Toy Balloon Flower Rose Flowerpot Bottle Book Box Laptop Camera Mug Cup Bowl Plate Chair Pillow Suitcase Umbrella Backpack Clock Vase Shoe Boot Couch Sofa Candle Ball Cake Sandwich Apple Tomato Orange Banana Pumpkin Fruit Pepper Fish Bird Duck Goose Cat Dog Sheep Cattle Horse Butterfly Parrot Elephant Zebra Giraffe Bear Deer Rabbit".lower().split()
)
NOUNS.update(
    [
        "mobile phone",
        "traffic sign",
        "coffee cup",
        "wine glass",
        "teddy bear",
        "sports ball",
        "traffic light",
        "picture frame",
        "computer mouse",
        "tennis ball",
        "hot dog",
        "flying disc",
        "water bottle",
        "bicycle helmet",
        "studio couch",
    ]
)


def rank(domain, *parts):
    return hashlib.sha256(canonical(["SW111", MASTER, domain, *parts])).hexdigest()


def frame(root):
    with (root / "names.csv").open() as f:
        names = {k: v.lower() for k, v in csv.reader(f)}
    excluded = set(json.loads((root / "exclude.json").read_text()))
    pairs = defaultdict(list)
    tally = Counter()
    with (root / "train-labels.csv").open() as f:
        for r in csv.DictReader(f):
            noun = names.get(r["LabelName"], "")
            if noun not in NOUNS:
                continue
            pairs[r["ImageID"], noun].append(r)
    pre = {}
    for (key, noun), r in pairs.items():
        if len(r) != 2:
            continue
        tally["exact_pairs"] += 1
        if min(float(q["PredictedIoU"] or "0") for q in r) < 0.8:
            continue
        rects = [[float(q[j]) for j in ("BoxXMin", "BoxYMin", "BoxXMax", "BoxYMax")] for q in r]
        if any(
            not (
                0 <= x < u <= 1
                and 0 <= y < v <= 1
                and u - x >= 0.1
                and v - y >= 0.1
                and (u - x) * (v - y) >= 0.028
            )
            for x, y, u, v in rects
        ):
            continue
        a, b = rects
        if min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1]):
            continue
        if min(len(q["Clicks"].strip()) for q in r) == 0:
            continue
        tally["geometric"] += 1
        if key not in pre or rank("noun", key, noun) < rank("noun", key, pre[key]["noun"]):
            pre[key] = {
                "key": key,
                "noun": noun,
                "rects": rects,
                "paths": [q["MaskPath"] for q in r],
                "clicks": [q["Clicks"] for q in r],
            }
    tally["technical_photos"] = len(pre)
    del pairs
    with (root / "train-meta.csv").open() as f:
        rows = []
        for r in csv.DictReader(f):
            k = r["ImageID"]
            if k not in pre:
                continue
            m = re.search(r"flickr.com/photos/([^/]+)/(\d+)", r["OriginalLandingURL"])
            if not (
                m
                and r["License"] == LICENSE
                and r["Subset"] == "train"
                and r["Rotation"] in ("0", "0.0")
                and r["OriginalMD5"]
                and r["AuthorProfileURL"]
                and r["Author"]
            ):
                continue
            tally["rights_rotation"] += 1
            if m[2] in excluded:
                continue
            tally["after_exposure"] += 1
            rows.append(
                {
                    **pre[k],
                    "id": m[2],
                    "author": r["AuthorProfileURL"],
                    "credit": [r[x] for x in ("OriginalLandingURL", "License", "Author", "Title")],
                    "md": r["OriginalMD5"],
                }
            )
    rows.sort(key=lambda x: rank("draw", x["key"]))
    result = []
    seen = set()
    for item in rows:
        keys = {(name, item[name]) for name in ("author", "id", "key", "md")}
        if seen & keys:
            continue
        seen.update(keys)
        require(re.fullmatch("[0-9a-f]{16}", item["key"]) is not None, "image key format")
        result.append(item)
    tally["one_per_author"] = len(result)
    return result, dict(tally)


if __name__ == "__main__":
    import sys

    root = Path(sys.argv[1])
    pool, counts = frame(root)
    print(counts, flush=True)
    print("candidate noun counts", Counter(q["noun"] for q in pool).most_common(12), flush=True)
    write(root / "frame.json", {"counts": counts, "rows": pool})
