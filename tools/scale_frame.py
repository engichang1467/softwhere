"""PR 115 candidate selection. Read metadata only, excluding the complete parent frame."""

import csv
import re
from collections import defaultdict

from tools.oi_train_frame import LICENSE, NOUNS
from tools.synthetic_panel import hash_value, read
from tools.vg_blind_locate import require

MASTER = "93a29960819c5d78abb0aa3c5210d45cff2161f4"
ADDED = {
    "aircraft",
    "alpaca",
    "ambulance",
    "armadillo",
    "artichoke",
    "axe",
    "bagel",
    "barge",
    "barrel",
    "beaker",
    "beer",
    "binoculars",
    "bread",
    "briefcase",
    "broccoli",
    "bull",
    "burrito",
    "cabbage",
    "calculator",
    "camel",
    "canary",
    "canoe",
    "cantaloupe",
    "carrot",
    "cello",
    "cheese",
    "cheetah",
    "chicken",
    "chisel",
    "chopsticks",
    "cocktail",
    "coin",
    "cookie",
    "crocodile",
    "croissant",
    "cucumber",
    "dice",
    "dolphin",
    "doughnut",
    "drink",
    "dumbbell",
    "eagle",
    "envelope",
    "eraser",
    "falcon",
    "fedora",
    "flashlight",
    "flute",
    "football",
    "fox",
    "frog",
    "goat",
    "goldfish",
    "grape",
    "grapefruit",
    "guitar",
    "hamburger",
    "hammer",
    "hamster",
    "handbag",
    "harmonica",
    "harpsichord",
    "hat",
    "hedgehog",
    "hippopotamus",
    "jug",
    "kangaroo",
    "kettle",
    "kite",
    "koala",
    "ladle",
    "lemon",
    "leopard",
    "lighthouse",
    "limousine",
    "lion",
    "lizard",
    "loveseat",
    "lynx",
    "magpie",
    "mango",
    "maracas",
    "monkey",
    "mouse",
    "muffin",
    "mule",
    "mushroom",
    "ostrich",
    "otter",
    "oven",
    "owl",
    "oyster",
    "pancake",
    "panda",
    "pastry",
    "peach",
    "pear",
    "pen",
    "penguin",
    "piano",
    "pig",
    "pizza",
    "platter",
    "pomegranate",
    "popcorn",
    "potato",
    "pretzel",
    "printer",
    "raccoon",
    "racket",
    "radish",
    "raven",
    "rhinoceros",
    "rocket",
    "ruler",
    "saucer",
    "saxophone",
    "scissors",
    "screwdriver",
    "sculpture",
    "segway",
    "shark",
    "skateboard",
    "skunk",
    "snake",
    "snowmobile",
    "sparrow",
    "spatula",
    "spoon",
    "squirrel",
    "stapler",
    "starfish",
    "strawberry",
    "surfboard",
    "swan",
    "tart",
    "teapot",
    "tiger",
    "toaster",
    "tortoise",
    "towel",
    "turkey",
    "turtle",
    "waffle",
    "watch",
    "watermelon",
    "whale",
    "wheel",
    "woodpecker",
    "wrench",
    "zucchini",
}
ADDED.update(
    [
        "alarm clock",
        "baseball bat",
        "baseball glove",
        "bell pepper",
        "bicycle wheel",
        "billiard table",
        "blue jay",
        "bronze sculpture",
        "brown bear",
        "christmas tree",
        "common sunflower",
        "computer keyboard",
        "digital clock",
        "dog bed",
        "fire hydrant",
        "golf ball",
        "jet ski",
        "red panda",
        "remote control",
        "sea lion",
        "sea turtle",
        "stop sign",
        "table tennis racket",
        "tablet computer",
        "tennis racket",
        "washing machine",
    ]
)


def key(stage, *args):
    return hash_value(["SW115", MASTER, stage, *args])


def conflicts(row):
    return [(k, row[k]) for k in ("author", "id", "key", "md")]


def metadata(source):
    with (source / "names.csv").open() as fd:
        names = {k: v.lower() for k, v in csv.reader(fd)}
    old = read(source / "frame.json")["rows"]
    blocked = set(read(source / "exclude.json"))
    require(len(old) == 3314 and len(blocked) == 203315, "historical list changed")
    prior = {p for row in old for p in conflicts(row)}
    allowed = NOUNS | ADDED
    pairs = defaultdict(list)
    with (source / "train-labels.csv").open() as fd:
        for r in csv.DictReader(fd):
            name = names.get(r["LabelName"])
            if name in allowed:
                pairs[r["ImageID"], name].append(r)
    pool = defaultdict(list)
    for (img, noun), rec in pairs.items():
        if len(rec) != 2 or ("key", img) in prior:
            continue
        if any(float(z["PredictedIoU"] or "0") < 0.8 or not z["Clicks"].strip() for z in rec):
            continue
        boxes = [[float(z[k]) for k in ("BoxXMin", "BoxYMin", "BoxXMax", "BoxYMax")] for z in rec]
        if not all(
            0 <= x < w <= 1 and 0 <= y < h <= 1 and w - x >= 0.10 and h - y >= 0.10
            for x, y, w, h in boxes
        ):
            continue
        small = min((w - x) * (h - y) for x, y, w, h in boxes) < 0.028
        a, b = boxes
        cross = min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])
        group = (
            ("new" if noun in ADDED else "old")
            + ("_small" if small else "_large")
            + ("_overlap" if cross else "_clear")
        )
        paths = [z["MaskPath"] for z in rec]
        if len(set(paths)) != 2:
            continue
        pool[img].append({"key": img, "noun": noun, "rects": boxes, "paths": paths, "group": group})
    del pairs
    available = []
    with (source / "train-meta.csv").open() as fd:
        for r in csv.DictReader(fd):
            k = r["ImageID"]
            if k not in pool:
                continue
            m = re.search(r"flickr.com/photos/([^/]+)/(\d+)", r["OriginalLandingURL"])
            if (
                not (
                    m
                    and r["License"] == LICENSE
                    and r["Subset"] == "train"
                    and r["Rotation"] in ("0", "0.0")
                    and r["OriginalMD5"]
                    and r["AuthorProfileURL"]
                    and r["Author"]
                )
                or m[2] in blocked
            ):
                continue
            attr = {
                "id": m[2],
                "author": r["AuthorProfileURL"],
                "md": r["OriginalMD5"],
                "credit": [r[x] for x in ("OriginalLandingURL", "License", "Author", "Title")],
            }
            if not any((x, attr[x]) in prior for x in ("id", "author", "md")):
                available.extend(dict(t, **attr) for t in pool[k])
    return available


def select(rows, mode):
    ordered = sorted(
        (z for z in rows if z["group"] in mode),
        key=lambda r: (key("draw", r["key"]), key("category", r["key"], r["noun"])),
    )
    used = set()
    result = []
    for z in ordered:
        if not used.intersection(conflicts(z)):
            used.update(conflicts(z))
            result.append(z)
    return result


TOTAL = 5740
TARGET = 1000
TYPES = tuple(
    x + "_" + s + "_" + y
    for x in ("old", "new")
    for s in ("small", "large")
    for y in ("clear", "overlap")
)


def census(source, history, root):
    from collections import Counter
    from pathlib import Path

    from tools.vg_blind_locate import digest
    from tools.vg_retired_draw import write

    expected = read(Path(__file__).resolve().parents[1] / "docs/research/pr111-pins.json")
    require(all(digest(source / k) == v for k, v in expected.items()), "metadata or source changed")
    prior = read(source / "frame.json")["rows"]
    old = read(history / "exclusions.json")
    require(
        old["permanent"] == len(prior) == 3314 and old["frame"] == hash_value(prior),
        "prior exclusion commitment",
    )
    rows = select(metadata(source), TYPES)
    require(len(rows) == TOTAL, "metadata census drift")
    deny = {p for r in prior for p in conflicts(r)}
    require(all(not deny.intersection(conflicts(r)) for r in rows), "prior exposure")
    require(all(re.fullmatch("[0-9a-f]{16}", x["key"]) for x in rows), "invalid key")
    require(
        all(len({r[k] for r in rows}) == TOTAL for k in ("author", "id", "key", "md")),
        "repeated identity",
    )
    write(root / "frame.json", {"previous": hash_value(prior), "rows": rows})
    print(TOTAL, dict(Counter(z["group"] for z in rows)), len({r["noun"] for r in rows}))


if __name__ == "__main__":
    import sys
    from pathlib import Path

    census(*map(Path, sys.argv[1:]))
