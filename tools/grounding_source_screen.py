"""Train-only annotation and identity screen. Never emit case records, rosters or IDs."""

import argparse
import json
import re
import unicodedata
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import file_digest
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from textaware.refcoco import Frame
from tools.donor_feasibility import Photo, pair_count
from tools.refclef_joint_design import inputs, inventory

# Authors' original metadata releases only. All three Stanford archives are ZIPs.
PINS = {
    "annotations.zip": "1bdde439e41fa936e31e6d72898f1886d49bb4298f2abcdb50771de4f516b026",
    "train.txt": "7fac836ec29afdbda7396fe5473c4156908d60d248cae75892f5a94f08016516",
    "val.txt": "764e1d2b2bae38bde75f8edda435a7ad20d404e83b77233934844f6a7dbccd9a",
    "test.txt": "58c576ebf3af64f346cc3e2ede7eb66523ab172b45c8b42414daa9f2914047e1",
    "UNRELATED_CAPTIONS": "160c7f08433af2a24f762e936c54b276b082f88a8e8aa3a1621ef30a3758d39d",
    "sceneGraphs.zip": "59f6a3f6ac5227bac6cc615508e542dd546e309c7dbbdb666de05e42d7c51989",
    "image_data.json": "b87a94918cb2ff4d952cf1dfeca0b9cf6cd6fd204c2f8704645653be1163681a",
    "region_descriptions.json": "038382219029c9cb0d7b0308b1d45f7537cf5a47b98f493f6d0e30c8947fb15d",
}
FLICKR_REV = "68b3d6f12d1d710f96233f6bd2b6de799d6f4e5b"
URLS = {
    name: f"https://raw.githubusercontent.com/BryanPlummer/flickr30k_entities/{FLICKR_REV}/{name}"
    for name in ("train.txt", "test.txt", "val.txt", "annotations.zip", "UNRELATED_CAPTIONS")
}
URLS.update(
    {
        name: "https://visualgenome.org/files/static/data/dataset/" + name
        for name in ("image_data.json", "region_descriptions.json")
    }
)
URLS["sceneGraphs.zip"] = "https://downloads.cs.stanford.edu/nlp/data/gqa/sceneGraphs.zip"


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def check_files(root):
    for name, h in PINS.items():
        p = root / name
        require(p.is_file() and not p.is_symlink(), "missing input")
        with p.open("rb") as f:
            require(file_digest(f, "sha256").hexdigest() == h, "unregistered input " + name)


def normalized(s):
    return " ".join(unicodedata.normalize("NFKC", s).casefold().split())


def valid(box, w, h):
    return (
        all(type(a) is int for a in box) and 0 <= box[0] < box[2] <= w and 0 <= box[1] < box[3] <= h
    )


def voc(coords):
    a, b, c, d = coords
    return a - 1, b - 1, c, d


def xywh(x, y, w, h):
    return x, y, x + w, y + h


def disjoint_pair(boxes):
    # Half-open rectangles intersect pairwise iff both open projections do.
    if len(boxes) < 2:
        return False
    return max(b[0] for b in boxes) >= min(b[2] for b in boxes) or (
        max(b[1] for b in boxes) >= min(b[3] for b in boxes)
    )


@lru_cache(maxsize=8192)
def support(layout):
    w, h, x, y = layout
    return ((x + w) // 14 - (x + 13) // 14) * ((y + h) // 14 - (y + 13) // 14)


def screen(shape, annotations, phrases, blocked):
    """Filter chains only after counting every alias and ambiguous wording."""
    w, h = shape
    names = defaultdict(set)
    for key, span in phrases:
        cleaned = normalized(span)
        if cleaned:
            names[cleaned].add(key)
    unique = {next(iter(s)) for s in names.values() if len(s) == 1}
    owners = defaultdict(set)
    for key, boxes in annotations.items():
        for box in boxes:
            owners[box].add(key)
    basic = [box for box in owners if valid(box, w, h)]
    filtered = [
        boxes[0]
        for key, boxes in annotations.items()
        if key not in blocked
        and len(boxes) == 1
        and len(owners[boxes[0]]) == 1
        and key in unique
        and valid(boxes[0], w, h)
    ]
    return disjoint_pair(basic), disjoint_pair(filtered)


def count_screen(counts, photos, key, w, h, result):
    require(type(w) is int and type(h) is int and min(w, h) > 0, "bad dimensions")
    counts["screened"] += 1
    counts["disjoint_geometry"] += int(result[0])
    counts["unique_phrase_pair"] += int(result[1])
    require(not result[1] or result[0], "inconsistent filter")
    if result[1] and support(Frame(w, h).layout) >= 84:
        photos.append(Photo(key, w, h))


def totals(counts, photos):
    n = len(photos)
    # Independently reproduce PR #99 adjacency using only parity of class counts.
    sizes = Counter(Frame(p.width, p.height).layout for p in photos)
    odd = sum(v % 2 for v in sizes.values())
    exact = pair_count(photos, "layout")
    require(2 * exact + odd == n, "donor mismatch")
    return dict(
        counts,
        usable_metadata=n,
        arithmetic_blocks=n // 2,
        layout_classes=len(sizes),
        odd_photos=odd,
        geometry_blocks=exact,
        retain75_blocks=3 * exact // 4,
        after_menu_blocks=max(0, exact - 128),
        after_menu_retain75=max(0, 3 * exact // 4 - 128),
        accredited=0,
    )


def split_ids(directory):
    splits = {}
    for split in ("train", "val", "test"):
        seq = (directory / (split + ".txt")).read_text().split()
        require(len(seq) == len(set(seq)) and all(x.isdecimal() for x in seq), "invalid split")
        splits[split] = set(seq)
    require(sum(map(len, splits.values())) == len(set.union(*splits.values())), "cross split")
    return splits


def entity_record(xml, caption, expected):
    require(b"<!DOCTYPE" not in xml.upper() and b"<!ENTITY" not in xml.upper(), "invalid XML")
    r = ET.fromstring(xml)
    require(Path(r.findtext("filename", "")).stem == expected, "XML identity mismatch")
    w, h = (int(r.findtext("size/" + k)) for k in ("width", "height"))
    boxes = defaultdict(list)
    blocked = {"0"}
    for o in r.findall("object"):
        for field in o.findall("name"):
            name = field.text
            b = o.findall("bndbox")
            if not b or any(o.findtext(k, "0") == "1" for k in ("scene", "nobndbox")):
                blocked.add(name)
            for coords in b:
                boxes[name].append(
                    voc(tuple(int(coords.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")))
                )
    spans = re.findall(r"\[/EN#(\d+)/[^\s\]]+\s+([^\]]+)\]", caption)
    require({k for k, _ in spans} <= (set(boxes) | blocked), "unresolved phrase ID")
    if caption.count("[") != len(spans):
        return w, h, None
    return w, h, screen((w, h), boxes, spans, blocked)


def flickr(directory, split):
    rejected = {
        line.split()[0]
        for line in (directory / "UNRELATED_CAPTIONS").read_text().splitlines()
        if line.strip() and not line.startswith("#")
    }
    train = split["train"]
    photos = []
    stats = Counter(train=len(train), caption_excluded=len(train & rejected), malformed=0)
    with ZipFile(directory / "annotations.zip") as z:
        require(len(z.namelist()) == len(z.NameToInfo), "ambiguous archive member")
        for key in sorted(train - rejected):
            w, h, pair = entity_record(
                z.read("Annotations/" + key + ".xml"),
                z.read("Sentences/" + key + ".txt").decode(),
                key,
            )
            if pair is None:
                stats["malformed"] += 1
                continue
            count_screen(stats, photos, key, w, h, pair)
    require(
        stats["train"] == stats["screened"] + stats["caption_excluded"] + stats["malformed"],
        "missing training rows",
    )
    return totals(stats, photos)


def member(directory, file, part):
    with ZipFile(directory / file) as z:
        require(len(z.namelist()) == len(z.NameToInfo), "duplicate archive member")
        return z.read(part)


def parent_spans(raw):
    """Second, quote-aware structural scan. Never interpret nested field values."""
    quoted = False
    escape = False
    depth = 0
    start = None
    for i, char in enumerate(raw):
        if quoted:
            if escape:
                escape = False
            elif char == 92:
                escape = True
            elif char == 34:
                quoted = False
        elif char == 34:
            quoted = True
        elif char == 123:
            if depth == 0:
                start = i
            depth += 1
        elif char == 125:
            depth -= 1
            require(depth >= 0, "broken parent")
            if depth == 0:
                require(start is not None, "missing parent")
                yield start, i + 1
    require(not quoted and depth == 0, "unterminated container")


def region_projection(raw, allowed):
    """Locate parent keys in the pinned encoding, decode only approved training records."""
    begin = re.compile(rb'\{\s*"regions"\s*:\s*\[')
    finish = re.compile(rb'\]\s*,\s*"id"\s*:\s*(\d+)\s*\}')
    seen = set()
    pos = 0
    for start, last, span in zip(
        begin.finditer(raw), finish.finditer(raw), parent_spans(raw), strict=True
    ):
        require(span == (start.start(), last.end()), "parent boundary disagreement")
        require(
            start.end() <= last.start() and raw[pos : start.start()].strip() in (b"[", b","),
            "changed region container",
        )
        pos = last.end()
        key = last[1].decode()
        if key not in allowed:
            continue
        require(key not in seen, "repeated region parent")
        seen.add(key)
        entry = json.loads(raw[start.start() : pos])
        require(
            str(entry["id"]) == key and all(str(o["image_id"]) == key for o in entry["regions"]),
            "region ownership",
        )
        yield key, entry["regions"]
    require(raw[pos:].strip() == b"]", "truncated region archive")


def usable_identity(train, metadata, other_ids):
    require(set(train) == set(metadata), "incomplete identity map")
    stats = Counter(train=len(train))
    identities = Counter(o["flickr_id"] for o in metadata.values())
    keep = {}
    for key, m in metadata.items():
        flick = m.get("flickr_id")
        t = train[key]
        if m["coco_id"] is not None:
            stats["coco_link"] += 1
        elif type(flick) is not int or flick <= 0:
            stats["missing_identity"] += 1
        elif identities[flick] != 1:
            stats["repeated_identity"] += 1
        elif str(flick) in other_ids:
            stats["flickr_overlap"] += 1
        elif (t["width"], t["height"]) != (m["width"], m["height"]):
            stats["resolution_mismatch"] += 1
        else:
            keep[key] = (t["width"], t["height"])
    require(
        sum(v for k, v in stats.items() if k != "train") + len(keep) == len(train), "bad partition"
    )
    stats["identity_candidates"] = len(keep)
    return dict(stats), keep


def regions_and_graphs(directory, split):
    train = json.loads(member(directory, "sceneGraphs.zip", "train_sceneGraphs.json"))
    entries = json.loads(member(directory, "image_data.json", "image_data.json"))
    selected = [o for o in entries if str(o["image_id"]) in train]
    metadata = {str(o["image_id"]): o for o in selected}
    require(len(selected) == len(metadata), "ambiguous VG join")
    census, keep = usable_identity(train, metadata, set.union(*split.values()))
    gq, vg = Counter(), Counter()
    gphotos, vphotos = [], []
    for key, (w, h) in keep.items():
        objects = train[key]["objects"]
        boxes = {i: [xywh(o["x"], o["y"], o["w"], o["h"])] for i, o in objects.items()}
        labels = [(i, o["name"]) for i, o in objects.items()]
        count_screen(gq, gphotos, key, w, h, screen((w, h), boxes, labels, set()))
    raw = member(directory, "region_descriptions.json", "region_descriptions.json")
    for key, regions in region_projection(raw, keep):
        w, h = keep[key]
        # Region identifiers are local to this photo. Equal-coordinate records
        # do not qualify as distinct targets, including same-box aliases.
        boxes = {i: [xywh(o["x"], o["y"], o["width"], o["height"])] for i, o in enumerate(regions)}
        labels = [(i, o["phrase"]) for i, o in enumerate(regions)]
        count_screen(vg, vphotos, key, w, h, screen((w, h), boxes, labels, set()))
    require(vg["screened"] == len(keep), "missing train regions")
    # Never disclose a tiny intersection or complementary cell across the two proxies.
    census["shared_image_family"] = True
    return {
        "exclusions": census,
        "vg_phrases": totals(vg, vphotos),
        "gqa_names": totals(gq, gphotos),
    }


def audit(root, previous):
    check_files(root)
    split = split_ids(root)
    old = inventory(inputs(previous))
    output = regions_and_graphs(root, split)
    output["flickr_entities"] = flickr(root, split)
    output["recheck"] = old
    for tag in ("flickr_entities", "vg_phrases", "gqa_names"):
        s = output[tag]
        # Conditional supply scenarios only. No claim of geometric retention.
        r = old["roles"]["80"]
        rate = r["ceiling"]["intact"] / r["pre_screen_blocks"]
        photo_rate = r["pre_pilot_qualified"] / (2 * r["pre_screen_blocks"])
        s["intact_yield_expected_blocks"] = rate * s["geometry_blocks"]
        s["ideal_photo_yield_expected_blocks"] = photo_rate * s["usable_metadata"] / 2
    output["authorized"] = {"enrollment": False, "scoring": False, "training": False}
    output["input_sha256"] = PINS
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path)
    parser.add_argument("previous", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    x = audit(args.archives, args.previous)
    with args.output.open("x") as fp:
        fp.write(json.dumps(x, sort_keys=True, indent=2, allow_nan=False) + "\n")
    print("Completed public aggregate source audit. No scientific eligibility.")


if __name__ == "__main__":
    main()
