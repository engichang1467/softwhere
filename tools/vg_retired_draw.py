"""Private randomisation for an automated, permanently retired VG pilot."""

import argparse
import json
import os
from collections import Counter
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from urllib.parse import urlsplit

from textaware.refcoco import Frame
from tools import grounding_source_screen as vg
from tools.donor_feasibility import Photo, _adjacent
from tools.grounding_source_screen import require

N = 17514
SAMPLE = 400
COMMITMENT = "e71767283162f0b5c4d3fa379d6f1f7d1d8a569d667c86c984ba38508ad63595"


def canonical(v):
    return json.dumps(
        v, separators=(",", ":"), ensure_ascii=False, sort_keys=True, allow_nan=False
    ).encode()


def order(key, domain, *items):
    return sha256(key + canonical([domain, *items])).digest()


def write(path, record):
    data = canonical(record) + b"\n"
    if path.exists():
        require(
            not path.is_symlink() and path.read_bytes() == data, "refuse to redraw or overwrite"
        )
        return
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("xb") as fp:
        fp.write(data)
        fp.flush()
        os.fsync(fp.fileno())
    os.link(tmp, path)
    tmp.unlink()


def targets(regions, w, h):
    owners = Counter(vg.normalized(x["phrase"]) for x in regions)
    boxes = [vg.xywh(x["x"], x["y"], x["width"], x["height"]) for x in regions]
    counts = Counter(boxes)
    return [
        (i, b, r["phrase"])
        for i, (b, r) in enumerate(zip(boxes, regions, strict=True))
        if vg.valid(b, w, h)
        and counts[b] == 1
        and vg.normalized(r["phrase"])
        and owners[vg.normalized(r["phrase"])] == 1
    ]


def no_overlap(a, b):
    return a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1]


def choose(key, image, options):
    feasible = ((a, b) for a, b in combinations(options, 2) if no_overlap(a[1], b[1]))
    selected = min(feasible, key=lambda pair: order(key, "targets", image, pair[0][0], pair[1][0]))
    return sorted(selected, key=lambda x: order(key, "direction", image, x[0]))


def draw(key, pairs, count):
    edges = [tuple(sorted(e)) for e in pairs]
    require(
        0 < count <= len(edges) and len({x for pair in edges for x in pair}) == 2 * len(edges),
        "pilot frame reused or short",
    )
    ranks = [(order(key, "blocks", *e), e) for e in edges]
    require(len({x[0] for x in ranks}) == len(edges), "rank collision")
    return [e for _, e in sorted(ranks)[:count]]


def seal(root, key):
    vg.check_files(root)
    split = vg.split_ids(root)
    train = json.loads(vg.member(root, "sceneGraphs.zip", "train_sceneGraphs.json"))
    images = json.loads(vg.member(root, "image_data.json", "image_data.json"))
    meta = {str(x["image_id"]): x for x in images if str(x["image_id"]) in train}
    require(len(meta) == len(train) == 74942, "training map changed")
    _, keep = vg.usable_identity(train, meta, set.union(*split.values()))
    require(len(keep) == 35368, "identity drift")
    all_ids = Counter(x["flickr_id"] for x in images if x.get("flickr_id"))
    regions = vg.member(root, "region_descriptions.json", "region_descriptions.json")
    frame = []
    for image, collection in vg.region_projection(regions, keep):
        w, h = keep[image]
        cand = targets(collection, w, h)
        if vg.disjoint_pair([r[1] for r in cand]) and vg.support(Frame(w, h).layout) >= 84:
            frame.append(Photo(image, w, h))
    require(len(frame) == 35354, "target eligibility mismatch")
    edges = list(_adjacent(frame, "layout"))
    require(len(edges) == N, "pairing mismatch")
    selected = draw(key, edges, SAMPLE)
    lookup = {i for pair in selected for i in pair}
    require(len(lookup) == 2 * SAMPLE, "repeated identity")
    photos = {}
    for image, collection in vg.region_projection(regions, lookup):
        w, h = keep[image]
        m = meta[image]
        url = urlsplit(m["url"])
        require(
            url.hostname == "cs.stanford.edu"
            and url.path.startswith("/people/rak248/")
            and Path(url.path).name == image + ".jpg",
            "untrusted source",
        )
        refs = choose(key, image, targets(collection, w, h))
        photos[image] = {
            "key": image,
            "original": m["flickr_id"],
            "path": url.path,
            "width": w,
            "height": h,
            "unique_source": all_ids[m["flickr_id"]] == 1,
            "targets": [
                {"ticket": order(key, "ticket", image, j).hex(), "box": box, "text": span}
                for j, box, span in refs
            ],
        }
    require(
        set(photos) == lookup and len({p["original"] for p in photos.values()}) == 2 * SAMPLE,
        "photo collision",
    )
    blocks = []
    for left, right in selected:
        pair = [photos[left], photos[right]]
        require(len({Frame(t["width"], t["height"]).layout for t in pair}) == 1, "geometry drift")
        blocks.append(pair)
    return {
        "version": "VG108-1",
        "purpose": "retired_automated_pilot",
        "training": False,
        "release": False,
        "blocks": blocks,
    }


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("private", type=Path)
    args = parser.parse_args()
    require(
        args.private.is_dir()
        and not args.private.is_symlink()
        and not args.private.stat().st_mode & 0o077,
        "restricted directory required",
    )
    key = (args.private / "draw.key").read_bytes()
    require(len(key) == 32 and sha256(key).hexdigest() == COMMITMENT, "incorrect blinding seed")
    m = seal(args.data, key)
    photos = [p for b in m["blocks"] for p in b]
    entries = [r for p in photos for r in p["targets"]]
    require(len(entries) == len({r["ticket"] for r in entries}) == 1600, "ticket drift")
    write(args.private / "sealed.json", m)

    def identity(namespace, value):
        return sha256(canonical(["vg108-exclude", namespace, str(value)])).hexdigest()

    write(
        args.private / "retire.json",
        {
            "deny": ["training", "confirmation", "80", "76", "transfer"],
            "version": "VG108-1",
            "vg": sorted(identity("vg", p["key"]) for p in photos),
            "flickr": sorted(identity("flickr", p["original"]) for p in photos),
        },
    )
    write(
        args.private / "describe.json",
        {
            "photos": len(photos),
            "blocks": len(m["blocks"]),
            "expressions": len(entries),
            "identity_flags": sum(not p["unique_source"] for p in photos),
            "repeated_phrases": sum(
                bool(
                    {vg.normalized(t["text"]) for t in a["targets"]}
                    & {vg.normalized(t["text"]) for t in b["targets"]}
                )
                for a, b in m["blocks"]
            ),
            "small": sum((x[2] - x[0]) * (x[3] - x[1]) < 9216 for x in (t["box"] for t in entries)),
            "one_word": sum(len(t["text"].split()) == 1 for t in entries),
            "no_letters": sum(not any(c.isalpha() for c in t["text"]) for t in entries),
            "deictic": sum(
                bool(
                    set(vg.normalized(t["text"]).split())
                    & {
                        "this",
                        "that",
                        "these",
                        "those",
                        "here",
                        "there",
                        "he",
                        "she",
                        "it",
                        "them",
                        "they",
                    }
                )
                for t in entries
            ),
        },
    )
    print("Sealed", len(photos), "training photos and", len(entries), "expressions")


if __name__ == "__main__":
    main()
