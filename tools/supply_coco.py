"""Training annotations only. An area or color proxy cannot qualify a photo."""

import argparse
import json
import re
from collections import Counter, defaultdict
from math import isfinite
from pathlib import Path
from urllib.parse import urlsplit

from tools.supply_provenance import (
    PINS,
    WORDS,
    archive,
    check,
    need,
    nonfinite,
    original,
    parental,
    planning,
    read,
)


def split(row):
    u = urlsplit(row["coco_url"])
    if u.hostname != "images.cocodataset.org":
        return "unknown"
    match = re.fullmatch(r"/(train2017|unlabeled2017)/(\d+)\.jpg", u.path)
    if match and row["id"] == int(match[2]):
        return match[1]
    return "unknown"


def registered(row, parents):
    p = parents.get(row["id"])
    return bool(
        p
        and p["split"] == split(row)
        and p["registry"] == (row["width"], row["height"], row["license"])
        and p["photo"]
        and original(row.get("flickr_url", "")) == p["photo"]
    )


def ingest(rows, parents, source):
    for r in rows:
        k = r["id"]
        need(
            split(r) == source and k not in parents and r["width"] > 0 and r["height"] > 0,
            "parent registry",
        )
        parents[k] = {
            "split": source,
            "registry": (r["width"], r["height"], r["license"]),
            "photo": original(r["flickr_url"]),
        }


def valid_area(a, w, h):
    if type(a) not in {int, float} or not isfinite(a):
        return False
    # Form the integer pixel count first. For example 0.01 * 448 * 400
    # rounds above 1792 and would reject a mask exactly at the boundary.
    pixels = w * h
    return pixels / 100 <= a <= pixels


def polygon(r, w, h):
    if r.get("iscrowd", 0) != 0 or not valid_area(r.get("area"), w, h):
        return False
    box = r.get("bbox")
    if not box or len(box) != 4 or not all(isfinite(t) for t in box):
        return False
    x, y, dx, dy = box
    if not (
        x >= 0
        and y >= 0
        and dx >= 0.1 * w
        and dy >= 0.1 * h
        and x + dx <= w + 1e-6
        and y + dy <= h + 1e-6
    ):
        return False
    p = r.get("segmentation")
    if not p or not isinstance(p, list):
        return False
    for z in p:
        if not isinstance(z, list) or len(z) < 6 or len(z) % 2:
            return False
        if not all(isfinite(t) and 0 <= t <= (h if i % 2 else w) + 1e-6 for i, t in enumerate(z)):
            return False
        if (
            sum(
                z[i] * z[(i + 3) % len(z)] - z[i + 1] * z[(i + 2) % len(z)]
                for i in range(0, len(z), 2)
            )
            == 0
        ):
            return False
    return True


def single(r, colors):
    c = r.get("dom_color_ids")
    if r.get("unknown_color") != 0 or not c or len(c) != 1:
        return None
    return colors.get(c[0])


def summary(kept, parents, blocked):
    valid = {k for k in kept if parents[k]["photo"]}
    distinct = {parents[k]["photo"] for k in valid}
    fresh = {k for k in valid if parents[k]["photo"] not in blocked}
    licensed = {k for k in valid if parents[k]["registry"][2] == 4}
    return {
        "canonical": len(kept),
        "originals": len(distinct),
        "listed": len(distinct & blocked),
        "train": sum(parents[k]["split"] == "train2017" for k in kept),
        "unlabeled": sum(parents[k]["split"] == "unlabeled2017" for k in kept),
        "attribution": len(licensed),
        "unlisted": len(distinct - blocked),
        "unlisted_attribution": len({parents[k]["photo"] for k in fresh & licensed}),
        "author_attested": 0,
    }


def instance(doc, name, parents, blocked):
    paco = name == "paco"
    images = {img["id"]: img for img in doc["images"]}
    need(len(images) == len(doc["images"]), "duplicate photo")
    good = {k for k, i in images.items() if registered(i, parents)}
    vocab = {
        v["id"]: v["name"].lower().replace("_", " ")
        for v in doc["categories"]
        if not paco or v["supercategory"] == "OBJECT"
    }
    colors = {
        v["id"]: re.sub("^(dark|light)_", "", v["name"])
        for v in doc.get("attributes", [])
        if 0 <= v["id"] < 29
    }
    if paco:
        need(len(colors) == 29, "PACO palette")
    groups = defaultdict(list)
    for a in doc["annotations"]:
        if a["category_id"] in vocab:
            need(a["image_id"] in images, "orphan annotation")
            groups[a["image_id"], a["category_id"]].append(a)
    stats = Counter()
    sets = defaultdict(set)
    for (k, c), rs in groups.items():
        if len(rs) != 2:
            continue
        if paco:
            stats[
                "reported_"
                + str(sum(r["unknown_color"] == 0 and len(r["dom_color_ids"]) == 1 for r in rs))
            ] += 1
        stats["pairs"] += 1
        sets["two"].add(k)
        img = images[k]
        if k not in good:
            continue
        sets["parent_two"].add(k)
        if rs[0]["id"] == rs[1]["id"] or not all(polygon(z, img["width"], img["height"]) for z in rs):
            continue
        sets["geometry"].add(k)
        if paco:
            a, b = (single(z, colors) for z in rs)
            if a and b:
                sets["reported_both"].add(k)
                if a != b:
                    sets["reported_diff"].add(k)
        if c in img.get("not_exhaustive_category_ids", []) or c in img.get("neg_category_ids", []):
            continue
        stats["technical_pairs"] += 1
        sets["technical"].add(k)
        exact = vocab[c] in WORDS
        if exact:
            sets["frozen"].add(k)
        if paco:
            x, y = (single(r, colors) for r in rs)
            if x and y:
                sets["both_known"].add(k)
                if x != y:
                    sets["different"].add(k)
                    if exact:
                        sets["different_frozen"].add(k)
    diag = {
        "photos": len(images),
        "rows": len(doc["annotations"]),
        "objects": sum(map(len, groups.values())),
        "groups": len(groups),
        "parent": len(good),
        "absent": len(set(images) - parents.keys()),
        "conflicting": len(images) - len(good) - len(set(images) - parents.keys()),
        "pairs": stats["pairs"],
        "two": len(sets["two"]),
        "parent_two": len(sets["parent_two"]),
        "geometry": len(sets["geometry"]),
        "technical_pairs": stats["technical_pairs"],
        "technical": len(sets["technical"]),
        "frozen": len(sets["frozen"]),
        "all_summary": summary(sets["technical"], parents, blocked),
        "frozen_summary": summary(sets["frozen"], parents, blocked),
    }
    if paco:
        diag["pair_color_counts"] = [stats["reported_" + str(i)] for i in range(3)]
        for key in ["reported_both", "reported_diff", "both_known", "different", "different_frozen"]:
            diag[key] = len(sets[key])
    return diag, {"images": good, "technical": sets["technical"], "frozen": sets["frozen"]}


def pan_screen(rows, cats, parents, blocked, foreign=False):
    seen = set()
    keysets = defaultdict(set)
    n = Counter()
    for k, w, h, lic, segments in rows:
        need(w > 0 and h > 0 and k not in seen, "duplicate or invalid panoptic row")
        seen.add(k)
        if not foreign:
            if k not in parents:
                n["missing_parent"] += 1
                continue
            if (w, h) != parents[k]["registry"][:2]:
                n["mismatch"] += 1
                continue
            if lic != parents[k]["registry"][2]:
                n["license_conflict"] += 1
                continue
        keysets["images"].add(k)
        gs = defaultdict(list)
        for s in segments:
            _sid, c, a, crowd, thing = s
            n["segments"] += 1
            if thing == 1:
                n["things"] += 1
                n["missing_area"] += int(a is None)
                n["missing_crowd"] += int(crowd is None)
                gs[c].append(s)
        for c, v in gs.items():
            if len(v) != 2 or v[0][0] == v[1][0]:
                continue
            n["pairs"] += 1
            keysets["two"].add(k)
            if any(s[3] != 0 for s in v) and not (foreign and all(s[3] is None for s in v)):
                continue
            keysets["proxy"].add(k)
            if cats.get(c) in WORDS:
                keysets["proxy_frozen"].add(k)
            if not all(valid_area(z[2], w, h) for z in v):
                continue
            keysets["area"].add(k)
            if cats.get(c) in WORDS:
                keysets["area_frozen"].add(k)
            if all(z[3] == 0 for z in v):
                keysets["technical"].add(k)
    out = {"photos": len(seen)}
    for name in (
        "segments",
        "things",
        "missing_area",
        "missing_crowd",
        "pairs",
        "missing_parent",
        "mismatch",
        "license_conflict",
    ):
        out[name] = n[name]
    for name in ("images", "two", "proxy", "proxy_frozen", "area", "area_frozen", "technical"):
        out[name] = len(keysets[name])
    if not foreign:
        out["proxy_summary"] = summary(keysets["proxy"], parents, blocked)
        out["area_summary"] = summary(keysets["area"], parents, blocked)
    return out, keysets


def large_rows(doc):
    # A filename's numeric suffix does not recover a missing upstream identity.
    images = {i["id"]: i for i in doc["images"] if "id" in i}
    need(len(images) == sum("id" in i for i in doc["images"]), "duplicate object register")
    for z in doc["annotations"]:
        im = images.get(z["image_id"])
        if not im:
            continue
        need(
            im["object365_file_name"] and im["object365_file_name"] == z.get("object365_file_name"),
            "source alias",
        )
        yield (
            im["id"],
            im["width"],
            im["height"],
            None,
            [
                (s["id"], s["category_id"], s.get("area"), s.get("iscrowd"), s["isthing"])
                for s in z["segments_info"]
            ],
        )


def incomplete(doc):
    seen = {row["id"] for row in doc["images"] if "id" in row}
    unmatched = 0
    proxy = 0
    need(
        len({z["image_id"] for z in doc["annotations"]}) == len(doc["annotations"]),
        "duplicate annotation key",
    )
    for a in doc["annotations"]:
        if a["image_id"] in seen:
            continue
        unmatched += 1
        g = defaultdict(list)
        for t in a["segments_info"]:
            if t["isthing"]:
                g[t["category_id"]].append(t)
        proxy += any(
            len(z) == 2 and len({t["id"] for t in z}) == 2 and all(t.get("iscrowd") == 0 for t in z)
            for z in g.values()
        )
    return {
        "annotation_rows": len(doc["annotations"]),
        "unmatched": unmatched,
        "unmatched_proxy": proxy,
        "image_rows": len(doc["images"]),
        "missing_ids": len(doc["images"]) - len(seen),
    }


def census(root, work, exclude):
    blocked = set(read(exclude))
    parents = {}
    d = {"planning": planning()}
    sets = {}
    for name in ["coco", "unlabeled", "lvis", "paco"]:
        obj = archive(root, name)
        if name != "paco":
            need(
                any(z["id"] == 4 and z["url"].endswith("/by/2.0/") for z in obj["licenses"]),
                "license mapping",
            )
        if name in {"coco", "unlabeled"}:
            ingest(obj["images"], parents, "unlabeled2017" if name == "unlabeled" else "train2017")
        if name == "coco":
            train = {r["photo"] for r in parents.values() if r["photo"]}
            d["history"] = parental(work, blocked, train)
        if name == "unlabeled":
            d["registry"] = {
                "unlabeled": len(obj["images"]),
                "total": len(parents),
                "missing": sum(not v["photo"] for v in parents.values()),
                "originals": len({v["photo"] for v in parents.values() if v["photo"]}),
            }
        else:
            d[name], sets[name] = instance(obj, name, parents, blocked)
        del obj
    coco, lvis, paco = sets["coco"], sets["lvis"], sets["paco"]
    d["overlap"] = {
        kind: dict(
            intersection=len(coco[kind] & lvis[kind]),
            paco_in_lvis=len(paco[kind] & lvis["images"]),
            **summary(coco[kind] | lvis[kind], parents, blocked),
        )
        for kind in ("images", "technical", "frozen")
    }
    large = archive(root, "nut365")
    cats = {c["id"]: c["name"].lower().replace("_", " ") for c in large["categories"] if c["isthing"]}
    d["nut365"], _ = pan_screen(large_rows(large), cats, parents, blocked, True)
    d["nut365"]["file_names"] = len(
        {p.get("object365_file_name", p.get("object365_name")) for p in large["images"]}
    )
    d["nut365"].update(incomplete(large))
    del large
    path = root / "nutb.jsonl"
    check(path, PINS[path.name])
    with path.open() as stream:
        d["nutb"], s = pan_screen(
            (json.loads(line, parse_constant=nonfinite) for line in stream), cats, parents, blocked
        )

    # Sensitivity only. Preserve the original registry's license codes in the
    # upper bound, ignoring derivative mismatches. This never grants clearance.
    def loose():
        with path.open() as stream:
            for line in stream:
                k, w, h, _, segs = json.loads(line, parse_constant=nonfinite)
                yield k, w, h, parents[k]["registry"][2] if k in parents else None, segs

    d["nutb_upper"], _ = pan_screen(loose(), cats, parents, blocked)
    united = coco["technical"] | lvis["technical"]
    d["nutb"].update(
        shared=len(s["proxy"] & united), union_proxy=summary(s["proxy"] | united, parents, blocked)
    )
    official = archive(root, "nutb-official")
    parents_b = {i["id"]: i for i in official["images"]}
    need(len(parents_b) == len(official["images"]), "training register")
    okkeys = {z["image_id"] for z in official["annotations"]}
    need(len(okkeys) == len(official["annotations"]), "duplicate labels")

    def other():
        for z in official["annotations"]:
            if z["image_id"] not in parents_b:
                continue
            i = parents_b[z["image_id"]]
            yield (
                i["id"],
                i["width"],
                i["height"],
                i["license"],
                [
                    (v["id"], v["category_id"], v.get("area"), v["iscrowd"], v["isthing"])
                    for v in z["segments_info"]
                ],
            )

    stats, osets = pan_screen(other(), cats, parents, blocked)
    d["comparison"] = {
        "official": stats,
        "registry": len(parents_b),
        "annotation_only": len(okkeys - parents_b.keys()),
        "image_only": len(parents_b.keys() - okkeys),
        "exact_parent": sum(registered(i, parents) for i in parents_b.values()),
        "missing_flickr": sum("flickr_url" not in i for i in parents_b.values()),
        "difference": len(osets["proxy"] ^ s["proxy"]),
        "exact_keys": len(osets["images"] & s["images"]),
    }
    return d


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "work", "exclude"):
        parser.add_argument(k, type=Path)
    print(json.dumps(census(**vars(parser.parse_args())), sort_keys=True))
