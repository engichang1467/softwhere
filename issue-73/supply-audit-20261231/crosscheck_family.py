"""Reference counter for PR 118. Separate grouping, box and identity logic. No image files."""

import collections, json, re, sys
from pathlib import Path
from tools.oi_train_frame import NOUNS
from tools.scale_frame import ADDED

root, ledger = map(Path, sys.argv[1:])
seen = set(json.loads(ledger.read_text()))
core = {}
cohorts = {}


def attr(x):
    m = re.findall(r"/(\d+)_", x["flickr_url"])
    return m[0] if m else None


def index(rows):
    return {
        x["id"]: (x["width"], x["height"], x.get("license"), attr(x), x["coco_url"].split("/")[-2])
        for x in rows
    }


def check(s):
    doc = json.loads((root / (s + ".json")).read_bytes())
    images = index(doc["images"])
    if s in ("coco", "unlabeled"):
        core.update(images)
    if s == "unlabeled":
        return
    cats = {
        v["id"]: v["name"].lower().replace("_", " ")
        for v in doc["categories"]
        if s != "paco" or v["supercategory"] == "OBJECT"
    }
    hard = {
        x["id"]: set(x.get("not_exhaustive_category_ids", []) + x.get("neg_category_ids", []))
        for x in doc["images"]
    }
    sets = collections.defaultdict(set)
    counter = collections.Counter(
        (a["image_id"], a["category_id"]) for a in doc["annotations"] if a["category_id"] in cats
    )
    pending = {}
    for row in doc["annotations"]:
        i, j = row["image_id"], row["category_id"]
        key = i, j
        if counter[key] != 2:
            continue
        sets["two"].add(i)
        if images[i] != core.get(i) or not core[i][3]:
            continue
        w, h, *_ = core[i]
        if row.get("iscrowd", False) or not w * h / 100 <= row["area"] <= w * h:
            continue
        x, y, a, b = row["bbox"]
        if x < 0 or y < 0 or x + a > w + 1e-6 or y + b > h + 1e-6 or a < w * 0.10 or b < h * 0.10:
            continue

        def good(p):
            if len(p) < 6 or len(p) % 2:
                return False
            xs, ys = p[::2], p[1::2]
            if min(p) < 0 or max(xs) > w + 1e-6 or max(ys) > h + 1e-6:
                return False
            return sum(a * (ys[(k + 1) % len(ys)] - ys[k - 1]) for k, a in enumerate(xs)) != 0

        if not row["segmentation"] or not all(map(good, row["segmentation"])):
            continue
        if key not in pending:
            pending[key] = row
            continue
        other = pending.pop(key)
        if row["id"] == other["id"] or j in hard[i]:
            continue
        sets["keep"].add(i)
        if cats[j] in NOUNS | ADDED:
            sets["exact"].add(i)
        if s == "paco":
            if all(
                r["unknown_color"] == 0
                and len(r["dom_color_ids"]) == 1
                and 0 <= r["dom_color_ids"][0] < 29
                for r in (row, other)
            ):
                sets["known"].add(i)
                family = [0] + [q for q in range(1, 9) for _ in range(3)] + [9, 10, 10, 10]
                if family[row["dom_color_ids"][0]] != family[other["dom_color_ids"][0]]:
                    sets["contrast"].add(i)
    print(s, {tag: len(v) for tag, v in sets.items()})
    cohorts[s] = sets


for s in ("unlabeled", "coco", "lvis", "paco"):
    check(s)
for tag in ("keep", "exact"):
    group = cohorts["coco"][tag] | cohorts["lvis"][tag]
    n = {core[i][3] for i in group if core[i][2] == 4} - seen
    print(tag, len(group), len({core[i][3] for i in group} - seen), len(n))
for name in ("nutb-official", "nut365"):
    doc = json.loads((root / (name + ".json")).read_bytes())
    ims = {r["id"]: r for r in doc["images"] if "id" in r}
    both = set()
    area = set()
    two = set()
    for row in doc["annotations"]:
        i = row["image_id"]
        if i not in ims:
            continue
        im = ims[i]
        if name == "nutb-official" and (
            i not in core or (im["width"], im["height"], im["license"]) != core[i][:3]
        ):
            continue
        groups = collections.defaultdict(list)
        for v in row["segments_info"]:
            if v["isthing"]:
                groups[v["category_id"]].append(v)
        for g in groups.values():
            if len(g) != 2 or len(set(r["id"] for r in g)) != 2:
                continue
            two.add(i)
            if any(r.get("iscrowd", 0) for r in g):
                continue
            both.add(i)
            if all(
                im["width"] * im["height"] * 0.01 <= (r.get("area") or 0) <= im["width"] * im["height"]
                for r in g
            ):
                area.add(i)
    print(name, len(two), len(both), len(area))
    del doc


# Identity-level second check for the training column projection. Check group count before area.
def projected():
    pools = {k: set() for k in ("raw", "matched", "area", "complete")}
    rows = 0
    with open(root / "nutb.jsonl") as stream:
        for line in stream:
            i, w, h, lic, records = json.loads(line)
            assert (w, h) == core[i][:2]
            rows += 1
            groups = collections.defaultdict(list)
            for item in records:
                if item[-1] == 1:
                    groups[item[1]].append(item)
            for z in groups.values():
                if len(z) != 2 or z[0][0] == z[1][0] or any(x[3] != 0 for x in z):
                    continue
                pools["raw"].add(i)
                if lic == core[i][2]:
                    pools["matched"].add(i)
                if min((r[2] or 0) for r in z) >= w * h / 100 and max(r[2] for r in z) <= w * h:
                    pools["area"].add(i)
                    if lic == core[i][2]:
                        pools["complete"].add(i)
    print(
        "B",
        rows,
        [
            (
                k,
                len(a),
                len({core[i][3] for i in a} - seen),
                len({core[i][3] for i in a if core[i][2] == 4} - seen),
            )
            for k, a in pools.items()
        ],
    )


projected()
