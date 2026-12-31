"""Open Images training metadata census with the entire historical frame retired."""

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import unquote, urlsplit

from tools.oi_train_frame import LICENSE, frame
from tools.scale_frame import TYPES, metadata, select
from tools.supply_provenance import WORDS, Groups, capacity, check, need, owner, read
from tools.synthetic_panel import hash_value


def reproduce(source, history, retired):
    a, _ = frame(source)
    b = select(metadata(source), TYPES)
    first, second = read(source / "frame.json"), read(retired / "frame.json")
    need(
        a == first["rows"] and b == second["rows"] and second["previous"] == hash_value(a),
        "frame mismatch",
    )
    for path, rows, n in [(history, a, 3314), (retired, b, 5740)]:
        entry = read(path / "exclusions.json")
        need(
            entry["permanent"] == len(rows) == n and entry["frame"] == hash_value(rows),
            "retirement mismatch",
        )
    for key in ("key", "id", "author", "md"):
        need(len({r[key] for r in a + b}) == 9054, "identity collision")
    return a + b


def pair_stage(rows):
    if len(rows) != 2:
        return 0
    if len({x["MaskPath"].strip() for x in rows if x["MaskPath"].strip()}) != 2:
        return 1
    if not all(0.8 <= float(x["PredictedIoU"] or 0) <= 1 and x["Clicks"].strip() for x in rows):
        return 2
    for row in rows:
        x, y, u, v = (float(row[k]) for k in ("BoxXMin", "BoxYMin", "BoxXMax", "BoxYMax"))
        if not (0 <= x < u <= 1 and 0 <= y < v <= 1 and u - x >= 0.1 and v - y >= 0.1):
            return 3
    return 4


def labels(source):
    with (source / "names.csv").open() as f:
        names = {k: v.lower() for k, v in csv.reader(f)}
    groups = defaultdict(list)
    with (source / "train-labels.csv").open() as f:
        for r in csv.DictReader(f):
            groups[r["ImageID"], r["LabelName"]].append(r)
    result = {
        "rows": sum(map(len, groups.values())),
        "photos": len({k for k, _ in groups}),
        "categories": len({v for _, v in groups}),
        "groups": len(groups),
    }
    screens = {}
    for arm in ("frozen", "all"):
        sets = [set() for _ in range(5)]
        num = Counter()
        for (k, c), rs in groups.items():
            if arm == "frozen" and names[c] not in WORDS:
                continue
            level = pair_stage(rs)
            num[level] += 1
            for s in sets[: level + 1]:
                s.add(k)
        screens[arm] = sets[-1]
        result[arm] = dict(
            zip(("labeled", "two", "distinct", "quality", "geometry"), map(len, sets), strict=True),
            pairs=sum(v for k, v in num.items() if k),
            technical_pairs=num[4],
        )
    return result, screens


def landing(url):
    u = urlsplit(url)
    if u.hostname not in ("www.flickr.com", "flickr.com"):
        return ""
    m = re.match(r"^/photos/[^/]+/(\d+)(?:/|$)", unquote(u.path))
    return str(int(m[1])) if m else ""


def profile(r):
    return (landing(r["OriginalLandingURL"]), r["OriginalMD5"].strip(), owner(r["AuthorProfileURL"]))


def screen(meta, screens, retired, blocked, extra):
    g = Groups()

    # Connect every photo before applying eligibility. Unusable rows can bridge
    # a retired digest and a fresh-looking identifier. Never link missing keys.
    def link(key, fid, md):
        if fid:
            g.add(("key", key), ("f", fid))
        if md:
            g.add(("key", key), ("md", md))

    wanted = set().union(*screens.values())
    records = {}
    # First pass groups every known origin/digest, even outside the mask release.
    # Store digest to original edges for the full table, key nodes for the screen.
    for r in meta():
        key = r["ImageID"]
        fid = landing(r["OriginalLandingURL"])
        md = r["OriginalMD5"].strip()
        if fid and md:
            g.add(("f", fid), ("md", md))
        if key in wanted:
            need(key not in records, "duplicate source key")
            link(key, fid, md)
            records[key] = r
    bad_keys = {r["key"] for r in retired}
    bad_owners = {owner(r["author"]) for r in retired}
    need("" not in bad_owners, "unresolved old owner")
    for r in retired:
        link(r["key"], r["id"], r["md"])
    history = {g.top(("f", fid)) for fid in blocked}
    closed = {g.top(("key", key)) for key in bad_keys}
    other = {g.top((t, v)) for fid, md, _ in extra for t, v in (("f", fid), ("md", md)) if v}
    people = {a for _, _, a in extra if a}
    relevant = {g.top(("key", key)) for key in records}
    ids = defaultdict(set)
    sigs = defaultdict(set)
    owners = defaultdict(set)
    rights = defaultdict(set)
    for r in meta():
        fid, md, a = profile(r)
        if not (fid or md or r["ImageID"] in wanted):
            continue
        group = g.top(("f", fid) if fid else ("md", md) if md else ("key", r["ImageID"]))
        if group not in relevant:
            continue
        if fid:
            ids[group].add(fid)
        if md:
            sigs[group].add(md)
        if a:
            owners[group].add(a)
        rights[group].add((r["License"], r["Subset"]))

    def one(keys):
        counts = Counter(
            dict.fromkeys(
                (
                    "attributed",
                    "never_listed",
                    "unused_identity",
                    "unused_owner",
                    "consistent",
                    "missing",
                    "invalid",
                    "no_owner",
                    "bad_license",
                    "orientation",
                    "blocked",
                    "retired_identity",
                    "retired_author",
                    "conflict",
                    "extra_excluded",
                ),
                0,
            )
        )
        edges = set()
        clear = set()
        for k in keys:
            if k not in records:
                counts["missing"] += 1
                continue
            r = records[k]
            fid, md, a = profile(r)
            gk = g.top(("key", k))
            ok = bool(
                fid
                and md
                and a
                and r["Author"].strip()
                and r["License"] == LICENSE
                and r["Subset"] == "train"
                and r["Rotation"] in ("0", "0.0")
            )
            conflict = any(len(d[gk]) != 1 for d in [ids, sigs, owners, rights])
            hard = gk in closed
            prev = gk in history
            seen = a in bad_owners
            counts["no_owner"] += int(not a or not r["Author"].strip())
            counts["bad_license"] += int(r["License"] != LICENSE)
            counts["orientation"] += int(r["Rotation"] not in ("0", "0.0"))
            counts["invalid"] += int(not ok)
            counts["blocked"] += int(prev)
            counts["retired_identity"] += int(hard)
            counts["retired_author"] += int(seen)
            counts["conflict"] += int(conflict)
            if not ok:
                continue
            counts["attributed"] += 1
            if prev:
                continue
            counts["never_listed"] += 1
            if hard:
                continue
            counts["unused_identity"] += 1
            if seen:
                continue
            counts["unused_owner"] += 1
            if conflict:
                continue
            counts["consistent"] += 1
            edges.add((a, gk))
            if gk in other or a in people:
                counts["extra_excluded"] += 1
            else:
                clear.add((a, gk))
        return dict(
            counts,
            authors=len({a for a, _ in edges}),
            components=len({b for _, b in edges}),
            maximum=capacity(edges),
            after_supplement=capacity(clear),
        )

    return {key: one(keys) for key, keys in screens.items()}


def verify_exclusions(blocked, meta, work):
    """A same-size substitution must fail even when only the Open Images CLI runs."""
    from tools.supply_coco import ingest
    from tools.supply_provenance import archive, parental

    parents = {}
    ingest(archive(meta, "coco")["images"], parents, "train2017")
    parental(work, blocked, {p["photo"] for p in parents.values() if p["photo"]})


def census(source, history, retired, supplement, meta, work):
    pins = read(Path(__file__).resolve().parents[1] / "docs/research/pr111-pins.json")
    for name in ("names.csv", "train-labels.csv", "train-meta.csv"):
        check(source / name, pins[name])
    blocked = set(read(source / "exclude.json"))
    verify_exclusions(blocked, meta, work)
    old = reproduce(source, history, retired)
    diag, screens = labels(source)

    def stream():
        with (source / "train-meta.csv").open() as f:
            yield from csv.DictReader(f)

    extra = {profile(r) for r in read(supplement)} if supplement else set()
    diag.update(
        retired=len(old),
        extra_metadata=len(extra),
        retired_owners=len({owner(r["author"]) for r in old}),
    )
    for k, v in screen(stream, screens, old, blocked, extra).items():
        diag[k].update(v)
    return diag


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["source", "history", "retired"]:
        parser.add_argument(name, type=Path)
    parser.add_argument("--meta", type=Path, required=True, help="pinned COCO training registry directory")
    parser.add_argument("--work", type=Path, required=True, help="VG and Flickr30k identity inventory directory")
    parser.add_argument(
        "--supplement", type=Path, help="optional private array of prior credit fields"
    )
    print(json.dumps(census(**vars(parser.parse_args())), sort_keys=True))
