"""Issue #129. Offline structural qualification. Never enroll, retire or load pixels."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from textaware.refcoco import Frame
from tools import flickr_supply as supply
from tools import grounding_source_screen as old

DOMAIN = "sw-flickr-129-v1"


def stamp(*parts):
    payload = json.dumps([DOMAIN, *parts], ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return sha256(payload.encode()).hexdigest()


@dataclass(frozen=True)
class Photo:
    key: str
    layout: tuple
    bundle: str
    pair: tuple
    lexical: bool
    supported: bool


def original(value):
    old.require(
        isinstance(value, str) and value.isascii() and value.isdecimal() and int(value) > 0,
        "noncanonical original",
    )
    return str(int(value))


def split_edges(split):
    # Aliases within the candidate split are connected. Across splits, fail closed.
    roles, train, edges = {}, {}, []
    for role, ids in split.items():
        for key in sorted(ids):
            photo = original(key)
            old.require(roles.setdefault(photo, role) == role, "cross-role original ID")
            if role == "train" and photo in train:
                edges.append((key, train[photo]))
            if role == "train":
                train[photo] = key
    return edges


def phrases(xml, caption, size, key):
    """Reconstruct #132 eligibility, selecting by a fixed hash only after filtering."""
    spans = re.findall(r"\[/EN#(\d+)/[^\s\]]+\s+([^\]]+)\]", caption)
    verbatim = defaultdict(set)
    aliases, boxes, owners = defaultdict(set), defaultdict(list), defaultdict(set)
    blocked = {"0"}
    for entity, text in spans:
        name = old.normalized(text)
        if name:
            aliases[name].add(entity)
            verbatim[entity, name].add(text)
    old.require(b"<!DOCTYPE" not in xml.upper() and b"<!ENTITY" not in xml.upper(), "invalid XML")
    for obj in ET.fromstring(xml).findall("object"):
        for entry in obj.findall("name"):
            k = entry.text
            if not obj.findall("bndbox") or any(
                obj.findtext(t, "0") == "1" for t in ("scene", "nobndbox")
            ):
                blocked.add(k)
            for item in obj.findall("bndbox"):
                rect = old.voc(tuple(int(item.findtext(t)) for t in ("xmin", "ymin", "xmax", "ymax")))
                owners[rect].add(k)
                boxes[k].append(rect)
    targets = []
    for name, matches in aliases.items():
        if len(matches) != 1:
            continue
        entity = next(iter(matches))
        if entity in blocked or len(boxes[entity]) != 1:
            continue
        rect = boxes[entity][0]
        if len(owners[rect]) != 1 or not old.valid(rect, *size):
            continue
        words = re.findall(r"[^\W\d_]+", name)
        enough = sum(word not in supply.OMIT for word in words) >= 2
        targets.append((entity, name, rect, enough, supply.sites(rect, Frame(*size))))
    ranked = []
    for a, b in combinations(sorted(targets), 2):
        if a[0] == b[0] or not old.disjoint_pair((a[2], b[2])):
            continue
        # Select without scores, target area or linguistic outcome. The
        # sensitivities below refer to this SAME preselected pair.
        ranked.append((stamp("entities", key, a[0], b[0]), stamp("phrases", key, a[:2], b[:2]), a, b))
    old.require(bool(ranked), "pair screen drift")
    _, _, a, b = min(ranked)

    def entry(which):
        entity, phrase, rect = which[:3]
        text = min(verbatim[entity, phrase], key=lambda s: stamp("verbatim", key, entity, s))
        return entity, text, rect

    return (entry(a), entry(b)), a[3] and b[3], a[4] >= 4 and b[4] >= 4


def bundle(caption):
    """Exact normalized bundle fingerprint, independent of entity ID spelling."""
    plain = re.sub(r"\[/EN#\d+/[^\s\]]+\s+([^\]]+)\]", r"\1", caption)
    lines = sorted(old.normalized(s) for s in plain.splitlines() if s.strip())
    valid = len(lines) == 5 and "[" not in plain and "]" not in plain
    return stamp("captions", lines), len(lines), valid


def unique_components(fingerprints, blocked, extra_edges=(), *, candidates=None):
    """Conservative exclusion propagates transitively, before layout matching."""
    parent = {k: k for k in fingerprints}

    def root(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    def join(a, b):
        old.require(a in parent and b in parent, "missing component endpoint")
        x, y = sorted((root(a), root(b)))
        parent[y] = x

    seen = {}
    for k, h in fingerprints.items():
        join(k, seen.setdefault(h, k))
    for a, b in extra_edges:
        join(a, b)
    groups = defaultdict(set)
    for k in fingerprints:
        groups[root(k)].add(k)
    keep = set()
    for members in groups.values():
        eligible = members if candidates is None else members.intersection(candidates)
        if eligible and not members.intersection(blocked):
            keep.add(min(eligible, key=lambda k: stamp("representative", k)))
    return keep, sum(len(g) > 1 for g in groups.values())


def blocks(rows):
    """Generate candidate pairs deterministically within each exact frame."""
    buckets = defaultdict(list)
    old.require(len({original(p.key) for p in rows}) == len(rows), "reused endpoint")
    old.require(len({p.bundle for p in rows}) == len(rows), "uncollapsed aliases")
    for photo in rows:
        buckets[photo.layout].append(photo)
    edges, odd = [], 0
    for layout, items in sorted(buckets.items()):
        ordered = sorted(items, key=lambda r: stamp("donor", layout, r.key))
        odd += len(ordered) % 2
        for a, b in zip(ordered[::2], ordered[1::2]):
            edges.append((a, b))
    old.require(2 * len(edges) + odd == len(rows), "invalid matching")
    old.require(len({x.key for edge in edges for x in edge}) == 2 * len(edges), "invalid reuse")
    return edges, odd


def scenario(ordered, fraction):
    old.require(fraction in (0, 10, 20), "unregistered sensitivity")
    count = len(ordered) * fraction // 100
    reserved = {p.key for p in ordered[:count]}
    pool = ordered[count:]
    edges, odd = blocks(pool)
    sealed = []
    for a, b in edges:
        old.require(a.layout == b.layout and not {a.key, b.key}.intersection(reserved), "role collision")
        sealed.append((a.key, a.pair, b.key, b.pair, a.layout))
    return dict(
        reserved=count,
        remaining=len(pool),
        odd=odd,
        candidate_blocks=len(edges),
        digest=stamp("private-pairs", fraction, sealed),
        reserve_digest=stamp("excluded", sorted(reserved)),
        planning=supply.cutoff(len(edges)) if len(edges) > 200 else None,
    )


def inventory(root, history):
    for name in ("annotations.zip", "train.txt", "val.txt", "test.txt", "UNRELATED_CAPTIONS"):
        supply.pinned(root / name)
    split = old.split_ids(root)
    edges = split_edges(split)
    reject = {
        original(s.split()[0])
        for s in (root / "UNRELATED_CAPTIONS").read_text().splitlines()
        if s.strip() and not s.startswith("#")
    }
    ids, prior_counts = supply.prior_ids(root, history)
    previous = set.union(*ids.values())
    forbidden, prints, candidates = set(), {}, {}
    n_caption = Counter()
    malformed = set()
    with ZipFile(root / "annotations.zip") as z:
        old.require(len(z.namelist()) == len(z.NameToInfo), "duplicate member")
        for key in sorted(split["train"]):
            s = z.read(f"Sentences/{key}.txt").decode()
            prints[key], length, valid = bundle(s)
            n_caption[length] += 1
            if not valid:
                malformed.add(key)
                forbidden.add(key)
            if original(key) in previous or original(key) in reject:
                forbidden.add(key)
                continue
            xml = z.read(f"Annotations/{key}.xml")
            w, h, good = old.entity_record(xml, s, key)
            frame = Frame(w, h)
            if good and good[1] and old.support(frame.layout) >= 84:
                candidates[key] = Photo(key, frame.layout, prints[key], *phrases(xml, s, (w, h), key))
    capacity = sum(n // 2 for n in Counter(p.layout for p in candidates.values()).values())
    old.require(
        (len(prints), len(candidates), capacity) == (29783, 16492, 8094), "historical count drift"
    )
    keep, repeated = unique_components(prints, forbidden, edges, candidates=set(candidates))
    old.require(not keep.intersection(forbidden), "forbidden endpoint")
    old.require(len(keep) == len({original(k) for k in keep}), "unresolved duplicate")
    rows = sorted(
        (candidates[k] for k in keep.intersection(candidates)), key=lambda p: stamp("reserve", p.key)
    )
    scenarios = {str(v): scenario(rows, v) for v in (0, 10, 20)}
    lexical = [p for p in rows if p.lexical]
    supported = [p for p in lexical if p.supported]
    return dict(
        version=DOMAIN,
        metadata_revision=old.FLICKR_REV,
        train_ids=len(prints),
        caption_lines=dict(n_caption),
        indexed_source_counts=prior_counts,
        before_components=dict(photos=len(candidates), blocks=capacity),
        malformed_bundles=len(malformed),
        identity_alias_edges=len(edges),
        repeated_components=repeated,
        candidate_exclusions=len(candidates) - len(rows),
        candidates=len(rows),
        planning=scenarios,
        fixed_pair_sensitivity=dict(
            lexical=len(lexical),
            lexical_blocks=len(blocks(lexical)[0]),
            lexical_four=len(supported),
            lexical_four_blocks=len(blocks(supported)[0]),
        ),
        checked_sources=["COCO train2017", "COCO unlabeled2017", "Visual Genome", "Flickr split lists"],
        other_role_clearance=False,
        semantic_clearance=False,
        cleared_blocks=0,
        mask_audit=False,
        near_duplicate_audit=False,
        photo_access=False,
        pilot_drawn=False,
        assigned_roles=False,
        enrollment=False,
        training=False,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for field in ("metadata", "history"):
        p.add_argument("--" + field, required=True, type=Path)
    args = p.parse_args()
    print(json.dumps(inventory(args.metadata, args.history), sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
