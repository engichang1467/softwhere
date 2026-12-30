"""Construct the owner-authorized, variance-only development draw. Never a gate release."""

from __future__ import annotations

import argparse
from hashlib import sha256
from itertools import chain
import json
import os
from pathlib import Path
import unicodedata

from textaware.refcoco import Frame
from textaware.refcoco_menu import check_pair
from tools import refclef_capacity as prior
from tools.donor_feasibility import Photo, _adjacent, support
from tools.refclef_capacity import require
from tools.refclef_power import read_capacity

PROTOCOL = "softwhere/refclef/variance/v1/42"
DECISION = 8229281196
BLOCKS = 200


def canonical(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)+"\n").encode()


def commit(value):
    return sha256(canonical(value)).hexdigest()


def draw(photos, count, expected_pairs):
    """Input is limited to eligible primary singletons, without wording or outcomes."""
    edges = [tuple(sorted(pair)) for pair in _adjacent(photos, "layout")]
    require(len(edges) == expected_pairs and 0 < count <= len(edges), "cohort size drift")
    def order(edge):
        return sha256("|".join((PROTOCOL, *edge)).encode()).digest(), edge
    return sorted(edges, key=order)[:count]


def eligible_singles(primary, donors, passes):
    bins = prior.census(passes, donors, [])
    singles = [Photo(row["group_id"], *row["size"]) for i, row in enumerate(primary)
               if passes[i] == 2 and passes[donors[i]] < 2]
    return singles, bins["block_bins"][2]


def disjoint(pairs, allowed, protected):
    ids = list(chain.from_iterable(pairs))
    require(all(len(pair) == 2 for pair in pairs) and len(ids) == len(set(ids))
            and set(ids) <= set(allowed) and not set(ids).intersection(protected),
            "invalid endpoint or overlap")


def validate_geometry(a, b):
    require(a["group_id"] != b["group_id"] and a["image_id"] != b["image_id"]
            and a["sha256"] != b["sha256"] and a["rgb_sha256"] != b["rgb_sha256"],
            "duplicate donor")
    x, y = Frame(*a["size"]), Frame(*b["size"])
    require(x.layout == y.layout and support(*a["size"]) == support(*b["size"]),
            "unequal letterbox or site set")
    for row, frame in ((a, x), (b, y)):
        check_pair(frame, row["expressions"])


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def enroll(reservations, review, receipt, summary, capacity):
    rosters, order = prior.load_rosters(reservations)
    rows, hits = prior.replay(review, receipt, summary)
    require([r["ticket"] for r in rows] == order and
            prior.public_counts(prior.join(rows, hits, rosters)) == read_capacity(capacity),
            "source reconciliation failed")
    by_ticket = {r["ticket"]: (r, k) for r, k in zip(rows, hits, strict=True)}
    primary, donors, _ = rosters["80"]
    status = [by_ticket[prior.key("ticket", r["group_id"])][1] for r in primary]
    pool, intact = eligible_singles(primary, donors, status)
    require(len(pool) == 813 and intact == 329, "wrong donor provenance")
    pairs = draw(pool, BLOCKS, 405)
    allowed = {item.group for item in pool}
    protected = {row["group_id"] for rows, _, _ in rosters.values() for row in rows} - allowed
    disjoint(pairs, allowed, protected)
    roster = {r["group_id"]:r for r in primary}
    result, conflicts = [], 0
    for pair in pairs:
        block = []
        for gid in pair:
            row = roster[gid]
            sealed, count = by_ticket[prior.key("ticket", gid)]
            require(count == 2 and prior.matches(row, sealed), "expression or image mismatch")
            block.append({**row, **{k: sealed[k] for k in ("rgb_sha256", "offset", "length")}})
        validate_geometry(*block)
        a, b = ({normalize(ref["text"]) for ref in r["expressions"]} for r in block)
        conflicts += bool(a & b)
        result.append(block)
    flat = list(chain.from_iterable(result))
    for field in ("group_id", "image_id", "sha256", "rgb_sha256"):
        require(len({r[field] for r in flat}) == 2 * BLOCKS, "repeated identity")
    # The machine audit verified every original foreground mask against its
    # box and native pixels. Do not send masks or machine judgments to a reader.
    exclusion = dict(schema=PROTOCOL, decision=DECISION, forbid=["fit", "confirmation",
                     "gate80", "gate76", "transfer"], groups=sorted(chain.from_iterable(pairs)))
    manifest = dict(schema=PROTOCOL, decision=DECISION, purpose="variance_only",
                    scientific_release=False, training=False, role="80-primary-singletons",
                    exclusions=commit(exclusion), review_head=json.loads(
                        receipt.read_text().splitlines()[-1])["journal_head"], blocks=result)
    census = dict(photos=len(flat), blocks=len(pairs), distinct_endpoints=2*BLOCKS,
                  intact_preserved=intact, singleton_pool=len(pool), candidate_blocks=405,
                  equal_geometry=len(result), exact_wording_overlap=conflicts,
                  confirmation_exclusions=len(exclusion["groups"]))
    return manifest, exclusion, census


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reservations", "review", "receipt", "summary", "capacity", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    inputs = vars(parser.parse_args())
    out = inputs.pop("output")
    manifest, exclusion, stats = enroll(**inputs)
    out.mkdir(mode=0o700)
    for name, data in (("cohort", manifest), ("exclusions", exclusion), ("checks", stats)):
        with (out / (name+".json")).open("xb") as handle:
            handle.write(canonical(data))
            handle.flush()
            os.fsync(handle.fileno())
    print("Validated pilot-only cohort and exclusions. No inference.")


if __name__ == "__main__":
    main()
