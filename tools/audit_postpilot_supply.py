"""Reconcile existing machine screening, role commitments and permanent exclusions.

No JPEG or image bank is opened. Only the original assignment metadata, mask
membership, a sealed journal and the pinned planning aggregates are required.
The output never includes endpoints, expression text, pairings or permissions.
"""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import sqlite3
from types import SimpleNamespace

from textaware.machine_review import Review, identity
from textaware.review_provider import _digest, _unique
from textaware.review_transport_loss import TransportBook
from tools import refclef_capacity as previous
from tools import refclef_joint_design as design
from tools import refclef_variance_cohort as pilot
from tools.donor_feasibility import Photo, pair_count
from tools.refclef_capacity import require

TARGET = {"80": 1600, "76": 128}


def read_decisions(review, journal_head):
    """Reconcile metadata and verified mask points without requesting any new judgment."""
    folder = review / "data"
    pin = (folder / "expected.sha").read_text().strip()
    blob = previous.pinned(folder / "panel.json.gz", pin)
    catalog = json.loads(gzip.decompress(blob), object_pairs_hook=_unique)
    require(catalog["schema"] == "blind-review-web-v1", "different metadata")
    rows = catalog["rows"]
    ids = tuple(_digest([r["ticket"], i]) for r in rows for i in (0, 1))
    require(len(rows) == 3888 and len(set(ids)) == 7776, "unexpected assignment")
    panel = SimpleNamespace(pin=pin, rows=rows, ids=ids)
    path = review / "machine" / "machine.sqlite"
    require(path.is_file() and not path.is_symlink(), "invalid journal")
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        db.execute("PRAGMA query_only=ON")
        book = TransportBook(db, identity(panel))
        require(book.done and not book.pending and book.chain == journal_head,
                "journal is incomplete or changed")
        signed = Review(panel, book)
        hits = [all(verdict[-1] for verdict in record.values()) for record in signed.decisions()]
        passes = [int(a)+int(b) for a, b in zip(hits[::2], hits[1::2], strict=True)]
        require(Counter(passes) == {0: 425, 1: 1670, 2: 1793}, "changed decisions")
        return rows, passes
    finally:
        db.close()


def role_counts(photos, donor, passes, excluded):
    """A reconstruction retains every intact block. Only eligible singles can be rematched."""
    original = previous.census(passes, donor, [])
    groups = [photo.group for photo in photos]
    require(len(groups) == len(donor) == len(set(groups)), "photograph identity mismatch")
    require(excluded <= set(groups), "retirement outside role")
    retired_edges = set()
    singles = []
    for i, photo in enumerate(photos):
        if photo.group in excluded:
            require(passes[i] == 2 and passes[donor[i]] < 2, "not an eligible singleton")
            retired_edges.add(min(i, donor[i]))
        elif passes[i] == 2 and passes[donor[i]] < 2:
            singles.append(photo)
    require(len(retired_edges) == len(excluded), "repeated retired link")
    intact = original["block_bins"][2]
    remaining = original["photo_bins"][2] - len(excluded)
    require(remaining == intact*2 + len(singles), "double counting")
    matches = pair_count(singles, "layout")
    # Independent cardinality check. Members of distinct rounded layouts cannot pair.
    histogram = Counter(p.geometry("layout") for p in singles)
    require(matches == sum(n//2 for n in histogram.values()), "geometry matching mismatch")
    return dict(photos=remaining, intact=intact, exact=intact+matches,
                arithmetic=remaining//2, unmatched=len(singles)-2*matches,
                fixed_links_perfect_screen=len(groups)//2-len(retired_edges))


def certificate(roles, protected):
    require(set(roles) == set(previous.ROLES), "roles missing or pooled")
    reports = {}
    for gate, need in TARGET.items():
        primary, reserve = roles[gate], roles[gate+"-alternates"]
        for x in (primary, reserve):
            require(0 <= x["intact"] <= x["exact"] <= x["arithmetic"] == x["photos"]//2
                    and x["photos"] == x["unmatched"] + 2*x["exact"], "impossible role counts")
        # The ceiling is a sensitivity. No reserve is actually reassigned.
        upper = {name: primary[name] + reserve[name] for name in primary}
        reports[gate] = dict(target=need, primary=primary, with_reserves=upper,
                             gaps={k: max(0, need-upper[k])
                                   for k in ("intact", "exact", "arithmetic", "fixed_links_perfect_screen")})
    photos = sum(x["photos"] for x in roles.values())
    return dict(schema="post-pilot-supply-v1", gates=reports, screened_remaining=photos,
                protected_unopened=protected, required_photos=2*sum(TARGET.values()),
                minimum_photo_deficit=max(0, 2*sum(TARGET.values())-photos),
                within_role_block_gap=sum(r["gaps"]["arithmetic"] for r in reports.values()),
                exact_layout_block_gap=sum(r["gaps"]["exact"] for r in reports.values()),
                independent_release=False, training=False, scoring=False, enrolled=0)


def pilot_evidence(roster, evidence, evidence_sha256):
    """The digest must come from the earlier run record, outside the restore tree."""
    pins = json.loads(previous.pinned(evidence, evidence_sha256), object_pairs_hook=_unique)
    require(set(pins) == {"cohort", "checks", "exclusions"}, "wrong pilot files")
    docs = {key: json.loads(previous.pinned(roster / (key+".json"), pin),
                            object_pairs_hook=_unique) for key, pin in pins.items()}
    require(docs["cohort"]["exclusions"] == pins["exclusions"]
            and docs["checks"]["confirmation_exclusions"] == 400
            and docs["checks"]["blocks"] == 200, "inconsistent pilot commitments")
    return docs["cohort"], docs["exclusions"]


def run(sources, reservations, review, roster, evidence, evidence_sha256):
    pinned = design.inputs(sources)
    prev = design.inventory(pinned)
    original, slots = previous.load_rosters(reservations)
    recorded, retire = pilot_evidence(roster, evidence, evidence_sha256)
    require(recorded["decision"] == retire["decision"] == pilot.DECISION
            and recorded["schema"] == retire["schema"] == pilot.PROTOCOL
            and recorded["role"] == "80-primary-singletons"
            and recorded["purpose"] == "variance_only" and recorded["training"] is False
            and recorded["scientific_release"] is False
            and retire["forbid"] == ["fit", "confirmation", "gate80", "gate76", "transfer"],
            "different exclusion scope")
    rows, hits = read_decisions(review, recorded["review_head"])
    require([r["ticket"] for r in rows] == slots
            and previous.public_counts(previous.join(rows, hits, original)) == pinned["capacity"],
            "role or decision drift")
    require(len({r["rgb_sha256"] for r in rows}) == len(rows), "repeated decoded identity")
    by_slot = dict(zip(slots, hits, strict=True))
    roles = {}
    for role, (items, donor, _) in original.items():
        passes = [by_slot.pop(previous.key("ticket", r["group_id"])) for r in items]
        photos = [Photo(r["group_id"], *r["size"]) for r in items]
        excluded = set()
        if role == "80":
            available, intact = pilot.eligible_singles(items, donor, passes)
            edges = pilot.draw(available, pilot.BLOCKS, pinned["cohort"]["exact_candidate_blocks"])
            saved = [tuple(r["group_id"] for r in pair) for pair in recorded["blocks"]]
            excluded = {endpoint for pair in edges for endpoint in pair}
            require(len(excluded) == prev["clef"]["retired"] == 400 and edges == saved
                    and sorted(excluded) == retire["groups"]
                    and intact == pinned["cohort"]["intact_blocks_untouched"], "changed pilot draw")
        roles[role] = role_counts(photos, donor, passes, excluded)
    require(not by_slot, "leftover tickets")
    result = certificate(roles, prev["clef"]["protected"])
    for gate, row in result["gates"].items():
        for name, source in (("primary", "primary"), ("with_reserves", "ceiling")):
            require(all(row[name][k] == v for k, v in prev["roles"][gate][source].items()),
                    "aggregate cross-check failed")
    result.update(verified_sources=len(pinned), retired=prev["clef"]["retired"],
                  refcoco_plus_fresh=prev["plus"]["fresh"], reviewed=len(rows))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for key in ("sources", "reservations", "review", "roster", "evidence"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--evidence-sha256", required=True)
    print(json.dumps(run(**vars(parser.parse_args(argv))), sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
