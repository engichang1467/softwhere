"""Offline capacity, never panel release. Public outputs contain only counts."""

from __future__ import annotations

import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import sqlite3

from textaware.machine_review import Review, identity
from textaware.review_panel import Panel
from textaware.review_transport_loss import TransportBook
from tools.audit_machine_review import audit


ALLOCATION = "b72d1e8632b2b0f22f53cbaa0e4182ed09d7f3df017dfedddeae3a1a5475a293"
GEOMETRY = "35b3a1d71f1963ac2bec1560bd26521ffd5d726838678ab322e87198bb1045f7"
SALT = "softwhere/refclef/73/v1/42"
ROLES = {"80": 3200, "76": 256, "80-alternates": 400, "76-alternates": 32}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def pinned(path, expected):
    require(path.is_file() and not path.is_symlink(), "missing or linked input")
    data = path.read_bytes()
    require(sha256(data).hexdigest() == expected, "pinned input changed")
    return data


def key(domain, group):
    return sha256(f"{SALT}|{domain}|{group}".encode()).hexdigest()


def matches(reserved, row):
    """The canonical text, box, side order and image identity must all agree."""
    target = [{"text": ref["text"], "box": ref["box"]} for ref in reserved["expressions"]]
    return (key("ticket", reserved["group_id"]) == row["ticket"]
            and reserved["sha256"] == row["sha256"] and reserved["size"] == row["size"]
            and len(target) == 2 and target == row["expressions"])


def census(passes, donor, unequal):
    """Use the fixed reciprocal map. A singleton never becomes a new donor."""
    n = len(passes)
    require(n > 0 and n % 2 == 0 and len(donor) == n, "incomplete roster")
    require(all(type(v) is int and 0 <= v <= 2 for v in passes), "invalid pass count")
    require(all(type(j) is int and 0 <= j < n and j != i and donor[j] == i
                for i, j in enumerate(donor)), "non-reciprocal donors")
    edges = [(i, j) for i, j in enumerate(donor) if i < j]
    require(len(set(unequal)) == len(unequal) and set(unequal) <= set(edges), "unknown block")
    sizes = {edge: sum(passes[i] == 2 for i in edge) for edge in edges}
    def hist(values):
        counts = Counter(values)
        return [counts[i] for i in range(3)]
    photos = hist(passes)
    groups = hist(sizes.values())
    sensitivity = hist(v for edge, v in sizes.items() if edge not in unequal)
    require(photos[2] == groups[1] + 2 * groups[2], "lost singleton")
    return dict(photos=n, expressions_pass=sum(passes), photo_bins=photos,
                blocks=len(edges), block_bins=groups, equal_block_bins=sensitivity)


def original_pairs(rows):
    order = sorted(range(len(rows)), key=lambda i: (
        Fraction(*rows[i]["size"]), key("donor", rows[i]["group_id"])))
    require(len(order) % 2 == 0, "odd roster")
    result = [None] * len(rows)
    for a, b in zip(order[::2], order[1::2], strict=True):
        result[a], result[b] = b, a
    return result


def join(panel_rows, qualified, rosters):
    """Reconstruct the immutable roster by ticket, never by sorting survivors."""
    require(len(panel_rows) == len(qualified), "wrong decision count")
    index = {r["ticket"]: (r, count) for r, count in zip(panel_rows, qualified, strict=True)}
    require(len(index) == len(panel_rows), "duplicate ticket")
    seen = {k: set() for k in ("group_id", "image_id", "sha256")}
    result, ordered = {}, []
    for role, (rows, donor, mismatch) in rosters.items():
        require(original_pairs(rows) == donor, "pairing drift")
        values, small, both_small = [], 0, 0
        for row in rows:
            for field, ids in seen.items():
                require(row[field] not in ids, "repeated roster identity")
                ids.add(row[field])
            group = row["group_id"]
            ordered.append((key("allocation", group), group))
            entry = index.pop(key("ticket", group), None)
            require(entry is not None and matches(row, entry[0]), "target or membership drift")
            values.append(entry[1])
            areas = [(x1-x0)*(y1-y0) for x0, y0, x1, y1
                     in (e["box"] for e in row["expressions"])]
            if entry[1] == 2:
                small += sum(area < 9216 for area in areas)
                both_small += int(max(areas) < 9216)
        result[role] = census(values, donor, mismatch)
        result[role].update(small_targets_on_qualified=small, both_small_on_qualified=both_small)
    require(not index and ordered == sorted(ordered), "extra rows or allocation order drift")
    return result


def public_counts(rosters):
    """Remove small subgroups that could identify outcomes by subtraction."""
    result = {}
    for role, row in rosters.items():
        keep = ("photos", "expressions_pass", "photo_bins", "blocks", "block_bins")
        public = {key: row[key] for key in keep}
        if role in ("76", "80"):
            public["intact_equal_letterbox"] = row["equal_block_bins"][2]
            public["small_targets_on_qualified"] = row["small_targets_on_qualified"]
        result[role] = public
    return dict(panels=result, scoring_cleared=False, training_cleared=False)


def load_rosters(root):
    alloc, geo = root / "reservation-v1", root / "donors-v1"
    seal = json.loads(pinned(alloc / "aggregate.json", ALLOCATION))
    geometry = json.loads(pinned(geo / "geometry.json", GEOMETRY))
    require(geometry["reservation_sha256"] == ALLOCATION and seal["salt"] == SALT
            and not geometry["scoring_cleared"] and not geometry["training_cleared"],
            "wrong study")
    result = {}
    for role, count in ROLES.items():
        a, b = seal["allocation"][role], geometry["allocation"][role]
        doc = json.loads(pinned(alloc / (role + ".json"), a["sha256"]))
        side = json.loads(pinned(geo / (role + ".json"), b["donors_sha256"]))
        rows, donors = doc["photos"], side["donors"]
        require(doc["study"] == role == side["study"] and doc["source_split"] == "unc/train"
                and not doc["scoring_cleared"] and not side["training_cleared"]
                and not side["scoring_cleared"] and len(rows) == count
                and side["roster_sha256"] == a["sha256"] == b["roster_sha256"]
                and doc.get("donors", donors) == donors and ("donors" in doc) == role.startswith("80"),
                "wrong panel or donor sidecar")
        ids = b"".join((json.dumps([i]) + "\n").encode() for i in sorted(r["image_id"] for r in rows))
        require(sha256(ids).hexdigest() == a["membership_sha256"], "membership mismatch")
        unequal = [tuple(e) for e in side["shape_mismatches"]]
        require(len(unequal) == b["different_letterbox"] and b["groups"] * 2 == count,
                "geometry mismatch")
        result[role] = rows, donors, unequal
    mixed = pinned(alloc / "blind-review.jsonl", seal["blind_review_sha256"])
    queue = [json.loads(line) for line in mixed.splitlines()]
    by_ticket = {key("ticket", r["group_id"]): r for rows, _, _ in result.values() for r in rows}
    require([r["ticket"] for r in queue] == sorted(by_ticket) and
            all(matches(by_ticket[q["ticket"]], q) and by_ticket[q["ticket"]]["image"] == q["image"]
                for q in queue), "mixed queue mismatch")
    return result, [r["ticket"] for r in queue]


def replay(review_root, receipt, expected_summary):
    """Open the completed private ledger read-only. There is no transport."""
    panel = Panel(review_root / "data")
    ledger = review_root / "machine" / "machine.sqlite"
    seal = json.loads(receipt.read_text().splitlines()[-1])
    require(seal["complete"] and seal["locked"] and not seal["pending"], "open study")
    db = sqlite3.connect(ledger.resolve().as_uri()+"?mode=ro", uri=True)
    try:
        db.execute("PRAGMA query_only=ON")
        book = TransportBook(db, identity(panel))
        require(book.done and book.chain == seal["journal_head"]
                and book.seal == seal["blind_seal"], "wrong ledger")
        review = Review(panel, book)
        review.readback()
        summary = audit(panel, review, ledger)
        require(summary == json.loads(expected_summary.read_bytes())
                and (summary["locked"], summary["finished"], summary["accepted"]) ==
                (21078, 31617, 5256) and sum(summary["refusals"].values()) == 1,
                "Issue 86 reconciliation failed")
        ok = [all(judgment[-1] for judgment in item.values()) for item in review.decisions()]
        require(len(ok) == 7776 and sum(ok) == 5256, "expression count")
        passes = [a+b for a, b in zip(ok[::2], ok[1::2], strict=True)]
        require(Counter(passes) == {0: 425, 1: 1670, 2: 1793}, "photo count")
        return panel.rows, passes
    finally:
        db.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("reservations", "review", "receipt", "summary"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    rosters, order = load_rosters(args.reservations)
    rows, counts = replay(args.review, args.receipt, args.summary)
    require([r["ticket"] for r in rows] == order, "catalog order")
    result = join(rows, counts, rosters)
    print(json.dumps(public_counts(result), sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
