"""Blinded feasibility counts. Never persist edges, maps, identifiers or examples."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256

from textaware.refcoco import Frame
from textaware.refcoco_menu import valid_sites
from tools import refclef_capacity as prior
from tools.refclef_capacity import require
from tools.refclef_power import read_capacity


@dataclass(frozen=True)
class Photo:
    """Only the non-outcome inputs needed to form a hypothetical match."""
    group: str
    width: int
    height: int

    def order(self):
        pin = sha256(f"softwhere/refclef/99/v1/42|donor|{self.group}".encode()).digest()
        return Fraction(self.width, self.height), pin

    def geometry(self, kind):
        if kind == "layout":
            return Frame(self.width, self.height).layout
        if kind == "support":
            return support(self.width, self.height)
        raise ValueError("unregistered geometry")


@lru_cache(maxsize=4096)
def support(w, h):
    sites = tuple(valid_sites(Frame(w, h)))
    require(len(sites) >= 84, "insufficient support")
    return sites


def _adjacent(photos, kind):
    """In-memory pairing only. No roster or persistent partner mapping."""
    buckets = defaultdict(list)
    identity = set()
    for item in photos:
        require(item.group not in identity, "repeated component")
        identity.add(item.group)
        buckets[item.geometry(kind)].append(item)
    for options in buckets.values():
        ordered = sorted(options, key=Photo.order)
        for left, right in zip(ordered[::2], ordered[1::2]):
            require(left.group != right.group and left.geometry("support") == right.geometry("support"),
                    "incompatible pair")
            yield left.group, right.group


def pair_count(photos, kind):
    """Cross-check adjacent matching with exact class-parity capacity."""
    partner = {}
    for left, right in _adjacent(photos, kind):
        require(left not in partner and right not in partner, "endpoint reuse")
        partner[left], partner[right] = right, left
    require(all(partner[b] == a for a, b in partner.items()), "non-reciprocal edge")
    occupancy = Counter(item.geometry(kind) for item in photos)
    odd = sum(size % 2 for size in occupancy.values())
    require(len(partner) == len(photos) - odd, "unmatched count")
    return len(partner) // 2


def one_role(photos, donors, passes):
    """Keep intact pairs intact. A full rebuild is a distinct sensitivity."""
    require(len(photos) == len(passes) == len(donors), "missing row")
    require(len({p.group for p in photos}) == len(photos), "repeated group")
    counts = prior.census(passes, donors, [])
    intact = counts["block_bins"][2]
    eligible = [p for p, hits in zip(photos, passes, strict=True) if hits == 2]
    singles = [p for i, p in enumerate(photos) if passes[i] == 2 and passes[donors[i]] != 2]
    exact = intact + pair_count(singles, "layout")
    aligned = intact + pair_count(singles, "support")
    rebuilt = pair_count(eligible, "layout")
    require(intact <= exact <= aligned <= len(eligible)//2, "capacity order")
    require(len(singles) == len(eligible) - 2*intact, "singleton mismatch")
    # Retain existing mismatched layouts in the original and singleton plans.
    # A strict all-photo rebuild can consequently differ in either direction.
    inventory = Counter(p.geometry("layout") for p in singles)
    return dict(qualified=len(eligible), original=intact, exact=exact,
                site_support=aligned, rebuild=rebuilt, arithmetic=len(eligible)//2,
                unmatched_exact=len(eligible)-2*exact), inventory


def reconstruct(rosters, panel_rows, passes, expected):
    """Count within roles before summing. Pool anonymous frequencies only for future supply."""
    require(prior.public_counts(prior.join(panel_rows, passes, rosters)) == expected,
            "PR 98 count drift")
    lookup = {r["ticket"]: p for r, p in zip(panel_rows, passes, strict=True)}
    tables, profiles = {}, {}
    for study in ("80", "76"):
        combined, sizes = Counter(), Counter()
        for role in (study, study + "-alternates"):
            rows, donors, _ = rosters[role]
            photos = [Photo(r["group_id"], *r["size"]) for r in rows]
            hits = [lookup.pop(prior.key("ticket", p.group)) for p in photos]
            result, bins = one_role(photos, donors, hits)
            combined.update(result)
            sizes.update(bins)
            if role == study:
                primary = result
        tables[study] = dict(primary=primary, ceiling=dict(combined))
        profiles[study] = sorted(sizes.values(), reverse=True)
        require(sum(profiles[study]) == combined["qualified"] - 2*combined["original"],
                "wrong frequency total")
    require(not lookup, "unexpected records")
    return tables, profiles


def checked_inputs(reservations, review, receipt, summary, capacity):
    expected = read_capacity(capacity)
    rosters, tickets = prior.load_rosters(reservations)
    rows, passes = prior.replay(review, receipt, summary)
    require(tickets == [r["ticket"] for r in rows], "wrong blinded order")
    return reconstruct(rosters, rows, passes, expected)
