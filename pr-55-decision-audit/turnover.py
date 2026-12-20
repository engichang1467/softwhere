"""Post hoc PR55 component turnover for one already aligned, authenticated seed.

A-B always compares A to reference B. Counts pool images, including distinct
images of one scene. Components are image-local 3..25 patch regions.
Small and crowded require at least three and six eligible components per
image respectively before selection. Percentages pool components.
No claim about semantic identity across images or about a training trajectory.

Only the six four-map policies have comparable quota order. Owners are 1..4
in execution order, bands are consecutive groups of six slots within owner.
The first hit gets distinct-component credit. Every later hit is a duplicate
for this metric, even though it may carry useful segmentation information.
Site displacement is one-sided set difference. A shared site at another
rank changes a slot without displacing a site. Timing refers to pick order.
"""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np


_TRAINED = ("control", "exchange", "replay", "live_exchange", "live_replay")
_ARMS = ("frozen", "grid", "lookwhere", *_TRAINED)
_SHARED = frozenset(("frozen", *_TRAINED))
# Mirror concordance.PAIRS without importing its archive loader.
PAIRS = (
    ("live_replay", "live_exchange"), ("replay", "exchange"),
    ("live_replay", "replay"), ("live_exchange", "exchange"),
    ("live_replay", "frozen"), ("live_exchange", "frozen"),
    ("control", "frozen"), ("live_replay", "control"),
    ("live_replay", "lookwhere"), ("live_replay", "grid"),
)
_K = 72
_RANK = np.arange(_K, dtype=np.int16)
_NEVER = _K
_SIZES = ((3, 5), (6, 12), (13, 25))


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _count(mask):
    return int(np.count_nonzero(mask))


def _rate(count, total):
    return 100. * count / total if total else None


@dataclass(frozen=True)
class _Support:
    targets: np.ndarray
    base: np.ndarray
    image: np.ndarray
    sizes: np.ndarray


@dataclass(frozen=True)
class _Layout:
    sites: np.ndarray
    position: np.ndarray
    component: np.ndarray
    first: np.ndarray
    first_at_pick: np.ndarray


def _support(labels):
    _require(isinstance(labels, np.ndarray) and labels.dtype == np.int16
             and labels.ndim == 2 and labels.shape[1] == 1369 and len(labels) > 0
             and labels.min() >= -1 and labels.max() < 1369 // 3, "Invalid component grid")
    targets = labels.max(axis=1).astype(np.int64) + 1
    base = targets.cumsum() - targets
    # Disjoint component numbers across images, even when scene IDs repeat.
    image = np.repeat(np.arange(len(labels)), targets)
    row, col = np.nonzero(labels >= 0)
    sizes = np.bincount(base[row] + labels[row, col], minlength=len(image))
    _require(((sizes >= 3) & (sizes <= 25)).all(), "Noncontiguous or out-of-range component sizes")
    return _Support(targets, base, image, sizes)


def _layout(arm, labels, support):
    n = len(labels)
    _require(isinstance(arm, Mapping), "Expected arm arrays")
    for field, shape in (("sites", (n, _K)), ("hits", (n,)), ("targets", (n,))):
        x = arm.get(field)
        _require(isinstance(x, np.ndarray) and x.shape == shape and x.dtype.kind in "iu",
                 f"Invalid {field} array")
    sites = arm["sites"]
    _require(sites.min() >= 0 and sites.max() < 1369, "Invalid patch ID")
    sites = sites.astype(np.int64, copy=False)
    position = np.full(labels.shape, _NEVER, dtype=np.int8)
    position[np.arange(n)[:, None], sites] = _RANK
    taken = (position < _K).reshape(n, 37, 37).astype(np.uint8)
    squares = taken[:, :-1, :-1] + taken[:, :-1, 1:] + taken[:, 1:, :-1] + taken[:, 1:, 1:]
    _require((taken.sum((1, 2)) == _K).all() and squares.max() <= 1, "Duplicate sites or D2 conflict")

    local = np.take_along_axis(labels, sites, axis=1)
    count = len(support.image)
    comp = np.where(local < 0, count, support.base[:, None] + local)
    first = np.full(count + 1, _NEVER, dtype=np.int16)
    # Explicit ranks keep repeated-index reduction aligned across all rows.
    row, slot = np.nonzero(local >= 0)
    np.minimum.at(first, comp[row, slot], slot.astype(np.int16))
    at_pick = first[comp]
    hits = (at_pick == _RANK).sum(1)
    _require(np.array_equal(arm["targets"], support.targets), "Target counts disagree with grid")
    _require(np.array_equal(arm["hits"], hits), "Distinct hits disagree with grid")
    _require(np.array_equal(hits, np.bincount(support.image[first[:-1] < _K], minlength=n)),
             "First-hit count mismatch")
    return _Layout(sites, position, comp, first[:-1], at_pick)


def _visits(first):
    unique = _count(first == _RANK)
    off = _count(first == _NEVER)
    duplicates = _count(first < _RANK)
    _require(unique + off + duplicates == first.size, "Visit accounting failed")
    return dict(visits=int(first.size), unique=unique, duplicates=duplicates, off_eligible=off)


def _summary(layout, rows, total, shared):
    first = layout.first_at_pick[rows]
    result = _visits(first)
    result["recall_pct"] = _rate(result["unique"], total)
    if shared:
        owners = []
        for i in range(4):
            part = slice(i * 18, (i + 1) * 18)
            f, rank = first[:, part], _RANK[part]
            unique = _count(f == rank)
            off = _count(f == _NEVER)
            prior = _count(f < i * 18)
            same = _count((f >= i * 18) & (f < rank))
            _require(unique + prior + same + off == f.size, "Owner accounting failed")
            owners.append(dict(owner=i+1, visits=int(f.size), unique=unique, off_eligible=off,
                               duplicates=prior+same, first_in_prior_owner=prior, first_in_same_owner=same))
        for k in ("visits", "unique", "duplicates", "off_eligible"):
            _require(sum(o[k] for o in owners) == result[k], "Owner totals disagree")
        result["owners"] = owners
    return result


def _joint(fa, fb, same_site):
    a, b = fa < _K, fb < _K
    both = _count(a & b)
    gained, lost = _count(a & ~b), _count(b & ~a)
    neither = _count(~(a | b))
    common = _count(same_site)
    _require(not (same_site & ~(a & b)).any() and both + gained + lost + neither == len(a),
             "Invalid joint coverage")
    return dict(targets=len(a), a_hits=_count(a), b_hits=_count(b), both=both, neither=neither,
                gained=gained, lost=lost, net=gained-lost, delta_pp=_rate(gained-lost, len(a)),
                shared_site=common, different_sites_only=both-common)


def _movement(at_a):
    """Rank of each B site in A, or 72 if absent. Equal cardinality in both arms."""
    changed = at_a != _RANK
    displaced = (at_a == _NEVER).sum(1)
    slots = changed.sum(1)
    moved = _count(changed & (at_a < _K))
    _require((slots >= displaced).all() and int(slots.sum()) == int(displaced.sum()) + moved,
             "Site displacement disagrees with slot turnover")
    n = len(at_a)
    return dict(images=n, slots=n*_K, identical_images=_count(slots == 0),
                order_only_images=_count((slots > 0) & (displaced == 0)),
                changed_set_images=_count(displaced > 0), disjoint_images=_count(displaced == _K),
                changed_sites=int(displaced.sum()), changed_slots=int(slots.sum()),
                same_slot=_count(~changed), retained_other_slot=moved,
                mean_changed_sites=float(displaced.mean()) if n else None,
                mean_changed_slots=float(slots.mean()) if n else None)


def _quota(fa, fb, div, at_a, at_b, image, joint):
    """First A and B component-hit ranks, slot divergence and directional site ranks.

    A delay starts only if A has not hit the component through B's first-hit
    slot. A later pick can recover it at any site. Permanence ends at K72.
    Quota rows use the first B owner for loss, the first A owner for gain.
    The first-hit matrix is B rows by A columns, restricted to joint hits.
    Owner-end prefix counts are cumulative and must not be summed over owners.
    first_divergence also counts the B site itself returning later in A,
    independently of whether the site was needed for distinct coverage.
    """
    both = (fa < _K) & (fb < _K)
    later = both & (fa > fb)
    earlier = both & (fa < fb)
    same = both & (fa == fb)
    lost = (fb < _K) & (fa == _NEVER)
    gained = (fa < _K) & (fb == _NEVER)
    flow = np.bincount(4 * (fb[both] // 18) + fa[both] // 18, minlength=16).reshape(4, 4)
    timing = dict(earlier=_count(earlier), same_slot=_count(same),
                  missing_at_b_first=_count(later | lost), recovered_later=_count(later),
                  recovered_later_owner=_count(later & (fa // 18 > fb // 18)),
                  permanently_lost=_count(lost))
    _require(_count(earlier) + _count(same) + _count(later) == joint["both"]
             and int(flow.sum()) == joint["both"], "First-hit flow disagrees with coverage")

    owners = []
    for owner in range(4):
        start, end = owner*18, (owner+1)*18
        ref = (fb >= start) & (fb < end)
        new = (fa >= start) & (fa < end)
        dest = at_a[:, start:end]
        absent = _count(dest == _NEVER)
        entrants = _count(at_b[:, start:end] == _NEVER)
        kept_here = _count((dest >= start) & (dest < end))
        kept_other = _count((dest < _K) & ((dest < start) | (dest >= end)))
        _require(absent + kept_here + kept_other == dest.size, "Wrong reference owner site partition")
        _require(flow[owner].sum() + _count(ref & lost) == _count(ref)
                 and flow[:, owner].sum() + _count(new & gained) == _count(new),
                 "First owner attribution failed")
        prefix_missing = (fb < end) & (fa >= end)
        owners.append(dict(owner=owner+1, a_first=_count(new), b_first=_count(ref),
                           prefix_missing=_count(prefix_missing),
                           prefix_recovered_after=_count(prefix_missing & later),
                           prefix_permanently_lost=_count(prefix_missing & lost),
                           gained=_count(new & gained), lost=_count(ref & lost),
                           earlier=_count(ref & earlier), same_hit_slot=_count(ref & same),
                           recovered_later=_count(ref & later),
                           recovered_later_owner=_count(ref & later & (fa >= end)),
                           same_site_slot=_count(dest == _RANK[start:end]),
                           retained_same_owner=kept_here, retained_other_owner=kept_other,
                           removed_sites=absent, added_sites=entrants))
    _require(sum(o["removed_sites"] for o in owners) == sum(o["added_sites"] for o in owners),
             "Unequal entry and exit counts")

    # Exactly one band per changed image. Attribute all final churn in that
    # stratum separately from the fate of the very first differing pick.
    first = div[image]
    _require((np.minimum(fa[fa != fb], fb[fa != fb]) >= first[fa != fb]).all(),
             "Coverage diverged before the first different site")
    bands = []
    # Index changed rows only. Unchanged rows have the out-of-bounds rank 72.
    start = np.flatnonzero(div < _K)
    where = at_a[start, div[start]]
    _require((where > div[start]).all(), "First different site occurred in the common prefix")
    for j in range(12):
        rows = div // 6 == j
        group = first // 6 == j
        debut = group & (fb == first)
        held = _count(debut & same)
        recovered = _count(debut & later)
        missing = _count(debut & lost)
        _require(held + recovered + missing == _count(debut), "Invalid first-pick attribution")
        destinations = where[rows[start]]
        bands.append(dict(owner=j//3+1, band=j%3+1, images=_count(rows),
                          site_recovered_later=_count(destinations < _K),
                          site_permanently_lost=_count(destinations == _K),
                          gained=_count(group & gained), lost=_count(group & lost),
                          first_b_new=_count(debut), first_kept=held,
                          first_recovered_later=recovered, first_permanently_lost=missing))
    _require(sum(g["images"] for g in bands) == _count(div < _K)
             and all(sum(g[k] for g in bands) == joint[k] for k in ("lost", "gained")),
             "Divergence bands disagree with final turnover")
    return dict(first_hit_flow=flow.tolist(), timing=timing, owners=owners, first_divergence=bands)


def _exclusive(picks, other, distinct):
    """Partition sites present on one side only, allowing repeated components."""
    eligible = picks[picks < len(other)]
    off = len(picks) - len(eligible)
    survives = _count(other[eligible] < _K)
    exclusive = len(eligible) - survives
    _require(len(np.unique(eligible[other[eligible] == _NEVER])) == distinct,
             "Site and component differences disagree")
    return dict(sites=len(picks), off_eligible=off, jointly_covered_visits=survives,
                exclusive_unique=distinct, exclusive_duplicates=exclusive-distinct)


def _contrast(a, b, support, rows, sa, sb, shared, by_size):
    use = rows[support.image]
    fa, fb = a.first[use], b.first[use]
    at_a = np.take_along_axis(a.position[rows], b.sites[rows], axis=1)
    at_b = np.take_along_axis(b.position[rows], a.sites[rows], axis=1)
    _require(np.array_equal((at_a == _NEVER).sum(1), (at_b == _NEVER).sum(1)),
             "Different membership counts")
    common = np.zeros(len(support.image) + 1, dtype=bool)
    common[b.component[rows][at_a < _K]] = True
    common = common[:-1][use]
    joint = _joint(fa, fb, common)
    delta = {k: sa[k] - sb[k] for k in ("unique", "duplicates", "off_eligible")}
    _require(joint["a_hits"] == sa["unique"] and joint["b_hits"] == sb["unique"]
             and delta["unique"] == joint["net"] and sum(delta.values()) == 0,
             "Turnover does not conserve all visits")
    movement = _movement(at_a)
    removed = _exclusive(b.component[rows][at_a == _NEVER], a.first, joint["lost"])
    added = _exclusive(a.component[rows][at_b == _NEVER], b.first, joint["gained"])
    _require(removed["sites"] == added["sites"] == movement["changed_sites"]
             and added["off_eligible"] - removed["off_eligible"] == delta["off_eligible"],
             "Exclusive visit accounting failed")
    image = (np.cumsum(rows) - 1)[support.image[use]]
    gains = np.bincount(image[(fa < _K) & (fb == _K)], minlength=len(at_a))
    losses = np.bincount(image[(fb < _K) & (fa == _K)], minlength=len(at_a))
    _require(((gains + losses == 0) | (at_a == _K).any(1)).all(), "Order alone changed coverage")
    result = dict(sites=movement, components=joint, visit_delta=delta, added=added, removed=removed,
                  images=dict(net_positive=_count(gains > losses), net_negative=_count(gains < losses),
                              equal_support=_count(gains + losses == 0),
                              equal_count_changed_support=_count((gains == losses) & (gains > 0))))
    if by_size:
        sizes = support.sizes[use]
        groups = {}
        for low, high in _SIZES:
            match = (sizes >= low) & (sizes <= high)
            groups[f"{low}-{high}"] = _joint(fa[match], fb[match], common[match])
        for k in joint:
            if k != "delta_pp":
                _require(sum(g[k] for g in groups.values()) == joint[k], "Size totals disagree")
        result["by_size"] = groups
    if shared:
        changed = at_a != _RANK
        div = np.where(changed.any(1), changed.argmax(1), _NEVER)
        result.update(_quota(fa, fb, div, at_a, at_b, image, joint))
    return result


def analyze(arms, labels, scenes):
    """Return JSON-safe counts for one seed. No resampling or scene reweighting.

    Pass the eight aligned arm dictionaries inside dense_credit_report.assemble.
    Required fields are integer sites [N,72], hits and targets [N]. Other fields
    are ignored. Use the authenticated int16 [N,1369] grid with -1 elsewhere.
    Input row identity must be authenticated upstream. Empty rates are None.

    Each arm and A-B contrast has full, small and crowded panels. In a contrast,
    'added' and 'removed' partition A-only and B-only sites. 'visit_delta' is
    A minus B, so net distinct hits = -delta duplicates -delta off eligible.
    'components' partitions the union of hits plus misses by both. 'shared_site'
    counts components touched at a common site. 'different_sites_only' counts
    other joint hits. 'by_size' splits small and crowded targets by area.
    Owner fields are omitted for grid and LookWhere comparisons. first_divergence
    stratifies changed images by first unequal slot. Its first_* fields track
    only a new B component at that slot. Its site_* fields concern the B site
    at that slot. Its gained/lost fields cover the whole image. No causal
    attribution to a map, pick or update is implied.
    """
    _require(isinstance(arms, Mapping) and set(arms) == set(_ARMS), "Expected all eight PR55 arms")
    support = _support(labels)
    ids = np.asarray(scenes, dtype=object)
    _require(ids.shape == (len(labels),) and all(
        (isinstance(s, str) and s.strip()) or
        (isinstance(s, (int, np.integer)) and not isinstance(s, bool)) for s in ids),
        "Invalid scene alignment")
    layouts = {arm: _layout(arms[arm], labels, support) for arm in _ARMS}
    result = dict(population={}, arms={arm: {} for arm in _ARMS},
                  contrasts={f"{a}-{b}": {} for a, b in PAIRS})
    for scope, threshold in (("full", 0), ("small", 3), ("crowded", 6)):
        rows = support.targets >= threshold
        targets = int(support.targets[rows].sum())
        result["population"][scope] = dict(images=_count(rows), scenes=len(set(ids[rows])),
                                           visits=_K*_count(rows), targets=targets)
        for arm in _ARMS:
            result["arms"][arm][scope] = _summary(layouts[arm], rows, targets, arm in _SHARED)
        for a, b in PAIRS:
            result["contrasts"][f"{a}-{b}"][scope] = _contrast(
                layouts[a], layouts[b], support, rows, result["arms"][a][scope],
                result["arms"][b][scope], a in _SHARED and b in _SHARED, scope != "full")
    return result
