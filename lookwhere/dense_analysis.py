"""Aggregate-only descriptive analysis for one Study A replay seed and budget."""

import hashlib
from itertools import product

import numpy as np
from scipy.ndimage import minimum_filter

if __package__:
    from .dense_operating_point import BUDGETS
    from .dense_stats import _bootstrap_scores, _group_totals, miou, paired_miou_interactions
else:
    from dense_operating_point import BUDGETS
    from dense_stats import _bootstrap_scores, _group_totals, miou, paired_miou_interactions


_HEADS = {42: "t242_d2", 43: "t243_d2"}
_REFERENCES = ("lookwhere", "lookwhere_nms", "lookthere_fixed")
_SOURCES = ("lookwhere", "t242", "t243")
_GRID = 37


def _fallback_counts(sites):
    """Find the time each site first becomes blocked, including diagonal neighbors."""
    n, k = sites.shape
    ranks = np.full((n, _GRID**2), k, dtype=np.int16)
    steps = np.arange(k)
    ranks[np.arange(n)[:, None], sites] = steps
    blocked = minimum_filter(ranks.reshape(n, _GRID, _GRID), size=(1, 3, 3),
                             mode="constant", cval=k).reshape(n, -1)
    # An earlier neighbor is legal only after every possible site is blocked.
    close = np.take_along_axis(blocked, sites, axis=1) < steps
    exhausted = steps > blocked.max(axis=1, keepdims=True)
    if not np.array_equal(close, exhausted):
        raise ValueError("D2 spacing violation before grid exhaustion")
    return close.sum(axis=1)


def _allocation(name, k, fallback):
    # Map quotas refer to consecutive slots. Exhausted slots use the pooled
    # maximum, so the source map of a fallback cannot be inferred from its ID.
    width = 4 if name.removesuffix("_reassigned") in _HEADS.values() else 1
    quota = (k + width - 1) // width
    starts = np.arange(width) * quota
    spaced = np.clip((k - fallback[:, None]) - starts, 0, quota)
    return dict(quota_per_image=np.minimum(quota, k - starts).tolist(),
                spaced_by_map=spaced.sum(axis=0).tolist(), fallback_picks=int(fallback.sum()),
                fallback_images=int(np.count_nonzero(fallback)))


def _validate(merged, candidate):
    ids = np.asarray(merged["ids"], dtype=object)
    methods = tuple(merged["methods"])
    counts, sites = np.asarray(merged["counts"]), np.asarray(merged["sites"])
    if (ids.ndim != 1 or not ids.size or any(not isinstance(i, str) or not i for i in ids)
            or len(set(ids)) != len(ids)):
        raise ValueError("Expected unique nonempty image IDs")
    if (any(not isinstance(m, str) or not m for m in methods) or len(set(methods)) != len(methods)
            or not {candidate, *_REFERENCES}.issubset(methods)):
        raise ValueError("Missing or duplicate replay methods")
    shape = (len(ids), len(methods))
    if (counts.ndim != 4 or counts.shape[:3] != (*shape, 2) or not counts.shape[-1]
            or counts.dtype.kind not in "iu" or counts.min() < 0 or (counts[:, :, 0] > counts[:, :, 1]).any()):
        raise ValueError("Expected integer [images, methods, 2, classes] intersections and unions")
    if int(counts.max()) * len(ids) * 2 * counts.shape[-1] > np.iinfo(np.int64).max:
        raise ValueError("Pixel counts exceed safe pooled integer range")
    # Each valid pixel contributes twice to intersection + union, even on errors.
    twice = counts.sum(axis=(2, 3), dtype=np.int64)
    if ((twice % 2).any() or (twice != twice[:, :1]).any()
            or (counts[:, :, 1].max(axis=2) > twice // 2).any()):
        raise ValueError("Inconsistent valid pixel counts across methods")
    if (sites.ndim != 3 or sites.shape[:2] != shape or sites.shape[-1] not in BUDGETS
            or sites.dtype.kind not in "iu" or (sites < 0).any() or (sites >= _GRID**2).any()):
        raise ValueError("Expected valid integer replay sites at a registered budget")
    sites = sites.astype("<i2", copy=False)
    if (np.diff(np.sort(sites, axis=-1), axis=-1) == 0).any():
        raise ValueError("Duplicate site within one selection")
    if hashlib.sha256(sites.tobytes()).hexdigest() != merged["selection_sha256"]:
        raise ValueError("Ordered site digest differs from merge_ranks")
    return ids, tuple(map(str, methods)), counts, sites, twice[:, 0] // 2


def _exclude(keys, ids):
    if isinstance(keys, str):
        raise ValueError("Expected a collection of exclusion IDs")
    excluded = set(keys)
    if not excluded.issubset(ids):
        raise ValueError("Unknown exclusion IDs")
    return excluded


def _donor_groups(ids, donor_ids, exact, near):
    """Use the minimum ID in each private cycle as its common group label."""
    expected = set(ids)
    if (not isinstance(donor_ids, dict) or set(donor_ids) != expected
            or any(not isinstance(v, str) for v in donor_ids.values())
            or set(donor_ids.values()) != expected):
        raise ValueError("Expected donor_ids to be a permutation of the evaluation IDs")
    excluded = exact | near
    groups = []
    for key in ids:
        donor = donor_ids[key]
        third = donor_ids[donor]
        if donor == key or (third != key and donor_ids[third] != key):
            raise ValueError("Donors must form self-free 2- or 3-cycles")
        if (key in exact) != (donor in exact) or (key in excluded) != (donor in excluded):
            raise ValueError("Exclusion filter splits a donor cycle")
        groups.append(min(key, donor, third))
    return np.asarray(groups, dtype=object)


def _diagnostic_columns(index, donor_ids):
    columns = {}
    for family in ("common", "raw"):
        names = [f"{family}_{source}_{distance}{suffix}" for source in _SOURCES
                 for distance in ("d1", "d2") for suffix in ("", "_reassigned")]
        if all(m in index for m in names):
            columns[family] = [index[m] for m in names]
        elif donor_ids is not None and any(m in index for m in names):
            raise ValueError(f"Incomplete {family} donor diagnostic")
    return columns


def _panel(counts, keep, columns, active, dtype):
    # Gather one policy at a time so the 24-policy panel never needs a full
    # int64 intermediate. A globally absent class is absent in every draw.
    panel = np.empty((len(keep), len(columns), 2, len(active)), dtype=dtype)
    for j, col in enumerate(columns):
        rows = counts[keep, col]
        panel[:, j] = rows if len(active) == counts.shape[-1] else rows[..., active]
    return panel


def _comparisons(panel, draws):
    # All three comparisons use identical image draws. Score the candidate
    # once per resample, preserving paired_miou(..., seed=42, tail=0).
    scores = _bootstrap_scores(panel, draws, seed=42, chunk_size=128)
    deltas = 100 * (scores[:, :1] - scores[:, 1:])
    low, high = np.quantile(deltas, [.025, .975], axis=0).round(12).tolist()
    pooled = panel.sum(axis=0, keepdims=True)
    candidate = miou(pooled[:, 0])
    return {
        ref: dict(gain_pp=round(100 * (candidate - miou(pooled[:, j + 1])), 12),
                  ci_low_pp=low[j], ci_high_pp=high[j])
        for j, ref in enumerate(_REFERENCES)
    }


def _diagnostics(panel, columns, groups, draws):
    _, sizes = np.unique(groups, return_counts=True)
    result = dict(bootstrap=dict(unit="donor_cycle", units=len(sizes), pairs=int((sizes == 2).sum()),
                                 triples=int((sizes == 3).sum()), draws=int(draws), seed=42, nominal_ci=.95))
    # One joint draw matrix spans every source and both normalizations.
    effects = paired_miou_interactions(panel, groups=groups, draws=draws, seed=42)
    for (family, source), summary in zip(product(columns, _SOURCES), effects, strict=True):
        result.setdefault(family, {})[source] = summary
    return result



def joined_groups(scenes, cycles):
    """Resample a connected set of alias scenes and their donors together."""
    if len(scenes) != len(cycles):
        raise ValueError("Missing donor or scene IDs")
    parents = list(range(len(scenes)))

    def root(i):
        while i != parents[i]:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    for values in (scenes, cycles):
        lookup = {}
        for i, value in enumerate(values):
            parents[root(i)] = root(lookup.setdefault(value, i))
    return np.asarray([root(i) for i in range(len(scenes))])


def analyze_replay(merged, seed, *, exclude_exact=(), exclude_near=(), draws=20_000,
                   donor_ids: dict[str, str] | None = None, scene_ids=None):
    """Summarize pooled mIoU (%) and candidate-minus-reference differences (pp).

    The input digest binds the original ordered sites. Sort images by ID for
    reproducible paired resampling across rank orders. The only support available
    from intersections/unions is union support, including prediction-only classes.
    For each complete common/raw panel, supply the evaluation recipient-to-donor
    permutation. Resample whole cycles for own minus reassigned at each distance
    and the D2 minus D1 interaction. Main comparisons remain image-paired.
    """
    if not isinstance(seed, (int, np.integer)) or seed not in _HEADS:
        raise ValueError("Expected Study A seed 42 or 43")
    if isinstance(draws, bool) or not isinstance(draws, (int, np.integer)) or draws < 1:
        raise ValueError("Expected a positive integer draw count")
    draws = int(draws)
    candidate = _HEADS[seed]
    ids, methods, counts, sites, pixels = _validate(merged, candidate)
    k = sites.shape[-1]
    exact, near = _exclude(exclude_exact, ids), _exclude(exclude_near, ids)
    index = {name: i for i, name in enumerate(methods)}
    primary = [index[m] for m in (candidate, *_REFERENCES)]
    columns = _diagnostic_columns(index, donor_ids)
    if columns or donor_ids is not None:
        groups = _donor_groups(ids, donor_ids, exact, near)
    fallbacks = {}
    for name, i in index.items():
        base = name.removesuffix("_reassigned")
        if base == "lookwhere_nms" or base.endswith("_d2"):
            fallbacks[name] = _fallback_counts(sites[:, i])

    if scene_ids is not None:
        if set(scene_ids) != set(ids) or not all(isinstance(v, str) and v for v in scene_ids.values()):
            raise ValueError("Invalid scene assignment")
        scenes = np.asarray([scene_ids[k] for k in ids], dtype=object)
    order = np.argsort(ids)

    def summarize(excluded):
        keep = order[[ids[i] not in excluded for i in order]]
        valid = int(pixels[keep].sum())
        if not valid:
            raise ValueError("No valid pixels after exclusions")
        summaries = {}
        supported = np.zeros(counts.shape[-1], dtype=bool)
        for name, i in index.items():
            pooled = counts[keep, i].sum(axis=0, keepdims=True, dtype=np.int64)
            union = pooled[0, 1]
            supported |= union > 0
            summary = dict(miou_pct=100 * miou(pooled), support=int(np.count_nonzero(union)),
                           absent_classes=np.flatnonzero(union == 0).tolist(), union_pixels=union.tolist())
            if name in fallbacks:
                summary["d2"] = _allocation(name, k, fallbacks[name][keep])
            summaries[name] = summary
        active = np.flatnonzero(supported)
        comparisons = _comparisons(_panel(counts, keep, primary, active, np.float64), draws)
        result = dict(images=len(keep), excluded=len(excluded), valid_pixels=valid,
                      methods=summaries, comparisons=comparisons)
        if scene_ids is not None:
            grouped = _group_totals(_panel(counts, keep, primary, active, np.float64), scenes[keep])
            result["scene_sensitivity"] = dict(units=len(grouped), comparisons=_comparisons(grouped, draws))
        if columns:
            # Each union is bounded by its image's valid pixel count. The
            # bootstrap sums the compact integer inputs in float64.
            dtype = np.int32 if pixels.max() <= np.iinfo(np.int32).max else np.int64
            panel = _panel(counts, keep, np.concatenate(list(columns.values())), active, dtype)
            units = groups[keep] if scene_ids is None else joined_groups(scenes[keep], groups[keep])
            result["diagnostics"] = _diagnostics(panel, columns, units, draws)
            if scene_ids is not None:
                result["diagnostics"]["bootstrap"].update(
                    unit="linked_scenes_and_donors", maximum_group=int(np.unique(units, return_counts=True)[1].max()))
        return result

    splits = {}
    cache = {}
    for name, excluded in (("all", set()), ("minus_exact", exact), ("minus_exact_near", exact | near)):
        key = frozenset(excluded)
        if key not in cache:
            cache[key] = summarize(excluded)
        splits[name] = cache[key]
    return dict(study="A", seed=int(seed), k=k, candidate=candidate, classes=counts.shape[-1],
                selection_sha256=merged["selection_sha256"], zero_union="omit",
                bootstrap=dict(unit="image", draws=int(draws), seed=42, nominal_ci=0.95),
                splits=splits)
