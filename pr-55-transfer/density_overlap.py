"""Paired descriptive PR55 overlap of coverage changes and dense segmentation.

Call compare(candidate, base, labels) on one aligned panel. The first two
groups are target-count bins fixed before selection. Within the >=6 bin the
four groups depend on the two observed hit sets. They describe co-occurrence,
not a causal path or changes to pixels inside particular components.

For a common active class with full-panel totals Ia, Ua, Ib, Ub, sum the
following contribution across images in a group (delta means A minus B):

    (100/C) * [delta_i * (Ua + Ub) - delta_u * (Ia + Ib)] / (2 * Ua * Ub)

The coefficients are constant across images, so we aggregate integer deltas
first. Summing all six groups reduces to (100/C) * (Ia/Ua - Ib/Ub) per class.
Use exact fractions until JSON conversion. This symmetric ratio identity is
distinct from grouped Shapley attribution. No group mIoU, hybrid predictor,
deployment claim or uncertainty estimate is implied.
"""

from collections.abc import Mapping
from fractions import Fraction
from math import fsum

import numpy as np


_SIDE, _K = 37, 72
_CELLS, _PIXELS = _SIDE ** 2, 518 ** 2


def _array(x):
    return isinstance(x, np.ndarray) and not np.ma.isMaskedArray(x)


def _counts(arm, name, shape, limit):
    x = arm.get(name)
    if (not _array(x) or x.shape != shape or x.dtype.kind not in "iu"
            or x.min() < 0 or x.max() > limit):
        raise ValueError("Invalid shape, type or range for " + name)
    # In particular, difference arrays must never wrap in an unsigned dtype.
    return np.asarray(x, dtype=np.int64)


def _arm(arm, n, classes):
    out = {name: _counts(arm, name, (n, classes), _PIXELS)
           for name in ("intersection", "union")}
    for name, limit in (("correct", _PIXELS), ("pixels", _PIXELS),
                        ("hits", _K), ("targets", _CELLS // 3)):
        out[name] = _counts(arm, name, (n,), limit)
    inter, union = out["intersection"], out["union"]
    if ((inter > union).any() or (union > out["pixels"][:, None]).any()
            or not np.array_equal(inter.sum(1), out["correct"])
            or not np.array_equal(out["correct"] + union.sum(1), 2 * out["pixels"])):
        raise ValueError("Inconsistent per-image dense counts")
    out["sites"] = _counts(arm, "sites", (n, _K), _CELLS - 1)
    return out


def _components(labels, targets):
    # Component identities are local to an image. The final column is the
    # -1 background sink and is always dropped, even on a zero-target panel.
    if labels.dtype.kind != "i" or (labels < -1).any() or (labels >= targets[:, None]).any():
        raise ValueError("Invalid component labels")
    width = int(targets.max())
    sizes = np.zeros((len(targets), width + 1), dtype=np.int16)
    np.add.at(sizes, (np.arange(len(targets))[:, None], labels), 1)
    present = np.arange(width) < targets[:, None]
    if ((sizes[:, :-1][present] < 3) | (sizes[:, :-1][present] > 25)).any():
        raise ValueError("Component IDs must be contiguous with 3 to 25 cells each")
    return width


def _covered(arm, labels, width):
    sites = arm["sites"]
    rows = np.arange(len(sites))[:, None]
    y, x = divmod(sites, _SIDE)
    board = np.zeros((len(sites), _SIDE + 2, _SIDE + 2), dtype=bool)
    board[rows, y + 1, x + 1] = True
    if ((np.diff(np.sort(sites, axis=1), axis=1) == 0).any()
            or any(board[rows, y + 1 + dy, x + 1 + dx].any()
                   for dy, dx in ((0, 1), (1, -1), (1, 0), (1, 1)))):
        raise ValueError("Duplicate site or D2 conflict")
    seen = np.zeros((len(sites), width + 1), dtype=bool)
    seen[rows, np.take_along_axis(labels, sites, axis=1)] = True
    hits = seen[:, :-1]
    if not np.array_equal(hits.sum(axis=1), arm["hits"]):
        raise ValueError("Distinct component hits disagree with saved totals")
    return hits


def _ratios(a, b, masks):
    ia, ua, ib, ub = (arm[key].sum(axis=0).tolist() for arm in (a, b)
                      for key in ("intersection", "union"))
    if any(bool(x) != bool(y) for x, y in zip(ua, ub, strict=True)):
        raise ValueError("Full-panel active class sets differ")
    active = [c for c, u in enumerate(ua) if u]
    if not active:
        raise ValueError("Full-panel mIoU has no active classes")
    scale = Fraction(100, len(active))
    ma = scale * sum(Fraction(ia[c], ua[c]) for c in active)
    mb = scale * sum(Fraction(ib[c], ub[c]) for c in active)
    di = a["intersection"] - b["intersection"]
    du = a["union"] - b["union"]
    parts = {}
    for name, keep in masks.items():
        i, u = di[keep].sum(0).tolist(), du[keep].sum(0).tolist()
        parts[name] = scale * sum(
            Fraction(i[c] * (ua[c] + ub[c]) - u[c] * (ia[c] + ib[c]), 2 * ua[c] * ub[c])
            for c in active)
    if sum(parts.values()) != ma - mb:
        raise ArithmeticError("Symmetric contributions failed exact conservation")
    return len(active), ma, mb, parts


def compare(a, b, labels) -> dict:
    """Return JSON-safe aggregate counts and full-metric contributions in pp.

    Supply aligned integer counts [N,C], count vectors [N], sites [N,72]
    and signed component labels [N,1369]. N and C can vary in synthetic
    tests. The caller authenticates row alignment and the component grid.
    Improved/flat/worse compare correct pixel counts on paired valid support.
    Gained and lost are sizes of the two directed hit-set differences summed
    over images. Multiple visits contribute once. Empty groups return zeros.

    groups contains six disjoint rows. crowded is the >=6 subtotal and must
    not be added again. sum_pp sums the six exported floats, residual_pp is
    that sum minus gap_pp (only conversion rounding after exact verification).
    """
    if (not _array(labels) or labels.ndim != 2 or labels.shape[1] != _CELLS
            or not len(labels) or not isinstance(a, Mapping) or not isinstance(b, Mapping)):
        raise ValueError("Expected aligned nonempty component labels and two arms")
    inter = a.get("intersection")
    if not _array(inter) or inter.ndim != 2 or not inter.shape[1]:
        raise ValueError("Expected nonempty class columns")
    n = len(labels)
    a, b = (_arm(arm, n, inter.shape[1]) for arm in (a, b))
    if any(not np.array_equal(a[key], b[key]) for key in ("pixels", "targets")):
        raise ValueError("Unpaired valid pixels or target counts")
    targets = a["targets"]
    width = _components(labels, targets)
    ha, hb = (_covered(arm, labels, width) for arm in (a, b))
    gained, lost = (ha & ~hb).sum(axis=1), (hb & ~ha).sum(axis=1)
    delta = a["correct"] - b["correct"]
    crowded = targets >= 6
    masks = dict(g0=targets <= 2, g1=(targets >= 3) & ~crowded,
                 more=crowded & (gained > lost), fewer=crowded & (gained < lost),
                 same_count_changed=crowded & (gained == lost) & (gained > 0),
                 identical=crowded & (gained == 0) & (lost == 0))
    if not np.all(np.sum(list(masks.values()), axis=0) == 1):
        raise ArithmeticError("Overlap groups do not partition the panel")
    active, ma, mb, parts = _ratios(a, b, masks)

    def row(keep, contribution):
        change = delta[keep]
        return dict(n=int(keep.sum()), improved=int((change > 0).sum()),
                    flat=int((change == 0).sum()), worse=int((change < 0).sum()),
                    net_correct=int(change.sum()), valid_pixels=int(a["pixels"][keep].sum()),
                    components=int(targets[keep].sum()), hits_a=int(a["hits"][keep].sum()),
                    hits_b=int(b["hits"][keep].sum()), gained=int(gained[keep].sum()),
                    lost=int(lost[keep].sum()), contribution_pp=float(contribution))

    groups = {k: row(mask, parts[k]) for k, mask in masks.items()}
    subtotal = sum(parts[k] for k in ("more", "fewer", "same_count_changed", "identical"))
    total = fsum(group["contribution_pp"] for group in groups.values())
    gap = float(ma - mb)
    return dict(n=n, active_classes=active, miou_a_pct=float(ma), miou_b_pct=float(mb),
                gap_pp=gap, sum_pp=total, residual_pp=total - gap,
                groups=groups, crowded=row(crowded, subtotal))
