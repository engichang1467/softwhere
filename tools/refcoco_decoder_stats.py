"""Paired decoder sensitivity on the frozen K72 RefCOCO development panel.

Each caller-aligned row is one equally weighted photograph. Average both
directions of every eligible pair within the photo, including invalid boxes
as misses, before calling analyze. The caller checks identity and coverage.
These proportions cannot recover recipient-level disagreement counts.
"""

import numpy as np


TAGS = ("42-C", "43-C", "42-D", "43-D")
PHOTOS = 1_538
DRAWS = 20_000
SEED = 42
COLUMNS = ("scalar_matched", "scalar_swapped", "fixed_matched", "fixed_swapped")
EFFECTS = ("scalar_ms", "fixed_ms", "interaction", "matched_drift", "swapped_drift",
           "matched_abs_photo_drift", "swapped_abs_photo_drift")


def _effects(x):
    """Per-photo percentage point contrasts, with subtraction in float64."""
    if (not isinstance(x, np.ndarray) or np.ma.isMaskedArray(x)
            or x.shape != (PHOTOS, len(COLUMNS)) or x.dtype.kind not in "iuf"
            or not np.isfinite(x).all() or np.any(x < 0) or np.any(x > 1)):
        raise ValueError("Expected a complete 1538 by 4 array of finite proportions in [0, 1]")
    sm, ss, fm, fs = np.asarray(x, dtype=np.float64).T
    scalar, fixed = sm - ss, fm - fs
    matched, swapped = fm - sm, fs - ss
    return 100 * np.column_stack((scalar, fixed, fixed - scalar, matched, swapped,
                                  np.abs(matched), np.abs(swapped)))


def _intervals(panel):
    """One PCG64 stream for every fit, condition and derived statistic."""
    rng = np.random.Generator(np.random.PCG64(SEED))
    draws = np.empty((DRAWS, panel.shape[1]), dtype=np.float64)
    for start in range(0, DRAWS, 250):
        block = draws[start:start + 250]
        ids = rng.integers(PHOTOS, size=(len(block), PHOTOS))
        ids += PHOTOS * np.arange(len(block))[:, None]
        counts = np.bincount(ids.ravel(), minlength=ids.size).reshape(ids.shape)
        block[:] = (counts @ panel) / PHOTOS
    nominal = np.quantile(draws, [.025, .975], axis=0, method="linear")
    interactions = draws[:, EFFECTS.index("interaction")::len(EFFECTS)]
    tail = .025 / len(TAGS)
    adjusted = np.quantile(interactions, [tail, 1 - tail], axis=0, method="linear")
    return nominal, adjusted


def _decision(lo, hi, margin):
    """Classify simultaneous intervals. Touching a boundary never passes."""
    if np.all((lo > -margin) & (hi < margin)):
        return "resolved_within"
    if np.any((lo > margin) | (hi < -margin)):
        return "resolved_outside"
    return "inconclusive"


def analyze(cells: dict[str, np.ndarray]) -> dict:
    """Return aggregate JSON-safe estimates for four frozen fits, without pooling seeds.

    Columns follow COLUMNS. MS is matched minus swapped. Drift is fixed minus
    scalar. abs_estimate is the magnitude of a signed aggregate. The separate
    abs_photo_drift effects take absolute values *before* averaging photos.
    The only simultaneous family is the four signed MS interactions.
    """
    if not isinstance(cells, dict) or set(cells) != set(TAGS):
        raise ValueError("Expected exactly the four C/D fits for seeds 42 and 43")
    panel = np.column_stack([_effects(cells[tag]) for tag in TAGS])
    means = panel.mean(axis=0)
    (lo, hi), (adj_lo, adj_hi) = _intervals(panel)
    bounds = np.maximum(np.abs(adj_lo), np.abs(adj_hi))
    fits = {}
    for i, tag in enumerate(TAGS):
        rates = np.asarray(cells[tag], dtype=np.float64).mean(axis=0) * 100
        fit = {"accuracy_pct": dict(zip(COLUMNS, rates.tolist(), strict=True))}
        for j, effect in enumerate(EFFECTS, start=i * len(EFFECTS)):
            fit[effect] = dict(estimate=float(means[j]), lo95=float(lo[j]), hi95=float(hi[j]),
                               sign=int(np.sign(means[j])))
        for effect in ("matched_drift", "swapped_drift"):
            fit[effect]["abs_estimate"] = abs(fit[effect]["estimate"])
        fit["sign_reversal"] = fit["scalar_ms"]["sign"] * fit["fixed_ms"]["sign"] == -1
        fit["interaction"].update(adj_lo=float(adj_lo[i]), adj_hi=float(adj_hi[i]),
                                  bound_pp=float(bounds[i]))
        fits[tag] = fit

    def verdict(margin):
        status = _decision(adj_lo, adj_hi, margin)
        return dict(margin_pp=margin, status=status, passed=status == "resolved_within",
                    by_fit={tag: _decision(adj_lo[i], adj_hi[i], margin) for i, tag in enumerate(TAGS)})

    return dict(photos=PHOTOS, draws=DRAWS, bootstrap_seed=SEED, family_size=len(TAGS),
                unit="photo", effect_unit="pp", nominal_level=.95, adjusted_level=.9875,
                cells=fits, max_simultaneous_bound_pp=float(bounds.max()),
                primary=verdict(.25), sensitivity=verdict(.50),
                methods=[
                    "MS = matched minus swapped. Interaction = fixed MS minus scalar MS.",
                    "Drift = fixed minus scalar. Absolute photo drift averages absolute photo differences.",
                    "Paired whole-photo PCG64 percentile intervals. Bonferroni applies to the four interactions only.",
                    "Resolved within requires all intervals strictly inside. Resolved outside requires at least one "
                    "interval wholly beyond a margin. Other outcomes are inconclusive.",
                    "Stability concerns average interaction for these frozen fits only. It establishes neither "
                    "selector superiority nor individual prediction parity.",
                ])
