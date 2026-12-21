"""Exploratory frozen K72 color diagnostic on a locked development panel.

All margins are true minus foil summed log likelihood in nats, excluding EOS.
The caller authenticates image order, recipient prompts, answers and checkpoint
identity. Token counts and frozen text-only score pairs are consistency checks,
not unique image IDs. Each image has equal weight and keeps both questions in
every draw. A likelihood win need not imply a correct generated answer.

Raster order may change decoder familiarity. Projected tokens retain global
image context and may depend on the original extraction order. S measures the
matched advantage under raster replay, not causal target-object mediation.
V also changes the prompt's visual length. Passing only motivates follow-up.
"""

import math

import numpy as np


_TAGS = ("LA42", "LC42", "LX42", "LX43", "LC43", "LA43")
_CONDITIONS = ("MN", "SN", "MR", "SR", "T")
_PRIMARY = ("LC42/S", "LC-LX42/S", "LC43/S", "LC-LX43/S")
_IMAGES = 64
_DRAWS = 20_000
_SEED = 42


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _row(row):
    _require(isinstance(row, dict) and row.keys() == {"sites", "tokens", "scores"},
             "Invalid question record")
    sites, tokens, scores = row["sites"], row["tokens"], row["scores"]
    _require(isinstance(sites, list) and len(sites) == 72
             and all(type(i) is int and 0 <= i < 37*37 for i in sites)
             and len(set(sites)) == 72, "Invalid K72 layout")
    points = {divmod(i, 37) for i in sites}
    _require(not any((y+dy, x+dx) in points for y, x in points
                     for dy, dx in ((0, 1), (1, -1), (1, 0), (1, 1))), "D2 violation")
    _require(isinstance(tokens, list) and len(tokens) == 2
             and all(type(n) is int and 1 <= n <= 16 for n in tokens), "Invalid answer token counts")
    _require(isinstance(scores, dict) and scores.keys() == set(_CONDITIONS), "Invalid conditions")
    for values in scores.values():
        _require(isinstance(values, list) and len(values) == 2
                 and all(type(x) in (int, float) and math.isfinite(x) and x <= 0 for x in values),
                 "Invalid true or foil log probability")


def _arm(tag, panel, signatures):
    _require(isinstance(panel, list) and len(panel) == _IMAGES, "Expected 64 paired images")
    margins = np.empty((_IMAGES, 2, len(_CONDITIONS)), dtype=np.float64)
    order_changed = set_changed = 0
    overlaps = []
    for i, pair in enumerate(panel):
        _require(isinstance(pair, list) and len(pair) == 2, "Expected two questions per image")
        for row in pair:
            _row(row)
        a, b = pair
        _require(a["tokens"] == b["tokens"][::-1], "True and foil token counts do not reverse")
        same = a["sites"] == b["sites"]
        _require(same or not tag.startswith("LA"), "Image-only selection changed")
        first, second = set(a["sites"]), set(b["sites"])
        order_changed += int(not same)
        set_changed += int(first != second)
        overlaps.append(len(first & second) / len(first | second))
        for q, row in enumerate(pair):
            scores = row["scores"]
            signature = (tuple(row["tokens"]), tuple(scores["T"]))
            _require(signatures.setdefault((i, q), signature) == signature,
                     "Misaligned token lengths or text-only control across checkpoints")
            if same:
                _require(scores["MN"] == scores["SN"] and scores["MR"] == scores["SR"],
                         "Identical ordered layouts changed recipient scores")
            for j, key in enumerate(_CONDITIONS):
                true, foil = scores[key]
                margins[i, q, j] = true - foil

    stats = dict(margins=dict(zip(_CONDITIONS, margins.mean(axis=(0, 1)).tolist(), strict=True)),
                 wins=dict(zip(_CONDITIONS, (margins > 0).sum(axis=(0, 1)).tolist(), strict=True)),
                 ties=dict(zip(_CONDITIONS, (margins == 0).sum(axis=(0, 1)).tolist(), strict=True)),
                 order_changed=order_changed, set_changed=set_changed, jaccard=math.fsum(overlaps)/_IMAGES)
    mn, sn, mr, sr, text = np.moveaxis(margins, -1, 0)
    support, native = mr - sr, mn - sn
    return stats, {"S": support, "O": native - support, "N": native, "V": mr - text}


def _intervals(columns):
    # Form contrasts before averaging the paired questions. Bootstrap the 64
    # resulting rows jointly, using #61's PCG64 stream but a four-test family.
    values = np.column_stack([x.mean(axis=1) for x in columns.values()])
    rng = np.random.Generator(np.random.PCG64(_SEED))
    draws = np.empty((_DRAWS, len(columns)))
    for start in range(0, _DRAWS, 250):
        block = draws[start:start+250]
        indices = rng.integers(_IMAGES, size=(len(block), _IMAGES))
        counts = np.zeros(indices.shape, dtype=np.int32)
        np.add.at(counts, (np.arange(len(block))[:, None], indices), 1)
        block[:] = counts @ values / _IMAGES
    tail = .025 / len(_PRIMARY)
    bounds = np.quantile(draws, [.025, .975, tail, 1-tail], axis=0, method="linear")
    _require(np.isfinite(bounds).all(), "Nonfinite interval")
    return {
        name: dict(mean=float(mean), lo=float(lo), hi=float(hi),
                   adj_lo=float(lower) if name in _PRIMARY else None,
                   adj_hi=float(upper) if name in _PRIMARY else None)
        for name, mean, (lo, hi, lower, upper) in zip(columns, values.mean(axis=0), bounds.T, strict=True)
    }


def summarize(panels):
    """Return aggregate margins and paired effects only, separately by seed.

    S = MR - SR, N = MN - SN, O = N - S, V = MR - T. LC-LX is the
    within-image difference of S. Wins and ties count individual questions
    (128); layout changes and mean Jaccard count image pairs (64).
    """
    _require(isinstance(panels, dict) and panels.keys() == set(_TAGS), "Expected all six fit tags")
    arms, columns, signatures = {}, {}, {}
    try:
        with np.errstate(over="raise", invalid="raise"):
            for tag in _TAGS:
                arms[tag], terms = _arm(tag, panels[tag], signatures)
                columns.update({f"{tag}/{key}": x for key, x in terms.items()})
            for seed in (42, 43):
                columns[f"LC-LX{seed}/S"] = columns[f"LC{seed}/S"] - columns[f"LX{seed}/S"]
            effects = _intervals(columns)
    except (FloatingPointError, OverflowError):
        raise ValueError("Unrepresentable log margin or paired effect") from None
    return dict(images=_IMAGES, seeds=[42, 43], draws=_DRAWS, bootstrap_seed=_SEED,
                family_size=len(_PRIMARY), passed=all(effects[k]["adj_lo"] > 0 for k in _PRIMARY),
                arms=arms, effects=effects)
