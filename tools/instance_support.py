"""Frozen PR 117 candidate and synthetic witnesses. No loader or model invocation."""

import hashlib
import math

import numpy as np
from scipy.stats import rankdata

from tools.scale_verification import RADIUS
from tools.vg_retired_draw import canonical

SIDE = 352
IMAGE = 518
MIN_AREA = 256.0
TIE = 1e-12


def grid_box(rect):
    if rect is None:
        return None
    b = np.asarray(rect, dtype=np.float64)
    if b.shape != (4,) or not np.isfinite(b).all():
        raise ValueError("malformed rectangle")
    x, y, w, h = b
    if not (0 <= x < w <= IMAGE and 0 <= y < h <= IMAGE):
        raise ValueError("invalid clipped coordinates")
    return b * SIDE / IMAGE


def weights(rect):
    """Piecewise-constant pixel cells, exact fractional area, half-open rectangle."""
    lo = np.asarray(rect[:2])
    hi = np.asarray(rect[2:])
    start = np.arange(SIDE)[:, None]
    xy = np.maximum(0.0, np.minimum(start + 1, hi) - np.maximum(start, lo))
    return np.outer(xy[:, 1], xy[:, 0])


def exclusive(a, b):
    first = weights(a)
    second = weights(b)
    intersection = weights([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])
    out = np.stack((first, second)) - intersection
    if out.min() < -1e-9:
        raise ArithmeticError("overlap drift")
    out = np.maximum(out, 0.0)
    sizes = out.sum(axis=(1, 2))
    required = np.maximum(MIN_AREA, 0.10 * np.array([first.sum(), second.sum()]))
    return out, sizes, bool(np.all(sizes + 1.0e-9 >= required))


def field_result(fields, boxes):
    """Takes ONLY frozen query fields and two assigned clipped predictions."""
    x = np.asarray(fields)
    if x.dtype != np.float32 or x.shape != (2, SIDE, SIDE) or not np.isfinite(x).all():
        raise ValueError("invalid native fields")
    if len(boxes) != 2:
        raise ValueError("need two assigned regions")
    a, b = map(grid_box, boxes)
    peaks = []
    for v in x:
        j, i = divmod(int(np.argmax(v)), SIDE)
        peaks.append([(i + 0.5) * IMAGE / SIDE, (j + 0.5) * IMAGE / SIDE])
    result = {
        "peaks": peaks,
        "areas": None,
        "matrix": None,
        "margin": None,
        "spacing": False,
        "score": None,
        "accept": False,
    }
    if a is None or b is None:
        return result
    centers = [((z[0] + z[2]) / 2, (z[1] + z[3]) / 2) for z in boxes]
    spacing = math.dist(*centers) >= RADIUS and math.dist(*peaks) >= RADIUS
    result["spacing"] = spacing
    if spacing:
        result["score"] = max(math.dist(c, p) for c, p in zip(centers, peaks, strict=True))
    w, sizes, ok = exclusive(a, b)
    result["areas"] = sizes.tolist()
    if not ok:
        return result
    # SciPy may preserve the FP32 input dtype. Promote before subtracting
    # and normalizing ranks so a nominal tie is not changed by FP32 division.
    raw = rankdata(x.reshape(2, -1), axis=1, method="average")
    ranks = (np.asarray(raw, dtype=np.float64) - 0.5) / (SIDE * SIDE)
    means = ranks @ (w.reshape(2, -1) / sizes[:, None]).T
    diff = min(means[0, 0] - means[0, 1], means[1, 1] - means[1, 0])
    result.update(matrix=means.tolist(), margin=float(diff), accept=bool(spacing and diff > TIE))
    return result


def ranks(scores, keys, seed, setting, domain):
    """Opaque tie breakers, independent of the query and any label."""
    if not seed or not setting or domain not in ("calibration", "validation"):
        raise ValueError("require a precommitted domain")
    if len(keys) != len(scores) or len(set(keys)) != len(keys):
        raise ValueError("non-unique units")
    ties = [hashlib.sha256(canonical(["SW117", seed, setting, domain, k])).hexdigest() for k in keys]
    if len(set(ties)) != len(keys):
        raise ValueError("hash collision")
    values = []
    for d, u in zip(scores, ties, strict=True):
        if d is not None and not (0 <= d <= IMAGE * math.sqrt(2)):
            raise ValueError("bad score")
        values.append(None if d is None else (d, u))
    return values


def calibrate(scores, accept, keys, seed, setting):
    """Freeze exactly one operational threshold. Never pass reference outcomes."""
    if len(scores) != len(accept) or not all(isinstance(v, (bool, np.bool_)) for v in accept):
        raise ValueError("bad indicators")
    data = ranks(scores, keys, seed, setting, "calibration")
    if any(v and d is None for v, d in zip(accept, data, strict=True)):
        raise ValueError("ineligible approval")
    k = int(sum(accept))
    if k == 0:
        raise ValueError("stop: zero approvals")
    ordered = sorted(v for v in data if v is not None)
    return ("bounded", ordered[k - 1]) if k < len(ordered) else ("all", None)


def apply_cutoff(scores, keys, cutoff, seed, setting):
    data = ranks(scores, keys, seed, setting, "validation")
    if not isinstance(cutoff, tuple) or len(cutoff) != 2:
        raise ValueError("no committed cutoff")
    mode, value = cutoff
    if mode == "all" and value is None:
        return [v is not None for v in data]
    if mode != "bounded" or not isinstance(value, tuple) or len(value) != 2:
        raise ValueError("malformed cutoff")
    return [v is not None and v <= value for v in data]


def check_partitions(calibration, validation, exclusions):
    """Run before field acquisition. Each row is source, author and duplicate-component ID."""
    from tools.instance_power import CALIBRATION

    if len(calibration) != CALIBRATION or len(validation) != 10500:
        raise ValueError("insufficient units")
    for tag in ("source", "author", "component"):
        ids = [r[tag] for r in (*calibration, *validation)]
        if not all(ids) or len(set(ids)) != len(ids) or set(ids) & set(exclusions[tag]):
            raise ValueError("identity reused")


def operational_cutoff(scores, accept, keys, seed, setting):
    from tools.instance_power import CALIBRATION

    if len(keys) != CALIBRATION:
        raise ValueError("calibration size")
    return calibrate(scores, accept, keys, seed, setting)


def witness():
    """Two fields with the same maxima and peak locations but opposite assignments."""
    regions = np.array([[32, 80, 144, 272], [208, 80, 320, 272]], float)
    boxes = regions * IMAGE / SIDE
    signal = np.zeros((SIDE, SIDE), np.float32)
    signal[80:272, 32:144] = 1.0
    signal[80:272, 208:320] = -1.0
    # Reserve the two peak cells before flipping so even each histogram is equal.
    signal[176, [88, 264]] = 0.0
    a = np.stack([signal, -signal])
    b = -a
    for fields in (a, b):
        fields[0, 176, 88] = 2
        fields[1, 176, 264] = 2
    return boxes, a, b


def fixtures():
    boxes, a, b = witness()
    u = field_result(a, boxes)
    v = field_result(b, boxes)
    if u["peaks"] != v["peaks"] or not u["accept"] or v["accept"] or v["margin"] >= 0:
        raise ArithmeticError("bad witness")
    cases = {
        "supports_assignment": u,
        "opposes_assignment": v,
        "swap_queries": field_result(a[::-1], boxes),
        "co_permute": field_result(a[::-1], boxes[::-1]),
        "duplicate": field_result(a[[0, 0]], boxes),
        "constant": field_result(np.zeros_like(a), boxes),
        "containment": field_result(a, [boxes[0], [0, 0, IMAGE, IMAGE]]),
        "small": field_result(a, [[0, 0, 1, 1], boxes[1]]),
        "missing": field_result(a, [None, boxes[1]]),
        "monotone": field_result(3 * a + 7, boxes),
    }
    if {k for k, v in cases.items() if v["accept"]} != {
        "supports_assignment",
        "co_permute",
        "monotone",
    }:
        raise ArithmeticError("fixture outcome mismatch")
    if (
        cases["monotone"] != u
        or cases["duplicate"]["margin"] > TIE
        or abs(cases["constant"]["margin"]) > TIE
    ):
        raise ArithmeticError("rank or tie invariant")
    return {
        k: {
            "accepted": v["accept"],
            "margin": v["margin"],
            "means": v["matrix"],
            "spacing": v["spacing"],
        }
        for k, v in cases.items()
    }
