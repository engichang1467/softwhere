"""Post hoc PR55 dense mIoU decomposition and paired deletion diagnostics.

Call analyze once per seed on the verified calibration panel. Units are
percentage points (pp) except for miou_pct, which is in percent. Pair names
mean left minus right. The interaction subtracts the initial-label replay
advantage from the live replay advantage. It does not use the frozen head.

Pool intersection and union before averaging. An arm contributes
100 * IoU_c / (# nonempty unions in that arm) for class c, zero if absent.
Prediction-only classes count in the denominator. Five equal groups rank
all 150 classes by mean pooled union over the eight arms, ties in original
column order. Support includes predictions and is therefore post-treatment.
Groups are descriptive within a seed and need not match across seeds.
Only anonymous contributions sorted by value within each group are returned.

Each omission recomputes arm-specific class denominators. leave_one_scene
omits an entire linked group at once, including singleton groups in turn.
drop_linked removes every image of every nonsingleton group. one_per_scene
enumerates all ways to keep one member of each such group simultaneously.
These are paired sensitivity ranges conditional on the fitted heads, not
confidence intervals, retraining estimates or changes to the registered gate.
"""

from collections.abc import Mapping
from itertools import product
from math import fsum, prod

import numpy as np


_ARMS = ("control", "exchange", "replay", "live_exchange", "live_replay",
         "grid", "lookwhere", "frozen")
_LIVE = "live_replay-live_exchange"
_CONTRASTS = (_LIVE, "interaction", "live_replay-frozen", "live_replay-grid")
_CLASSES = 150
# Count only strict reversals. Treat roundoff-scale differences as ties for
# sign counts alone. Never round the contributions or omit them from sums.
_EPS = 1e-12


def _panel(arms, scenes):
    if not isinstance(arms, Mapping) or set(arms) != set(_ARMS):
        raise ValueError("Expected all eight PR55 arms")
    ids = np.asarray(scenes, dtype=object)
    if ids.ndim != 1 or not len(ids) or any(not isinstance(x, str) or not x.strip() for x in ids):
        raise ValueError("Expected one nonempty scene string per image")
    _, index, sizes = np.unique(ids, return_inverse=True, return_counts=True)
    if len(sizes) < 2:
        raise ValueError("At least two scenes are needed")
    for arm in arms.values():
        if not isinstance(arm, Mapping):
            raise ValueError("Invalid arm")
        for name in ("intersection", "union", "pixels", "correct", "hits", "targets"):
            v = arm.get(name)
            shape = (len(ids), _CLASSES) if name in ("intersection", "union") else (len(ids),)
            limit = {"hits": 72, "targets": 37**2 // 3}.get(name, 518**2)
            if (not isinstance(v, np.ndarray) or v.shape != shape or v.dtype.kind not in "iu"
                    or v.min() < 0 or v.max() > limit):
                raise ValueError(f"Invalid {name} counts")
        i, u = arm["intersection"], arm["union"]
        correct = i.sum(axis=1, dtype=np.int64)
        if ((i > u).any() or (u > arm["pixels"][:, None]).any()
                or not np.array_equal(correct, arm["correct"])
                or not np.array_equal(correct + u.sum(axis=1, dtype=np.int64),
                                      2 * arm["pixels"].astype(np.int64))
                or (arm["hits"] > arm["targets"]).any()):
            raise ValueError("Inconsistent image counts")
        if any(not np.array_equal(arm[k], arms["control"][k]) for k in ("pixels", "targets")):
            raise ValueError("Unpaired pixels or targets")
    linked = np.flatnonzero(sizes > 1)
    # The original 2019 images in 2010 scenes imply at most 2**9 choices.
    if prod(int(x) for x in sizes[linked]) > 512:
        raise ValueError("Too many representative choices for PR55")
    members = [np.flatnonzero(index == j) for j in linked]
    choices = np.asarray(list(product(*members)), dtype=np.intp)
    return index, sizes, linked, choices


def _iou(counts):
    i, u = counts[..., 0, :], counts[..., 1, :]
    present = u > 0
    return np.divide(i, u, out=np.zeros_like(i, dtype=np.float64), where=present), present


def _mean(sums, n):
    # Removing the last class with support leaves an undefined score.
    return 100 * np.divide(sums, n, where=n > 0, out=np.full(np.shape(sums), np.nan))


def _miou(counts):
    iou, present = _iou(counts)
    return _mean(iou.sum(axis=-1), present.sum(axis=-1))


def _arm(arm, index, sizes, linked, choices):
    counts = np.stack((arm["intersection"], arm["union"]), axis=1).astype(np.int64, copy=False)
    groups = np.zeros((len(sizes), 2, _CLASSES), dtype=np.int64)
    np.add.at(groups, index, counts)
    total = groups.sum(axis=0)
    iou, present = _iou(total)
    n = int(present.sum())
    if not n:
        raise ValueError("No valid pixels in the full panel")
    score = float(_miou(total))
    parts = 100 * iou / n
    omit = _mean(iou.sum() - iou, n - present.astype(np.int64))
    # Retain only scores for deletion cases. Never construct a scene-by-arm
    # tensor for the entire panel or return the private grouping.
    omitted = _miou(total - groups)
    singletons = total - groups[linked].sum(axis=0)
    representatives = np.broadcast_to(singletons, (len(choices), 2, _CLASSES)).copy()
    for selected in choices.T:
        representatives += counts[selected]
    return dict(score=score, parts=parts, present=n, union=total[1],
                leave_one_class=omit, leave_one_scene=omitted,
                drop_linked=float(_miou(singletons)), one_per_scene=_miou(representatives))


def _difference(scores, contrast, key):
    if contrast == "interaction":
        return (_difference(scores, _LIVE, key)
                - (scores["replay"][key] - scores["exchange"][key]))
    a, b = contrast.split("-")
    return scores[a][key] - scores[b][key]


def _composition(parts):
    pos, neg = parts > _EPS, parts < -_EPS
    return dict(delta_pp=fsum(parts), positive_pp=fsum(parts[parts > 0]),
                negative_pp=fsum(parts[parts < 0]), positive=int(pos.sum()),
                negative=int(neg.sum()), ties=int((~(pos | neg)).sum()))


def _range(values, full):
    finite = values[np.isfinite(values)]
    row = dict(evaluated=len(finite), undefined=len(values) - len(finite))
    positive, negative = int((finite > _EPS).sum()), int((finite < -_EPS).sum())
    changes = negative if full > _EPS else positive if full < -_EPS else 0
    return dict(**row, positive=positive, negative=negative, ties=len(finite)-positive-negative,
                sign_changes=changes, min_pp=float(finite.min()) if len(finite) else None,
                max_pp=float(finite.max()) if len(finite) else None,
                max_abs_change_pp=float(np.max(np.abs(finite-full))) if len(finite) else None)


def _report(scores, name, order):
    delta = _difference(scores, name, "score")
    parts = _difference(scores, name, "parts")
    composition = _composition(parts)
    strata = [dict(quintile=q, **_composition(parts[cols]), class_pp=np.sort(parts[cols]).tolist())
              for q, cols in enumerate(order, 1)]
    # The direct score difference uses the original PR55 order of operations.
    # Sums of separately scaled contributions can differ by floating point ulps.
    checks = (composition["delta_pp"], composition["positive_pp"] + composition["negative_pp"],
              fsum(r["delta_pp"] for r in strata), fsum(x for r in strata for x in r["class_pp"]))
    if any(abs(v - delta) > _EPS for v in checks) or any(
            sum(r[k] for r in strata) != composition[k] for k in ("positive", "negative", "ties")):
        raise ArithmeticError("Class composition failed to reconstruct pooled mIoU")
    drop = _difference(scores, name, "drop_linked")
    linked = dict(delta_pp=None, change_pp=None, sign_change=None)
    if np.isfinite(drop):
        linked = dict(delta_pp=drop, change_pp=drop-delta,
                      sign_change=(drop > _EPS and delta < -_EPS) or (drop < -_EPS and delta > _EPS))
    cases = {key: _range(_difference(scores, name, key), delta)
             for key in ("leave_one_class", "leave_one_scene", "one_per_scene")}
    return dict(delta_pp=delta, composition=composition, strata=strata, drop_linked=linked, **cases)


def analyze(arms, scenes):
    """Return aggregate-only, JSON-safe PR55 diagnostics for one aligned seed.

    Require the six integer count fields of dense_credit_stats per arm.
    Ignore all extra fields. The caller authenticates image order and split.
    All classes, including those absent in some arms, occupy a support rank.
    Ranges count undefined deletions separately. A change is deletion minus
    full-panel contrast. Ties within 1e-12 pp do not count as sign reversals.
    """
    index, sizes, linked, choices = _panel(arms, scenes)
    scores = {name: _arm(arms[name], index, sizes, linked, choices) for name in _ARMS}
    mean_union = np.mean([v["union"] for v in scores.values()], axis=0)
    order = np.argsort(mean_union, kind="stable").reshape(5, 30)
    support = [dict(quintile=q, classes=len(cols), min_mean_union=float(mean_union[cols[0]]),
                    max_mean_union=float(mean_union[cols[-1]])) for q, cols in enumerate(order, 1)]
    population = dict(images=len(index), scenes=len(sizes), linked_scenes=len(linked),
                      linked_images=int(sizes[linked].sum()), repeat_images=len(index)-len(sizes),
                      one_per_scene_choices=len(choices), classes=_CLASSES,
                      present_classes={a: row["present"] for a, row in scores.items()})
    return dict(population=population, miou_pct={a: row["score"] for a, row in scores.items()},
                support=support, contrasts={k: _report(scores, k, order) for k in _CONTRASTS})
