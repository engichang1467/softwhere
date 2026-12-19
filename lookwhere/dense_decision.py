"""Offline arithmetic for the single registered post-Study-B confirmation.

The loader and auditor must independently establish provenance, frozen model
and split identities, draw independence, eligibility, power and scene linkage.
The checker cannot verify elapsed-time boundaries, warmup, synchronization,
arm randomization, retained stalls or independence of timing blocks.
"""

from collections.abc import Mapping
import hashlib
import json

import numpy as np

from .dense_operating_point import ANCHOR, BUDGETS, EXTERNAL, SEEDS, _unique_fields
from .dense_stats import FAMILY_SIZE, TAIL, paired_latency, paired_miou


_CLASSES = {"unseen_ade150": 150, "coco_stuff_transfer": 171}
_CANDIDATE = "softwhere"
_INTERNAL = ("softwhere_d2", "single_exchange")
_TIMED = (_CANDIDATE, *EXTERNAL)
_ALL = (*_TIMED, *_INTERNAL)


def _validate_lock(locked_k, inference_ids):
    if (not isinstance(locked_k, Mapping) or set(locked_k) != set(_ALL)
            or any(type(k) is not int or k not in BUDGETS for k in locked_k.values())
            or locked_k["lookthere_native"] != ANCHOR
            or any(locked_k[arm] != locked_k[_CANDIDATE] for arm in _INTERNAL)):
        raise ValueError("Expected all six registered budgets and both controls at the candidate K")
    identities = [inference_ids[s][arm] for s in SEEDS for arm in _ALL]
    if (any(not isinstance(i, str) or not i.strip() for i in identities)
            or len(set(identities)) != len(identities)):
        raise ValueError("Expected a distinct locked inference identity per seed and policy")


def _ordered_ids(row, timed):
    ids = np.asarray(row.get("ids"), dtype=object)
    scenes = np.asarray(row.get("scene_ids"), dtype=object)
    shape = (32, 32) if timed else (ids.size,)
    if not ids.size or ids.shape != shape or scenes.shape != shape:
        raise ValueError("Expected aligned sample and scene IDs, [N] or [32,32] for timing")
    samples, groups = tuple(ids.flat), tuple(scenes.flat)
    for key in (*samples, *groups):
        if isinstance(key, (bool, np.bool_)) or not isinstance(key, (str, int, np.integer)) or key == "":
            raise ValueError("Invalid sample or scene ID")
    if len(set(samples)) != ids.size or (timed and len(set(groups)) != ids.size):
        raise ValueError("Repeated sample or repeated timing scene")
    return samples, groups


def _counts(row, arm, n, classes):
    data = np.asarray(row.get("counts"))
    native = arm == "lookthere_native"
    shape = (n, 3, 2, classes) if native else (n, 2, classes)
    if (data.shape != shape or data.dtype.kind not in "iu" or (data < 0).any()
            or (data[..., 0, :] > data[..., 1, :]).any()):
        raise ValueError(f"Expected integer intersections and unions of shape {shape} for {arm}")
    # Check every raw draw. Opposite pixel-count errors could cancel in a mean.
    twice = data.sum(axis=(-1, -2), dtype=np.int64)
    if ((twice % 2).any() or (data[..., 1, :].max(axis=-1) > twice // 2).any()
            or (native and (twice != twice[:, :1]).any())):
        raise ValueError("Inconsistent valid pixel counts")
    if native:
        return data.mean(axis=1, dtype=np.float64), twice[:, 0]
    return data, twice


def _validated_inputs(accuracy, latency, locked_k, inference_ids, classes):
    for records, arms in ((accuracy, _ALL), (latency, _TIMED), (inference_ids, _ALL)):
        if (not isinstance(records, Mapping) or set(records) != set(SEEDS)
                or any(not isinstance(s, (int, np.integer)) for s in records)
                or any(not isinstance(r, Mapping) or set(r) != set(arms) for r in records.values())):
            raise ValueError("Expected seeds 42 and 43 with exactly the registered policies")
    _validate_lock(locked_k, inference_ids)
    counts, times = {}, {}
    panels = {}
    pixels = None
    for timed, records, arms in ((False, accuracy, _ALL), (True, latency, _TIMED)):
        for seed in SEEDS:
            for arm in arms:
                row = records[seed][arm]
                if (not isinstance(row, Mapping) or not isinstance(row.get("inference_id"), str)
                        or row["inference_id"] != inference_ids[seed][arm]
                        or type(row.get("k")) is not int or row["k"] != locked_k[arm]):
                    raise ValueError("Evidence differs from locked inference identity or K")
                panel = _ordered_ids(row, timed)
                if panels.setdefault(timed, panel) != panel:
                    raise ValueError("Ordered sample or scene IDs differ across policies or seeds")
                if timed:
                    ms = np.asarray(row.get("ms"))
                    if (ms.shape != (32, 32) or ms.dtype.kind not in "iuf"
                            or not np.isfinite(ms).all() or (ms <= 0).any()):
                        raise ValueError("Expected positive finite [32,32] request times")
                    times[seed, arm] = ms
                else:
                    counts[seed, arm], valid = _counts(row, arm, len(panel[0]), classes)
                    if pixels is not None and not np.array_equal(valid, pixels):
                        raise ValueError("Valid pixel counts differ across policies or seeds")
                    pixels = valid
    samples, scenes = panels[False]
    if len({s for s, valid in zip(scenes, pixels, strict=True) if valid}) < 2:
        raise ValueError("A scene bootstrap requires at least two scenes with valid pixels")
    scene_by_id = dict(zip(samples, scenes, strict=True))
    if any(scene_by_id.get(i, s) != s for i, s in zip(*panels[True], strict=True)):
        raise ValueError("A sample has different scene IDs across endpoints")
    return counts, times, scenes


def _accuracy(candidate, reference, scenes, margin):
    def paired(draws):
        return paired_miou(candidate, reference, groups=scenes, draws=draws, seed=42,
                           tail=TAIL, margin_pp=margin)

    primary = paired(20_000)
    near = margin - 0.05 <= primary["adjusted_low_pp"] <= margin + 0.05
    recheck = paired(100_000) if near else None
    return dict(primary=primary, recheck=recheck,
                passed=primary["passed"] and (not near or recheck["passed"]))


def decide_confirmation(accuracy, latency, *, route, locked_k, inference_ids):
    """Return all 16 comparisons and their conjunction. Invalid evidence raises ValueError.

    This is arithmetic only. Use decide_registered_confirmation for the research result.
    Use the registered route and point["locked_k"]. Index accuracy, latency and
    frozen inference_ids by integer seed then policy. Each identity is an opaque
    string binding fit, route, policy, precision, readout and deployment setting.
    Both result rows contain inference_id, k, ids and scene_ids. For native
    LookThere, k=219 is an anchor only. Accuracy adds integer counts [N,2,C]
    or [N,3,2,C] for native draws. Timing adds ms [32,32], with IDs the same
    shape. Each endpoint requires a common ordered panel across all fits.
    Timing uses 1,024 distinct scenes. Shared sample IDs must agree on scene.
    """
    if not isinstance(route, str) or route not in _CLASSES:
        raise ValueError("Expected one independent confirmation route")
    classes = _CLASSES[route]
    counts, times, scenes = _validated_inputs(accuracy, latency, locked_k, inference_ids, classes)
    scores, speed = {}, {}
    for seed in SEEDS:
        scores[seed] = {
            arm: _accuracy(counts[seed, _CANDIDATE], counts[seed, arm], scenes,
                           0.5 if arm in EXTERNAL else 0.0)
            for arm in (*EXTERNAL, *_INTERNAL)
        }
        speed[seed] = {arm: paired_latency(times[seed, _CANDIDATE], times[seed, arm]) for arm in EXTERNAL}
    passed = all(test["passed"] for family in (scores, speed) for seed in SEEDS for test in family[seed].values())
    return dict(route=route, classes=classes, family_size=FAMILY_SIZE, tail=TAIL,
                accuracy=scores, latency=speed, passed=passed, scope="arithmetic_only")


def decide_registered_confirmation(accuracy, latency, *, registration, expected_sha, commit,
                                   groups, manifest_path, inference_ids):
    """Bind the arithmetic to previously approved private panels, without publishing their IDs.

    Supply the public registration digest and the separately locked inference identities.
    Eligibility review and verification of the actual image bytes remain independent checks.
    """
    from .dense_protocol import verify_registration

    seal = verify_registration(registration, expected_sha, commit, groups)
    route = seal["route"]
    if route not in _CLASSES:
        raise ValueError("Exploratory runs cannot establish confirmation")

    # Check the exact bytes we parse, even if a file changed after the preflight.
    def checked_json(path, checksum):
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != checksum:
            raise ValueError("Digest differs from the registered evidence")
        value = json.loads(data, object_pairs_hook=_unique_fields)
        if not isinstance(value, dict):
            raise ValueError("Expected an object for registered evidence")
        return value

    eligibility = checked_json(registration.parent / "eligibility.json", seal["evidence"]["eligibility"])
    checksum = eligibility["sealed_manifest_sha256"]
    manifest = checked_json(manifest_path, checksum)
    if manifest.get("route") != route:
        raise ValueError("Confirmation route differs from the sealed manifest")
    for name, records in (("accuracy", accuracy), ("latency", latency)):
        expected = manifest.get(name)
        rows = records.get(SEEDS[0]) if isinstance(records, Mapping) else None
        reference = rows.get(_CANDIDATE) if isinstance(rows, Mapping) else None
        if not isinstance(expected, Mapping) or not isinstance(reference, Mapping):
            raise ValueError(f"Missing registered {name} panel")
        timed = name == "latency"
        if _ordered_ids(reference, timed) != _ordered_ids(expected, timed):
            raise ValueError(f"Ordered {name} panel differs from the sealed manifest")

    # _validated_inputs checks that all other arms and seeds use those exact panels.
    result = decide_confirmation(accuracy, latency, route=route,
                                 locked_k=seal["point"]["locked_k"], inference_ids=inference_ids)
    return dict(result, scope="registered_panels", registration_sha256=expected_sha,
                sealed_manifest_sha256=checksum)
