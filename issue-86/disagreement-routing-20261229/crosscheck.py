def independent_decisions(raw, click, boxes, astra_raw, astra_click):
    if len(raw) != 2 or len(astra_raw) != 2 or len(boxes) != 2:
        raise ValueError("expected two offers")

    if any(type(v) is not bool for v in (*raw, *astra_raw)):
        raise ValueError("invalid approval flags")

    for point in (click, astra_click):
        if point is not None and (
            type(point) is not tuple
            or len(point) != 2
            or any(type(v) is not int for v in point)
        ):
            raise ValueError("invalid click")

    for box in boxes:
        if len(box) != 4 or any(type(v) is not int for v in box):
            raise ValueError("invalid rectangle")
        if box[0] >= box[2] or box[1] >= box[3]:
            raise ValueError("empty rectangle")

    a, b = boxes
    if min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1]):
        raise ValueError("overlapping rectangles")

    def hits(point, box):
        return (
            point is not None
            and point[0] in range(box[0], box[2])
            and point[1] in range(box[1], box[3])
        )

    luna_hits = tuple(hits(click, box) for box in boxes)
    luna = tuple(raw[i] and luna_hits[i] for i in range(2))
    astra = tuple(astra_raw[i] and hits(astra_click, boxes[i]) for i in range(2))

    conflicts = tuple(
        click is not None and raw[i] and not luna_hits[i]
        for i in range(2)
    )
    trigger = any(conflicts)
    guard = luna if any(luna) else tuple(
        conflicts[i] and astra[i] for i in range(2)
    )

    return {
        "trigger": trigger,
        "luna": luna,
        "astra": astra,
        "guard": guard,
    }

def verify_plan(flags, random_rank, uncertainty_rank, indices):
    """Verify four frozen routing policies using only blind selection inputs."""
    from collections.abc import Mapping

    n, quota = 128, 32
    policies = {"fixed", "uncertainty", "conflict", "hybrid"}

    if type(flags) is not list or len(flags) != n:
        raise ValueError("Expected exactly 128 flags")
    if any(type(flag) is not bool for flag in flags):
        raise ValueError("Every flag must be a boolean")

    def preorder(ranks):
        if type(ranks) is not list or len(ranks) != n:
            raise ValueError("Expected exactly 128 rank positions")
        order = [None] * n
        for prompt, position in enumerate(ranks):
            if type(position) is not int or not 0 <= position < n:
                raise ValueError("Invalid rank position")
            if order[position] is not None:
                raise ValueError("Duplicate rank position")
            order[position] = prompt
        return order

    def partition(order):
        # Preserve the frozen preorder within both groups.
        triggered = [i for i in order if flags[i]]
        fillers = [i for i in order if not flags[i]]
        # Overflow truncates the trigger group. Shortfalls use ordered fillers.
        return (triggered + fillers)[:quota]

    random_order = preorder(random_rank)
    uncertainty_order = preorder(uncertainty_rank)

    expected = {
        "fixed": random_order[:quota],
        "uncertainty": uncertainty_order[:quota],
        "conflict": partition(random_order),
        "hybrid": partition(uncertainty_order),
    }

    if not isinstance(indices, Mapping) or set(indices) != policies:
        raise ValueError("Expected exactly the four registered policies")

    for policy, wanted in expected.items():
        selected = indices[policy]
        if type(selected) is not list or len(selected) != quota:
            raise ValueError(f"{policy}: expected exactly 32 selected prompts")
        if any(type(i) is not int or not 0 <= i < n for i in selected):
            raise ValueError(f"{policy}: invalid prompt index")
        if len(set(selected)) != quota:
            raise ValueError(f"{policy}: duplicate prompt index")
        if selected != wanted:
            raise ValueError(f"{policy}: selection or ordering differs from frozen policy")

    return True

from collections import Counter
from math import comb


def audit_hist(shifts, base, quota):
    """Count exact final-error frequencies for uniform selection of quota remaining prompts."""
    shifts = tuple(shifts)
    n = len(shifts)

    if n > 128:
        raise ValueError("Expected at most 128 remaining prompts")
    if type(base) is not int or not 0 <= base <= 256:
        raise ValueError("Invalid baseline error count")
    if type(quota) is not int or not 0 <= quota <= n:
        raise ValueError("Invalid remaining quota")
    if any(type(d) is not int or not -2 <= d <= 2 for d in shifts):
        raise ValueError("Each prompt shift must be an integer from -2 to 2")

    # Coefficient indexed by (selected prompts, total final errors).
    state = {(0, base): 1}
    remaining = n

    for delta, multiplicity in sorted(Counter(shifts).items()):
        remaining -= multiplicity
        coefficients = [
            comb(multiplicity, j)
            for j in range(min(multiplicity, quota) + 1)
        ]
        updated = Counter()

        for (selected, errors), frequency in state.items():
            lower = max(0, quota - selected - remaining)
            upper = min(multiplicity, quota - selected)

            for j in range(lower, upper + 1):
                key = (selected + j, errors + j * delta)
                updated[key] += frequency * coefficients[j]

        state = updated

    histogram = {
        errors: frequency
        for (selected, errors), frequency in state.items()
        if selected == quota and frequency > 0
    }

    total = comb(n, quota)
    if sum(histogram.values()) != total:
        raise ArithmeticError("Schedule count mismatch")

    # Each remaining prompt appears in exactly C(n-1, quota-1) subsets.
    inclusion_count = comb(n - 1, quota - 1) if quota else 0
    expected_first_moment = base * total + inclusion_count * sum(shifts)
    observed_first_moment = sum(
        errors * frequency for errors, frequency in histogram.items()
    )

    if observed_first_moment != expected_first_moment:
        raise ArithmeticError("Schedule first moment mismatch")

    return dict(sorted(histogram.items()))

import numpy as np


def audit_resampling(luna, astra, random_rank, uncertainty_rank, flag):
    luna = np.asarray(luna)
    astra = np.asarray(astra)
    random_rank = np.asarray(random_rank)
    uncertainty_rank = np.asarray(uncertainty_rank)
    flag = np.asarray(flag)

    for x in (luna, astra, random_rank, uncertainty_rank, flag):
        if x.shape != (128,):
            raise ValueError("Expected 128 entries per input")

    for x in (luna, astra):
        if x.dtype.kind not in "iu" or np.any(x < 0) or np.any(x > 2):
            raise ValueError("Expected integer error counts from zero to two")

    for x in (random_rank, uncertainty_rank):
        if x.dtype.kind not in "iuf" or not np.isfinite(x).all():
            raise ValueError("Expected finite numeric ranks")
        if np.unique(x).size != 128:
            raise ValueError("Expected a strict frozen ranking")

    if flag.dtype.kind != "b":
        raise ValueError("Expected boolean trigger flags")

    priority = np.empty(128, dtype=np.int16)
    priority[np.argsort(random_rank, kind="stable")] = np.arange(128)
    priority[~flag] += 128

    delta = astra.astype(np.int16) - luna.astype(np.int16)
    rng = np.random.default_rng(42)
    photos = np.empty((20000, 64), dtype=np.int16)

    for start, n in ((0, 32), (32, 16), (48, 16)):
        photos[:, start:start + n] = (
            start + rng.integers(0, n, size=(20000, n))
        )

    result = np.empty((20000, 2), dtype=np.float64)

    for start in range(0, 20000, 256):
        stop = min(start + 256, 20000)
        selected_photos = photos[start:stop]
        prompts = np.empty((stop - start, 128), dtype=np.int16)
        prompts[:, 0::2] = 2 * selected_photos
        prompts[:, 1::2] = 2 * selected_photos + 1

        changes = delta[prompts]
        d_order = np.argsort(priority[prompts], axis=1, kind="stable")
        u_order = np.argsort(uncertainty_rank[prompts], axis=1, kind="stable")

        d_change = np.take_along_axis(
            changes, d_order[:, :32], axis=1
        ).sum(axis=1, dtype=np.int32)
        u_change = np.take_along_axis(
            changes, u_order[:, :32], axis=1
        ).sum(axis=1, dtype=np.int32)
        uniform_change = changes.sum(axis=1, dtype=np.int32) * (32 / 128)

        result[start:stop, 0] = (d_change - uniform_change) * (100 / 256)
        result[start:stop, 1] = (d_change - u_change) * (100 / 256)

    return result
