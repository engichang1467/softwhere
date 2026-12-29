from collections import Counter
from itertools import product
from math import comb


def require(condition, message):
    if not condition:
        raise ValueError(message)


def binary_pair(values):
    return (
        type(values) in (list, tuple)
        and len(values) == 2
        and all(type(v) is bool for v in values)
    )


def strict(boxes, width, height, approvals, point, ties=(False, False)):
    """A tied decision is represented by False plus a separate tie flag."""
    require(type(width) is type(height) is int and min(width, height) > 0,
            "Invalid dimensions")
    require(type(boxes) in (list, tuple) and len(boxes) == 2,
            "Expected two boxes")
    require(binary_pair(approvals) and binary_pair(ties),
            "Expected binary approval and tie pairs")
    require(not any(a and t for a, t in zip(approvals, ties)),
            "Unresolved offer cannot be approved")

    for box in boxes:
        require(type(box) in (list, tuple) and len(box) == 4
                and all(type(v) is int for v in box),
                "Invalid box coordinates")
        x1, y1, x2, y2 = box
        require(0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height,
                "Invalid box extent")

    a, b = boxes
    require(min(a[2], b[2]) <= max(a[0], b[0])
            or min(a[3], b[3]) <= max(a[1], b[1]),
            "Overlapping boxes")

    if point is None:
        return (False, False)

    require(type(point) is tuple and len(point) == 2
            and all(type(v) is int for v in point),
            "Expected an integer pixel tuple")
    x, y = point
    require(x in range(width) and y in range(height),
            "Point outside native raster")

    return tuple(
        approved and x in range(left, right) and y in range(top, bottom)
        for approved, (left, top, right, bottom) in zip(approvals, boxes)
    )


def eligibility(boxes, width, height, approvals, point, ties=(False, False)):
    """Luna-only eligibility. No reference classes or Astra inputs."""
    kept = strict(boxes, width, height, approvals, point, ties)
    return point is not None and any(approvals) and not any(kept)


def switches(before, after):
    """Signed offer-level changes, preserving simultaneous additions and removals."""
    require(binary_pair(before) and binary_pair(after), "Invalid decisions")
    return tuple(int(b) - int(a) for a, b in zip(before, after))


def audit(boxes, width, height, luna_approvals, luna_point,
          astra_approvals=None, astra_point=None, *, selected=True,
          luna_ties=(False, False), astra_ties=(False, False)):
    require(type(selected) is bool, "Invalid selection flag")

    luna = strict(boxes, width, height, luna_approvals, luna_point, luna_ties)
    conflict = tuple(
        luna_point is not None and approved and not retained
        for approved, retained in zip(luna_approvals, luna)
    )
    eligible = any(conflict) and not any(luna)

    if selected:
        astra = strict(boxes, width, height, astra_approvals,
                       astra_point, astra_ties)
        full = astra
        guard = tuple(
            luna[i] or (eligible and conflict[i] and astra[i])
            for i in range(2)
        )
    else:
        astra = None
        full = guard = luna

    require(sum(guard) <= 1 and sum(full) <= 1, "Dual retention")
    require(all(not luna[i] or guard[i] for i in range(2)),
            "Guard withdrew an existing approval")
    require(all(not guard[i] or luna_approvals[i] for i in range(2)),
            "Guard introduced an unapproved offer")
    require(luna_point is not None or not any(guard),
            "Guard reversed an abstention")

    return {
        "eligible": eligible,
        "conflict": conflict,
        "luna": luna,
        "astra": astra,
        "guard": guard,
        "full": full,
        "guard_switch": switches(luna, guard),
        "full_switch": switches(luna, full),
    }


def schedules(eligible, frozen_random_order, frozen_uncertainty_order):
    """Orders are complete permutations of prompt indices, best first."""
    n = 1024
    require(len(eligible) == n and all(type(v) is bool for v in eligible),
            "Invalid eligibility vector")

    for order in (frozen_random_order, frozen_uncertainty_order):
        require(len(order) == n and all(type(i) is int for i in order)
                and sorted(order) == list(range(n)),
                "Invalid frozen permutation")

    count = sum(eligible)
    k = min(count, 112)
    guard = tuple(i for i in frozen_random_order if eligible[i])[:k]
    uncertainty = tuple(frozen_uncertainty_order[:k])
    uniform = tuple(frozen_random_order[:k])
    union = frozenset(guard) | frozenset(uncertainty) | frozenset(uniform)

    require(len(guard) == len(uncertainty) == len(uniform) == k,
            "Quota mismatch")
    require(all(eligible[i] for i in guard), "Guard filler prohibited")
    require(k <= len(union) <= min(3*k, n), "Invalid dispatch union")

    return {
        "eligible_count": count,
        "quota": k,
        "overflow": count > 112,
        "descriptive_only": count > 112,
        "guard": guard,
        "uncertainty": uncertainty,
        "uniform": uniform,
        "dispatch_union": union,
        "uniform_subsets": comb(n, k),
    }


def synthetic_crosscheck():
    boxes = ((0, 0, 5, 5), (5, 0, 10, 5))
    points = (None, (0, 0), (4, 4), (5, 0), (9, 4),
              (0, 5), (10, 0), (11, 7))
    masks = tuple(product((False, True), repeat=2))
    states = tuple(product(masks, points))
    counts = Counter()

    # Independent geometric oracle for these particular synthetic boxes.
    def site(p):
        if p is None or p[1] >= 5 or p[0] >= 10:
            return None
        return int(p[0] >= 5)

    for (lr, lp), (ar, ap) in product(states, repeat=2):
        result = audit(boxes, 12, 8, lr, lp, ar, ap)

        li, ai = site(lp), site(ap)
        left = tuple(lr[i] and li == i for i in range(2))
        right = tuple(ar[i] and ai == i for i in range(2))
        eligible = lp is not None and any(lr) and not any(left)
        expected_guard = tuple(
            left[i] or (eligible and lr[i] and right[i])
            for i in range(2)
        )

        assert result["luna"] == left
        assert result["astra"] == right
        assert result["full"] == right
        assert result["guard"] == expected_guard
        assert result["eligible"] == eligible
        assert eligibility(boxes, 12, 8, lr, lp) == eligible

        swapped = audit(boxes[::-1], 12, 8, lr[::-1], lp, ar[::-1], ap)
        assert swapped["eligible"] == eligible
        for key in ("luna", "astra", "conflict", "guard", "full",
                    "guard_switch", "full_switch"):
            assert swapped[key] == result[key][::-1]

        unselected = audit(boxes, 12, 8, lr, lp, selected=False)
        assert unselected["guard"] == unselected["full"] == left
        assert unselected["guard_switch"] == (0, 0)
        assert unselected["full_switch"] == (0, 0)

        counts["combinations"] += 1
        counts["conflicts"] += any(result["conflict"])
        counts["eligible"] += eligible
        counts["guard_additions"] += result["guard_switch"].count(1)
        counts["guard_removals"] += result["guard_switch"].count(-1)
        counts["full_additions"] += result["full_switch"].count(1)
        counts["full_removals"] += result["full_switch"].count(-1)
        counts["full_offer_exchanges"] += set(result["full_switch"]) == {-1, 1}
        counts["eligible_full_additions"] += eligible and any(right)
        counts["guard_abstention_reversals"] += lp is None and any(result["guard"])

    assert counts == {
        "combinations": 1024,
        "conflicts": 544,
        "eligible": 416,
        "guard_additions": 64,
        "guard_removals": 0,
        "full_additions": 224,
        "full_removals": 224,
        "full_offer_exchanges": 32,
        "eligible_full_additions": 104,
        "guard_abstention_reversals": 0,
    }

    # A tied Luna approval cannot be recovered, even if Astra endorses it.
    tied = audit(boxes, 12, 8, (False, True), (0, 0),
                 (True, False), (0, 0), luna_ties=(True, False))
    assert tied["eligible"]
    assert tied["guard"] == (False, False)
    assert tied["full"] == (True, False)

    # Double approval with one retained sibling cannot trigger guarded rescue.
    sibling = audit(boxes, 12, 8, (True, True), (4, 4),
                    (True, True), (5, 0))
    assert any(sibling["conflict"]) and not sibling["eligible"]
    assert sibling["guard"] == (True, False)
    assert sibling["full_switch"] == (-1, 1)

    # An off-box approval may be restored only on the identical offer.
    for point, expected in (((0, 0), (True, False)),
                            ((5, 0), (False, False)),
                            (None, (False, False))):
        result = audit(boxes, 12, 8, (True, False), (11, 7),
                       (True, True), point)
        assert result["guard"] == expected

    random_order = list(reversed(range(1024)))
    uncertainty_order = list(range(1024))
    for n in (0, 1, 111, 112, 113, 1024):
        flags = [i < n for i in range(1024)]
        plan = schedules(flags, random_order, uncertainty_order)
        k = min(n, 112)
        assert plan["guard"] == tuple(reversed(range(n)))[:k]
        assert plan["quota"] == k
        assert plan["overflow"] == (n > 112)
        assert plan["descriptive_only"] == (n > 112)
        assert len(plan["dispatch_union"]) == len(
            set(plan["guard"]) | set(plan["uniform"]) | set(plan["uncertainty"])
        )

    return dict(counts)
