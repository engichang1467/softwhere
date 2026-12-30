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


