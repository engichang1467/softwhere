"""Exact retrospective component-coverage ceiling for frozen K72 layouts.

The witness is label-informed and must never enter model evaluation.
"""

import numpy as np


GRID = 37
N = GRID**2
K = 72
REPLACEMENTS = 8
_BITS = tuple(1 << i for i in range(N))
_ALL = (1 << N) - 1
_EDGE = sum(_BITS[i] for i in range(N)
            if i < GRID or i >= N - GRID or i % GRID in (0, GRID - 1))
_INTERIOR = _ALL ^ _EDGE


def _neighborhood(i):
    y, x = divmod(i, GRID)
    return sum(_BITS[a * GRID + b]
               for a in range(max(0, y - 1), min(GRID, y + 2))
               for b in range(max(0, x - 1), min(GRID, x + 2)))


_BLOCK = tuple(_neighborhood(i) for i in range(N))


def _ids(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


def _sites(values, size, name):
    a = np.asarray(values)
    if (a.shape != (size,) or a.dtype.kind not in "iu"
            or a.min() < 0 or a.max() >= N):
        raise ValueError(f"Expected {size} valid integer {name} sites")
    ids = a.tolist()
    if len(set(ids)) != size:
        raise ValueError(f"Duplicate {name} site")
    return ids


def _count(value, name):
    if (isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, np.integer))
            or not 0 <= value <= REPLACEMENTS):
        raise ValueError(f"Invalid {name}")
    return int(value)


def native_d2_conflicts(native):
    """Count unordered native pairs closer than Chebyshev distance two."""
    occupied = 0
    conflicts = 0
    for i in _sites(native, K, "native"):
        conflicts += (occupied & _BLOCK[i]).bit_count()
        occupied |= _BITS[i]
    return conflicts


def _pack(groups, limit, budget):
    """Select one legal representative per newly covered component.

    Each group is a disjoint bitset of sites with the same component ID.
    Branch on choosing each feasible representative or skipping the group.
    """
    best = ()

    def visit(options, path, left):
        nonlocal best
        if len(path) > len(best):
            best = path
        if len(best) == limit or len(path) == limit:
            return

        # Branch first on the component with fewest remaining choices.
        live = [g for g in options if g]
        live.sort(key=int.bit_count, reverse=True)
        interior = sum(bool(g & _INTERIOR) for g in live)
        rest = sum(live)  # Disjoint component masks.

        while live:
            # Border-only groups consume one unit of remaining allowance.
            upper = min(limit, len(path) + min(len(live), interior + left))
            if upper <= len(best):
                return

            group = live.pop()
            rest ^= group
            interior -= bool(group & _INTERIOR)
            seen = set()

            for cost, candidates in ((0, group & _INTERIOR),
                                     (1, group & _EDGE)):
                if cost > left:
                    continue
                for site in _ids(candidates):
                    available = rest & ~_BLOCK[site]
                    if left == cost:
                        available &= _INTERIOR

                    # Equivalent choices have identical future feasibility.
                    state = (cost, available)
                    if state in seen:
                        continue
                    seen.add(state)

                    visit([g & available for g in live],
                          path + (site,), left - cost)

                    if len(best) >= upper:
                        return
                    # A free, nonconflicting representative can always be
                    # added to any solution that skips this group.
                    if cost == 0 and available == rest:
                        return

            # Continuing the loop is the branch that skips this group.

    visit(groups, (), budget)
    return best


def solve(native, fixed, labels, remaining, border_remaining):
    """Return an optimal deterministic legal completion as flat int64 IDs.

    native contains all 72 original IDs. fixed contains the 64 anchors
    and the actual frozen insertion prefix. Labels are nonnegative
    component IDs, including zero, with -1 denoting background.

    Native conflicts involving discarded slots are harmless. A conflict
    among fixed sites makes the requested completion infeasible.
    """
    remaining = _count(remaining, "remaining count")
    budget = _count(border_remaining, "border allowance")
    original = _sites(native, K, "native")
    kept = _sites(fixed, K - remaining, "fixed")
    y = np.asarray(labels)
    if (y.shape != (N,) or y.dtype.kind not in "iu"
            or (y.dtype.kind == "i" and y.min() < -1)):
        raise ValueError("Expected 1369 integer component labels >= -1")

    originals = set(original)
    anchors = originals.intersection(kept)
    if len(anchors) != K - REPLACEMENTS:
        raise ValueError("Expected exactly 64 retained native anchors")

    blocked = 0
    for site in kept:
        if blocked & _BITS[site]:
            raise ValueError("Fixed sites violate D2")
        blocked |= _BLOCK[site]

    removed = originals - anchors
    prefix = set(kept) - anchors
    allowance = (sum(bool(_BITS[i] & _EDGE) for i in removed)
                 - sum(bool(_BITS[i] & _EDGE) for i in prefix))
    # Accept the exact remaining allowance or its equivalent clipped
    # to the number of vacant slots.
    if allowance < 0 or min(budget, remaining) != min(allowance, remaining):
        raise ValueError("Border allowance disagrees with fixed prefix")

    if remaining == 0:
        return np.empty(0, dtype=np.int64)

    forbidden = sum(_BITS[i] for i in original)
    legal = _ALL & ~(blocked | forbidden)
    if budget == 0:
        legal &= _INTERIOR

    values = y.tolist()
    covered = {values[i] for i in kept}
    covered.add(-1)
    groups = {}
    for site in np.flatnonzero(y >= 0).tolist():
        label = values[site]
        if label not in covered and legal & _BITS[site]:
            groups[label] = groups.get(label, 0) | _BITS[site]

    chosen = list(_pack(list(groups.values()), remaining, budget))

    # Filler cannot limit the optimum. Even with 71 occupied sites,
    # at most 71*9 + 72 of the 35*35 interior cells are excluded.
    # Interior fillers also consume no border allowance.
    free = legal & _INTERIOR
    for site in chosen:
        free &= ~_BLOCK[site]

    while len(chosen) < remaining:
        if not free:
            raise RuntimeError("Interior filler bound violated")
        site = (free & -free).bit_length() - 1
        chosen.append(site)
        free &= ~_BLOCK[site]

    return np.asarray(chosen, dtype=np.int64)
