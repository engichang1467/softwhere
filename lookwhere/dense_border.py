"""Border-constrained gap-8 on the original K72 panel, with independent replay checks."""

import numpy as np

from .dense_conditioning import READOUTS
from .dense_disruption import K, require_d2
from .dense_hybrid import METHODS as HISTORICAL, replace, vacancies
from .dense_ownership import check_gaps, reference as previous_reference


METHODS = ("soft_native", "soft_gap8", "soft_cap8",
           "matched_native", "matched_gap8", "matched_cap8", "grid", "random_d2")
CONTROLS = [0, 1, 3, 4, 6, 7]
PREVIOUS = [HISTORICAL.index(METHODS[j]) for j in CONTROLS]
PROFILES = ("soft_gap8", "soft_cap8", "matched_gap8", "matched_cap8")
PAIRS = ((0, 4), (3, 1))


def depth(sites):
    row, col = np.divmod(sites, 37)
    return np.minimum.reduce([row, col, 36-row, 36-col])


def binding(panel, start, maps):
    slots = vacancies(maps, 8)
    count = (depth(panel[:, start:start+3, slots]) == 0).sum(-1)
    return count[:, 1] > count[:, 0]


def audit_panel(panel, keys, seed):
    """Replay both greedy rules from coordinates, independent of the fast path."""
    if panel.shape != (len(keys), len(METHODS), K) or seed not in (42, 43):
        raise ValueError("Wrong border panel dimensions or seed")
    require_d2(panel)
    check_gaps(panel[:, [0, 1, 3, 4]])
    check_gaps(panel[:, [0, 2, 3, 5]], capped=True)
    for start, maps in PAIRS:
        same = (panel[:, start+1] == panel[:, start+2]).all(-1)
        if not np.array_equal(same, ~binding(panel, start, maps)):
            raise ValueError("Cap changed a nonbinding layout or missed a binding one")
        outer = (depth(panel[:, start:start+3]) == 0).sum(-1)
        if np.any(outer[:, 2] > outer[:, 0]):
            raise ValueError("Exceeded the native border count")


def reference(base, source, seed, role):
    """Use the full shape-matched PR 45 reference, then insert two new columns."""
    ref = previous_reference(base, source, seed, role)
    keys = source["ids"]
    panel = np.empty((len(keys), len(METHODS), K), dtype=np.int64)
    panel[:, CONTROLS] = ref["sites"][:, PREVIOUS]
    for start, maps in PAIRS:
        for row, key in zip(panel, keys, strict=True):
            row[start+2] = replace(row[start], maps, "cap8", key, seed)
    audit_panel(panel, keys, seed)
    units = [source["scenes"][k] for k in keys]
    if len(set(units)) != 2010:
        raise ValueError("Unexpected scene count")
    ref.update(panel=panel, units=units, clusters=dict(scenes=2010, units=2010))
    return ref


def verify_cells(panels, masks, source, ref, role):
    n = len(masks)
    if n not in (259, 2019) or not np.array_equal(masks[:, CONTROLS], ref["masks"][:n, PREVIOUS]):
        raise ValueError("Changed control masks or population")
    pixels = ref["counts"][:n, 0].sum((1, 2))
    for j, name in enumerate(READOUTS):
        data = panels[name]
        if (data["ids"].tolist() != source["ids"][:n]
                or not np.array_equal(data["sites"], ref["panel"][:n])
                or not (data["counts"].sum((2, 3)) == pixels[:, None]).all()):
            raise ValueError("Changed recipient, selection or pixel population")
        if (j == 0 or role == "score") and not np.array_equal(
                data["counts"][:, CONTROLS], ref["dense" if j else "counts"][:n, PREVIOUS]):
            raise ValueError("Control counts differ from PR 45")
        for start, maps in PAIRS:
            off = ~binding(data["sites"], start, maps)
            for array in (masks, data["counts"]):
                if not np.array_equal(array[off, start+1], array[off, start+2]):
                    raise ValueError("Predictions changed with an inactive cap")
