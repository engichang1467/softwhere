"""Post hoc component coverage on one authenticated PR55 crowded image.

Each row is an execution order of the four maps, in itertools.permutations
order. Bit m of a column selects the live replay (R) scores for identity m.
The other maps use live exchange (E). Map identities stay fixed under reordering.
No model or archive access. These counts describe stored-score substitutions
and cannot establish a training effect or a change in dense accuracy.
"""

import numpy as np


def _validate(labels, sites, expected_e, expected_r):
    if (not isinstance(labels, np.ndarray) or labels.shape != (1369,)
            or labels.dtype != np.int16):
        raise ValueError("Expected one int16 component grid")
    count = int(labels.max()) + 1
    if labels.min() < -1 or not 6 <= count <= labels.size // 3:
        raise ValueError("Expected a crowded component grid")
    sizes = np.bincount(labels[labels >= 0], minlength=count)
    if sizes.min() < 3 or sizes.max() > 25:
        raise ValueError("Expected contiguous components of 3 to 25 cells")

    if (not isinstance(sites, np.ndarray) or sites.shape != (24, 16, 72)
            or sites.dtype.kind != "i" or sites.min() < 0 or sites.max() >= labels.size):
        raise ValueError("Expected 24 by 16 signed K72 layouts in grid range")
    for col, archived in ((0, expected_e), (15, expected_r)):
        if (not isinstance(archived, np.ndarray) or archived.dtype != np.int64
                or archived.shape != (72,) or not np.array_equal(sites[0, col], archived)):
            raise ValueError("Ordered native endpoint disagrees with archive")
    ordered = np.sort(sites, axis=-1)
    if np.any(ordered[..., 1:] == ordered[..., :-1]):
        raise ValueError("Repeated site in a layout")
    return count


def _count(mask):
    return mask.sum(axis=-1, dtype=np.int64)


def evaluate(labels: np.ndarray, sites: np.ndarray, expected_e: np.ndarray,
             expected_r: np.ndarray) -> dict[str, np.ndarray]:
    """Return five int64 [24,16] count arrays for the parent to aggregate.

    The caller authenticates row alignment, labels and archived native picks,
    and checks all D2 layouts and the order/subset construction. Here each
    eligible component earns one hit on its first visit and one duplicate per
    later visit. Off counts every pick outside the eligible components.

    Gained and lost are distinct components relative to column 0 of the SAME
    execution order. Positive gained minus lost means more covered components
    than E. Rows are repeated interventions on one image. Sum counts before
    dividing by the common number of eligible components for pooled recall.
    """
    count = _validate(labels, sites, expected_e, expected_r)
    visits = labels[sites]
    # The final column absorbs -1. Repeated writes only ever set True.
    touched = np.zeros((24, 16, count + 1), dtype=bool)
    np.put_along_axis(touched, visits, True, axis=-1)
    covered = touched[..., :count]
    base = covered[:, :1, :]
    hits = _count(covered)
    gained = _count(covered & ~base)
    lost = _count(base & ~covered)

    # Count repeated visits independently of the component membership table.
    visits.sort(axis=-1)
    duplicates = _count((visits[..., 1:] >= 0) & (visits[..., 1:] == visits[..., :-1]))
    off = _count(visits == -1)
    if (np.any(hits + duplicates + off != 72) or np.any(gained[:, 0]) or np.any(lost[:, 0])
            or np.any(gained > hits) or np.any(lost > hits[:, :1])
            or np.any(hits[:, :1] + gained > count)
            or not np.array_equal(hits - hits[:, :1], gained - lost)):
        raise ValueError("Inconsistent visit or component turnover counts")

    # Check both native endpoints again with independent sets of component IDs.
    e = set(labels[expected_e].tolist()) - {-1}
    r = set(labels[expected_r].tolist()) - {-1}
    if (hits[0, 0], hits[0, 15], gained[0, 15], lost[0, 15]) != (
            len(e), len(r), len(r - e), len(e - r)):
        raise ValueError("Native coverage disagrees with archived picks")
    return dict(hits=hits, gained=gained, lost=lost, duplicates=duplicates, off=off)
