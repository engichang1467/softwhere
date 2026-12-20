"""Post hoc decomposition of a PR55 pooled dense mIoU contrast.

Use three disjoint groups fixed by the original eligible component count
before selection (0..2, 3..5, >=6). The caller pairs images and applies the
same whole-scene multiplicities to both policies. Only aggregate class
counts enter this calculation. The mixed tables describe an accounting
exercise and imply no deployable choice rule or causal effect.
"""

import numpy as np


# Predecessor masks, in order of subset size, for each of the three groups.
_BEFORE = np.array([[0, 2, 4, 6], [0, 1, 4, 5], [0, 1, 2, 3]])
_AFTER = _BEFORE + np.array([[1], [2], [4]])


def _validate(x):
    if (not isinstance(x, np.ndarray) or np.ma.isMaskedArray(x) or x.ndim < 3
            or x.shape[-3:-1] != (3, 2) or not x.size
            or x.dtype not in (np.int64, np.float64)):
        raise ValueError("Expected nonempty int64 or float64 counts [...,3,2,C]")
    if x.dtype == np.float64 and (not np.isfinite(x).all() or (x != np.floor(x)).any()):
        raise ValueError("Counts must be finite and integer-valued")
    if (x < 0).any() or (x[..., 0, :] > x[..., 1, :]).any():
        raise ValueError("Require 0 <= intersection <= union")


def _paired(a, b):
    _validate(a)
    _validate(b)
    if a.shape != b.shape:
        raise ValueError("Paired counts must have identical shapes")
    # Every integer in a per-group pixel check (2*C terms) or any pooled
    # class count (3 terms) is then exactly representable by float64.
    limit = 2**53 // max(2*a.shape[-1], 3)
    if a.max() <= limit and b.max() <= limit:
        a, b = a.astype(np.float64, copy=False), b.astype(np.float64, copy=False)
    else:
        # Preserve very large integral inputs without int64 overflow or
        # accidentally matching two pixel counts rounded to one float.
        exact = np.frompyfunc(int, 1, 1)
        a, b = exact(a), exact(b)
    mass = a.sum(axis=(-2, -1))
    if (mass % 2 != 0).any() or not np.array_equal(mass, b.sum(axis=(-2, -1))):
        raise ValueError("Expected matching integral valid pixel counts within every group")
    return a, b


def _values(a, b):
    # Each step appends the masks with the next group bit set. All leading
    # axes are batched. Only three groups are added, regardless of draw count.
    pooled = np.stack((b[..., 0, :, :], a[..., 0, :, :]), axis=-3)
    for g in (1, 2):
        pooled = np.concatenate((pooled + b[..., g:g+1, :, :],
                                 pooled + a[..., g:g+1, :, :]), axis=-3)
    intersection, union = pooled[..., 0, :], pooled[..., 1, :]
    present = union > 0
    classes = present.sum(axis=-1)
    if (classes == 0).any():
        raise ValueError("Undefined pooled mIoU for an entirely void draw")
    ratios = np.divide(intersection, union, where=present, out=np.zeros_like(intersection))
    return 100.0 * (ratios.sum(axis=-1, dtype=np.float64) / classes)


def allocate(a: np.ndarray, b: np.ndarray) -> dict[str, np.ndarray]:
    """Allocate candidate A minus baseline B on the original full metric.

    Each input has shape (...,3,2,C), with intersections first and unions
    second. All eight subsets pool counts over groups before dividing.
    A class with zero union in a given subset is omitted in that subset.
    Empty groups receive zero effect. Any entirely void draw raises ValueError.

    values[..., mask] is mIoU in percent with A on set bits and B elsewhere.
    effects[..., g] is the exact three-player Shapley contribution in pp.
    gap is the full A-B change in pp, a 0-D array for unbatched inputs.
    """
    a, b = _paired(a, b)
    values = _values(a, b)
    delta = values[..., _AFTER] - values[..., _BEFORE]
    # Among six insertion orders, empty and full predecessor sets occur
    # twice each and each singleton occurs once.
    effects = (2*(delta[..., 0] + delta[..., 3]) + (delta[..., 1] + delta[..., 2])) / 6
    gap = np.asarray(values[..., 7] - values[..., 0])
    if not np.allclose(effects.sum(axis=-1), gap, rtol=0, atol=1e-12):
        raise ArithmeticError("Group contributions do not reconcile to pooled mIoU")
    return dict(values=values, effects=effects, gap=gap)
