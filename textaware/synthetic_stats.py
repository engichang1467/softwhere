"""One-sided paired bootstrap for the synthetic TextAware controls."""

from collections.abc import Sequence

import numpy as np


def paired_summary(
    values: Sequence[float] | np.ndarray, *, draws: int = 20_000, seed: int = 42
) -> dict[str, int | float]:
    """Resample complete units. Callers pair outcomes and collapse each block first.

    Use one entry per reciprocal donor block (reader) or photograph (menu).
    The returned mean and lower bound have the same units as the inputs.
    """
    if type(draws) is not int or draws < 1 or type(seed) is not int or seed < 0:
        raise ValueError("draws must be a positive integer and seed a nonnegative integer")
    x = np.asarray(values)
    if x.ndim != 1 or x.size == 0 or x.dtype.kind not in "iuf":
        raise ValueError("expected a nonempty vector of paired numeric differences")
    x = x.astype(np.float64, copy=False)
    if not np.isfinite(x).all():
        raise ValueError("paired differences must be finite")

    rng = np.random.default_rng(seed)
    means = np.empty(draws, dtype=np.float64)
    for start in range(0, draws, 128):
        chunk = means[start : start + 128]
        indices = rng.integers(x.size, size=(chunk.size, x.size))
        chunk[:] = x[indices].mean(axis=1)
    return {
        "n": int(x.size),
        "mean": float(x.mean()),
        "lower95": float(np.quantile(means, 0.05, method="linear")),
    }
