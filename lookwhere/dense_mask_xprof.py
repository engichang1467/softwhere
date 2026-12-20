"""Assign all 64 serial profiles, rotating hardware between seeds."""

from .dense_mask_request import VARIANTS
from .dense_physical import METHODS


def targets(seed, role):
    if seed not in (42, 43) or role not in {f"P{n}" for n in range(8)}:
        raise ValueError("Invalid mask profiling group")
    half, rotation = divmod(int(role[1]), 4)
    return [f"{VARIANTS[(rank + rotation) % 4]}__{METHODS[4*half + (rank + seed - 42) % 4]}"
            for rank in range(4)]
