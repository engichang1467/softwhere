"""Independent PR #54 target-slot and rank-zero history checks."""

from hashlib import blake2b
from itertools import pairwise

import numpy as np


STEPS, RANKS, LOCAL = 568, 4, 8


def _ordered(ids, seed):
    # Recover the seed from the fit permutation, independently of the slots.
    order = ((blake2b(f"{seed}:train:{key}".encode(), digest_size=16).digest(), key) for key in ids)
    return all(a < b for a, b in pairwise(order))


def _slot(seed, position, key):
    batch = position // (RANKS * LOCAL)
    clock = 8 * (batch // 8)
    draw = blake2b(f"{seed}:{clock}:{key!r}".encode(), digest_size=16)
    return int.from_bytes(draw.digest(), "big") % 72


def check_labels(train, blocks, history) -> int:
    """Check every fit decision, including rejections, and return the training seed.

    Pass the four loaded caches in rank order and history["targets"]. Compare
    the returned seed with the receipt. Only rank zero logged target counts.
    """
    ids = [getattr(row, "id", None) for row in train]
    if (len(ids) != STEPS * RANKS * LOCAL or any(type(k) is not str or not k for k in ids)
            or len(set(ids)) != len(ids)):
        raise ValueError("Incomplete or duplicate training IDs")
    seeds = [seed for seed in (42, 43) if _ordered(ids, seed)]
    if len(seeds) != 1:
        raise ValueError("Expected a unique registered training order")
    seed = seeds[0]
    if len(blocks) != RANKS or len(history) != STEPS:
        raise ValueError("Incomplete target shards or history")
    expected = np.fromiter((_slot(seed, i, k) for i, k in enumerate(ids)), dtype=np.int8)
    expected = expected.reshape(STEPS, RANKS, LOCAL)
    for rank, block in enumerate(blocks):
        if not isinstance(block, dict):
            raise ValueError("Expected one decision cache per rank")
        cols = [block.get(k) for k in ("step", "owner", "exchange", "replay")]
        if any(not isinstance(x, np.ndarray) or x.shape != (STEPS * LOCAL,) or x.dtype.kind != "i"
               for x in cols):
            raise ValueError("Malformed target columns")
        step, owner, ex, rp = cols
        slots = expected[:, rank, :].reshape(-1)
        if not np.array_equal(step, slots) or not np.array_equal(owner, slots // 18):
            raise ValueError("Wrong target slot or owner")
        if (not np.isin(ex, (-1, 0, 1)).all() or not np.isin(rp, (-1, 0, 1)).all()
                or not np.array_equal(ex == 0, rp == 0)):
            raise ValueError("Invalid paired signs")

    ex, rp = (blocks[0][k].reshape(STEPS, LOCAL) for k in ("exchange", "replay"))
    active = (ex != 0).sum(axis=1)
    flips = (ex * rp == -1).sum(axis=1)
    for i, row in enumerate(history):
        if not isinstance(row, dict) or any(type(row.get(k)) is not int or row[k] != value
                                           for k, value in (("index", i), ("local_active", active[i]),
                                                            ("local_flips", flips[i]))):
            raise ValueError("Wrong rank-zero target history")
    return seed
