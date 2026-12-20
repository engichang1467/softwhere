"""Deterministic whole-image assignment for shared probing and donor replay."""

import hashlib
from collections import Counter, defaultdict

from torch.utils.data import DataLoader, Dataset

from .dense_data import DenseDataset, IGNORE_INDEX


def _key(seed, role, value):
    return hashlib.blake2b(f"{seed}:{role}:{value}".encode(), digest_size=16).digest()


def donor_indices(hashes, seed):
    """Pair different contents within a split. Each row donates exactly once.

    Interleaving the two halves of the ordered hash groups keeps identical
    images apart. An odd split ends with one three-cycle. Its members must
    be distinct too, so reject pathological inventories.
    """
    n = len(hashes)
    if n < 2 or max(Counter(hashes).values()) > n // 2:
        raise ValueError("Cannot assign a different image to every recipient")
    ordered = sorted(range(n), key=lambda i: (_key(seed, "donor", hashes[i]), i))
    partners = [-1] * n
    half = n // 2
    for i in range(half):
        a, b = ordered[i], ordered[i + half]
        partners[a], partners[b] = b, a
    if n % 2:
        c = ordered[-1]
        a = next(i for i in ordered[:-1] if hashes[c] not in (hashes[i], hashes[partners[i]]))
        partners[a], partners[c] = c, partners[a]
    return partners


def pair_donors(records, groups, seed):
    """Pair within exclusion strata so filtering recipients also filters their donors.

    Entries can be plain content digests for a smoke check, or (stratum, scene)
    pairs from the grouped audit. Group aliases can never donate to each other.
    """
    strata = defaultdict(list)
    for i, row in enumerate(records):
        value = groups[row.id]
        stratum, scene = value if isinstance(value, tuple) else ("all", value)
        strata[stratum].append((i, scene))
    partners = [-1] * len(records)
    for rows in strata.values():
        order = donor_indices([scene for _, scene in rows], seed)
        for (index, _), partner in zip(rows, order, strict=True):
            partners[index] = rows[partner][0]
    return partners


class ReplayRows(Dataset):
    """Static tails are explicit. Donors contribute maps only, never targets."""

    def __init__(self, records, hashes, seed, size=518):
        self.data = DenseDataset(records, "ade", size)
        self.partners = pair_donors(records, hashes, seed)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, row):
        real = row >= 0
        if not real and row != -1:
            raise IndexError(row)
        row = row if real else 0
        image, target, key = self.data[row]
        donor = self.data.image_only(self.partners[row])
        if not real:
            target.fill_(IGNORE_INDEX)
        return image, target, key, donor, real


def rank_batches(count, batch, rank, world_size, start=0):
    """One global tail, including ranks with zero real examples. start is a batch cursor."""
    if (min(count, batch, world_size) <= 0 or not 0 <= rank < world_size
            or batch % world_size or not 0 <= start <= (count + batch - 1) // batch):
        raise ValueError("Invalid distributed batch plan")
    local = batch // world_size
    for offset in range(start * batch, count, batch):
        first = offset + rank * local
        yield [i if i < count else -1 for i in range(first, first + local)]


def replay_loader(records, hashes, seed, ctx, batch, workers, *, start=0, size=518):
    rows = ReplayRows(records, hashes, seed, size)
    batches = list(rank_batches(len(rows), batch, ctx.rank, ctx.world_size, start))
    return DataLoader(rows, batch_sampler=batches, num_workers=workers,
                      pin_memory=ctx.device.type == "cuda",
                      **({"multiprocessing_context": "spawn", "prefetch_factor": 2} if workers else {}))


def train_order(records, seed):
    return sorted(records, key=lambda row: (_key(seed, "train", row.id), row.id))
