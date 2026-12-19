"""Training-only, eager CPU oracle for paired D2 interventions on frozen score maps."""

from dataclasses import dataclass, replace
from hashlib import blake2b
from math import isfinite, isqrt
from operator import index

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class Pick:
    step: int
    owner: int  # -1 for a pooled fallback
    site: int
    eligible: tuple[int, ...]  # ascending flat IDs before this pick
    fallback: bool


@dataclass(frozen=True)
class Probe:
    snapshot: int
    step: int
    owner: int
    original: tuple[int, ...]
    exchange: tuple[int, ...] = ()
    replay: tuple[int, ...] = ()
    skip: str | None = None

    @property
    def later_changed(self):
        return (self.skip is None and bool(self.replay)
                and self.original[self.step + 1:] != self.replay[self.step + 1:])


@dataclass(frozen=True)
class Preference:
    owner: int
    original: int
    alternative: int
    exchange_delta: float
    replay_delta: float

    @property
    def reversed(self):
        return (self.exchange_delta > 0) != (self.replay_delta > 0)


def _square(site, grid):
    """The clipped 3x3 suppression footprint, including its center."""
    row, col = divmod(site, grid)
    return {y * grid + x for y in range(max(0, row - 1), min(grid, row + 2))
            for x in range(max(0, col - 1), min(grid, col + 2))}


@torch.no_grad()
def trace_d2(scores, k, *, force=None):
    """Trace one [maps, grid**2] image. Optionally force one legal (step, site).

    Steps are zero-based. Exhaustion switches to unused sites ranked by the
    maximum across maps, matching select_per_map_nms_batched(min_dist=2).
    """
    if (scores.device.type != "cpu" or scores.ndim != 2 or scores.dtype != torch.float32
            or not scores.size(0) or not torch.isfinite(scores).all()):
        raise ValueError("Expected finite FP32 CPU scores [maps, grid**2] before ranking")
    maps, n = scores.shape
    grid = isqrt(n)
    if grid**2 != n or type(k) is not int or not 1 <= k <= n:
        raise ValueError("Expected a square grid and a positive budget within it")
    if force is not None:
        step, site = force
        if type(step) is not int or type(site) is not int or not 0 <= step < k:
            raise ValueError("Invalid forced decision")

    rows = scores.tolist()
    pooled = scores.amax(0).tolist()
    quota = (k + maps - 1) // maps
    available = set(range(n))
    unused = available.copy()
    path = []
    for t in range(k):
        fallback = not available
        owner = -1 if fallback else t // quota
        eligible = tuple(sorted(unused if fallback else available))
        row = pooled if fallback else rows[owner]
        # max keeps the first equal score, hence the lowest eligible ID.
        winner = max(eligible, key=row.__getitem__)
        if force is not None and t == step:
            if site not in eligible:
                raise ValueError("Forced site is ineligible at this decision")
            winner = site
        path.append(Pick(t, owner, winner, eligible, fallback))
        unused.remove(winner)
        available.difference_update(_square(winner, grid))
    return tuple(path)


def snapshot_for(sparse_update):
    """Return the required frozen snapshot or None on a non-probe update."""
    if type(sparse_update) is not int or not 0 <= sparse_update < 30_000:
        raise ValueError("Expected a zero-based sparse update in [0, 30000)")
    return sparse_update // 10_000 * 10_000 if sparse_update % 8 == 0 else None


def _branch_error(path, k, maps, grid):
    # Recheck spacing from scratch: an exchange can invalidate an unchanged later site.
    if any(p.fallback for p in path):
        return "fallback"
    quota = (k + maps - 1) // maps
    if len(path) != k or any(p.step != t or p.owner != t // quota for t, p in enumerate(path)):
        return "allocation"
    blocked = set()
    for p in path:
        if not 0 <= p.site < grid**2 or p.site in blocked:
            return "illegal"
        blocked.update(_square(p.site, grid))
    return None


@torch.no_grad()
def make_probe(scores, k, *, seed, sparse_update, image_id):
    """Use the common frozen [maps,N] scores from snapshot_for(sparse_update).

    None means off cadence. A Probe with a skip reason excludes both arms.
    Never resample an easier decision or neighbor after a failed check.
    """
    snapshot = snapshot_for(sparse_update)
    if snapshot is None:
        return None
    if type(seed) is not int or type(image_id) not in (int, str) or image_id == "":
        raise ValueError("Expected an integer seed and a stable string or integer image ID")
    original = trace_d2(scores, k)
    maps, n = scores.shape
    grid = isqrt(n)
    choices = [p for p in original if not p.fallback]
    key = f"{seed}:{sparse_update}:{image_id!r}".encode()
    draw = int.from_bytes(blake2b(key, digest_size=16).digest(), "big")
    pick = choices[draw % len(choices)]
    probe = Probe(snapshot, pick.step, pick.owner, tuple(p.site for p in original))
    error = _branch_error(original, k, maps, grid)
    if error:
        return replace(probe, skip=f"original: {error}")

    neighbors = _square(pick.site, grid).intersection(pick.eligible) - {pick.site}
    if not neighbors:
        return replace(probe, skip="no eligible neighbor")
    alternative = max(sorted(neighbors), key=scores[pick.owner].tolist().__getitem__)
    t = pick.step
    exchange = original[:t] + (replace(pick, site=alternative),) + original[t + 1:]
    replay = trace_d2(scores, k, force=(t, alternative))
    probe = replace(probe, exchange=tuple(p.site for p in exchange), replay=tuple(p.site for p in replay))
    for arm, path in (("exchange", exchange), ("replay", replay)):
        error = _branch_error(path, k, maps, grid)
        if error:
            return replace(probe, skip=f"{arm}: {error}")
    return probe


@torch.no_grad()
def label_probe(probe, original_ce, exchange_ce, replay_ce, *, valid_pixels):
    """Build one detached paired label from three scalar valid-pixel means.

    Use the same frozen state, crop and randomness for all three losses.
    None masks both auxiliary losses only. Keep supervised examples intact.
    """
    count = index(valid_pixels)
    if count < 0:
        raise ValueError("Negative valid pixel count")
    if probe is None or probe.skip or not count:
        return None
    # Widening already rounded tensors cannot recover small preference gaps.
    losses = [v if torch.is_tensor(v) else torch.as_tensor(v, dtype=torch.float32)
              for v in (original_ce, exchange_ce, replay_ce)]
    if any(x.device.type != "cpu" or x.numel() != 1 or x.dtype != torch.float32 for x in losses):
        raise ValueError("Compute all three scalar CPU branch losses in FP32")
    loss = torch.stack([x.reshape(()) for x in losses])
    delta = loss[0] - loss[1:]
    if not torch.isfinite(delta).all() or (delta.abs() <= 1e-6).any():
        return None
    return Preference(probe.owner, probe.original[probe.step], probe.exchange[probe.step], *delta.tolist())


def add_probe_loss(supervised, scores, labels, *, arm, global_valid_count=None, coefficient=1.0):
    """Add this rank's FP32 contribution using live [B,maps,N] scores.

    Pass one Preference or None per row. For summed rank gradients supply the
    total accepted image count across ranks. Omit it for a single CPU batch.
    """
    if coefficient == 0:
        return supervised
    if not isfinite(coefficient) or coefficient < 0 or arm not in ("exchange", "replay"):
        raise ValueError("Expected nonnegative finite coefficient and exchange or replay arm")
    if (scores.device.type != "cpu" or scores.ndim != 3 or scores.dtype != torch.float32
            or len(scores) != len(labels)):
        raise ValueError("Expected FP32 CPU [B,maps,N] scores and one label per image")
    rows = [(i, p) for i, p in enumerate(labels) if p is not None]
    count = len(rows) if global_valid_count is None else index(global_valid_count)
    if count < len(rows):
        raise ValueError("Global valid count is smaller than the local count")
    if not rows:
        # Keep a zero gradient path even on an entirely masked rank.
        return supervised + scores[:0].sum(dtype=torch.float32)
    terms = []
    for i, p in rows:
        delta = p.exchange_delta if arm == "exchange" else p.replay_delta
        row = scores[i, p.owner]
        margin = row[p.alternative] - row[p.original]
        terms.append(F.softplus(-margin if delta > 0 else margin))
    return supervised + coefficient * torch.stack(terms).sum() / count
