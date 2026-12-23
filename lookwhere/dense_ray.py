"""Optional CPU input adapters for dense replay on a caller-managed Ray runtime.

The training rank assigns whole local batches. Workers need the same checkout,
CPU transforms and readable dataset paths. Each rank may have at most
min(prefetch, max(1, workers)) batches in flight. Zero workers means serial
remote decoding. The caller owns the cursor, trainer, devices and Ray lifetime.
"""

from collections import deque
from copy import copy
from functools import lru_cache
from itertools import batched

import torch
from torch.utils.data import default_collate

from .dense_batches import ReplayRows, rank_batches
from .dense_loader import MeasuredLoader


def _runtime(*, data):
    import ray

    if not ray.is_initialized():
        raise RuntimeError("Initialize or connect to Ray before iterating a Ray replay loader")
    if data:
        import ray.data
    return ray


def _decode(rows, indices):
    # ReplayRows owns all pixel transforms, donor IDs and -1 tail handling.
    return default_collate([rows[int(i)] for i in indices])


def _decode_arrays(rows, indices):
    # Plain contiguous buffers use Ray's shared-memory array transport.
    # Keep the same transforms, FP32 values and target dtype as the reference.
    return tuple(x.numpy() if isinstance(x, torch.Tensor) else x for x in _decode(rows, indices))


def _owned_batch(values):
    # Object-store arrays are read-only. A bounded copy per field lets the
    # driver release Ray's reference before processing the next batch.
    import numpy as np

    return tuple(torch.from_numpy(x.copy(order="C")) if isinstance(x, np.ndarray) else x for x in values)


@lru_cache(maxsize=4)
def _resolve_index(ref):
    # Ray unwraps a top-level ObjectRef on every dispatch. A nested ref
    # lets each worker deserialize a large Python file index once per rank.
    # Key by the runtime object identity, never by a path or seed.
    import ray

    return ray.get(ref, timeout=60)


def _cached_arrays(token, indices):
    return _decode_arrays(_resolve_index(token[0]), indices)


def _cached(ray, rows_ref, plan, limit):
    yield from _core(ray, rows_ref, plan, limit, arrays=True, cache=True)


def _arrays(ray, rows_ref, plan, limit):
    yield from _core(ray, rows_ref, plan, limit, arrays=True)


def _core(ray, rows_ref, plan, limit, *, arrays=False, cache=False):
    decode = _decode_arrays if arrays else _decode
    if cache:
        rows_ref, decode = (rows_ref,), _cached_arrays
    task = ray.remote(num_cpus=1, num_gpus=0, max_retries=0)(decode)
    pending = deque()

    def ready():
        # Keep a timed-out task in the queue so the exception path can
        # cancel it and all later work before torchrun stops the peers.
        ref = pending[0]
        batch = ray.get(ref, timeout=120)
        pending.popleft()
        return _owned_batch(batch) if arrays else batch

    try:
        for indices in plan:
            pending.append(task.remote(rows_ref, indices))
            if len(pending) == limit:
                yield ready()
        while pending:
            yield ready()
    finally:
        for ref in pending:
            ray.cancel(ref)


def _ordered(results, window):
    """Validate even an all-padding window, then release it before the next map."""
    results.sort(key=lambda row: row["step"])
    if [r["step"] for r in results] != [step for step, _ in window]:
        raise RuntimeError("Missing, duplicate or unexpected Ray Data batch")
    for row in results:
        # Copy read-only object-store arrays into ordinary, writable CPU tensors.
        yield [torch.tensor(row["images"], device="cpu"), torch.tensor(row["targets"], device="cpu"),
               tuple(row["ids"]), torch.tensor(row["donors"], device="cpu"),
               torch.tensor(row["real"], device="cpu")]


def _data(ray, rows_ref, plan, limit):
    def decode(job):
        # Only the object reference crosses into the map closure. A dataset
        # row represents an entire local batch, including any masked slots.
        images, targets, ids, donors, real = _decode(ray.get(rows_ref), job["indices"])
        return dict(step=job["step"], images=images.numpy(), targets=targets.numpy(),
                    ids=list(ids), donors=donors.numpy(), real=real.numpy())

    # Ray Data may schedule past an iterator's consumer-side prefetch bound.
    # Submit just one bounded window at a time and verify it before yielding.
    for window in batched(enumerate(plan), limit):
        jobs = [dict(step=step, indices=indices) for step, indices in window]
        dataset = ray.data.from_items(jobs, override_num_blocks=len(jobs))
        mapped = dataset.map(decode, num_cpus=1, num_gpus=0, ray_remote_args_fn=lambda: {"max_retries": 0})
        yield from _ordered(mapped.take_all(), window)


class _ReplayLoader:
    def __init__(self, backend, records, hashes, seed, ctx, batch, workers, start, size, prefetch):
        if type(workers) is not int or workers < 0 or type(prefetch) is not int or prefetch < 1:
            raise ValueError("Expected nonnegative workers and positive prefetch")
        self.backend = backend
        self.rows = ReplayRows(records, hashes, seed, size)
        self.plan = list(rank_batches(len(self.rows), batch, ctx.rank, ctx.world_size, start))
        self.limit = min(prefetch, max(1, workers))

    def __len__(self):
        return len(self.plan)

    def __iter__(self):
        if self.plan:
            ray = _runtime(data=self.backend is _data)
            yield from self.backend(ray, ray.put(self.rows), self.plan, self.limit)


def bounded(loader: MeasuredLoader, steps: int) -> MeasuredLoader:
    """Limit Ray dispatch to the next steps of the existing rank plan.

    Stopping the consumer after N batches still submits prefetched work past N.
    Slice before dispatch, keeping the full row index (including donors), cursor
    and prefetch settings. Each view has its own wait history and can be reused.
    """
    if not isinstance(loader, MeasuredLoader) or not isinstance(loader.loader, _ReplayLoader):
        raise TypeError("Expected a measured Ray replay loader from loader_for")
    if type(steps) is not int or not 0 <= steps <= len(loader):
        raise ValueError("Expected an integer step count within the remaining Ray plan")
    source = copy(loader.loader)
    source.plan = source.plan[:steps]
    return MeasuredLoader(source)


def ray_core_loader(records, hashes, seed, ctx, batch, workers, *, start=0, size=518, prefetch=2):
    """Ordered Ray Core tasks. Close an interrupted iterator to cancel pending work."""
    return _ReplayLoader(_core, records, hashes, seed, ctx, batch, workers, start, size, prefetch)


def ray_cached_loader(records, hashes, seed, ctx, batch, workers, *, start=0, size=518, prefetch=3):
    """Use shared array batches with a bounded worker-side metadata cache."""
    return _ReplayLoader(_cached, records, hashes, seed, ctx, batch, workers, start, size, prefetch)


def ray_array_loader(records, hashes, seed, ctx, batch, workers, *, start=0, size=518, prefetch=3):
    """Ray Core with the same decoded batch transported as NumPy buffers."""
    return _ReplayLoader(_arrays, records, hashes, seed, ctx, batch, workers, start, size, prefetch)


def ray_data_loader(records, hashes, seed, ctx, batch, workers, *, start=0, size=518, prefetch=2):
    """Ray Data map over bounded windows of driver-assigned batches."""
    return _ReplayLoader(_data, records, hashes, seed, ctx, batch, workers, start, size, prefetch)
