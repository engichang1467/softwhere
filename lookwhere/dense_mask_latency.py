"""Three independent paired, single-request timing panels on a four-chip host."""

import time

import numpy as np
import torch

from .dense_audit import digest, write_json
from .dense_data import DenseDataset
from .dense_engine import _checksum, _fp32_matmuls
from .dense_hybrid_latency import _rgb, owner_turn
from .dense_mask_parity import actual, check_graph, expected, pixels
from .dense_mask_request import CHANGES, LABELS
from .dense_ownership import session
from .dense_parity import _read
from .dense_physical import METHODS
from .dense_replay import _barrier
from .dense_shift_run import coordinated
from .device_utils import synchronize


ARMS = tuple(f"{kind}__{m}" for kind in ("base", "test") for m in METHODS)
_ROTATIONS = tuple(CHANGES[i:] + CHANGES[:i] for i in range(3))
PERMUTATIONS = _ROTATIONS + tuple(v[::-1] for v in _ROTATIONS)


def schedule(keys, scenes, seed, role):
    small = role == "smoke"
    rotated = role == "B"
    plan = session(keys, scenes, seed, small, rotated, policies=ARMS)
    blocks = plan["blocks"]
    for i, block in enumerate(blocks):
        # Tie panel order to the canonical block, not the rotated owner.
        j = (i - int(rotated)) % len(blocks)
        slot = (j // 4 + 2 * (j % 4) + 3 * (seed - 42)) % 6
        block["panels"] = list(PERMUTATIONS[slot])
    return plan


def labels(panel):
    if panel == "lookup":
        return [a.replace("base__", "mask__").replace("test__", "both__") for a in ARMS]
    if panel not in CHANGES:
        raise ValueError("Unknown timing panel")
    return [a.replace("test__", panel + "__") for a in ARMS]


def call(request, rgb, key, label):
    synchronize(request.device)
    start = time.perf_counter_ns()
    ids, mask = request(rgb, key, label)
    synchronize(request.device)
    return (start, time.perf_counter_ns()), (ids, mask, None)


def warmup(request, dataset, lookup, rank, plan, root, names=LABELS):
    results, intervals = [], []
    for j, key in enumerate(plan["warm"]):
        i = lookup[key]
        rgb = _rgb(dataset.records[i])
        pos = (rank + j) % len(names)
        live = {a: call(request, rgb, key, a) for a in names[pos:] + names[:pos]}
        stamps = actual([live[a][1] for a in names], pixels(request, dataset, i, rgb), features=False)
        results.append((key, stamps))
        intervals.extend(t for t, _ in live.values())
    write_json(root / f"warm-{rank}.json", dict(rank=rank, observed=digest(results), intervals=intervals))


def record_panel(request, dataset, lookup, block, path, arms, names):
    times, orders, stamps = [], [], []
    for key, order in zip(block["keys"], block["orders"], strict=True):
        i = lookup[key]
        rgb = _rgb(dataset.records[i])
        live = {}
        for arm in order:
            name = names[arms.index(arm)]
            live[name] = call(request, rgb, key, name)
        # Record actual insertion order. Only hash and count after completing the row.
        orders.append(list(live))
        times.append([t for t, _ in live.values()])
        results = [live[name][1] for name in names]
        stamps.append((key, actual(results, pixels(request, dataset, i, rgb), features=False)))
    with path.open("xb") as f:
        np.savez(f, rank=block["rank"], ids=block["keys"], orders=orders,
                 intervals=times, observed=digest(stamps))


def measure(request, dataset, lookup, block, number, root):
    for panel in block["panels"]:
        record_panel(request, dataset, lookup, block, root / f"block-{number}-{panel}.npz", ARMS, labels(panel))
    print(f"Block {number + 1} complete on rank {block['rank']}", flush=True)


@torch.no_grad()
@_fp32_matmuls()
def benchmark(request, evaluation, plan, ctx, root, graphs, *, names=LABELS, measure_block=measure):
    dataset = DenseDataset(evaluation, "ade")
    lookup = {r.id: i for i, r in enumerate(evaluation)}
    signature = digest(plan)
    with coordinated(ctx, "creating warmup receipts"):
        if ctx.is_main:
            (root / "warmup").mkdir()
    _barrier(ctx)
    for i in range(4):
        with owner_turn(root / "warmup", i, ctx.rank, signature) as active:
            if active:
                warmup(request, dataset, lookup, ctx.rank, plan, root, names)
                check_graph(request, graphs)
    _barrier(ctx)
    for i, block in enumerate(plan["blocks"]):
        with owner_turn(root, i, ctx.rank, signature) as active:
            if active:
                measure_block(request, dataset, lookup, block, i, root)
                check_graph(request, graphs)
    _barrier(ctx)


def clock_checks(times, shape, last):
    times = np.asarray(times)
    if times.shape != (*shape, 2) or times.dtype.kind != "i":
        raise ValueError("Missing timing bounds")
    if times.flat[0] <= last or (np.diff(times.ravel()) <= 0).any():
        raise ValueError("Nonpositive or overlapping interval")
    return int(times.flat[-1])


def verify_panel(z, block, panel, observed, last):
    return verify_intervals(z, block, observed, last, ARMS, labels(panel))


def verify_intervals(z, block, observed, last, arms, names):
    orders = [[names[arms.index(a)] for a in row] for row in block["orders"]]
    if (int(z["rank"]) != block["rank"] or z["ids"].tolist() != block["keys"]
            or z["orders"].tolist() != orders or str(z["observed"]) != observed):
        raise ValueError("Timed chip, order or prediction mismatch")
    t = z["intervals"]
    stop = clock_checks(t, (len(orders), len(arms)), last)
    positions = np.array([[names.index(a) for a in row] for row in orders])
    ns = np.take_along_axis(t[..., 1] - t[..., 0], positions.argsort(axis=1), axis=1)
    return ns, positions[:, 0], stop


def collect(root, plan, keys, truth, *, lookup=False):
    index = {k: i for i, k in enumerate(keys)}

    def stamp(ids, copies):
        return digest([(k, expected(truth, index[k], features=False) * copies) for k in ids])

    last, checks = 0, []
    for rank in range(4):
        path = root / f"warm-{rank}.json"
        warm = _read(path)
        if warm["rank"] != rank or warm["observed"] != stamp(plan["warm"], 4):
            raise ValueError("Invalid warmup")
        last = clock_checks(warm["intervals"], (len(plan["warm"]) * 32,), last)
        checks.append(_checksum(path))
    panels = ("lookup",) if lookup else CHANGES
    values, first = {p: [] for p in panels}, {p: [] for p in panels}
    for i, block in enumerate(plan["blocks"]):
        wanted = stamp(block["keys"], 2)
        for panel in block["panels"]:
            path = root / f"block-{i}-{panel}.npz"
            with np.load(path, allow_pickle=False) as z:
                ns, leading, last = verify_panel(z, block, panel, wanted, last)
            values[panel].append(ns)
            first[panel].append(leading)
            checks.append(_checksum(path))
    return np.array(list(values.values())), np.array(list(first.values())), checks
