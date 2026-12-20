"""Four-chip B8/rank burst throughput. No burst result substitutes for B1 latency."""

import hashlib
import time

import numpy as np
import torch

from .dense_audit import digest, write_json
from .dense_budget import BUDGETS, METHODS, layout, require_layout
from .dense_engine import _checksum, _fp32_matmuls
from .dense_hybrid_latency import _rgb
from .dense_mask_ops import _bounded
from .dense_parity import _read
from .dense_policies import _selector_precision
from .dense_readout import _neighbor_plan, dense_argmax
from .dense_replay import _barrier
from .dense_shift_run import coordinated
from .device_utils import synchronize


def windows(plan):
    keys = [key for block in plan["blocks"] for key in block["keys"]]
    if len(keys) != 1024 or len(set(keys)) != len(keys):
        raise ValueError("Throughput requires 1024 distinct inputs")
    # Williams sequences give each method every position exactly once.
    base = [0] + [v for i in range(1, 8) for v in (i, 16-i)] + [8]
    for w in range(16):
        order = [METHODS[(v+w) % 16] for v in base]
        if plan["seed"] == 43:
            order.reverse()
        yield keys[w*64:w*64+64], order


def grid_cache(request):
    result = {}
    for method, (fixed, single, _) in request.grids.items():
        ids = single.expand(8, -1).contiguous()
        plan = _neighbor_plan(ids.int(), torch.ones_like(ids, dtype=torch.bool), 37, torch.float32)
        result[method] = np.tile(fixed, (8, 1)), ids, plan
    return result


def predict(request, cache, inputs, method, *, verify=False):
    images = torch.cat([request.prepare(x) for x in inputs]).to(request.device)
    if method in cache:
        with _selector_precision(request.device):
            prefix = request._prefix(images)
        picks, ids, plan = cache[method]
    else:
        prefix, scores = request.scores(images, method[:-2])
        picks = np.stack([layout(s, method) for s in scores])
        ids, plan = torch.from_numpy(picks).to(request.device), None
    if ids.shape != (8, BUDGETS[method]):
        raise ValueError("Throughput requires B8 and exact native width")
    tokens, scores = request.extract(images, prefix, ids, plan)
    if verify:
        # Independent live interpolation, finite scan and single-image resize.
        mask = dense_argmax(tokens, ids, request.probe).to(torch.uint8).cpu()
    else:
        mask = _bounded(scores, (518, 518)).cpu()
    if mask.shape != (8, 518, 518) or int(mask.numpy().max()) >= 150:
        raise ValueError("Invalid B8 host masks")
    return picks, mask


def _compare(measured, reference, method):
    (ids, mask), (again, labels) = measured, reference
    if not np.array_equal(ids, again) or not torch.equal(mask, labels):
        raise ValueError("B8 throughput changed ordered IDs or masks")
    for row in ids:
        require_layout(row, BUDGETS[method])
    return [(hashlib.sha256(np.asarray(row, dtype="<i8").tobytes()).hexdigest(),
             hashlib.sha256(y.numpy()).hexdigest()) for row, y in zip(ids, mask, strict=True)]


def host_fence(folder, rank):
    """Finish all four clocks before any peer starts a validation or TPU collective."""
    (folder / str(rank)).touch(exist_ok=False)
    deadline = time.monotonic() + 120
    while not all((folder / str(i)).is_file() for i in range(4)):
        if any(folder.glob("failed-*")):
            raise RuntimeError("A peer failed before returning its masks")
        if time.monotonic() > deadline:
            raise TimeoutError("A throughput rank did not finish")
        time.sleep(.002)


@torch.no_grad()
@_fp32_matmuls()
def burst(ctx, request, evaluation, root, plan, *, smoke=False):
    lookup = {r.id: r for r in evaluation}
    rank = ctx.rank
    with coordinated(ctx, "checking B8/rank output"):
        cache = grid_cache(request)
        warm = [_rgb(lookup[k]) for k in plan["warm"][:8]]
        for method in METHODS:
            _compare(predict(request, cache, warm, method),
                     predict(request, cache, warm, method, verify=True), method)
    if smoke:
        return
    rows = []
    for w, (keys, order) in enumerate(windows(plan)):
        with coordinated(ctx, "decoding burst"):
            local = keys[rank::4]
            rgb = [_rgb(lookup[k]) for k in local]
            batches = rgb[:8], rgb[8:]
        for method in order:
            folder = root / f"burst-{w}-{method}"
            with coordinated(ctx, "preparing burst"):
                if ctx.is_main:
                    folder.mkdir()
            _barrier(ctx)
            try:
                start = time.perf_counter_ns()
                outputs = [predict(request, cache, batch, method) for batch in batches]
                synchronize(ctx.device)
                stop = time.perf_counter_ns()
                host_fence(folder, rank)
            except BaseException:
                (folder / f"failed-{rank}").touch()
                raise
            with coordinated(ctx, "checking B8 burst"):
                hashes = [_compare(out, predict(request, cache, batch, method, verify=True), method)
                          for batch, out in zip(batches, outputs, strict=True)]
            rows.append(dict(window=w, method=method, rank=rank, ids=digest(local),
                             interval=[start, stop], checks=hashes))
        if ctx.is_main:
            print(f"Burst window {w+1} complete", flush=True)
    with coordinated(ctx, "publishing burst receipts"):
        write_json(root / f"bursts-{rank}.json", rows)
    _barrier(ctx)


def collect_bursts(root, plan, keys_by_index, truth):
    index = {k: i for i, k in enumerate(keys_by_index)}
    drift = {m: dict(sites=0, masks=0) for m in METHODS}
    paths = [root / f"bursts-{r}.json" for r in range(4)]
    data = [_read(path) for path in paths]
    if any(len(rank) != 16*16 for rank in data):
        raise ValueError("Missing B8 evidence")
    measured, last = {}, 0
    for w, (keys, order) in enumerate(windows(plan)):
        for j, m in enumerate(order):
            intervals = []
            for r, rows in enumerate(data):
                row = rows[16*w+j]
                if ((row["window"], row["method"], row["rank"], row["ids"]) != (w, m, r, digest(keys[r::4]))
                        or len(row["checks"]) != 2
                        or any(len(x) != 8 for x in row["checks"])):
                    raise ValueError("Invalid B8 burst proof")
                column = METHODS.index(m)
                for key, (sites, mask) in zip(keys[r::4], sum(row["checks"], []), strict=True):
                    if len(sites) != 64 or len(mask) != 64:
                        raise ValueError("Missing B8 fingerprints")
                    i = index[key]
                    values = truth["sites"][i, column, :BUDGETS[m]].astype("<i8")
                    drift[m]["sites"] += int(hashlib.sha256(values.tobytes()).hexdigest() != sites)
                    drift[m]["masks"] += int(truth["masks"][i, column] != mask)
                intervals.append(row["interval"])
            start, end = np.asarray(intervals).T
            if min(start) <= last or max(start) >= min(end):
                raise ValueError("Overlapping windows or non-concurrent ranks")
            last = int(max(end))
            measured.setdefault(m, []).append(dict(window=w, span_ns=last-int(min(start)),
                                                    launch_skew_ns=int(np.ptp(start))))
    metrics = {f"{m}/images_per_s": 1024e9/sum(x["span_ns"] for x in rows)
               for m, rows in measured.items()}
    metrics.update({"audit/verified": 16*1024, "audit/exact": 1})
    metrics["audit/repeated_b8_exact"] = 1
    for method, counts in drift.items():
        if method.startswith("grid") and counts["sites"]:
            raise ValueError("Fixed grid IDs changed with batch size")
        for name, count in counts.items():
            metrics[f"{method}/b1_b8_changed_{name}"] = count
    return dict(metrics=metrics, bursts=measured, receipts=[_checksum(p) for p in paths])
