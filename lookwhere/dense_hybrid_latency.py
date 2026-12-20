"""Batch-one latency protocol. One owner per block on a single four-chip host."""

from contextlib import contextmanager
import hashlib
import io
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from torchvision.transforms import v2

from .dense_audit import digest, write_json
from .dense_data import DenseDataset
from .dense_engine import _features, _fp32_matmuls
from .dense_hybrid import METHODS, audit_panel, native, replace
from .dense_parity import _read
from .dense_policies import _grid, _host_scores, _random_scores, _selector_precision
from .dense_readout import _argmax_from_grid, _neighbor_plan, dense_argmax
from .dense_stats import image_counts, miou
from .device_utils import synchronize


def schedule(keys, scenes, seed, *, preflight):
    """Fixed hash order, one image per scene, Williams rows paired with reversals."""
    if len(keys) != len(set(keys)) or not all(scenes.get(k) for k in keys):
        raise ValueError("Bad calibration keys or scene labels")
    n, size, warm = (4, 4, 8) if preflight else (32, 32, 28)

    def hashed(kind, value):
        return digest(["pr45-latency-v1", kind, value]), value

    reps = {}
    for k in sorted(keys, key=lambda k: hashed("representative", k)):
        reps.setdefault(scenes[k], k)
    ordered = [reps[s] for s in sorted(reps, key=lambda s: hashed("scene", s))]
    if len(ordered) < n * size + warm:
        raise ValueError("Too few independent scenes for the latency schedule")
    methods = sorted(METHODS, key=lambda m: hashed("method", m))
    base = (0, 1, 11, 2, 10, 3, 9, 4, 8, 5, 7, 6)
    blocks = []
    for b in range(n):
        rank = b % 4
        rows = []
        for j in range(size // 2):
            offset = ((b // 4) * (size // 2) + j + 2 * rank) % 6
            row = [methods[(x + offset) % 12] for x in base]
            if int(hashed("reverse", [b, j])[0][-1], 16) % 2:
                row.reverse()
            rows.extend([row, row[::-1]])
        blocks.append(dict(rank=rank, keys=ordered[b*size:(b+1)*size], orders=rows))
    plan = dict(seed=seed, blocks=blocks, warm=ordered[n*size:n*size+warm])
    validate_schedule(plan, scenes, preflight)
    return plan


def validate_schedule(plan, scenes, preflight):
    n, size, warm = (4, 4, 8) if preflight else (32, 32, 28)
    if len(plan["blocks"]) != n or len(plan["warm"]) != warm:
        raise ValueError("Wrong number of blocks or warmups")
    seen = [scenes[k] for k in plan["warm"]]
    positions = np.zeros((4, 12, 12), dtype=int)
    transitions = np.zeros_like(positions)
    for i, block in enumerate(plan["blocks"]):
        seen.extend(scenes[k] for k in block["keys"])
        orders = block["orders"]
        if (block["rank"] != i % 4 or len(block["keys"]) != size or len(orders) != size):
            raise ValueError("Bad timing block")
        for j, row in enumerate(orders):
            if sorted(row) != sorted(METHODS) or (j % 2 and orders[j-1] != row[::-1]):
                raise ValueError("Bad policy order")
            ids = [METHODS.index(m) for m in row]
            positions[i % 4, np.arange(12), ids] += 1
            transitions[i % 4, ids[:-1], ids[1:]] += 1
    if len(set(seen)) != len(seen):
        raise ValueError("Timing scenes overlap")
    if not preflight:
        for counts in (positions, transitions[:, ~np.eye(12, dtype=bool)]):
            if (counts.min() < 21 or counts.max() > 22 or counts.sum(0).min() < 85
                    or counts.sum(0).max() > 86):
                raise ValueError("Timing order is unbalanced")


def static_grid(features, probe, plan):
    """Reuse only grid geometry. Keep projection, accumulation, bias and resize identical."""
    with torch.autocast(features.device.type, enabled=False):
        batch, order, weights = plan
        values = F.linear(features.float(), probe.weight)
        logits = (values[batch, order] * weights.unsqueeze(-1)).sum(2)
        if probe.bias is not None:
            logits = logits + probe.bias
        scores = logits.transpose(1, 2).reshape(len(features), -1, 37, 37)
        return _argmax_from_grid(scores, (518, 518), 1)


class Request:
    """Accept a decoded RGB image. No recipient-dependent state survives the call."""

    def __init__(self, model, probe, seed, device):
        self.model, self.probe = model, probe
        self.seed, self.device = seed, device
        self.grid = _grid(72).numpy()
        self.sites = torch.from_numpy(self.grid[None]).to(device)
        self.plan = _neighbor_plan(self.sites.int(), torch.ones_like(self.sites, dtype=torch.bool),
                                   37, torch.float32)
        self.dataset = DenseDataset([], "ade")

    def prepare(self, rgb):
        resized = v2.functional.resize(rgb, [518], interpolation=v2.InterpolationMode.BICUBIC)
        return self.dataset._pixels(self.dataset.crop(resized)).unsqueeze(0).contiguous()

    def _prefix(self, images):
        # Grid and random layouts still require the recipient's prefix tokens,
        # but need neither the original spatial MLP nor the learned selector head.
        selector = self.model.transfer.model.selector
        low = F.interpolate(images, size=selector.img_size, mode="bilinear", align_corners=False)
        return selector.model.forward_features(low)[:, :selector.model.num_prefix_tokens]

    @torch.no_grad()
    def __call__(self, rgb, key, method):
        images = self.prepare(rgb).to(self.device)
        with _selector_precision(self.device):
            if method == "grid":
                prefix, picked, sites = self._prefix(images), self.grid, self.sites
            elif method == "random_d2":
                prefix = self._prefix(images)
                picked = native(_random_scores(self.seed, key)[None].numpy())
                sites = torch.from_numpy(picked[None]).to(self.device)
            else:
                source, arm = method.split("_")
                if source not in ("soft", "matched"):
                    raise ValueError("Unknown inference policy")
                name = f"t2{self.seed}_d2" if source == "soft" else "lookwhere_nms"
                prefix, maps = self.model._scores(images, name)
                scores = _host_scores(maps)[0].numpy()
                picked = replace(native(scores), len(scores), arm, key, self.seed)
                sites = torch.from_numpy(picked[None]).to(self.device)
        features = _features(self.model, images, prefix, sites)
        mask = (static_grid(features, self.probe, self.plan) if method == "grid" else
                dense_argmax(features, sites, self.probe))
        return picked, mask.to(torch.uint8).cpu()


def timed(request, rgb, key, method):
    synchronize(request.device)
    begin = time.perf_counter_ns()
    sites, mask = request(rgb, key, method)
    synchronize(request.device)
    elapsed = time.perf_counter_ns() - begin
    if (mask.device.type != "cpu" or mask.dtype != torch.uint8 or mask.shape != (1, 518, 518)
            or elapsed <= 0):
        raise ValueError("Invalid request result")
    return elapsed, sites, mask


def _rgb(record):
    with Image.open(record.image) as src:
        return src.convert("RGB")


@contextmanager
def owner_turn(output: Path, number, rank, plan, *, timeout=600):
    """Wait on an atomic host receipt instead of a competing TPU collective.

    Run only on a single host with a fresh directory. A failed owner wakes
    its peers. A hard worker loss is also covered by torchrun supervision.
    """
    owner = number % 4
    path = output / f"block-{number}.done"
    expected = dict(plan=plan, rank=owner, block=number, ok=True)
    if rank == owner:
        if path.exists():
            raise ValueError("Refusing to reuse a latency receipt")
        try:
            yield True
        except BaseException:
            write_json(path, dict(expected, ok=False))
            raise
        write_json(path, expected)
    else:
        end = time.monotonic() + timeout
        while not path.is_file():
            if time.monotonic() >= end:
                raise TimeoutError(f"Owner timeout at block {number}")
            time.sleep(.05)
        if _read(path) != expected:
            raise RuntimeError(f"Wrong or failed owner receipt for block {number}")
        yield False

def _execute_block(request, dataset, lookup, block, keys, out, number):
    start = time.monotonic_ns()
    rows, sites, stamps, counts = [], [], [], []
    for key, order in zip(block["keys"], block["orders"], strict=True):
        index = lookup[key]
        rgb = _rgb(dataset.records[index])
        observed = {m: timed(request, rgb, key, m) for m in order}
        # Verify preprocessing, output labels and fingerprints only after timing.
        ref, target, _ = dataset[index]
        if not torch.equal(ref, request.prepare(rgb)[0]):
            raise ValueError("Standalone preprocessing differs from replay")
        values = [observed[m] for m in METHODS]
        rows.append([ns for ns, _, _ in values])
        sites.append([p for _, p, _ in values])
        stamps.append([hashlib.sha256(y.numpy()).hexdigest() for _, _, y in values])
        counts.append(image_counts(torch.cat([y for _, _, y in values]),
                                   target.expand(len(METHODS), -1, -1), classes=150))
    with (out / f"block-{number}.npz").open("xb") as f:
        np.savez(f, methods=METHODS, ids=keys, orders=block["orders"], rank=block["rank"],
                 elapsed_ns=rows, sites=sites, stamps=stamps, counts=counts,
                 begin_ns=start, end_ns=time.monotonic_ns())


@torch.no_grad()
@_fp32_matmuls()
def benchmark(request, evaluation, plan, ctx, out):
    """No Ray producers, TPU peer collectives, W&B writes or tracing during timing."""
    from .dense_replay import _barrier
    from .dense_shift_run import coordinated

    dataset = DenseDataset(evaluation, "ade")
    lookup = {r.id: i for i, r in enumerate(evaluation)}
    signature = digest(plan)
    with coordinated(ctx, "warmup rendezvous"):
        if ctx.is_main:
            (out / "warmup").mkdir()
    _barrier(ctx)
    for owner_id in range(4):
        with owner_turn(out / "warmup", owner_id, ctx.rank, signature) as owner:
            if not owner:
                continue
            warm = {m: [] for m in METHODS}
            for i, key in enumerate(plan["warm"]):
                rgb = _rgb(evaluation[lookup[key]])
                offset = (ctx.rank + i) % len(METHODS)
                for m in METHODS[offset:] + METHODS[:offset]:
                    ns, _, pred = timed(request, rgb, key, m)
                    warm[m].append(ns)
                    if i == 0 and int(pred.max()) >= 150:
                        raise ValueError("Bad warmup prediction")
            # Fixed-shape guard. No changing aliases or memorized layouts in the timed path.
            a, b = plan["warm"][:2]
            for method in METHODS:
                sentinels = []
                for key in (a, b, a):
                    p, y = request(_rgb(evaluation[lookup[key]]), key, method)
                    sentinels.append((p.tobytes(), y.numpy().tobytes()))
                if sentinels[0] != sentinels[2] or sentinels[0][1] == sentinels[1][1]:
                    raise ValueError(f"Unstable or constant masks in {method}")
            write_json(out / f"warm-{ctx.rank}.json", warm)
    _barrier(ctx)
    for i, block in enumerate(plan["blocks"]):
        with owner_turn(out, i, ctx.rank, signature) as owner:
            if owner:
                if block["rank"] != ctx.rank:
                    raise ValueError("Incorrect latency owner")
                _execute_block(request, dataset, lookup, block, block["keys"], out, i)
                print(f"Block {i+1}/{len(plan['blocks'])} rank {ctx.rank} complete", flush=True)
    _barrier(ctx)


def read_blocks(root, plan, sites, masks, reference_counts, keys):
    """Align real host masks to the exact replay rows. Never discard a slow request."""
    lookup = {k: i for i, k in enumerate(keys)}
    previous = 0
    times, layout, mask, counts, hashes, recipient = [], [], [], [], [], []
    signature = digest(plan)
    for i, block in enumerate(plan["blocks"]):
        if _read(root / f"block-{i}.done") != dict(plan=signature, rank=i % 4, block=i, ok=True):
            raise ValueError("Missing owner receipt")
        indices = [lookup[k] for k in block["keys"]]
        path = root / f"block-{i}.npz"
        raw = path.read_bytes()
        hashes.append(hashlib.sha256(raw).hexdigest())
        with np.load(io.BytesIO(raw), allow_pickle=False) as z:
            elapsed, pred, positions = z["elapsed_ns"], z["counts"], z["sites"]
            n = len(indices)
            begin, end = int(z["begin_ns"]), int(z["end_ns"])
            if (tuple(z["methods"]) != METHODS or z["ids"].tolist() != block["keys"]
                    or z["orders"].tolist() != block["orders"] or int(z["rank"]) != i % 4
                    or begin < previous or elapsed.dtype.kind != "i" or elapsed.min() <= 0
                    or elapsed.shape != (n, len(METHODS)) or elapsed.sum() > end - begin
                    or positions.shape != (n, len(METHODS), 72) or positions.dtype.kind not in "iu"
                    or z["stamps"].shape != elapsed.shape or pred.shape != (n, len(METHODS), 2, 150)
                    or pred.dtype.kind != "i" or pred.min() < 0 or (pred[:, :, 0] > pred[:, :, 1]).any()
                    or not np.array_equal(pred.sum((2, 3)), reference_counts[indices].sum((2, 3)))):
                raise ValueError("Invalid, overlapping or mismatched latency block")
            audit_panel(positions, block["keys"], seed=plan["seed"])
            previous = end
            times.append(elapsed)
            layout.append((positions != sites[indices]).any(axis=-1))
            mask.append(z["stamps"] != masks[indices])
            counts.append(pred)
            recipient.extend(indices)
    if len(set(recipient)) != len(recipient):
        raise ValueError("Timing recipient repeated")
    return dict(times_ns=np.stack(times), sites_differ=np.vstack(layout), masks_differ=np.vstack(mask),
                counts=np.vstack(counts), hashes=hashes, positions=recipient)


def summarize_timing(blocks, replay, warm):
    ms = blocks["times_ns"] / 1e6
    idx = blocks["positions"]
    metrics = {}
    for j, name in enumerate(METHODS):
        v = ms[:, :, j]
        actual = blocks["counts"][:, j]
        ref = replay[idx, j]
        stats = {f"p{p}_ms": float(np.percentile(v, p)) for p in (50, 90, 95)}
        stats.update(first_ms=[w[name][0] / 1e6 for w in warm],
                     rank_p50_ms=[float(np.median(v[r::4])) for r in range(4)],
                     site_changes=int(blocks["sites_differ"][:, j].sum()),
                     mask_changes=int(blocks["masks_differ"][:, j].sum()),
                     count_changes=int((actual != ref).any(axis=(1, 2)).sum()),
                     b1_miou_pct=100 * miou(actual), replay_miou_pct=100 * miou(ref))
        metrics[name] = stats
    return metrics
