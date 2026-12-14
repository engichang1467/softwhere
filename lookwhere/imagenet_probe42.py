"""Paired dense transport check at update 1,920, using only future training images."""

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

if __package__:
    from . import imagenet_partitions as partitions
    from .device_utils import all_reduce_sum, amp_autocast
    from .imagenet_data import ImageNetDataset, _transform
else:
    from device_utils import all_reduce_sum, amp_autocast
    from imagenet_data import ImageNetDataset, _transform
    import imagenet_partitions as partitions


_SEED, _BATCH, _WORLD = 42, 8, 4
_SHAPE = (3, 518, 518)


def _rows(root):
    """Take the next five clean rows per class after the two PR41 holdouts."""
    pack = json.loads((root / "manifest.json").read_bytes())
    train, val = (partitions._index(root, pack["splits"][s], s) for s in ("train", "val"))
    prefix = partitions._PR40_PREFIX
    splits, _ = partitions._partition(train, val, prefix)
    # The PR41 training subset retains early rows. Exclude by original permutation
    # position, before filtering for duplicates, overlap and holdout membership.
    rng = torch.Generator(device="cpu").manual_seed(_SEED)
    order = torch.randperm(len(train), generator=rng, device="cpu").numpy()
    eligible = np.zeros(len(train), dtype=bool)
    eligible[splits["train"]] = True
    tail = order[prefix:]
    candidates = tail[eligible[tail]]
    labels = train["label"][candidates]
    counts = np.bincount(labels, minlength=partitions.packed.CLASSES)
    if counts.min() < 5:
        raise ValueError("Insufficient unseen training rows for transport probe")
    starts = counts.cumsum() - counts
    selected = candidates[labels.argsort(kind="stable")[starts[:, None] + np.arange(5)]]
    ids = np.sort(selected.ravel())  # Canonical global ID order for the bootstrap.
    # A single producer and IDs below 2**24 make FP32 SUM exact.
    return torch.from_numpy(np.column_stack((ids, train["label"][ids])).astype(np.float32))


def _prepare(root, rank):
    source = ImageNetDataset(root, "train", seed=_SEED)
    if source.digest != partitions._PINS["train"]:
        raise ValueError("Unexpected training index")
    source.transform = _transform("val")
    count = 5 * partitions.packed.CLASSES
    rows = _rows(root) if rank == 0 else torch.zeros((count, 2), dtype=torch.float32)
    return source, rows


def _checked(ctx, action, *args):
    """Agree on failures before advancing, suppressing row-specific loader errors."""
    try:
        result = action(*args)
    except Exception:
        result = None
    failed = torch.tensor([float(result is None)], dtype=torch.float32, device=ctx.device)
    if all_reduce_sum(failed).cpu().item():
        raise RuntimeError(f"ImageNet transport probe {action.__name__} failed on at least one rank")
    return result


def _batch(source, rows, model, device):
    # Keep both forwards static even on the three empty ranks at the tail.
    images = torch.zeros((_BATCH, *_SHAPE), dtype=torch.float32, device="cpu")
    for i, (row, target) in enumerate(rows.tolist()):
        image, label, actual = source[row]
        if actual != row or label != target or image.dtype != torch.float32 or image.shape != _SHAPE:
            raise ValueError("Unexpected probe sample")
        images[i].copy_(image)

    targets = rows[:, 1]
    values = torch.ones((len(rows), 5), dtype=torch.float32, device="cpu")
    for col, host in ((1, images), (3, images.bfloat16())):
        inputs = host.to(device).float()
        with amp_autocast(device):
            prefix = model.selector_prefix(inputs)
            logits = model.extractor.head(model.dense_cls(inputs, prefix)).float()
        if logits.shape != (_BATCH, partitions.packed.CLASSES):
            raise ValueError("Unexpected probe logits")
        scores = logits.cpu()[:len(rows)]
        values[:, col] = scores.argmax(1).eq(targets)
        values[:, col + 1] = F.cross_entropy(scores, targets, reduction="none")
    return values


def _summary(records):
    if not torch.isfinite(records).all() or not records[:, 0].eq(1).all():
        raise ValueError("Nonfinite, missing or duplicate probe observations")
    _, fp, fp_ce, bf, bf_ce = records.double().mean(0).tolist()
    delta = (records[:, 3] - records[:, 1]).numpy().astype(np.float64) * 100
    rng = np.random.default_rng(_SEED)
    draws = np.empty(20_000)
    for i in range(0, len(draws), 100):
        ids = rng.integers(len(delta), size=(100, len(delta)))
        draws[i:i + 100] = delta[ids].mean(axis=1)
    low, high = np.quantile(draws, [.025, .975])
    return dict(images=float(len(records)), fp32_top1_pct=100 * fp, bf16_top1_pct=100 * bf,
                fp32_ce=fp_ce, bf16_ce=bf_ce, top1_low_pp=float(low), top1_high_pp=float(high))


@torch.no_grad()
def probe(model, root, ctx) -> dict[str, float]:
    """Return identical global metrics on each rank. Bounds are BF16 minus FP32, in pp."""
    if ctx.world_size != _WORLD or not 0 <= ctx.rank < _WORLD:
        raise ValueError("Expected four ImageNet probe ranks")
    modes = [(module, module.training) for module in model.modules()]
    try:
        with torch.random.fork_rng(devices=[]):
            model.eval()
            source, rows = _checked(ctx, _prepare, Path(root), ctx.rank)
            rows = all_reduce_sum(rows.to(ctx.device)).cpu().long()
            if not (rows[1:, 0] > rows[:-1, 0]).all():
                raise ValueError("Missing or duplicate global probe IDs")
            records = torch.zeros((len(rows), 5), dtype=torch.float32, device="cpu")
            for start in range(0, len(rows), _BATCH * _WORLD):
                offset = start + ctx.rank * _BATCH
                block = slice(offset, offset + _BATCH)
                records[block] = _checked(ctx, _batch, source, rows[block], model, ctx.device)
            return _summary(all_reduce_sum(records.to(ctx.device)).cpu())
    finally:
        for module, training in modes:
            module.training = training
