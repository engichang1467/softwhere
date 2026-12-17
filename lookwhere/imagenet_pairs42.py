"""Paired ImageNet hits from the unchanged dense or native H5 validation pass."""

import torch

if __package__:
    from . import imagenet_eval as evaluation
else:
    import imagenet_eval as evaluation


def _check(metrics, hits, prefix=""):
    n = len(hits)
    top1, top5 = hits.sum(0).tolist()
    if (not n or metrics.get(prefix + "images") != n
            or metrics.get(prefix + "top1_pct") != 100 * top1 / n
            or metrics.get(prefix + "top5_pct") != 100 * top5 / n
            or (not prefix and (metrics.get("correct"), metrics.get("correct5")) != (top1, top5))):
        raise ValueError(f"Paired hits disagree with {prefix}validation metrics")


def score(model, loader, ctx, *, dense, overlap):
    """Return evaluation metrics and CPU bool [50000, 2] top-1/top-5 hits on every rank."""
    # The count column detects duplicate owners even for rows with two misses.
    records = torch.zeros((evaluation._IMAGES, 3), dtype=torch.float32, device="cpu")
    pending = []

    def capture(_head, _inputs, output):
        # Both H5 paths end at head(...).float(). Return the entire host batch
        # so evaluate's scores.cpu() reuses this transfer, even on empty ranks.
        scores = output.detach().float().cpu()
        pending.append(scores)
        return scores

    def batches():
        for batch in loader:
            yield batch
            # evaluate gathers loader status on every next(), including exhaustion.
            # Check and score here so a local capture error also stops the peers.
            if len(pending) != 1:
                raise ValueError("Missing or duplicate paired classifier call")
            _, labels, rows, valid = batch
            top = pending.pop()[valid].argsort(dim=1, descending=True, stable=True)[:, :5]
            hits = top.eq(labels[valid, None])
            values = torch.stack((torch.ones_like(hits[:, 0]), hits[:, 0], hits.any(1)), dim=1)
            records.index_add_(0, rows[valid], values.float())

    with model.extractor.head.register_forward_hook(capture):
        metrics = evaluation.evaluate(model, batches(), ctx, dense=dense, seed=42, overlap=overlap)

    records = evaluation.all_reduce_sum(records.to(ctx.device)).cpu()
    if not records[:, 0].eq(1).all():
        raise ValueError("Missing or duplicate paired validation rows")
    hits = records[:, 1:].bool()
    _check(metrics, hits)
    if overlap is not None:
        _check(metrics, hits[~overlap], "disjoint_")
    return metrics, hits
