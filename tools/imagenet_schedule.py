"""Integer training budget for the SoftWhere ImageNet-1K proposal."""

CLASSES = 1_000
TRAIN_IMAGES = 1_281_167
VAL_IMAGES = 50_000
_RANKS = 4
_WARM, _RL, _ROLLOUTS = 15, 20, 8


def workload(batch_per_rank: int = 16) -> dict:
    """Return the proposed masked schedule. Count training examples once per exposure."""
    if type(batch_per_rank) is not int or batch_per_rank not in (16, 32):
        raise ValueError("Expected 16 or 32 images per rank")
    batch = _RANKS * batch_per_rank
    full, remainder = divmod(TRAIN_IMAGES, batch)
    per_epoch = full + int(remainder != 0)
    masked = per_epoch * batch - TRAIN_IMAGES

    def counts(start, stop, *, rl=False):
        # Count epoch-ending batches in [start, stop), even when a stage splits an epoch.
        updates = stop - start
        tails = stop // per_epoch - start // per_epoch
        slots, padding = updates * batch, tails * masked
        result = dict(updates=updates, examples=slots - padding, slots=slots, padding=padding)
        if rl:
            result.update(valid_rollouts=result["examples"] * _ROLLOUTS, rollout_slots=slots * _ROLLOUTS)
        return result

    n = _RL * per_epoch
    bounds = (0, n // 3, 2 * n // 3, n)
    stages = [
        dict(grid=grid, start_update=start, stop_update=stop, **counts(start, stop, rl=True))
        for grid, start, stop in zip((6, 18, 37), bounds[:-1], bounds[1:], strict=True)
    ]
    return dict(
        scope="SoftWhere proposal, training only, masked final batch",
        classes=CLASSES, train_images=TRAIN_IMAGES, val_images=VAL_IMAGES,
        ranks=_RANKS, batch_per_rank=batch_per_rank, global_batch=batch,
        per_epoch=dict(last_batch_valid=batch - masked, **counts(0, per_epoch)),
        warm=dict(epochs=_WARM, **counts(0, _WARM * per_epoch)),
        rl=dict(epochs=_RL, rollouts_per_example=_ROLLOUTS, **counts(0, n, rl=True),
                stage_indexing="zero-based RL updates, stop exclusive", stages=stages),
        total=dict(epochs=_WARM + _RL, **counts(0, (_WARM + _RL) * per_epoch)),
        drop_last_per_epoch=dict(updates=full, examples=full * batch, dropped=remainder, padding=0),
    )
