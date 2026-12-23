"""Fenced B1 caption replay, separate from optimizer timing and XProf.

Run on every DDP rank. Native minus local includes reducer work, differences
in overlap, synchronization and rank arrival times. It cannot isolate the
duration of a collective. Both variants still reduce the validity count.
"""

from contextlib import nullcontext
from time import perf_counter_ns

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from device_utils import all_reduce_sum, amp_autocast, synchronize
from textaware.efficient_loss import loss_terms


_ACCUMULATION = 64  # Preserve the original four-rank B1 microstep gradient scale.
_FIELDS = {"input_ids", "attention_mask", "pixel_values", "labels", "question_mask"}


def _micro(step, batch, world_size, *, local):
    device, ddp = step.device, step.ddp

    def fence():
        synchronize(device)
        return perf_counter_ns()

    start = fence()
    inputs = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
    copied = fence()

    valid = (inputs["question_mask"].any(dim=1)
             & (inputs["input_ids"] == step.raw.image_token_id).sum(1).eq(1)
             & inputs["labels"].ne(-100).any(dim=1))
    if all_reduce_sum(valid.sum(dtype=torch.int32)).item() != world_size:
        raise ValueError("Every pilot example needs one image, a question and a valid answer")
    checked = fence()

    with ddp.no_sync() if local else nullcontext():
        with amp_autocast(device):
            ce, kl, div, _ = loss_terms(ddp, inputs, batch_per_rank=1)
            ce_part = ce / _ACCUMULATION
            div_part = div / _ACCUMULATION
        loss = ce_part + kl / _ACCUMULATION + 0.0 * div_part
        forwarded = fence()
        step.scaler.scale(loss).backward()
    finished = fence()
    return dict(h2d_ms=(copied - start) / 1e6, valid_ms=(checked - copied) / 1e6,
                forward_ms=(forwarded - checked) / 1e6, backward_ms=(finished - forwarded) / 1e6,
                total_ms=(finished - start) / 1e6), loss.detach()


def component_probe(step, batch, ctx, *, warmup=3, active=5):
    """Replay one CPU caption after the caller's restore, without any update.

    Each pair runs ordinary DDP then a local backward. Each mode receives
    'warmup' untabulated and 'active' recorded micros. Times are rank-local
    milliseconds. Loss is the unscaled local mean CE + KL over both active
    streams. Each micro starts with cleared gradients, including warmups.
    """
    if type(warmup) is not int or warmup < 0 or type(active) is not int or active < 1:
        raise ValueError("Expected nonnegative warmup and positive active counts")
    ddp = step.ddp
    if (not isinstance(ddp, DDP) or ddp.module is not step.raw or not ddp.training
            or not step.raw.training or not torch.is_grad_enabled() or not ddp.require_backward_grad_sync
            or dist.get_world_size() != ctx.world_size or dist.get_world_size(ddp.process_group) != ctx.world_size):
        raise ValueError("Expected the restored training model with ordinary DDP on all ranks")
    # Fail on every rank before entering the first timed validity collective.
    # This metadata check and the final finite check are outside all timers.
    aligned = (isinstance(batch, dict) and batch.keys() == _FIELDS
               and all(isinstance(t, torch.Tensor) and t.device.type == "cpu" and not t.requires_grad
                       and t.ndim and t.size(0) == 1 for t in batch.values())
               and batch["input_ids"].ndim == 2
               and all(batch[k].shape == batch["input_ids"].shape
                       for k in ("question_mask", "attention_mask", "labels")))
    ready = torch.tensor(int(aligned), dtype=torch.int32, device=step.device)
    if all_reduce_sum(ready).item() != ctx.world_size:
        raise ValueError("Expected a single aligned CPU caption per rank")

    timings = {"native": [], "local": []}
    losses = []
    ddp.zero_grad(set_to_none=True)
    for index in range(warmup + active):
        for mode in timings:
            try:
                timing, loss = _micro(step, batch, ctx.world_size, local=mode == "local")
            finally:
                ddp.zero_grad(set_to_none=True)
                # no_sync restores backward synchronization, but its forward
                # disables the *next* buffer broadcast. Re-arm ordinary DDP.
                ddp.require_forward_param_sync = True
            if index >= warmup:
                timings[mode].append(timing)
            losses.append(loss)

    # No metric transfer in the measured intervals.
    values = torch.stack(losses)
    finite = torch.isfinite(values).all().to(torch.int32)
    if all_reduce_sum(finite).item() != ctx.world_size:
        raise ValueError("Nonfinite diagnostic loss")
    mean = values[2 * warmup:].cpu().double().mean().item() * _ACCUMULATION
    return dict(warmup=warmup, active=active, loss=mean, **timings)
