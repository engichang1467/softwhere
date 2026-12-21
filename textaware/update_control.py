"""Microbatch backward for the fixed-size, question-aware MLP caption trials."""

from contextlib import contextmanager, nullcontext

from torch.nn.parallel import DistributedDataParallel as DDP

from device_utils import amp_autocast
from textaware.efficient_loss import loss_terms


def backward_microbatch(model, batch, *, batch_per_rank: int, micro: int,
                        grad_acc_steps: int, no_sync: bool = False, scaler=None, fixed_media: bool = False):
    """Accumulate one zero-based micro, returning detached, unscaled local means and sites.

    All ranks must use the same complete window. For a streaming input use
    accumulation() to check completion before unscaling, clipping and stepping.
    """
    if (type(grad_acc_steps) is not int or type(micro) is not int
            or not 0 <= micro < grad_acc_steps):
        raise ValueError("Expected a zero-based micro within a positive accumulation window")
    if type(fixed_media) is not bool:
        raise ValueError("Expected a boolean fixed-media option")
    if type(no_sync) is not bool or (no_sync and not isinstance(model, DDP)):
        raise ValueError("no_sync must be a bool and requires DDP when enabled")
    if isinstance(model, DDP) and not model.require_backward_grad_sync:
        raise ValueError("An enclosing no_sync would suppress the final reduction")

    defer = no_sync and micro + 1 < grad_acc_steps
    # DDP configures the reducer in forward. Backward alone is too late to defer.
    with model.no_sync() if defer else nullcontext():
        with amp_autocast(batch["input_ids"].device):
            extra = {"fixed_media": True} if fixed_media else {}
            ce, kl, div, sites = loss_terms(model, batch, batch_per_rank=batch_per_rank, **extra)
            ce_part = ce / grad_acc_steps
            div_part = div / grad_acc_steps
        # Match train.run_alignment's order and keep the zero-weight branch
        # in the graph. DDP already averages rank gradients.
        loss = ce_part + kl / grad_acc_steps + 0.0 * div_part
        (loss if scaler is None else scaler.scale(loss)).backward()
    return ce.detach(), kl.detach(), div.detach(), sites.detach()


@contextmanager
def accumulation(model, *, batch_per_rank: int, grad_acc_steps: int,
                 no_sync: bool = False, scaler=None, fixed_media: bool = False):
    """Yield backward(batch) for exactly one update. Step only after clean exit.

    On error discard the partial gradients. This helper never owns the optimizer.
    """
    if type(grad_acc_steps) is not int or grad_acc_steps < 1:
        raise ValueError("Expected a positive accumulation window")
    micro = 0

    def backward(batch):
        nonlocal micro
        if micro is None or micro >= grad_acc_steps:
            raise ValueError("Closed or exhausted accumulation window")
        result = backward_microbatch(model, batch, batch_per_rank=batch_per_rank,
                                     micro=micro, grad_acc_steps=grad_acc_steps,
                                     no_sync=no_sync, scaler=scaler, fixed_media=fixed_media)
        micro += 1
        return result

    try:
        yield backward
        if micro != grad_acc_steps:
            raise ValueError(f"Incomplete accumulation window ({micro}/{grad_acc_steps})")
    finally:
        micro = None
