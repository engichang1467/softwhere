"""Every-step credit on fixed PR #54 pairs with global, mass-matched weights."""

import math

import numpy as np
import torch
from torch.nn import functional as F

from . import dense_credit as credit
from .dense_disruption import GRID, require_d2
from .dense_hybrid import native
from .dense_shift_run import coordinated
from .device_utils import all_reduce_sum


ARMS = ("control", "exchange1", "replay1", "uniform_exchange", "uniform_replay",
        "flip_exchange", "flip_replay")


def pair_counts(data) -> tuple[int, int]:
    """Return local joint acceptances N and opposite-sign pairs D, including on control."""
    ex, rp = data["exchange"], data["replay"]
    if (any(not isinstance(s, np.ndarray) or s.ndim != 1 or s.dtype.kind != "i"
            or not np.isin(s, (-1, 0, 1)).all() for s in (ex, rp))
            or not np.array_equal(ex == 0, rp == 0)):
        raise ValueError("Expected jointly accepted or rejected frozen signs")
    return int(np.count_nonzero(ex)), int(np.count_nonzero(ex * rp == -1))


def weighted_sums(maps, data, arm: str, global_counts: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Local effective and raw loss sums. Both use the same global N denominator downstream.

    global_counts contains the all-reduced [N, D]. Keep the ratio on device.
    Apply weights outside softplus so uniform attenuation leaves the margin intact.
    """
    if (arm not in ARMS or maps.shape != (len(maps), 4, GRID**2) or maps.dtype != torch.float32
            or global_counts.shape != (2,) or global_counts.device != maps.device):
        raise ValueError("Invalid arm, score maps or global counts")
    if arm in ARMS[:3]:
        # These branches are always on (or always off) in the original solver.
        raw, _ = credit.paired_term(maps, data, arm, 0)
        return raw, raw

    mode, branch = arm.split("_")
    owner = data["owner"].astype(np.int64)
    ids = np.stack([data["original"], data["alternative"]], axis=1)
    idx = torch.from_numpy(owner[:, None] * GRID**2 + ids).to(maps.device)
    scores = maps.flatten(1).gather(1, idx)
    margin = scores[:, 1] - scores[:, 0]
    sign = torch.from_numpy(data[branch].astype(np.float32)).to(maps.device)
    terms = sign.abs() * F.softplus(-sign * margin)
    raw = terms.sum()
    if mode == "uniform":
        n, d = global_counts.detach().unbind()
        return raw * (d / n.clamp_min(1)), raw
    flips = data["exchange"] * data["replay"] == -1
    mask = torch.from_numpy(flips.astype(np.float32)).to(maps.device)
    return (terms * mask).sum(), raw


def _reduced_step(ctx, model, head, readout, optimizer, batch, data, seed, arm, cohort, accepted):
    """Use PR #54's supervised gradient, summed rank gradients and global clipping."""
    with coordinated(ctx, "weighted forward"):
        optimizer.zero_grad(set_to_none=True)
        images, prefix, maps, labels, counts = credit.inputs(ctx, model, readout, batch, seed)
        chosen = np.stack([native(row) for row in maps.detach().cpu().numpy()])
        require_d2(chosen)
        sites = torch.from_numpy(chosen).to(images.device)
        ce = credit.task_sum(model, images, prefix, maps, sites, readout, labels)
        aux, raw = weighted_sums(maps, data, arm, cohort)
        same = chosen[np.arange(credit.LOCAL), data["step"]] == data["original"]
        stats = torch.tensor([int(counts.sum()), int(same.sum())],
                             device=ctx.device, dtype=torch.float32)
        stats = torch.cat((torch.stack((ce.detach(), aux.detach(), raw.detach())), stats))

    totals = all_reduce_sum(stats)
    ce_sum, aux_sum, raw_sum, pixels, matched = totals.cpu().tolist()
    if not math.isfinite(ce_sum + aux_sum + raw_sum) or not pixels:
        raise FloatingPointError("Nonfinite loss or void global step")
    with coordinated(ctx, "weighted backward"):
        (ce / totals[3] + aux / cohort[0].clamp_min(1)).backward()
        params = list(head.parameters())
        if any(p.grad is None or p.grad.dtype != torch.float32 for p in params):
            raise ValueError("Disconnected or non-FP32 head")
        flat = torch.cat([p.grad.reshape(-1) for p in params])

    flat = all_reduce_sum(flat)
    norm = torch.linalg.vector_norm(flat)
    magnitude = float(norm.item())
    if not math.isfinite(magnitude):
        raise FloatingPointError("Nonfinite selector gradient")
    with coordinated(ctx, "weighted update"):
        flat = flat * (credit.CLIP / (norm + 1e-6)).clamp(max=1)
        for p, g in zip(params, flat.split([p.numel() for p in params]), strict=True):
            p.grad = g.view_as(p)
        optimizer.step()
    return dict(task_ce=ce_sum / pixels, pair_loss=aux_sum / max(1, accepted), active=accepted,
                pixels=int(pixels), step_matches=int(matched), grad_norm=magnitude,
                weight_raw=raw_sum / max(1, accepted))


def step(ctx, model, head, readout, optimizer, batch, data, seed, arm, update) -> dict:
    """One frozen-teacher AdamW step. All six pair arms retain every acceptance."""
    if arm not in ARMS or type(update) is not int or not 0 <= update < credit.STEPS:
        raise ValueError("Invalid weight-study arm or update")
    with coordinated(ctx, "frozen weight cohort"):
        local = pair_counts(data)
        if len(data["exchange"]) != credit.LOCAL:
            raise ValueError("Wrong local label count")
        cohort = torch.tensor(local, device=ctx.device, dtype=torch.float32)
        before = [p.detach().clone() for p in head.parameters()]
    cohort = all_reduce_sum(cohort)
    n, d = map(int, cohort.cpu().tolist())
    if not 0 <= d <= n <= credit.BATCH:
        raise ValueError("Invalid global weight cohort")

    if arm in ARMS[:3]:
        values = credit.step(ctx, model, head, readout, optimizer, batch, data, seed, arm, update)
        values["weight_raw"] = values["pair_loss"]
        mass = 0 if arm == "control" else n
    else:
        values = _reduced_step(ctx, model, head, readout, optimizer, batch, data, seed, arm, cohort, n)
        mass = d

    with coordinated(ctx, "measuring AdamW displacement"):
        # The parameter delta includes decay and moment history, even on D=0 steps.
        delta = torch.cat([(p.detach() - old).reshape(-1)
                           for p, old in zip(head.parameters(), before, strict=True)])
        displacement = float(torch.linalg.vector_norm(delta).item())
        if not math.isfinite(displacement) or values["active"] != (0 if arm == "control" else n):
            raise ValueError("Invalid parameter update or active count")
    return dict(values, weight_accepted=n, weight_flips=d, weight_mass=mass,
                weight_displacement=displacement)
