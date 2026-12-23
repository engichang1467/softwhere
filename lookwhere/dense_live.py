"""K72 live credit at scheduled pre-update states. No replay at inference."""

import math
from time import perf_counter

import numpy as np
import torch

from . import dense_credit as credit
from . import dense_live_survival as survival
from .dense_credit_labels import pack, summarize
from .dense_credit_probes import interventions
from .dense_disruption import require_d2
from .dense_engine import _features
from .dense_hybrid import native
from .dense_intervention import Probe
from .dense_shift_run import coordinated
from .device_utils import all_reduce_sum, synchronize


ARMS = ("control", "exchange", "replay", "live_exchange", "live_replay")
_COUNTS = ("attempts", "accepted", "excluded", "no_neighbor", "conflict", "fallback",
           "void", "tie", "legal", "scored", "changed", "changed_order",
           "exchange_only", "replay_only", "robust")
COUNTERS = (*_COUNTS, "flips", "both", "neither", "changed_sites", "changed_slots", *survival.COUNTERS)


@torch.no_grad()
def price(ctx, model, readout, batch, seed, update, prepared) -> tuple[dict[str, np.ndarray], list[Probe]]:
    """Price both branches from one live inputs() call using the raw update index."""
    if type(update) is not int or not 0 <= update < credit.STEPS:
        raise ValueError("Expected a zero-based training update")
    images, prefix, maps, labels, counts = prepared
    scores = maps.detach().cpu().numpy()
    probes = interventions(scores, batch[2], seed, update // 8)
    if any(tuple(native(row)) != p.original for row, p in zip(scores, probes, strict=True)):
        raise ValueError("Fresh original disagrees with live greedy D2")
    losses = []
    for field in ("original", "exchange", "replay"):
        picks = [p.original if p.skip else getattr(p, field) for p in probes]
        sites = torch.tensor(picks, device=ctx.device, dtype=torch.long)
        features = _features(model, images, prefix, sites)
        losses.append(credit.per_image(features, sites, readout, labels))
    fresh = pack(probes, torch.stack(losses, 1).cpu().numpy(), counts)
    return fresh, probes


def _counts(rows):
    summary = summarize(rows)
    ex, rp = rows["exchange"], rows["replay"]
    return dict({k: summary[k] for k in _COUNTS}, flips=summary["reversed"],
                both=int(((ex > 0) & (rp > 0)).sum()), neither=int(((ex < 0) & (rp < 0)).sum()),
                changed_sites=int(rows["changed"].sum()), changed_slots=int(rows["slots"].sum()))


def _check_pair(data, fresh, update):
    # The hash fixes the quota and slot, even if the chosen sites diverge.
    if any(not np.array_equal(data[k], fresh[k]) for k in ("owner", "step")):
        raise ValueError("Live draw differs from frozen owner or slot")
    if update == 0 and (data.keys() != fresh.keys() or any(
            data[k].dtype != v.dtype or not np.array_equal(data[k], v) for k, v in fresh.items())):
        raise ValueError("Step-zero live and frozen labels disagree")


def _live_update(ctx, model, head, readout, optimizer, prepared, chosen, data, fresh, branch, update):
    """Match the PR #54 gradient and clipping order with a fresh auxiliary pair."""
    with coordinated(ctx, "live loss"):
        images, prefix, maps, labels, counts = prepared
        sites = torch.from_numpy(chosen).to(images.device)
        ce = credit.task_sum(model, images, prefix, maps, sites, readout, labels)
        aux, n = credit.paired_term(maps, fresh, branch, update)
        # Measure retention against the frozen labels, never the tautological fresh pick.
        same = chosen[np.arange(credit.LOCAL), data["step"]] == data["original"]
        stats = torch.tensor([int(counts.sum()), n, int(same.sum())],
                             device=ctx.device, dtype=torch.float32)
        stats = torch.cat((torch.stack((ce.detach(), aux.detach())), stats))

    totals = all_reduce_sum(stats)
    ce_sum, aux_sum, pixels, active, matched = totals.cpu().tolist()
    if not math.isfinite(ce_sum + aux_sum) or not pixels:
        raise FloatingPointError("Nonfinite loss or void global step")
    with coordinated(ctx, "live backward"):
        (ce / totals[2] + aux / totals[3].clamp_min(1)).backward()
        params = list(head.parameters())
        if any(p.grad is None or p.grad.dtype != torch.float32 for p in params):
            raise ValueError("Disconnected or non-FP32 head")
        flat = torch.cat([p.grad.reshape(-1) for p in params])

    flat = all_reduce_sum(flat)
    norm = torch.linalg.vector_norm(flat)
    magnitude = float(norm.item())
    if not math.isfinite(magnitude):
        raise FloatingPointError("Nonfinite selector gradient")
    with coordinated(ctx, "live update"):
        flat = flat * (credit.CLIP / (norm + 1e-6)).clamp(max=1)
        for p, g in zip(params, flat.split([p.numel() for p in params]), strict=True):
            p.grad = g.view_as(p)
        optimizer.step()
    return dict(task_ce=ce_sum / pixels, pair_loss=aux_sum / max(1, active), active=int(active),
                pixels=int(pixels), step_matches=int(matched), grad_norm=magnitude)


def step(ctx, model, head, readout, optimizer, batch, data, seed, arm, update, *, audit=True) -> dict:
    """One optimizer update. Counts are global, price_s and audit_s are local wall seconds.

    Scheduled auxiliary counts use the respective arm's actual rows. Survival
    counts condition on frozen acceptance and are zero outside audited live steps.
    """
    if arm not in ARMS or type(update) is not int or not 0 <= update < credit.STEPS:
        raise ValueError("Unknown credit arm or update")
    branch = arm.removeprefix("live_")
    live = branch != arm
    scheduled = branch != "control" and update % 8 == 0
    counters = dict.fromkeys(COUNTERS, 0)
    price_s = audit_s = 0.0
    if scheduled:
        with coordinated(ctx, "paired credit counts"):
            if live:
                optimizer.zero_grad(set_to_none=True)
                prepared = credit.inputs(ctx, model, readout, batch, seed)
                synchronize(ctx.device)
                start = perf_counter()
                fresh, probes = price(ctx, model, readout, batch, seed, update, prepared)
                price_s = perf_counter() - start
                _check_pair(data, fresh, update)
                chosen = np.asarray([p.original for p in probes], dtype=np.int64)
                require_d2(chosen)
                if audit:
                    start = perf_counter()
                    observed = survival.audit(ctx, model, readout, prepared, probes, data, fresh)
                    audit_s = perf_counter() - start
                    if set(observed) != set(survival.COUNTERS) or any(
                            type(v) is not int or not 0 <= v <= credit.LOCAL for v in observed.values()):
                        raise ValueError("Invalid local survival counts")
                    counters.update(observed)
            counters.update(_counts(fresh if live else data))
            totals = torch.tensor([counters[k] for k in COUNTERS], device=ctx.device, dtype=torch.float32)
        # Keep the original five loss statistics and their reduction shape intact.
        totals = all_reduce_sum(totals).cpu().tolist()
        counters = dict(zip(COUNTERS, map(int, totals), strict=True))

    if live and scheduled:
        values = _live_update(ctx, model, head, readout, optimizer, prepared, chosen,
                              data, fresh, branch, update)
    else:
        values = credit.step(ctx, model, head, readout, optimizer, batch, data, seed, branch, update)
    if values["active"] != counters["accepted"]:
        raise ValueError("Auxiliary denominator disagrees with paired acceptance")
    return dict(values, **counters, price_s=price_s, audit_s=audit_s)
