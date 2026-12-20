"""Matched K72 credit gradients and disposable one-step task-only diagnostics."""

from copy import copy, deepcopy
import math
from time import perf_counter

import numpy as np
import torch
from torch import nn

from . import dense_credit as credit
from .dense_credit_labels import summarize
from .dense_data import IGNORE_INDEX
from .dense_disruption import require_d2
from .dense_engine import _features, _fp32_matmuls
from .dense_hybrid import native
from .dense_live import price
from .dense_readout import dense_probe_loss
from .dense_shift_run import coordinated
from .device_utils import all_reduce_sum, cpu_state_dict, synchronize


SHADOW_STEPS = (0, 136, 280, 424, 560)
_SOURCES = ("frozen", "live")
_BRANCHES = ("exchange", "replay")


def _shell(module):
    # The backbone and extractor are read-only. Give the copied parent its
    # own child registry so installing a head cannot replace a live module.
    result = copy(module)
    result._modules = module._modules.copy()
    return result


def _clone_head(module):
    """Copy only the selector tree. Never deepcopy a TPU tensor or run constructors."""
    result = _shell(module)
    result._parameters = {k: None if p is None else nn.Parameter(p.detach().clone(), p.requires_grad)
                          for k, p in module._parameters.items()}
    result._buffers = {k: None if b is None else b.detach().clone() for k, b in module._buffers.items()}
    for name, child in module.named_children():
        result._modules[name] = _clone_head(child)
    return result


def _fork(model, head, seed):
    index = seed - 42
    if model.transfer.heads[index] is not head or model.training or head.training:
        raise ValueError("Expected the selected evaluation-mode K72 head")
    replica = _shell(model)
    replica.transfer = _shell(model.transfer)
    replica.transfer.heads = _shell(model.transfer.heads)
    candidate = _clone_head(head)
    replica.transfer.heads[index] = candidate
    return replica, candidate


def _sites(maps):
    rows = np.stack([native(row) for row in maps.detach().cpu().numpy()])
    require_d2(rows)
    return torch.from_numpy(rows).to(maps.device)


def _state(head, optimizer):
    # CPU AdamW step counters may already be host tensors. The caller makes
    # independent CPU copies before load_state_dict, which can alias them.
    return dict(head=credit.fingerprint(head), optimizer=cpu_state_dict(optimizer.state_dict()),
                grads=[None if p.grad is None else p.grad.detach().cpu() for p in head.parameters()],
                rng=torch.get_rng_state())


def _losses(ctx, model, readout, batch, data, seed, update):
    prepared = credit.inputs(ctx, model, readout, batch, seed)
    images, prefix, maps, labels, counts = prepared
    fresh, _ = price(ctx, model, readout, batch, seed, update, prepared)
    if (any(not np.array_equal(data[k], fresh[k]) for k in ("owner", "step"))
            or (update == 0 and any(not np.array_equal(data[k], v) for k, v in fresh.items()))):
        raise ValueError("Unmatched frozen and live shadow decisions")
    task = credit.task_sum(model, images, prefix, maps, _sites(maps), readout, labels)
    losses, counts_host = [], [int(counts.sum())]
    for rows in (data, fresh):
        summary = summarize(rows)
        counts_host.extend((summary["accepted"], summary["reversed"]))
        for branch in _BRANCHES:
            loss, n = credit.paired_term(maps, rows, branch, update)
            if n != summary["accepted"]:
                raise ValueError("Unpaired shadow labels")
            losses.append(loss)
    stats = torch.cat((torch.tensor(counts_host, device=ctx.device, dtype=torch.float32),
                       torch.stack([task, *losses]).detach()))
    return maps, task, losses, stats


def _gradients(head, maps, task, losses, totals):
    # Backpropagate through the expensive extractor once. Combine upstream
    # scores before differentiating the head, exactly as in a joint update.
    task_grad, = torch.autograd.grad(task / totals[0], maps)
    upstream = [task_grad]
    for i, loss in enumerate(losses):
        denominator = totals[1 + 2 * (i // 2)].clamp_min(1)
        grad, = torch.autograd.grad(loss / denominator, maps, retain_graph=i + 1 < len(losses))
        upstream.append(grad)
    # Rows 0..4 are task, frozen E/R, live E/R. Rows 5..6 are the live joint updates.
    upstream.extend((task_grad + upstream[3], task_grad + upstream[4]))
    params = list(head.parameters())
    flat = []
    for i, grad in enumerate(upstream):
        parts = torch.autograd.grad(maps, params, grad, retain_graph=i + 1 < len(upstream))
        flat.append(torch.cat([g.reshape(-1) for g in parts]))
    return torch.stack(flat)


def _measure(gradients, totals):
    # Only small all-reduced head vectors reach CPU. Use double precision
    # here for reporting and retain FP32 for actual clipping and AdamW.
    host = gradients.detach().cpu()
    if not torch.isfinite(host).all():
        raise FloatingPointError("Nonfinite shadow gradient")
    task, *aux = host.double()
    pixels, fa, fr, la, lr, ce, *losses = totals.cpu().tolist()
    out = dict(task_pixels=int(pixels), task_ce=ce / pixels, task_norm=task.norm().item())

    def alignment(name, grad):
        norm = grad.norm().item()
        dot = grad.dot(task).item()
        scale = out["task_norm"] * norm
        out[name + "_norm"] = norm
        out[name + "_dot"] = dot
        out[name + "_cosine"] = min(1., max(-1., dot / scale)) if scale else 0.
        out[name + "_cosine_valid"] = int(scale > 0)

    for i, (source, accepted, flipped) in enumerate(zip(_SOURCES, (fa, la), (fr, lr), strict=True)):
        out[source + "_accepted"] = int(accepted)
        out[source + "_reversals"] = int(flipped)
        for j, branch in enumerate(_BRANCHES):
            key = f"{source}_{branch}"
            alignment(key, aux[2*i+j])
            out[key + "_loss"] = losses[2*i+j] / max(1, accepted)
        alignment(source + "_difference", aux[2*i+1] - aux[2*i])
    return out


def _apply(head, state, gradient):
    opt = credit.optimizer_for(head)
    opt.load_state_dict(deepcopy(state))
    norm = torch.linalg.vector_norm(gradient)
    if not math.isfinite(norm.item()):
        raise FloatingPointError("Nonfinite shadow clipping norm")
    clipped = gradient * (credit.CLIP / (norm + 1e-6)).clamp(max=1)
    params = list(head.parameters())
    for p, g in zip(params, clipped.split([p.numel() for p in params]), strict=True):
        p.grad = g.view_as(p)
    opt.step()


@torch.no_grad()
def _diagnose(ctx, model, candidate, original, state, readout, diagnostic, seed, gradients):
    values = []
    for gradient in (None, gradients[0], gradients[5], gradients[6]):
        if gradient is not None:
            candidate.load_state_dict(original.state_dict())
            _apply(candidate, state, gradient)
        images, prefix, maps, labels, counts = credit.inputs(ctx, model, readout, diagnostic, seed)
        sites = _sites(maps)
        features = _features(model, images, prefix, sites)
        values.append(dense_probe_loss(features, sites, readout, labels, ignore_index=IGNORE_INDEX,
                                       reduction="sum", chunk_size=1, retain_pixels=True))
    return torch.cat((torch.tensor([int(counts.sum())], dtype=torch.float32, device=ctx.device),
                      torch.stack(values)))


@torch.enable_grad()
@_fp32_matmuls()
def shadow(ctx, model, head, readout, optimizer, batch, diagnostic, data, seed, update) -> dict[str, float | int]:
    """Compare frozen/live auxiliary gradients and three updates from one pre-update state.

    Dot products and cosines reference the global unclipped task gradient.
    Differences are replay minus exchange. A zero norm makes cosine_valid=0.
    The caller supplies the unused final fit batch and the current frozen rows.
    """
    with coordinated(ctx, "shadow pre-update state"):
        synchronize(ctx.device)
        start = perf_counter()
        if seed not in (42, 43) or update not in SHADOW_STEPS or set(batch[2]).intersection(diagnostic[2]):
            raise ValueError("Invalid shadow schedule or overlapping diagnostic")
        params = list(head.parameters())
        if (len(optimizer.param_groups) != 1 or
                [id(p) for p in params] != [id(p) for p in optimizer.param_groups[0]["params"]]):
            raise ValueError("Wrong shadow optimizer parameters")
        before = deepcopy(_state(head, optimizer))
        states = before["optimizer"]["state"]
        if len(states) != (len(params) if update else 0) or any(int(s["step"]) != update for s in states.values()):
            raise ValueError("Expected the task-only optimizer before this update")
        replica, candidate = _fork(model, head, seed)
        maps, task, losses, stats = _losses(ctx, replica, readout, batch, data, seed, update)
    totals = all_reduce_sum(stats)
    with coordinated(ctx, "shadow global denominators"):
        if not torch.isfinite(totals.cpu()).all() or totals[0].item() <= 0:
            raise FloatingPointError("Invalid shadow loss or empty task batch")
        local = _gradients(candidate, maps, task, losses, totals)
    gradients = all_reduce_sum(local)
    with coordinated(ctx, "shadow AdamW and diagnostic evaluation"):
        out = _measure(gradients, totals)
        scores = _diagnose(ctx, replica, candidate, head, before["optimizer"], readout, diagnostic, seed, gradients)
    scores = all_reduce_sum(scores)
    with coordinated(ctx, "checking shadow isolation"):
        pixels, *losses = scores.cpu().tolist()
        if not 0 < pixels <= credit.BATCH * 518**2 or not all(math.isfinite(v) for v in losses):
            raise FloatingPointError("Invalid diagnostic CE or empty diagnostic batch")
        out["diagnostic_pixels"] = int(pixels)
        for name, ce in zip(("before", "control", "live_exchange", "live_replay"), losses, strict=True):
            out[f"diagnostic_{name}_ce"] = ce / pixels
        after = _state(head, optimizer)
        if after.pop("head") != before.pop("head"):
            raise RuntimeError("Shadow diagnostic changed the training head")
        torch.testing.assert_close(after, before, atol=0, rtol=0,
                                   msg="Shadow diagnostic changed training state")
        synchronize(ctx.device)
    return dict(out, update=update, state_unchanged=1, seconds=perf_counter() - start)
