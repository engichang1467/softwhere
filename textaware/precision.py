"""Precision contract for standalone TextAware trainable checkpoints.

The schedule dtype describes autocast, not parameter storage. Unversioned
#68 checkpoints can have an FP32 sparse stack and BF16 gated blocks/marker,
or entirely FP32 masters. Never infer which from the step, device or arm.
"""
import math
import warnings

import torch
from torch import nn


RESTORE_MODES = ("auto", "legacy", "fp32")
_DTYPES = (torch.float32, torch.bfloat16, torch.float16)
_STACK = ("resampler", "xattn_blocks")
_MARKER = "media_marker_delta"


def _leaves(raw):
    # Mirrors configure_trainable_parameters, NOT raw.named_parameters()
    # (which visits the root marker before the two registered modules).
    params = {f"{part}.{key}": p for part in _STACK
              for key, p in getattr(raw, part).named_parameters()}
    if raw.media_marker_delta is not None:
        params[_MARKER] = raw.media_marker_delta
    return params


def _ordered(raw, optimizer):
    leaves = _leaves(raw)
    groups = optimizer.param_groups
    if (len(groups) != 1 or list(map(id, groups[0]["params"])) != list(map(id, leaves.values()))
            or any(p.dtype != torch.float32 for p in leaves.values())):
        raise ValueError("Expected ordered FP32 trainable masters in one AdamW group")
    return leaves


def checkpoint_metadata(raw, optimizer):
    """Preserve archival receipt schemas unless FP32 initialization was requested."""
    if getattr(raw.config, "trainable_precision", None) != "fp32":
        return {}
    leaves = _ordered(raw, optimizer)
    origin = getattr(raw, "_master_origin", "fresh")
    return {"trainable_precision": dict(version=1, master="fp32", origin=origin, names=list(leaves))}


def _tensor(x, ref, name):
    if (not isinstance(x, torch.Tensor) or x.shape != ref.shape or x.dtype not in _DTYPES
            or x.layout != torch.strided or not torch.isfinite(x).all().item()):
        raise ValueError(f"Invalid trainable tensor: {name}")


def _source(raw, state):
    """Check the entire stack before allowing even the first in-place copy."""
    source = {}
    for part in _STACK:
        expected = getattr(raw, part).state_dict()
        saved = state.get(part)
        if not isinstance(saved, dict) or saved.keys() != expected.keys():
            raise ValueError(f"Incomplete trainable stack: {part}")
        for key, value in saved.items():
            _tensor(value, expected[key], f"{part}.{key}")
        dtypes = {x.dtype for x in saved.values()}
        if len(dtypes) > 1:
            raise ValueError(f"Inconsistent precision within {part}")
        if dtypes:
            source[part] = dtypes.pop()
    marker = state.get(_MARKER)
    if (marker is None) != (raw.media_marker_delta is None):
        raise ValueError("Missing or unexpected media marker offset")
    if marker is not None:
        _tensor(marker, raw.media_marker_delta, _MARKER)
        source[_MARKER] = marker.dtype
    if getattr(raw.config, "lookwhere_checkpoint", None) and source.get("resampler") != torch.float32:
        raise ValueError("Sparse selector and projector must be FP32")
    if "trainable_precision" in state:
        record = state["trainable_precision"]
        if (not isinstance(record, dict) or type(record.get("version")) is not int
                or record.get("version") != 1 or record.get("master") != "fp32"
                or record.get("origin") not in ("fresh", "unversioned-fp32", "promoted")
                or record.get("names") != list(_leaves(raw)) or set(source.values()) != {torch.float32}):
            raise ValueError("Invalid or unsupported trainable precision record")
    return source


def _saved(state, key):
    part, _, name = key.partition(".")
    return state[part][name] if name else state[part]


def _check_optimizer(raw, state, optimizer, source):
    """Check serialized leaves *before* AdamW maps IDs and casts its moments."""
    leaves = _ordered(raw, optimizer)
    saved = state["optimizer"]
    groups, moments = saved["param_groups"], saved["state"]
    ids = list(range(len(leaves)))
    order = [f"{part}.{k}" for part in _STACK for k in state[part] if f"{part}.{k}" in leaves]
    if _MARKER in leaves:
        order.append(_MARKER)
    if (len(groups) != 1 or groups[0]["params"] != ids or any(type(i) is not int for i in groups[0]["params"])
            or not isinstance(moments, dict) or any(type(i) is not int or i not in ids for i in moments)
            or (getattr(raw, "pilot", None) is not None and len(moments) != len(ids)) or order != list(leaves)):
        raise ValueError("Invalid AdamW parameter order or missing state")
    group = groups[0]
    if (not math.isfinite(group["lr"]) or group["lr"] < 0
            or any(group.get(k) != optimizer.param_groups[0][k]
                   for k in ("betas", "eps", "weight_decay", "amsgrad", "maximize"))):
        raise ValueError("Inconsistent AdamW settings")
    for i, key in enumerate(leaves):
        if i not in moments:  # Non-pilot leaves can have no gradients yet.
            continue
        param = _saved(state, key)
        row = moments[i]
        step = row.get("step") if isinstance(row, dict) else None
        if (not torch.is_tensor(step) or set(row) != {"step", "exp_avg", "exp_avg_sq"}
                or step.ndim != 0 or step.dtype not in (torch.float32, torch.float64)
                or not torch.isfinite(step).item() or step.item() < 1
                or not float(step.item()).is_integer()):
            raise ValueError("Invalid AdamW state or step")
        for name in ("exp_avg", "exp_avg_sq"):
            moment = row[name]
            _tensor(moment, param, f"AdamW {name}")
            if moment.dtype != param.dtype or (name == "exp_avg_sq" and (moment < 0).any().item()):
                raise ValueError(f"Invalid AdamW {name} precision or value")
    if "trainable_precision" in state:
        if getattr(raw.config, "trainable_precision", None) != "fp32":
            raise ValueError("Resume a versioned master checkpoint with --trainable-precision fp32")
        raw._master_origin = state["trainable_precision"]["origin"]
    else:
        raw._master_origin = "unversioned-fp32" if set(source.values()) == {torch.float32} else "promoted"


def prepare_stack(raw, state, precision, *, optimizer=None, wrapped=False):
    """Select storage before loading. Never replace DDP or optimizer leaves.

    auto restores each saved component exactly, fp32 explicitly promotes old
    weights, legacy reproduces the unversioned #68 constructor-time casts.
    """
    if precision not in RESTORE_MODES:
        raise ValueError("Unknown trainable precision policy")
    source = _source(raw, state)
    if optimizer is not None:
        if precision != "fp32":
            raise ValueError("Training resumes require FP32 masters")
        _check_optimizer(raw, state, optimizer, source)
    target = source.copy()
    if precision == "fp32":
        target = dict.fromkeys(source, torch.float32)
    elif precision == "legacy":
        if "trainable_precision" in state:
            raise ValueError("Cannot downgrade versioned FP32 masters")
        target = dict.fromkeys(source, raw.config.dtype)
        if getattr(raw.config, "lookwhere_checkpoint", None):
            target["resampler"] = torch.float32
        if target != source:
            warnings.warn("Explicit legacy replay casts trainables to the historical compute dtype",
                          RuntimeWarning, stacklevel=2)
            for key in _leaves(raw):
                value = _saved(state, key)
                dtype = target[key.partition(".")[0]]
                if value.dtype != dtype and not torch.isfinite(value.to(dtype)).all().item():
                    raise ValueError("Legacy precision conversion would overflow")
    for name, dtype in target.items():
        obj = getattr(raw, name)
        tensors = (obj,) if name == _MARKER else obj.state_dict().values()
        if all(t.dtype == dtype for t in tensors):
            continue
        if wrapped or optimizer is not None:
            raise ValueError("Cannot recast trainables after DDP or optimizer creation")
        if name == _MARKER:
            raw.media_marker_delta = nn.Parameter(obj.detach().to(dtype), requires_grad=obj.requires_grad)
        else:
            obj.to(dtype=dtype)
    return {name: str(dtype) for name, dtype in target.items()}
