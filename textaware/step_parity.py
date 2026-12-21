"""Private one-update AdamW snapshots and aggregate-only caption trial diagnostics.

Capture outside the timed section, once immediately after each independent
restore and again one optimizer update later. Keep the CPU snapshots private.
The caller authenticates the checkpoint, input order, effective batch, clipping,
scheduler, rank agreement and timing boundaries. This module has no collectives.
"""

from fractions import Fraction
import json
import math
from statistics import median

import numpy as np
import torch


_MOMENTS = ("exp_avg", "exp_avg_sq")
_FIELDS = ("params", *_MOMENTS, "grads")
_BITS = {torch.float16: torch.int16, torch.bfloat16: torch.int16,
         torch.float32: torch.int32, torch.float64: torch.int64}
_STEP_TYPES = (torch.float32, torch.float64, torch.int32, torch.int64)
_CHUNK = 262_144


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _copy(tensor):
    _require(isinstance(tensor, torch.Tensor) and tensor.layout == torch.strided
             and tensor.dtype in _BITS and tensor.numel(), "Expected a dense floating tensor")
    return tensor.detach().to(device="cpu", copy=True).contiguous()


def _metadata(model, optimizer, names):
    """Use parameter names, never serialized optimizer IDs or mapping order."""
    groups, seen = [], []
    for group in optimizer.param_groups:
        ids = [id(p) for p in group["params"]]
        _require(ids and all(i in names for i in ids), "Unexpected optimizer parameter")
        seen.extend(ids)
        ordered = [names[i] for i in ids]
        _require(group.get("param_names", ordered) == ordered, "Wrong optimizer parameter names")
        options = {k: v for k, v in group.items() if k not in ("params", "param_names")}
        _require(not options.get("amsgrad") and "lr" in options, "Expected ordinary AdamW")
        for key, value in options.items():
            if isinstance(value, torch.Tensor):
                _require(value.ndim == 0, "Non-scalar AdamW option")
                options[key] = value.detach().cpu().item()
        groups.append((sorted(ordered), options))
    _require(len(seen) == len(names) and set(seen) == set(names)
             and {id(p) for p in optimizer.state} == set(names), "Incomplete or duplicate optimizer coverage")
    # Freeze scalar metadata independently of future scheduler mutations.
    return json.dumps(dict(groups=sorted(groups), pilot=getattr(model, "pilot", None)),
                      allow_nan=False, sort_keys=True, separators=(",", ":"))


def _validate(snap):
    _require(isinstance(snap, dict) and set(snap) == {*_FIELDS, "step", "step_dtype", "metadata", "before"},
             "Incomplete snapshot")
    params = snap["params"]
    _require(isinstance(params, dict) and params and type(snap["step"]) is int and snap["step"] > 0
             and snap["step_dtype"] in {str(t) for t in _STEP_TYPES}
             and isinstance(snap["metadata"], str), "Invalid snapshot boundary")
    # A damaged snapshot might lose the same parameter from every mapping.
    meta = json.loads(snap["metadata"])
    _require(isinstance(meta, dict) and set(meta) == {"groups", "pilot"}
             and isinstance(meta["groups"], list), "Missing optimizer metadata")
    names = []
    for group in meta["groups"]:
        _require(isinstance(group, list) and len(group) == 2 and isinstance(group[0], list)
                 and group[0] and all(isinstance(k, str) for k in group[0])
                 and isinstance(group[1], dict) and "lr" in group[1], "Invalid optimizer metadata")
        names.extend(group[0])
    _require(len(names) == len(params) and set(names) == params.keys(), "Optimizer coverage changed")
    for field in _FIELDS:
        values = snap[field]
        if field == "grads" and values is None:
            continue
        _require(isinstance(values, dict) and values.keys() == params.keys(), "Incomplete tensor mapping")
        for name, x in values.items():
            _require(isinstance(x, torch.Tensor) and x.device.type == "cpu" and x.dtype in _BITS
                     and x.is_contiguous() and x.numel() and x.shape == params[name].shape
                     and x.dtype == params[name].dtype and torch.isfinite(x).all().item(),
                     "Invalid snapshot tensor")
            if field == "exp_avg_sq":
                _require(x.min().item() >= 0, "Negative second moment")


def _same_layout(left, right):
    p, q = left["params"], right["params"]
    _require(left["step_dtype"] == right["step_dtype"] and p.keys() == q.keys()
             and all(p[k].shape == q[k].shape and p[k].dtype == q[k].dtype for k in p),
             "Trainable names, shape or dtype changed")


def _transition(before, after):
    _require(before["before"] is None and after["step"] == before["step"] + 1,
             "Expected exactly one completed update")
    _same_layout(before, after)
    # The scheduler normally advances the learning rate after the update.
    def static(snap):
        info = json.loads(snap["metadata"])
        for _, group in info["groups"]:
            group.pop("lr")
        return info
    _require(static(before) == static(after), "AdamW settings or pilot identity changed within the trial")


def capture_step(model, optimizer, *, before=None):
    """Copy one initialized AdamW boundary to a private, CPU-only dictionary.

    Include gradients when present on all trainables. For clipped gradients
    capture after optimizer.step and before zero_grad. After zero_grad(None),
    the gradient diagnostic is absent. The private before snapshot is retained
    by reference, so treat it as immutable. No live model tensors are retained.
    """
    _require(isinstance(optimizer, torch.optim.AdamW), "Expected AdamW")
    if isinstance(model, torch.nn.parallel.DistributedDataParallel):
        model = model.module
    params = {name: p for name, p in model.named_parameters() if p.requires_grad}
    _require(params, "No trainable parameters")
    metadata = _metadata(model, optimizer, {id(p): name for name, p in params.items()})
    snap = {field: {} for field in _FIELDS}
    steps = set()
    for name, p in sorted(params.items()):
        state = optimizer.state[p]
        _require(set(state) == {"step", *_MOMENTS}, "Missing or extra AdamW state")
        step = state["step"]
        _require(isinstance(step, torch.Tensor) and step.ndim == 0
                 and step.dtype in _STEP_TYPES,
                 "Invalid AdamW step tensor")
        value = step.detach().cpu().item()
        _require(math.isfinite(value) and value == int(value) and value > 0, "Invalid AdamW step")
        steps.add((int(value), str(step.dtype)))
        snap["params"][name] = _copy(p)
        for field in _MOMENTS:
            snap[field][name] = _copy(state[field])
        if p.grad is not None:
            snap["grads"][name] = _copy(p.grad)
    _require(len(steps) == 1, "AdamW steps disagree")
    snap["step"], snap["step_dtype"] = steps.pop()
    snap.update(metadata=metadata, before=before, grads=snap["grads"] or None)
    _validate(snap)
    if before is not None:
        _validate(before)
        _transition(before, snap)
    return snap


def _bits(x):
    return x.reshape(-1).view(_BITS[x.dtype])


def _compatible(left, right):
    _same_layout(left, right)
    _require(left["step"] == right["step"] and left["metadata"] == right["metadata"],
             "Optimizer boundary, settings or pilot identity differ")
    _require((left["grads"] is None) == (right["grads"] is None), "Gradient availability differs")


def _drift(left, right, field):
    """Float64 vector differences, widening before subtracting either starting point."""
    key = "params" if field == "update" else field
    ref_norm = cand_norm = diff_norm = maximum = 0.
    elements = changed = 0
    for name in sorted(left[key]):
        x, y = left[key][name].view(-1), right[key][name].view(-1)
        elements += x.numel()
        if field == "update":
            p = left["before"]["params"][name].view(-1)
            q = right["before"]["params"][name].view(-1)
        for start in range(0, x.numel(), _CHUNK):
            sl = slice(start, start + _CHUNK)
            a, b = x[sl], y[sl]
            if field == "update":
                a, b = a.double() - p[sl].double(), b.double() - q[sl].double()
            changed += int((_bits(a) != _bits(b)).sum().item())
            a, b = a.double(), b.double()
            d = b - a
            ref_norm = math.hypot(ref_norm, torch.linalg.vector_norm(a).item())
            cand_norm = math.hypot(cand_norm, torch.linalg.vector_norm(b).item())
            diff_norm = math.hypot(diff_norm, torch.linalg.vector_norm(d).item())
            maximum = max(maximum, d.abs().max().item())
    relative = diff_norm / ref_norm if ref_norm else (0. if diff_norm == 0 else None)
    _require(all(x is None or math.isfinite(x) for x in (ref_norm, cand_norm, diff_norm, maximum, relative)),
             "Nonfinite vector statistic")
    return dict(exact=changed == 0, changed=changed, elements=elements, max_abs=maximum,
                reference_l2=ref_norm, candidate_l2=cand_norm, difference_l2=diff_norm,
                relative_l2=relative)


def compare_steps(reference, candidate):
    """Compare like boundaries. Reject mismatched restores or incompatible metadata.

    For two bare captures update is None. For two post-update captures the
    starting states must match bit for bit. Norms are global over all trainable
    elements, not averages of layer norms. Update is theta_after - theta_before,
    distinct from either a gradient or a difference of parameter norms.
    Relative L2 is ||candidate-reference|| / ||reference||, 0 for two zero
    vectors and JSON null for nonzero drift from zero. Exactness uses bits.
    """
    for snap in (reference, candidate):
        _validate(snap)
        if snap["before"] is not None:
            _validate(snap["before"])
            _transition(snap["before"], snap)
    _compatible(reference, candidate)
    a, b = reference["before"], candidate["before"]
    _require((a is None) == (b is None), "Both trials require the same capture points")
    if a is not None:
        _compatible(a, b)
        for key in _FIELDS:
            if a[key] is not None:
                _require(all(torch.equal(_bits(v), _bits(b[key][k])) for k, v in a[key].items()),
                         "Restored starting states differ")
    fields = {field: _drift(reference, candidate, field) if reference[field] is not None else None
              for field in _FIELDS}
    fields["update"] = _drift(reference, candidate, "update") if a is not None else None
    return dict(step=reference["step"], before_step=None if a is None else a["step"],
                exact=all(v["exact"] for v in fields.values() if v is not None), **fields)


def _six(values, *, zero=False):
    x = np.asarray(values)
    _require(not any(isinstance(v, (bool, np.bool_)) for v in np.asarray(values, dtype=object).flat),
             "Boolean timing")
    _require(x.shape in ((6,), (6, 4)) and x.dtype.kind in "iuf" and np.isfinite(x).all()
             and (x >= 0 if zero else x > 0).all(), "Expected six finite paired trials in seconds")
    return x if x.ndim == 1 else x.max(axis=1)


def _summary(values):
    try:
        out = dict(median=float(median(values)), min=float(min(values)), max=float(max(values)))
    except OverflowError:
        raise ValueError("Unrepresentable timing summary") from None
    _require(all(math.isfinite(v) for v in out.values()), "Nonfinite timing summary")
    return out


def paired_times(reference, candidate, *, input_s=None, warmup_s=None, restore_s=None):
    """Six aligned warm trial pairs in seconds, each [6] or [6,4] (slowest rank).

    Supply optional phases separately as (reference, candidate) series. They
    are never added to or subtracted from measured warm time. Positive savings
    favor the candidate. Delta is candidate minus reference. The strict screen
    requires throughput (reference time / candidate time) > 1.05 in all six pairs.
    No assumption of independent rank times, confidence interval or p-value.
    """
    r, c = _six(reference), _six(candidate)
    _require(np.shape(reference) == np.shape(candidate), "Inconsistent rank coverage")
    # Compare decimal durations exactly at the strict five-percent boundary.
    ratios = [Fraction(str(y)) / Fraction(str(x)) for x, y in zip(r, c, strict=True)]
    wins = sum(1 / x > Fraction(21, 20) for x in ratios)
    phases = {}
    for key, phase in (("input_s", input_s), ("warmup_s", warmup_s), ("restore_s", restore_s)):
        if phase is None:
            continue
        _require(len(phase) == 2 and np.shape(phase[0]) == np.shape(phase[1]), "Unpaired phase")
        phases[key] = dict(reference=_summary(_six(phase[0], zero=True).tolist()),
                           candidate=_summary(_six(phase[1], zero=True).tolist()))
    return dict(trials=6, ranks_per_trial=4 if np.ndim(reference) == 2 else None,
                reference_s=_summary(r.tolist()), candidate_s=_summary(c.tolist()),
                delta_s=_summary([float(y) - float(x) for x, y in zip(r, c, strict=True)]),
                ratio=_summary(ratios), savings_pct=_summary([100*(1-x) for x in ratios]),
                throughput_gain_pct=_summary([100*(1/x-1) for x in ratios]),
                wins_over_5pct=wins, all_over_5pct=wins == 6, **phases)
