"""Private detached K72 training labels and public, image-weighted cohort counts."""

import numpy as np
import torch

from .dense_disruption import GRID, K, _BLOCK, require_d2
from .dense_intervention import Probe, label_probe


ACCEPTED, NO_NEIGHBOR, CONFLICT, VOID, TIE, FALLBACK = range(6)
_SKIPS = {"no eligible neighbor": NO_NEIGHBOR, "exchange: illegal": CONFLICT,
          "original: fallback": FALLBACK, "replay: fallback": FALLBACK}
_DTYPES = dict(owner=np.int8, original=np.int16, alternative=np.int16,
               exchange=np.int8, replay=np.int8, step=np.int8, slots=np.int8,
               changed=np.int8, status=np.int8, robust=np.bool_,
               delta_ex=np.float32, delta_rp=np.float32)


def _geometry(p):
    """Only the suffix may differ after a single shared forced replacement."""
    t = p.step
    x, y, z = p.original, p.exchange, p.replay
    require_d2((y, z))
    if t == K - 1 and y != z:
        raise ValueError("Final slot changed the replay layout")
    if (x[t] == y[t] or y[t] not in _BLOCK[x[t]] or x[:t] != y[:t]
            or x[t+1:] != y[t+1:] or y[:t+1] != z[:t+1]):
        raise ValueError("Invalid exchange, prefix or forced alternative")
    slots = sum(a != b for a, b in zip(y, z, strict=True))
    return y[t], slots, len(set(z) - set(y))


def _robust(data):
    return ((data["exchange"] * data["replay"] == -1) & (data["changed"] > 0)
            & (np.abs(data["delta_ex"]) > 1e-4) & (np.abs(data["delta_rp"]) > 1e-4))


def pack(probes, losses, valid):
    """Cache FP32 original-minus-branch CE. Positive signs favor the alternative.

    The caller scores original layouts in all three positions for geometry skips.
    As in the K72 decision audit, slots counts differing positions and changed
    counts sites in replay absent from exchange. Legal voids and ties retain
    their geometry. Both signs are zero for every exclusion. No image,
    activation or autograd graph is retained.
    """
    n = len(probes)
    if (not isinstance(losses, np.ndarray) or losses.shape != (n, 3)
            or losses.dtype != np.float32 or not np.isfinite(losses).all()):
        raise ValueError("Expected finite FP32 losses [batch, 3]")
    if (not isinstance(valid, np.ndarray) or valid.shape != (n,) or valid.dtype.kind not in "iu"
            or (valid < 0).any() or (valid > 518**2).any()):
        raise ValueError("Invalid per-image valid pixel counts")
    out = {name: np.zeros(n, dtype=dtype) for name, dtype in _DTYPES.items()}
    with np.errstate(over="raise"):
        np.subtract(losses[:, 0], losses[:, 1], out=out["delta_ex"])
        np.subtract(losses[:, 0], losses[:, 2], out=out["delta_rp"])
    # Use the training oracle itself for the joint deadband and both arm signs.
    cpu = torch.from_numpy(losses.copy())
    for i, (p, count) in enumerate(zip(probes, valid, strict=True)):
        if (not isinstance(p, Probe) or type(p.step) is not int or not 0 <= p.step < K
                or type(p.owner) is not int or p.owner != p.step // (K // 4)):
            raise ValueError("Invalid K72 probe decision or owner")
        require_d2(p.original)
        out["step"][i], out["owner"][i] = p.step, p.owner
        out["original"][i] = p.original[p.step]
        a, b, c = losses[i]
        if p.skip is not None:
            if p.skip not in _SKIPS or a != b or a != c:
                raise ValueError("Unknown rejection or inconsistent original placeholders")
            out["alternative"][i] = p.original[p.step]
            out["status"][i] = _SKIPS[p.skip]
            continue

        alt, slots, changed = _geometry(p)
        if not slots and b != c:
            raise ValueError("Identical branch layouts have different losses")
        out["alternative"][i], out["slots"][i], out["changed"][i] = alt, slots, changed
        label = label_probe(p, *cpu[i], valid_pixels=int(count))
        if label is None:
            out["status"][i] = VOID if not count else TIE
        else:
            out["exchange"][i] = 1 if label.exchange_delta > 0 else -1
            out["replay"][i] = 1 if label.replay_delta > 0 else -1
    out["robust"] = _robust(out)
    return out


def summarize(data):
    """Flat public scalars. Scored means include ties. Empty means are zero."""
    status = data.get("status")
    if (not isinstance(status, np.ndarray) or status.ndim != 1
            or any(not isinstance(data.get(k), np.ndarray) or data[k].shape != status.shape
                   or data[k].dtype != dtype for k, dtype in _DTYPES.items())):
        raise ValueError("Invalid label cache columns")
    accepted = status == ACCEPTED
    scored = accepted | (status == TIE)
    legal = scored | (status == VOID)
    ex, rp = data["exchange"], data["replay"]
    dx, dr = data["delta_ex"], data["delta_rp"]
    slots, changed = data["slots"], data["changed"]
    step, x, y = data["step"], data["original"], data["alternative"]
    # Legal decisions store an immediate neighbor. Geometry skips store x twice.
    distance = np.maximum(np.abs(x // GRID - y // GRID), np.abs(x % GRID - y % GRID))
    margin = np.minimum(np.abs(dx), np.abs(dr))
    if ((status < 0).any() or (status > FALLBACK).any()
            or not np.isfinite(dx).all() or not np.isfinite(dr).all()
            or (step < 0).any() or (step >= K).any() or (data["owner"] != step // (K // 4)).any()
            or any(((v < 0) | (v >= GRID**2)).any() for v in (x, y))
            or (distance != legal).any() or ((~legal) & ((slots != 0) | (dx != 0) | (dr != 0))).any()
            or (changed < 0).any() or (changed > slots).any() or (slots >= K - step).any()
            or ((slots == 1) & (changed == 0)).any()
            or ((slots == 0) & (dx != dr)).any() or (accepted != (scored & (margin > 1e-6))).any()
            or (ex != np.where(accepted, np.sign(dx), 0)).any()
            or (rp != np.where(accepted, np.sign(dr), 0)).any()
            or not np.array_equal(data["robust"], _robust(data))):
        raise ValueError("Inconsistent paired decision cache")

    def mean(values, mask):
        return float(values[mask].mean(dtype=np.float64)) if mask.any() else 0.0

    flipped = ex * rp == -1
    return dict(attempts=len(status), excluded=int((~accepted).sum()), accepted=int(accepted.sum()),
                no_neighbor=int((status == NO_NEIGHBOR).sum()), conflict=int((status == CONFLICT).sum()),
                fallback=int((status == FALLBACK).sum()), void=int((status == VOID).sum()),
                tie=int((status == TIE).sum()), legal=int(legal.sum()), scored=int(scored.sum()),
                changed=int((changed > 0).sum()), changed_order=int((slots > 0).sum()),
                reversed=int(flipped.sum()), exchange_only=int((flipped & (ex > 0)).sum()),
                replay_only=int((flipped & (rp > 0)).sum()), robust=int(data["robust"].sum()),
                mean_delta_ex=mean(dx, scored), mean_delta_rp=mean(dr, scored),
                mean_delta_ex_accepted=mean(dx, accepted), mean_delta_rp_accepted=mean(dr, accepted),
                mean_abs_delta_ex_reversed=mean(np.abs(dx), flipped),
                mean_abs_delta_rp_reversed=mean(np.abs(dr), flipped))
