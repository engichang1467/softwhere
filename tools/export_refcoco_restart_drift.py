"""Blinded aggregate CPU export for the four-step engineering restart.

--root contains compare_refcoco_restarts' state.json, uninterrupted/ and
resumed/. Read only that receipt and eight pinned weights-only checkpoints.
Output is JSON on stdout. It contains no run labels, tensor names, hashes,
tokens, paths or per-example records.

Counts are unequal scalar values. bit_changes additionally detects signed
zero. BF16 is one post-hoc cast of the saved tensors, never a forward pass.
Overall L2 is the norm of the concatenated weights and two moment arrays,
a storage discrepancy, not an accuracy measure. Relative weight drift uses
the larger of the two displacements since their identical step-1 boundary.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import sys

if __name__ == "__main__":
    os.environ.update(SOFTWHERE_BACKEND="cpu", TORCH_DEVICE_BACKEND_AUTOLOAD="0",
                      HF_HUB_OFFLINE="1", WANDB_MODE="disabled", TPU_VISIBLE_CHIPS="")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from tools import check_refcoco_precision as precision
from tools import textaware_recovery_audit as recovery
from tools.textaware_recovery_audit import _bytes, _check


PARTS = ("weights", "exp_avg", "exp_avg_sq")
SIDES = ("uninterrupted", "resumed")
CHECKS = ("checkpoint_sha256", "tensors_sha256", "optimizer_sha256", "scheduler_sha256",
          "optimizer_step_counts", "next_lr")


def _difference(left, right, dtype):
    """Bound temporary memory and compute differences in double precision."""
    width = torch.int32 if dtype == torch.float32 else torch.int16
    bits = elements = changed = tensors = 0
    peak = 0.
    squares = []
    for x, y in zip(left, right, strict=True):
        _check(x.dtype == y.dtype == torch.float32 and x.shape == y.shape, "invalid leaves")
        before = changed
        for a, b in zip(x.reshape(-1).split(1 << 19), y.reshape(-1).split(1 << 19), strict=True):
            a, b = a.to(dtype).contiguous(), b.to(dtype).contiguous()
            diff = a.double() - b.double()
            elements += a.numel()
            changed += int(torch.count_nonzero(diff))
            bits += int(torch.count_nonzero(a.view(width) != b.view(width)))
            peak = max(peak, float(diff.abs().max()))
            squares.append(float(diff.square().sum()))
        tensors += changed != before
    norm = math.sqrt(math.fsum(squares))
    _check(elements and math.isfinite(norm), "nonfinite drift")
    return dict(elements=elements, changed=changed, changed_tensors=tensors, bit_changes=bits,
                max_abs=peak, l2=norm)


def _summary(left, right, dtype):
    parts = {k: _difference(left[k], right[k], dtype) for k in PARTS}
    overall = {k: sum(row[k] for row in parts.values())
               for k in ("elements", "changed", "changed_tensors", "bit_changes")}
    overall.update(l2=math.hypot(*(row["l2"] for row in parts.values())),
                   max_abs=max(row["max_abs"] for row in parts.values()))
    return dict(parts, overall=overall)


def _read(path, update, pins, evidence):
    info = precision.audit_checkpoint(path, 42, "C", update, require_v1=True,
                                      checkpoint_sha256=pins["checkpoint_sha256"])
    _check(_bytes({k: info[k] for k in CHECKS}) == _bytes({k: pins[k] for k in CHECKS})
           and info["schedule_sha256"] == evidence["schedule_sha256"]
           and info["world_size"] == 4 and info["effective_batch"] == 8
           and info["horizon"] == 128 and info["microbatches"] == update
           and info["origin"] == "fresh" and info["engineering"] is True, "unmatched receipt")
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    _check(state["schedule"]["head"] == evidence["selector_sha256"]
           and state["schedule"]["audit"] == evidence["manifest_sha256"]
           and recovery._file(path) == info["checkpoint_sha256"], "checkpoint changed")
    names = state["trainable_precision"]["names"]
    weights = [state[part][key] for part, _, key in (name.partition(".") for name in names)]
    moments = state["optimizer"]["state"]
    return dict(weights=weights, **{k: [moments[i][k] for i in range(len(names))] for k in PARTS[1:]})


def _validate(point, stats, u):
    _check(point["scheduler_exact"] is True and all(
        type(point[k]) is int for k in ("updates", "microbatches", "elements", "leaves"))
        and point["updates"] == point["microbatches"] == u
        and point["elements"] == stats["weights"]["elements"], "update or inventory mismatch")
    master = stats["weights"]["bit_changes"] == 0
    optimizer = all(stats[k]["bit_changes"] == 0 for k in PARTS[1:])
    # Optimizer digest includes step tensor types and group metadata as well.
    _check(point["weights_exact"] is master and point["optimizer_exact"] is optimizer
           and point["exact"] is (master and optimizer), "inconsistent state comparison")
    if not point["exact"]:
        drift = point["drift"]
        _check(drift["updates"] == u and drift["retyped_elements"] == 0
               and drift["checkpoint_sha256"] == point["uninterrupted"]["checkpoint_sha256"],
               "wrong drift reference")
        for k in PARTS:
            observed = point["drift"][k]
            _check(all(observed[key] == stats[k][key] for key in ("elements", "changed", "max_abs"))
                   and math.isclose(observed["l2"], stats[k]["l2"], rel_tol=1e-12), "wrong drift receipt")


def export(root):
    root = Path(root)
    evidence = recovery._json(root/"state.json")
    expected = dict(seed=42, arm="C", engineering=True, world_size=4, master_version=1, horizon=128,
                    pause=1, pause_verified=True, updates=4, microbatches=4, pause_microbatches=1,
                    global_batch=8, effective_batch=8, effective_samples=32, per_rank_samples=8,
                    samples_before_pause=8, samples_after_pause=24)
    _check(_bytes({k: evidence[k] for k in expected}) == _bytes(expected)
           and len(evidence["checkpoints"]) == 4, "unexpected engineering study")
    result = []
    for u, point in enumerate(evidence["checkpoints"], 1):
        paths = [root/side/"seed-42"/"seed-42-C"/f"checkpoint_{u}.pt" for side in SIDES]
        _check(not paths[0].samefile(paths[1]) and not any(p.is_symlink() for p in paths), "aliased weights")
        a, b = [_read(path, u, point[side], evidence) for side, path in zip(SIDES, paths, strict=True)]
        _check(point["leaves"] == len(a["weights"]) == len(b["weights"]), "wrong tensor count")
        fp32 = _summary(a, b, torch.float32)
        bf16 = _summary(a, b, torch.bfloat16)
        _validate(point, fp32, u)
        if u == 1:
            _check(point["exact"] is True, "pause checkpoint differs")
            baseline = a["weights"]
        movement = max(precision._delta(zip(baseline, side["weights"], strict=True))["l2"] for side in (a, b))
        result.append(dict(update=u, leaves=len(a["weights"]), fp32=fp32, bf16_cast=bf16,
                           state_exact=point["exact"], max_weight_movement_l2=movement,
                           relative_weight_l2=fp32["weights"]["l2"]/movement if movement else None))
        del a, b
    histories = evidence["history_sha256"]
    exact = all(row["state_exact"] for row in result)
    differences = evidence["history_differences"]
    _check(type(histories) is list and len(histories) == 2
           and all(isinstance(h, str) and re.fullmatch("[0-9a-f]{64}", h) for h in histories)
           and type(differences) is int and 0 <= differences <= 4
           and (histories[0] == histories[1]) == (differences == 0)
           and evidence["state_exact"] is (exact and histories[0] == histories[1]), "history comparison mismatch")
    return dict(updates=4, pause=1, checkpoints_exact=exact, histories_exact=histories[0] == histories[1],
                all_bf16_cast_weights_exact=all(row["bf16_cast"]["weights"]["bit_changes"] == 0 for row in result),
                steps=result)


def main(argv=None):
    parser = recovery._Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--root", type=Path, required=True)
    try:
        print(json.dumps(export(parser.parse_args(argv).root), allow_nan=False, sort_keys=True))
    except Exception:
        print(json.dumps(dict(error="invalid or incomplete restart evidence")))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
