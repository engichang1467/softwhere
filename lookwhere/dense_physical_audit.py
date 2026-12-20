"""Post-measurement grid parity and isolated profiles. No latency samples."""

from hashlib import sha256
import time

import numpy as np
import torch

from .dense_audit import digest, write_json
from .dense_engine import _fp32_matmuls
from .dense_hybrid_latency import _rgb, owner_turn
from .dense_parity import _read
from .dense_physical import METHODS, feature_hash
from .dense_readout import dense_argmax
from .dense_replay import _barrier
from .dense_shift_run import coordinated
from .device_utils import synchronize


# Each column is one physical chip. Compare widths on the same chip per seed.
PROFILE = {
    "C": ("soft_skip64", "grid72", "soft_rank72", "matched64"),
    "D": ("soft_native72", "grid64", "soft_full64", "matched72"),
}


def configuration(info, role, reference_commit):
    if (info["role"] != "A" or info["preflight"] or not info["reference_sha256"]
            or role not in PROFILE or info["seed"] not in (42, 43)):
        raise ValueError("Expected an independent grid audit with reference")
    targets = PROFILE[role]
    if info["seed"] == 43:
        targets = targets[1:] + targets[:1]
    return dict(info, role=role, mode="physical-audit", timed_scenes=0, reference_commit=reference_commit,
                grid_method="grid64" if role == "C" else "grid72", profile_by_rank=list(targets),
                profile_serial=True, profile_precision="highest", verify_profile_outputs=True)


def _mask_sha256(mask):
    # Hash bytes only after checking the full contract. Reshaping a mask or
    # reinterpreting its dtype can otherwise preserve every byte.
    if mask.device.type != "cpu" or mask.dtype != torch.uint8 or mask.shape != (1, 518, 518):
        raise ValueError("Expected a CPU uint8 [1, 518, 518] mask")
    return sha256(mask.contiguous().numpy()).hexdigest()


def check_prediction(ids, features, fast, live, expected):
    """Compare full masks and the independent B1 reference, including token order."""
    sites, tokens, stamp = expected
    dynamic = live.cpu()
    observed = feature_hash(features)
    if not np.array_equal(ids, sites) or observed != tokens or not torch.equal(fast, dynamic):
        raise ValueError("Grid geometry, features or pixel labels changed")
    cached = _mask_sha256(fast)
    fresh = _mask_sha256(dynamic.byte())
    if cached != stamp or fresh != stamp:
        raise ValueError("Grid mask hash changed")
    return ids.tolist(), observed, cached, fresh


@torch.no_grad()
def grid_pass(request, evaluation, info, rank, root, reference):
    method = info["grid_method"]
    width = info["widths"][method]
    j = METHODS.index(method)
    local = evaluation[rank::4]
    with np.load(reference / f"panel-{rank}.npz", allow_pickle=False) as z:
        if z["ids"].tolist() != [r.id for r in local] or tuple(z["methods"]) != METHODS:
            raise ValueError("Misaligned grid verification")
        sites, tokens, stamps = z["sites"][:, j, :width], z["features"][:, j], z["masks"][:, j]
    start = time.monotonic_ns()
    observed = []
    for i, r in enumerate(local):
        ids, fast, features = request.predict(_rgb(r), r.id, method)
        live = dense_argmax(features, torch.from_numpy(ids[None]).to(request.device), request.probe)
        result = check_prediction(ids, features, fast, live, (sites[i], tokens[i], stamps[i]))
        observed.append((rank + 4 * i, *result))
    stop = time.monotonic_ns()
    proof = dict(rank=rank, rows=len(observed), identity=digest(info), grid=method,
                 observed=digest(observed), interval=[start, stop])
    write_json(root / f"grid-{rank}.json", proof)
    print(f"Grid {method} rank {rank} verified {len(local)} masks", flush=True)


def grid_report(root, info, truth, device):
    method = info["grid_method"]
    j = METHODS.index(method)
    proofs, intervals = [], []
    for rank in range(4):
        proof = _read(root / f"grid-{rank}.json")
        masks = truth["masks"][rank::4, j].tolist()
        features = truth["features"][rank::4, j].tolist()
        sites = truth["sites"][rank::4, j, :int(method[-2:])].tolist()
        expected = [(rank + 4 * i, ids, token, mask, mask)
                    for i, (ids, token, mask) in enumerate(zip(sites, features, masks, strict=True))]
        interval = proof.get("interval")
        if (not valid_interval(interval)
                or proof != dict(rank=rank, rows=len(masks), identity=digest(info), grid=method,
                                 observed=digest(expected), interval=interval)):
            raise ValueError("Grid audit does not match full pass")
        proofs.append(digest(proof))
        intervals.append(interval)
    rows = len(truth["masks"])
    if rows != 2019:
        raise ValueError("Incomplete grid panel")
    return dict(metrics={"audit/exact": 1, "audit/timed": 0, "audit/verified_masks": rows},
                grid_receipts=proofs, device=device, grid_windows_ns=intervals)


def valid_interval(window):
    return (isinstance(window, list) and len(window) == 2
            and all(type(n) is int for n in window) and 0 < window[0] < window[1])


def profile_checks(root, plan, info, truth, keys, grid=None, *, method_for=lambda target: target, methods=METHODS,
                   budgets=None):
    """Verify what the profiler actually saw without hashing in the timed scopes."""
    positions = [keys.index(k) for k in plan["warm"][:8]]
    if len(set(positions)) != 8:
        raise ValueError("Incomplete profile population")
    windows, receipts = [], []
    last = 0 if grid is None else max(stop for _, stop in grid["grid_windows_ns"])
    for rank, target in enumerate(info["profile_by_rank"]):
        proof = _read(root / f"capture-{rank}.json")
        method = method_for(target)
        j = methods.index(method)
        width = int(method[-2:]) if budgets is None else budgets[method]
        ids = truth["sites"][positions, j, :width].tolist()
        expected = list(zip(ids, truth["masks"][positions, j].tolist(), strict=True))
        when = proof.get("interval")
        if (not valid_interval(when) or last >= when[0]
                or proof != dict(method=target, rank=rank, identity=digest(info), precision="highest",
                                 interval=when, observed=digest(expected))):
            raise ValueError("Mismatch or overlap in isolated profile")
        last = when[1]
        windows.append(when)
        receipts.append(digest(proof))
    return dict(capture_windows_ns=windows, capture_receipts=receipts)


@_fp32_matmuls()
def isolated_profiles(ctx, root, run, request, evaluation, plan, info, *, defer_log=False):
    """Prevent concurrent TPU work or a peer collective while collecting each trace."""
    from .wandb_xprof import XProfCapture

    turns = root / "profile-turns"
    with coordinated(ctx, "preparing isolated profiles"):
        if ctx.is_main:
            turns.mkdir()
        lookup = {r.id: r for r in evaluation}
        inputs = [(k, _rgb(lookup[k])) for k in plan["warm"][:8]]
    _barrier(ctx)
    run_identity = digest(info)
    methods = info["profile_by_rank"]
    signature = digest([plan, methods])
    target = methods[ctx.rank]
    path = root / "xprof" / f"rank-{ctx.rank}"
    for rank in range(4):
        with owner_turn(turns, rank, ctx.rank, signature) as active:
            if active:
                outputs = []
                start = time.monotonic_ns()
                with XProfCapture(ctx.device, root.name, 8, enabled=True, start_step=3,
                                  active_steps=5, profile_dir=path) as trace:
                    for i, (key, rgb) in enumerate(inputs):
                        if i < 3:
                            outputs.append(request(rgb, key, target))
                            synchronize(ctx.device)
                        else:
                            # step_context already fences completion before advancing.
                            with trace.step_context(i, label=target):
                                outputs.append(request(rgb, key, target))
                stop = time.monotonic_ns()
                observed = [(sites.tolist(), _mask_sha256(mask)) for sites, mask in outputs]
                write_json(root / f"capture-{rank}.json",
                           dict(method=target, rank=rank, identity=run_identity,
                                precision=torch.get_float32_matmul_precision(),
                                interval=[start, stop], observed=digest(observed)))
    if defer_log:
        _barrier(ctx)
        return trace
    with coordinated(ctx, "logging isolated profile"):
        if ctx.is_main:
            trace.log_to_wandb(run, title=f"Isolated B1 · {target} · balanced readout")
    _barrier(ctx)
