"""Post-measurement grid parity and isolated profiles. No latency samples."""

from hashlib import sha256

import numpy as np
import torch

from .dense_audit import digest, write_json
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
                profile_serial=True)


def check_prediction(ids, features, fast, live, expected):
    """Compare full masks and the independent B1 reference, including token order."""
    sites, tokens, stamp = expected
    if (not np.array_equal(ids, sites) or feature_hash(features) != tokens
            or fast.shape != (1, 518, 518) or fast.device.type != "cpu"
            or fast.dtype != torch.uint8 or sha256(fast.numpy()).hexdigest() != stamp
            or not torch.equal(fast, live.cpu())):
        raise ValueError("Grid geometry, features or pixel labels changed")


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
    for i, r in enumerate(local):
        ids, fast, features = request.predict(_rgb(r), r.id, method)
        live = dense_argmax(features, torch.from_numpy(ids[None]).to(request.device), request.probe)
        check_prediction(ids, features, fast, live, (sites[i], tokens[i], stamps[i]))
    proof = dict(rank=rank, rows=len(local), identity=digest(info), grid=method,
                 masks=digest(stamps.tolist()), features=digest(tokens.tolist()))
    write_json(root / f"grid-{rank}.json", proof)
    print(f"Grid {method} rank {rank} verified {len(local)} masks", flush=True)


def grid_report(root, info, truth, device):
    method = info["grid_method"]
    j = METHODS.index(method)
    proofs = []
    for rank in range(4):
        proof = _read(root / f"grid-{rank}.json")
        masks = truth["masks"][rank::4, j].tolist()
        features = truth["features"][rank::4, j].tolist()
        if proof != dict(rank=rank, rows=len(masks), identity=digest(info), grid=method,
                         masks=digest(masks), features=digest(features)):
            raise ValueError("Grid audit does not match full pass")
        proofs.append(digest(proof))
    rows = len(truth["masks"])
    if rows != 2019:
        raise ValueError("Incomplete grid panel")
    return dict(metrics={"audit/exact": 1, "audit/timed": 0, "audit/verified_masks": rows},
                grid_receipts=proofs, device=device)


def isolated_profiles(ctx, root, run, request, evaluation, plan, methods):
    """Prevent concurrent TPU work or a peer collective while collecting each trace."""
    from .wandb_xprof import XProfCapture

    turns = root / "profile-turns"
    with coordinated(ctx, "preparing isolated profiles"):
        if ctx.is_main:
            turns.mkdir()
        lookup = {r.id: r for r in evaluation}
        inputs = [(k, _rgb(lookup[k])) for k in plan["warm"][:8]]
    _barrier(ctx)
    signature = digest([plan, methods])
    target = methods[ctx.rank]
    path = root / "xprof" / f"rank-{ctx.rank}"
    for rank in range(4):
        with owner_turn(turns, rank, ctx.rank, signature) as active:
            if active:
                with XProfCapture(ctx.device, root.name, 8, enabled=True, start_step=3,
                                  active_steps=5, profile_dir=path) as trace:
                    for i, (key, rgb) in enumerate(inputs):
                        if i < 3:
                            request(rgb, key, target)
                            synchronize(ctx.device)
                        else:
                            # step_context already fences completion before advancing.
                            with trace.step_context(i, label=target):
                                request(rgb, key, target)
    with coordinated(ctx, "logging isolated profile"):
        if ctx.is_main:
            trace.log_to_wandb(run, title=f"Isolated B1 · {target} · balanced readout")
    _barrier(ctx)
