"""Untimed diagnosis of mask differences using only the 28 warmup images."""

from collections import Counter

import numpy as np
import torch

from .dense_audit import digest, write_json
from .dense_engine import _fp32_matmuls
from .dense_hybrid_latency import _rgb
from .dense_mask_ops import KERNELS, MaskEndpoint
from .dense_mask_request import Replay
from .dense_parity import _read
from .dense_physical import METHODS
from .dense_replay import _barrier
from .dense_shift_run import coordinated
from .wandb_xprof import finish_distributed_run, init_wandb_run


@torch.no_grad()
@_fp32_matmuls()
def differences(request, evaluation, plan, ctx):
    records = {r.id: r for r in evaluation}
    ops = {("compiled_" if c else "eager_") + kind: MaskEndpoint(ctx.device, kind, compile=c)
           for c in (False, True) for kind in KERNELS}
    counts = Counter()
    for key in plan["warm"][ctx.rank::4]:
        rgb = _rgb(records[key])
        for method in METHODS:
            sites, mask, tokens = request.predict(rgb, key, "base__" + method)
            ref = tokens.cpu()
            for label in ["project", *ops]:
                if label != "project":
                    request.endpoint = ops[label]
                tag = ("project" if label == "project" else "mask") + "__" + method
                ids, output, features = request.predict(rgb, key, tag)
                diff = int((output != mask).sum())
                counts[f"{label}/sites"] += int(not np.array_equal(sites, ids))
                counts[f"{label}/features"] += int((ref != features.cpu()).sum())
                counts[f"{label}/masks"] += int(diff > 0)
                counts[f"{label}/pixels"] += diff
                counts[f"{label}/calls"] += 1
    for k, op in ops.items():
        counts[f"{k}/replays"] = op.replays
    return dict(counts)


def diagnose(ctx, model, probe, evaluation, plan, info, root):
    with coordinated(ctx, "warmup parity across six mask kernels"):
        request = Replay(model, probe, info["seed"], ctx.device)
        records = differences(request, evaluation, plan, ctx)
        write_json(root / f"diag-{ctx.rank}.json", records)
    _barrier(ctx)
    with coordinated(ctx, "recording diagnosis"):
        if ctx.is_main:
            rows = [_read(root / f"diag-{r}.json") for r in range(4)]
            if len(rows[0]) != 41 or any(d.keys() != rows[0].keys() for d in rows):
                raise ValueError("Incomplete mask diagnostics")
            metrics = {k: sum(d[k] for d in rows) for k in rows[0]}
            if any(v != 224 for k, v in metrics.items() if k.endswith("/calls")):
                raise ValueError("Unexpected warmup size")
            write_json(root / "schedule.json", plan)
            write_json(root / "scoring.json", dict(metrics=metrics))
            with init_wandb_run(name=f"mask-{info['seed']}-diagnose", job_type="dense-replay",
                                device=ctx.device, config=info, tags=["pr52", "diagnose"]) as run:
                run.log(metrics)
                run.summary.update(metrics)
                write_json(root / "metrics.json", dict(config=info, metrics=metrics,
                                                       wandb_url=run.url, wandb_id=run.id))
            print("Diagnosis", metrics, flush=True)
    finish_distributed_run(ctx)
    if ctx.is_main:
        write_json(root / "complete.json", dict(identity=digest(info), rows_sha256=digest(rows),
                                                scoring_sha256=digest({"metrics": metrics})))
