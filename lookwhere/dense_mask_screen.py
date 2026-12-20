"""Select a mask implementation without timing or scoring any real scene."""

import argparse
from pathlib import Path
from time import perf_counter_ns
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from .dense_audit import write_json
from .dense_engine import _fp32_matmuls
from .dense_mask_ops import KERNELS, MaskEndpoint, compact_projection
from .dense_parity import _read
from .dense_readout import _argmax_from_grid
from .dense_replay import _barrier, _open_output
from .dense_shift_run import coordinated
from .device_utils import amp_autocast, cleanup_distributed, init_distributed, synchronize


def synthetic(device):
    generator = torch.Generator().manual_seed(52)
    dense = [torch.randn(1, 1369, 150, generator=generator) for _ in range(4)]
    tie = torch.zeros_like(dense[0])
    tie[:, :, [49, 50, 149]] = 1
    boundary = tie.clone()
    boundary[:, ::2, 149] += torch.finfo(torch.float32).eps
    boundary[:, [0, 36, 1332, 1368], 0] = 2
    for x in [*dense, tie, boundary]:
        yield x.to(device).transpose(1, 2).reshape(1, 150, 37, 37)


def reference(scores):
    return _argmax_from_grid(scores, (518, 518), 1).to(torch.uint8).cpu()


def graph_count():
    from torch._dynamo.utils import counters
    return int(counters["stats"]["unique_graphs"])


def check_masks(inputs, expected, impl, compiled):
    before = graph_count()
    start = perf_counter_ns()
    failures = sum(not torch.equal(impl(x), y) for x, y in zip(inputs, expected, strict=True))
    if failures:
        raise ValueError(f"{failures} synthetic mask mismatches")
    for value in (float("nan"), float("inf"), -float("inf")):
        x = inputs[0].clone()
        x[:, 0, 0, 0] = value
        try:
            impl(x)
        except FloatingPointError:
            continue
        raise ValueError("Nonfinite score not rejected")
    after = graph_count()
    if compiled and after <= before:
        raise ValueError("No compiled graph observed")
    return dict(warm_ms=(perf_counter_ns() - start) / 1e6, graphs=after - before)


def time_masks(inputs, compiled, rank):
    expected = [reference(x) for x in inputs]
    impls = {"reference": reference}
    records = {}
    for use_compile in ([False, True] if compiled else [False]):
        for kind in KERNELS:
            name = ("compiled_" if use_compile else "eager_") + kind
            try:
                fn = MaskEndpoint(inputs[0].device, kind, compile=use_compile)
                records[name] = check_masks(inputs, expected, fn, use_compile)
                impls[name] = fn
            except Exception as error:
                # Only the synthetic screen tolerates an unsupported implementation.
                print("Screen rejected", name, type(error).__name__, str(error)[:180], flush=True)
                records[name] = {"rejected": type(error).__name__}
    names = list(impls)
    measurements = {k: [] for k in names}
    # Warm every input independently. Vary order across chips and calls.
    for k in names:
        for x in inputs[:4]:
            impls[k](x)
    for i in range(len(names) * 8):
        n = (i + rank) % len(names)
        order = names[n:] + names[:n]
        x = inputs[(i + rank) % 4]
        for k in order:
            synchronize(x.device)
            graphs = graph_count()
            t = perf_counter_ns()
            out = impls[k](x)
            synchronize(x.device)
            ns = perf_counter_ns() - t
            if not torch.equal(out, expected[(i + rank) % 4]):
                raise ValueError("Unstable mask")
            if graph_count() != graphs:
                records[k] = {"rejected": "warm_recompilation"}
            measurements[k].append(ns)
    for k, values in measurements.items():
        if "rejected" not in records.setdefault(k, {}):
            records[k].update(p50_ms=float(np.median(values) / 1e6), samples=len(values))
    return records


def check_projection(device):
    torch.manual_seed(52)
    conv = nn.Conv2d(3, 768, 14, stride=14).to(device)
    model = SimpleNamespace(patch_embed=SimpleNamespace(proj=conv, norm=nn.Identity(), flatten=True),
                            pos_embed=torch.randn(1, 1369, 768).to(device))
    result = {}
    for k in (64, 72):
        images = torch.randn(1, 3, 518, 518).to(device)
        sites = torch.randperm(1369)[:k].reshape(1, k).to(device)
        with amp_autocast(device):
            full = conv(images).flatten(2).transpose(1, 2) + model.pos_embed
            a = full[0][sites]
            b = compact_projection(model, images, sites)
        result[str(k)] = float((a - b).abs().max())
    return result


@torch.no_grad()
@_fp32_matmuls()
def execute(args, ctx):
    from .wandb_xprof import finish_distributed_run, init_wandb_run

    if ctx.world_size != 4 or ctx.device.type != "tpu":
        raise ValueError("Four-chip TPU required")
    config = dict(world_size=4, synthetic=True, seed=52, compile=args.compile, updates=0,
                  commit=(args.output.parent / "commit").read_text().strip())
    root = args.output
    _open_output(root, config, False, ctx)
    with coordinated(ctx, "screen"):
        projection = check_projection(ctx.device)
        inputs = list(synthetic(ctx.device))
        masks = time_masks(inputs, args.compile, ctx.rank)
        write_json(root / f"screen-{ctx.rank}.json", dict(projection=projection, masks=masks))
    _barrier(ctx)
    with coordinated(ctx, "recording the screen"):
        data = [_read(root / f"screen-{r}.json") for r in range(4)]
        if ctx.is_main:
            summary = {}
            for k in data[0]["masks"]:
                values = [d["masks"][k] for d in data]
                ok = all("p50_ms" in v for v in values)
                summary[k + "/eligible"] = int(ok)
                if ok:
                    summary[k + "/median_ms"] = float(np.median([v["p50_ms"] for v in values]))
            for k in ("64", "72"):
                summary[f"project{k}/max_abs"] = max(d["projection"][k] for d in data)
            with init_wandb_run(name="mask-synthetic", job_type="dense-replay", device=ctx.device,
                                config=config, tags=["pr52", "synthetic"]) as run:
                run.log(summary)
                run.summary.update(summary)
                write_json(root / "metrics.json", dict(config=config, metrics=summary,
                           wandb_id=run.id, wandb_url=run.url))
            print("Screen summary", summary, flush=True)
    finish_distributed_run(ctx)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    context = init_distributed()
    try:
        execute(args, context)
    finally:
        cleanup_distributed()
