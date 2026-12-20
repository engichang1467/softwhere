"""Select a mask implementation without timing or scoring any real scene."""

import argparse
from pathlib import Path
from time import perf_counter_ns
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .dense_audit import write_json
from .dense_engine import _fp32_matmuls
from .dense_mask_ops import ColumnProjection, KERNELS, MaskEndpoint, compact_projection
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


def investigate_projection(device, rank):
    """Diagnose shape-sensitive BF16 differences without using study inputs."""
    torch.manual_seed(52)
    conv = nn.Conv2d(3, 768, 14, stride=14).to(device)
    pos = torch.randn(1, 1369, 768).to(device)
    snapshot = SimpleNamespace(patch_embed=SimpleNamespace(proj=conv, norm=nn.Identity(), flatten=True),
                               pos_embed=pos)
    from .dense_mask_ops import columns, gather_rows
    packed_op = ColumnProjection(snapshot, dtype=torch.bfloat16)
    packed_fp = ColumnProjection(snapshot, dtype=torch.float32)
    result = {}
    for k in (64, 72):
        image = torch.randn(1, 3, 518, 518)
        ix = torch.randperm(1369)[:k]
        ids, x = ix[None].to(device), image.to(device)
        patches = image.reshape(3, 37, 14, 37, 14).permute(1, 3, 0, 2, 4).reshape(-1, 3, 14, 14)[ix]
        with amp_autocast(device):
            full = conv(x).flatten(2).transpose(1, 2)
            expected = (full + pos)[0][ids].cpu().float()
            # Distinguish errors in packing, bias, position or the projection itself.
            base = full.cpu()[0][ix[None]].float()
            observed = {}

            def compare(tag, z):
                with torch.autocast(device.type, enabled=False):
                    y = (z + pos[0][ids]).cpu().float()
                    diff = (expected - y).abs()
                    raw = (base - z.cpu().float()).abs()
                    observed[tag] = dict(max_abs=diff.max().item(), changed=int((diff != 0).sum()),
                                         raw=raw.max().item(), dtype=str(z.dtype))

            from .dense_mask_ops import compact_image
            for h in [1, 2, 4, 8, k // 4, k // 2, k]:
                packed = patches.reshape(h, k // h, 3, 14, 14).permute(2, 0, 3, 1, 4)
                packed = packed.reshape(1, 3, 14 * h, 14 * (k // h)).contiguous()
                if h == k // 4 and not torch.equal(packed, compact_image(x, ids).cpu()):
                    raise ValueError("Incorrect pixels")
                compare(f"h{h}", conv(packed.to(device)).flatten(2).transpose(1, 2))
            batch = patches.contiguous().to(device)
            compare("batch", conv(batch).reshape(1, k, -1))
            for perm, order in (("chw", (0, 1, 2, 3)), ("hwc", (0, 2, 3, 1)),
                                ("cwh", (0, 1, 3, 2)), ("whc", (0, 3, 2, 1))):
                data = batch.permute(order).reshape(1, k, -1)
                weight = conv.weight.permute(order).reshape(768, -1)
                compare(perm, F.linear(data, weight, conv.bias))
                with torch.autocast(device.type, enabled=False):
                    a, w = data.bfloat16(), weight.bfloat16()
                    compare(perm + "_bias", F.linear(a, w) + conv.bias.bfloat16())
                    compare(perm + "_fp", (F.linear(a.float(), w.float()) + conv.bias.bfloat16().float()).bfloat16())
        # Stress the narrow candidates across independent images and sites.
        torch.manual_seed(5200 + 100 * k + rank)
        raw = changed = 0
        variants = {}
        for n in range(48):
            x = torch.randn(1, 3, 518, 518).to(device)
            ix = torch.cat([torch.tensor([0, 36, 1332, 1368]), torch.randperm(1295)[:k-4] + 37])
            ids = ix[torch.randperm(k)][None].to(device)
            with amp_autocast(device):
                full = conv(x).flatten(2).transpose(1, 2)
                if full.dtype != torch.bfloat16:
                    raise ValueError("BF16 autocast required")
                expected = (full + pos)[0][ids].cpu().float()
                base = full[0][ids].cpu().float()
                # Reconstruct the rejected early BF16 packing explicitly.
                early = gather_rows(x, ids, packed_op.offset).transpose(0, 1)
                actual = F.linear(columns(early.bfloat16()), packed_op.weight, packed_op.bias).unsqueeze(0)
                if actual.shape != base.shape or actual.dtype != torch.bfloat16:
                    raise ValueError("Incorrect packed output")
                raw += int((actual.cpu().float() != base).sum())
                changed += int(((actual + pos[0][ids]).cpu().float() != expected).sum())
                # Hold the same input, site IDs, bias and reference convolution fixed
                # while isolating cached weight dtype from activation layout.
                tiles = gather_rows(x, ids, packed_op.offset).transpose(0, 1)
                if not torch.equal(tiles.cpu(), x.cpu().reshape(3, 37, 14, 37, 14)
                                   .permute(1, 3, 0, 2, 4).reshape(1369, 3, 14, 14)[ids.cpu()[0]]):
                    raise ValueError("Packing changes RGB values")
                for depth in (256, 512):
                    def by_column(z):
                        return F.pad(z.permute(0, 3, 2, 1).flatten(2), (0, depth - 42))
                    a, w = by_column(tiles), by_column(conv.weight)
                    for tag, pred in (
                        ("linear", F.linear(a.flatten(1), w.flatten(1), conv.bias)),
                        ("tap", F.conv2d(a.transpose(1, 2).unsqueeze(2), w.transpose(1, 2).unsqueeze(2),
                                         conv.bias, stride=(1, 14)).reshape(k, -1)),
                        ("fresh", F.linear(by_column(tiles.contiguous()).flatten(1), w.flatten(1), conv.bias))):
                        name = f"{tag}_{depth}"
                        variants[name] = variants.get(name, 0) + int((pred.cpu().float() != base[0]).sum())
                for tag, pred in (
                        ("cached_fp", packed_fp(x, ids)),
                        ("cast_input", packed_op(x, ids)),
                        ("repeat_dense", conv(x).flatten(2).transpose(1, 2)[0][ids])):
                    variants[tag] = variants.get(tag, 0) + int((pred.cpu().float().reshape_as(base) != base).sum())
                packed = compact_image(x, ids)
                for width in (1, 2, 4):
                    q = packed.reshape(1, 3, k//4, 14, 4, 14).transpose(3, 4)
                    q = q.reshape(1, 3, k//width, width, 14, 14).transpose(3, 4)
                    z = conv(q.reshape(1, 3, -1, width * 14)).flatten(2).transpose(1, 2)
                    name = f"w{width}_stress"
                    last = observed.get(name)
                    compare(name, z)
                    if last:
                        observed[name]["changed"] += last["changed"]
                        for field in ("max_abs", "raw"):
                            observed[name][field] = max(last[field], observed[name][field])
        for tag, differences in dict(**variants, packed=raw, positioned=changed).items():
            observed["raw_" + tag] = dict(changed=differences, images=48)
        result[str(k)] = observed
    return result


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
    config = dict(world_size=4, synthetic=True, projection_only=args.projection, ordering=args.order, diagnostic=args.signature, seed=52, compile=args.compile, updates=0,
                  commit=(args.output.parent / "commit").read_text().strip())
    root = args.output
    _open_output(root, config, False, ctx)
    with coordinated(ctx, "screen"):
        if args.signature:
            from .dense_mask_reduction import signature
            projection = signature(ctx.device, ctx.rank, root)
            masks = {}
        elif args.order:
            from .dense_mask_order import investigate
            projection = investigate(ctx.device, ctx.rank)
            masks = {}
        elif args.projection:
            projection = investigate_projection(ctx.device, ctx.rank)
            masks = {}
        else:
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
                if args.signature:
                    for tag in ("full", "wide", "thin", "linear"):
                        for r, d in enumerate(data):
                            summary[f"levels{k}/{tag}_r{r}"] = d["projection"][k][tag]
                elif args.order:
                    for tag in data[0]["projection"][k]:
                        summary[f"raw{k}/{tag}"] = sum(d["projection"][k][tag] for d in data)
                elif args.projection:
                    for tag in data[0]["projection"][k]:
                        if tag.startswith("raw_"):
                            summary[f"diff{k}/{tag}"] = sum(d["projection"][k][tag]["changed"] for d in data)
                        else:
                            summary[f"project{k}/{tag}"] = max(d["projection"][k][tag]["max_abs"] for d in data)
                else:
                    summary[f"project{k}/max_abs"] = max(d["projection"][k] for d in data)
            with init_wandb_run(name=("signature-check" if args.signature else "order-check" if args.order else "project-check" if args.projection else "mask-synthetic"), job_type="dense-replay", device=ctx.device,
                                config=config, tags=["pr52", "synthetic"]) as run:
                run.log(summary)
                run.summary.update(summary)
                write_json(root / "metrics.json", dict(config=config, metrics=summary,
                           wandb_id=run.id, wandb_url=run.url))
            print("Screen summary", summary, flush=True)
    finish_distributed_run(ctx)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--compile", action="store_true")
    mode.add_argument("--projection", action="store_true")
    mode.add_argument("--order", action="store_true")
    mode.add_argument("--signature", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    context = init_distributed()
    try:
        execute(args, context)
    finally:
        cleanup_distributed()
