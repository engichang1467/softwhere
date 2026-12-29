"""Measure signed AdamW changes in a standalone gate on all four TPU ranks.

This mechanism control is independent of model training. The crossed reference
rounds at storage boundaries only. The real optimizer also rounds within kernels.
"""
import argparse
import json
import math
from pathlib import Path

import torch


def crossed_reference(start, gradients, weight_dtype, moment_dtype, lr):
    """Round master weights and moments separately after FP32 arithmetic."""
    weight = start.to(weight_dtype)
    m = torch.zeros_like(start, dtype=moment_dtype)
    v = torch.zeros_like(m)
    rows = []
    for step, g in enumerate(gradients, 1):
        m32 = m.float() * 0.9 + g * 0.1
        v32 = v.float() * 0.999 + g.square() * 0.001
        proposal = -lr * (m32 / (1 - 0.9 ** step)) / (
            (v32 / (1 - 0.999 ** step)).sqrt() + 1e-8
        )
        previous = weight.float()
        weight = (previous + proposal).to(weight_dtype)
        m, v = m32.to(moment_dtype), v32.to(moment_dtype)
        rows.append((proposal, weight.float() - previous))
    return rows


def inputs():
    gates = torch.tensor([2.0**-7, 2.0**-5, 2.0**-4, 1.0])
    # Interleave the two signs and one zero-history negative control.
    start = gates.repeat_interleave(3)
    first = torch.tensor([0.125, -0.125, 0.0]).repeat(4)
    return start, [first, first, -first, first / 4, -first, -first, -first, first]


def probe(device, lr):
    start, gradients = inputs()
    result = []
    for dtype in (torch.float32, torch.bfloat16):
        param = torch.nn.Parameter(start.to(device=device, dtype=dtype, copy=True))
        opt = torch.optim.AdamW([param], lr=lr, weight_decay=0.0, foreach=False)
        opt.step()
        if opt.state or not torch.equal(param.detach().float().cpu(), start):
            raise RuntimeError("Missing gradient must skip an update")
        refs = {str(md): crossed_reference(start, gradients, dtype, md, lr)
                for md in (torch.float32, torch.bfloat16)}
        for step, grad in enumerate(gradients):
            prev = param.detach().clone()
            param.grad = grad.to(device=device, dtype=dtype)
            opt.step()
            post = param.detach()
            state = opt.state[param]
            if not all(state[k].dtype == dtype for k in ('exp_avg', 'exp_avg_sq')):
                raise RuntimeError("Unexpected stock optimizer moment dtype")
            before = prev.float().cpu()
            after = post.float().cpu()
            delta = after - before
            gate_delta = (post.tanh().float() - prev.tanh().float()).cpu()
            if not torch.isfinite(after).all() or torch.count_nonzero(delta[2::3]):
                raise RuntimeError("Invalid or unprompted update")
            for i, change in enumerate(delta.tolist()):
                p = before[i].to(torch.bfloat16)
                row = dict(lr=lr, step=step + 1, dtype=str(dtype), initial=start[i].item(),
                           grad=grad[i].item(), before=before[i].item(), after=after[i].item(),
                           delta=change, tanh_delta=gate_delta[i].item(),
                           bf16_down=torch.nextafter(p, torch.tensor(-math.inf, dtype=p.dtype)).item(),
                           bf16_up=torch.nextafter(p, torch.tensor(math.inf, dtype=p.dtype)).item())
                for md, seq in refs.items():
                    row[md + '_proposal'] = seq[step][0][i].item()
                    row[md + '_delta'] = seq[step][1][i].item()
                result.append(row)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    from lookwhere.device_utils import init_distributed, cleanup_distributed, synchronize
    from lookwhere.wandb_xprof import XProfCapture
    ctx = init_distributed("tpu")
    try:
        if not ctx.enabled or ctx.world_size != 4 or ctx.device.type != "tpu":
            raise RuntimeError("Require all four TPU ranks")
        folder = args.output / f"rank-{ctx.rank}"
        folder.mkdir(parents=True, exist_ok=False)
        rows = [r for lr in (1e-4, 1e-5) for r in probe(ctx.device, lr)]
        (folder / "changes.json").write_text(json.dumps(rows, allow_nan=False) + "\n")
        torch.distributed.barrier()
        if ctx.is_main:
            for rank in range(1, 4):
                if json.loads((args.output / f"rank-{rank}" / "changes.json").read_text()) != rows:
                    raise ValueError("Rank disagreement")
            print("Verified", len(rows), "observations per rank, including zero controls", flush=True)
        torch.distributed.barrier()
        initial, gs = inputs()
        params = [torch.nn.Parameter(initial.to(ctx.device, dtype=dt)) for dt in (torch.float32, torch.bfloat16)]
        opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=0.0, foreach=False)
        label = f"gate_probe_r{ctx.rank}"
        with XProfCapture(ctx.device, label, 8, enabled=True, start_step=3,
                          active_steps=5, profile_dir=folder / 'profile') as trace:
            for i, grad in enumerate(gs):
                with trace.step_context(i, label=label):
                    for param in params:
                        param.grad = grad.to(ctx.device, dtype=param.dtype)
                    opt.step()
                    for param in params:
                        param.detach().tanh()
                    if i < 3:
                        synchronize(ctx.device)
        synchronize(ctx.device)
        torch.distributed.barrier()
        # Flush device and trace callbacks on all ranks before tearing down the group.
        import gc
        del opt, params, trace
        gc.collect()
        synchronize(ctx.device)
        torch.distributed.barrier()
        print(f"Rank {ctx.rank} probe and trace complete", flush=True)
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
