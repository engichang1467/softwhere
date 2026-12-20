"""Exploratory operator control. Independent of the registered mask replay."""

import argparse
from itertools import permutations
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from .dense_audit import digest, write_json
from .dense_engine import _fp32_matmuls
from .dense_gap_report import require
from .dense_hybrid_latency import owner_turn
from .dense_mask_ops import ColumnProjection, columns, gather_rows
from .dense_mask_screen import graph_count
from .dense_ownership_run import bindings, device_record
from .dense_parity import _read
from .dense_physical_run import set_inputs
from .dense_replay import _barrier, _open_output, _prepare
from .dense_shift_run import coordinated
from .device_utils import amp_autocast, cleanup_distributed, init_distributed, maybe_compile, synchronize
from .wandb_xprof import finish_distributed_run, init_wandb_run


ARMS = ("dense", "eager", "lookup")
ORDERS = tuple(permutations(ARMS))


def row_table(device):
    """One immutable list of 14 row addresses for every site. No image cache."""
    site = torch.arange(1369)[:, None]
    return ((site // 37 * 14 + torch.arange(14)) * 37 + site % 37).to(device)


def pack(image, sites, rows):
    addresses = rows.index_select(0, sites.flatten()).flatten()
    runs = image.reshape(3, 518 * 37, 14).index_select(1, addresses)
    return columns(runs.reshape(3, -1, 14, 14).transpose(0, 1))


class LookupProjection(ColumnProjection):
    def __init__(self, model, *, compile):
        super().__init__(model, dtype=torch.bfloat16)
        device = self.weight.device
        self.register_buffer("rows", row_table(device), persistent=False)
        self.gather = maybe_compile(pack, device, enable=compile, fullgraph=True, dynamic=False)

    def packed(self, image, sites):
        if (image.shape != (1, 3, 518, 518) or image.dtype != torch.float32
                or sites.shape not in ((1, 64), (1, 72)) or sites.dtype != torch.long
                or not image.device == sites.device == self.weight.device):
            raise ValueError("Unexpected lookup projection input")
        with torch.autocast(image.device.type, enabled=False):
            result = self.gather(image, sites, self.rows)
        require(result.shape == (sites.shape[1], 3584) and result.device == image.device
                and result.dtype == torch.float32, "Unexpected packed projection")
        return result

    def forward(self, image, sites):
        return F.linear(self.packed(image, sites), self.weight, self.bias).unsqueeze(0)


def arm_order(n, seed, rank, width):
    # Three 6-trial blocks. Each of the nine cross-input transitions occurs
    # twice per 18-trial cycle. In 96 examples each occurs 10 or 11 times.
    phases = ((0, 1, 2, 3, 4, 5), (0, 1, 2, 4, 5, 3), (0, 2, 5, 3, 4, 1))
    order = ORDERS[phases[(n // 6) % 3][n % 6]]
    return tuple(ARMS[(ARMS.index(a) + seed + rank + width) % 3] for a in order)


def check_sites(sites, width):
    require(sites.device.type == "cpu" and sites.dtype == torch.long and width in (64, 72)
            and sites.shape == (width,) and sites.unique().numel() == width
            and int(sites.min()) >= 0 and int(sites.max()) < 1369, "Invalid synthetic sites")


def generate(seed, rank, width, device):
    """Six warmups and 16 blocks, each with six different examples and all six orders."""
    gen = torch.Generator().manual_seed(seed * 10000 + rank * 100 + width)
    order = torch.randperm(1369, generator=gen)
    for n in range(-6, 96):
        image = torch.randn(1, 3, 518, 518, generator=gen).to(device)
        if n == -6:
            tail = order[~torch.isin(order, torch.tensor([0, 36, 1332, 1368]))]
            sites = torch.cat([torch.tensor([1368, 36, 1332, 0]), tail[:width-4]])
        elif 0 <= n < 22:
            # Guarantee full address coverage on the first 22 measured examples.
            sites = order.roll(-n * width)[:width]
        else:
            sites = torch.randperm(1369, generator=gen)[:width]
        check_sites(sites, width)
        yield image, sites[None].to(device), arm_order(n, seed, rank, width)


def equal_bits(a, b):
    if a.shape != b.shape or a.dtype != b.dtype or a.dtype not in (torch.float32, torch.bfloat16):
        return False
    dtype = torch.int16 if a.dtype == torch.bfloat16 else torch.int32
    return bool(torch.isfinite(a).all()
                and torch.equal(a.contiguous().view(dtype), b.contiguous().view(dtype)))


def position(model, live, image, sites):
    """Through positional addition and selection, stopping before prefix concatenation."""
    if live is None:
        grid = model.patch_embed(image) + model.pos_embed
        batch = torch.arange(image.shape[0], device=image.device)[:, None]
        return grid[batch, sites]
    return model.patch_embed.norm(live(image, sites)) + model.pos_embed[0][sites]


def compare(model, ops, image, sites):
    eager, lookup = ops["eager"], ops["lookup"]
    expected = columns(gather_rows(image, sites, eager.offset).transpose(0, 1)).cpu()
    with amp_autocast(image.device):
        actual = lookup.packed(image, sites).cpu()
        packed = expected.dtype == torch.float32 and equal_bits(expected, actual)
        ref = model.patch_embed.proj(image).flatten(2).transpose(1, 2).cpu()[:, sites.cpu()[0]]
        raw = [op(image, sites).cpu() for op in (eager, lookup)]
        x, y, z = [position(model, op, image, sites).cpu() for op in ops.values()]
    shape = (1, sites.shape[1], 768)
    require(x.shape == ref.shape == shape and x.dtype == torch.float32, "Wrong projection contract")
    return [packed, ref.dtype == torch.bfloat16 and all(equal_bits(ref, t) for t in raw),
            equal_bits(x, y) and equal_bits(x, z)]


def summarize(ns):
    """Inputs are ordered as ARMS. Pair across identical inputs within a chip."""
    timings = np.asarray(ns, dtype=np.int64)
    require(timings.shape == (96, 3) and timings.min() > 0, "Incomplete component sample")
    blocks = np.median(timings.reshape(16, 6, 3), axis=1)
    med = np.median(timings, axis=0)
    result = {f"{k}_us": v / 1e3 for k, v in zip(ARMS, med.tolist(), strict=True)}
    ok = True
    for j, name in enumerate(ARMS[:2]):
        wins = int((blocks[:, 2] < blocks[:, j]).sum())
        result[f"wins_vs_{name}"] = wins
        ok &= 20 * med[2] <= 19 * med[j] and wins >= 13
    return {**result, "pass": int(ok)}


def serial(model, ops, examples, device, widths):
    sizes = {}
    for k in widths:
        timing, intervals, sequence = [], [], []
        for i, (image, sites, order) in enumerate(examples[k]):
            values, costs = {}, {}
            for name in order:
                synchronize(device)
                begin = time.perf_counter_ns()
                with amp_autocast(device):
                    values[name] = position(model, ops[name], image, sites)
                synchronize(device)
                end = time.perf_counter_ns()
                costs[name] = end - begin
                intervals.append([begin, end])
            x, y, z = (values[t].cpu() for t in ARMS)
            require(equal_bits(x, y) and equal_bits(x, z), "Timed projection changed")
            if i >= 6:
                timing.append([costs[t] for t in ARMS])
                sequence.append(ORDERS.index(tuple(costs)))
        sizes[str(k)] = dict(us=summarize(timing), times=timing, intervals=intervals, order=sequence)
    return sizes


def aggregate(root, config):
    rows, metrics, end = [], {}, 0
    for rank in range(4):
        proof = _read(root / f"pack-{rank}.json")
        require(proof["rank"] == rank and proof["identity"] == digest(config), "Wrong rank or run")
        rows.append(proof)
        metrics[f"r{rank}/graphs"] = proof["graphs"]
        for w in ("64", "72"):
            checks = np.asarray(proof["checks"][w])
            require(checks.shape == (102, 3) and checks.dtype == bool, "Missing synthetic checks")
            for i, part in enumerate(("columns", "raw", "position")):
                metrics[f"k{w}_r{rank}/{part}_changed"] = int((~checks[:, i]).sum())
    ready = all(p["graphs"] == 2 and all(np.all(c) for c in p["checks"].values()) for p in rows)
    metrics["screen/exact_stable"] = int(ready)
    accepted = []
    for rank, p in enumerate(rows):
        if not ready:
            require(p["samples"] == {}, "Unexpected timing of an unqualified candidate")
            continue
        widths = [64, 72] if (rank + config["seed"]) % 2 == 0 else [72, 64]
        for k in widths:
            width = p["samples"][str(k)]
            expected = [ORDERS.index(arm_order(i, config["seed"], rank, k)) for i in range(-6, 96)]
            require(width["order"] == expected[6:], "Wrong arm sequence")
            clock = np.asarray(width["intervals"], dtype=np.int64)
            require(clock.shape == (306, 2) and clock[0, 0] > end and np.diff(clock.flatten()).min() > 0,
                    "Missing samples or overlapping component measurements")
            end = clock[-1, 1]
            ns = (clock[:, 1] - clock[:, 0]).reshape(102, 3)
            in_order = [[d[ORDERS[t].index(v)] for v in ARMS] for d, t in zip(ns, expected, strict=True)]
            require(np.array_equal(in_order[6:], width["times"]), "Timing order mismatch")
            result = summarize(width["times"])
            require(result == width["us"], "Inconsistent component summary")
            accepted.append(result["pass"])
            for name, value in result.items():
                metrics[f"k{k}_r{rank}/{name}"] = value
    metrics["screen/pass"] = int(len(accepted) == 8 and all(accepted))
    return dict(metrics=metrics, proofs=[digest(p) for p in rows], chips=bindings(root))


@torch.no_grad()
@_fp32_matmuls()
def execute(args, ctx):
    model, _, _, _, _, cfg, _ = _prepare(args, ctx)
    extractor = model.transfer.model.extractor.model
    root, rank = args.output, ctx.rank
    require(args.compile and ctx.device.type == "tpu" and ctx.world_size == 4, "Requires compiled TPU")
    host = digest(Path("/proc/sys/kernel/random/boot_id").read_text().strip())
    config = dict(host=host, seed=args.seed, compile=args.compile, commit=cfg["commit"], checkpoints=cfg["checkpoints"],
                  role="packing", world_size=4, synthetic=True, widths=[64, 72], warm=6, timed=96, updates=0)
    _open_output(root, config, False, ctx)
    with init_wandb_run(name=f"pack-probe-{args.seed}", job_type="dense-replay", device=ctx.device,
                        config=config, enabled=ctx.is_main, tags=["pr52", "packing", "synthetic"]) as run:
        with coordinated(ctx, "frozen synthetic parity"):
            before = device_record(rank)
            count = graph_count()
            ops = dict(dense=None, eager=ColumnProjection(extractor, dtype=torch.bfloat16),
                       lookup=LookupProjection(extractor, compile=args.compile))
            widths = [64, 72] if (rank + args.seed) % 2 == 0 else [72, 64]
            examples = {k: list(generate(args.seed, rank, k, ctx.device)) for k in widths}
            checks = {}
            for n, k in enumerate(widths, 1):
                checks[str(k)] = []
                for x, sites, _ in examples[k]:
                    checks[str(k)].append(compare(extractor, ops, x, sites))
                    require(graph_count() - count == n, "Expected one TPU graph per width")
            graphs = graph_count() - count
            print(f"Packing specialization done rank {rank} widths {widths} graphs {graphs}", flush=True)
            ok = graphs == 2 and all(np.all(c) for c in checks.values())
            write_json(root / f"ready-{rank}.json", dict(ok=ok))
        _barrier(ctx)
        with coordinated(ctx, "serial component comparison"):
            samples = {}
            if all(_read(root / f"ready-{r}.json")["ok"] for r in range(4)):
                for turn in range(4):
                    with owner_turn(root, turn, rank, digest(config)) as active:
                        if active:
                            print(f"Packing measurements begin rank {rank}", flush=True)
                            samples = serial(extractor, ops, examples, ctx.device, widths)
                            require(graph_count() - count == graphs, "Compilation during timing")
            require(device_record(rank) == before, "Changed TPU binding")
            write_json(root / f"chip-{rank}.json", before)
            write_json(root / f"pack-{rank}.json", dict(rank=rank, identity=digest(config),
                       graphs=graphs, checks=checks, samples=samples))
        _barrier(ctx)
        with coordinated(ctx, "verify screen"):
            if ctx.is_main:
                result = aggregate(root, config)
                write_json(root / "scoring.json", result)
                run.log(result["metrics"])
                proof = dict(identity=digest(config), scoring_sha256=digest(result),
                             wandb_id=run.id, wandb_url=run.url)
                run.summary.update({**proof, **result["metrics"]})
                write_json(root / "metrics.json", dict(config=config, result=proof,
                           wandb_id=run.id, wandb_url=run.url))
    finish_distributed_run(ctx)
    with coordinated(ctx, "confirm"):
        if ctx.is_main:
            write_json(root / "complete.json", proof)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--seed", type=int, required=True, choices=(42, 43))
    p.add_argument("--compile", action="store_true", required=True)
    p.add_argument("--archives", type=Path, default=Path("personal"))
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    set_inputs(args)
    if os.environ.get("SOFTWHERE_PACK_HLO") == "1":
        # Private per-worker compiler evidence. Keep it out of run artifacts.
        path = Path(os.environ["SOFTWHERE_SCRATCH"]) / args.output.parent.name / "hlo"
        path = path / f"rank-{int(os.environ['LOCAL_RANK'])}"
        path.mkdir(mode=0o700, parents=True, exist_ok=False)
        flags = f"--xla_dump_to={path} --xla_dump_hlo_as_text"
        os.environ["XLA_FLAGS"] = f'{os.environ.get("XLA_FLAGS", "")} {flags}'.strip()
    ctx = init_distributed()
    try:
        execute(args, ctx)
    finally:
        cleanup_distributed()
