"""Supplemental, untimed BF16 projection audit. Never supplies timing inputs."""

import hashlib
from pathlib import Path
import time

import numpy as np
import torch

from .dense_audit import digest, write_json
from .dense_engine import _fp32_matmuls
from .dense_gap_report import require
from .dense_hybrid_latency import _rgb
from .dense_mask_report import verify
from .dense_mask_request import Replay
from .dense_ownership_run import bindings, device_ids, device_record
from .dense_parity import _read
from .dense_physical import BUDGETS, METHODS
from .dense_replay import _barrier, _open_output, _prepare
from .dense_shift_inputs import check_sources
from .dense_shift_run import coordinated
from .device_utils import amp_autocast
from .wandb_xprof import finish_distributed_run, init_wandb_run


MEASURED = "215fe2b3264f0a80b0f2140b8af7b47de0fe5f95"
OPERATOR_DIGEST = "a557fd8ecacc2534695884c9c695383035d1410e1f6dec842ab9f4f045945342"
# The TextAware loader adds guards for construction on the meta device.
# Pin the entire nine-file variant separately. Never label it with the
# digest of the original measurement.
TEXTAWARE_OPERATOR_DIGEST = "ea5086627a864a39e86a50d2d9bf44e224857213d87f578fe9f7ef7e65c29479"
SOURCES = ("dense_mask_ops dense_mask_request dense_physical dense_hybrid_latency "
           "dense_data dense_engine dense_replay device_utils modeling").split()


def verify_operators():
    """Bind the historical audit to the measured input, autocast and projection code."""
    root = Path(__file__).resolve().parent
    hashes = {k: hashlib.sha256((root / (k + ".py")).read_bytes()).hexdigest() for k in SOURCES}
    actual = digest(hashes)
    require(actual in (OPERATOR_DIGEST, TEXTAWARE_OPERATOR_DIGEST),
            "Changed projection or preprocessing implementation")
    return actual


def ordered(layout, width):
    sites = layout[:width]
    require(layout.shape == (72,) and layout.dtype.kind == "i" and width in (64, 72)
            and np.unique(sites).size == width and sites.min() >= 0 and sites.max() < 1369
            and not (layout[width:] != -1).any(), "Invalid archived layout")
    return torch.tensor(sites[None], dtype=torch.long)


def bits(tensor, length):
    """Count changes in the BF16 representation, including the sign of zero."""
    require(tensor.shape == (1, length, 768) and tensor.dtype == torch.bfloat16
            and tensor.device.type == "cpu" and torch.isfinite(tensor).all().item(), "Invalid projection")
    return tensor.contiguous().view(torch.int16)


def difference(a, b, width):
    x, y = bits(a, width), bits(b, width)
    changed = x != y
    return dict(scalars=int(changed.sum()), patches=int(changed.any(dim=-1).sum()),
                max_abs=float((a.float() - b.float()).abs().max()))


def layout_hash(keys, sites):
    return digest([digest(keys), hashlib.sha256(np.ascontiguousarray(sites, dtype="<i8")).hexdigest()])


@torch.no_grad()
@_fp32_matmuls()
def audit_shard(request, evaluation, sites):
    # One convolution per image. Gather the reference independently on the host.
    conv = request.model.transfer.model.extractor.model.patch_embed.proj
    rows = []
    for record, layouts in zip(evaluation, sites, strict=True):
        image = request.prepare(_rgb(record)).to(request.device)
        require(image.shape == (1, 3, 518, 518) and image.dtype == torch.float32, "Expected one FP32 image")
        with amp_autocast(request.device):
            dense = conv(image).flatten(2).transpose(1, 2).cpu()
        bits(dense, 1369)
        row = []
        for layout, width in zip(layouts, BUDGETS.values(), strict=True):
            ids = ordered(layout, width)
            expected = dense.index_select(1, ids[0])
            with amp_autocast(request.device):
                actual = request.project(image, ids.to(request.device)).cpu()
            row.append(difference(expected, actual, width))
        rows.append(dict(input_sha256=layout_hash([record.id], layouts), methods=row))
    return rows


def summarize(rows):
    require(len(rows) == 2019 and all(len(r) == len(METHODS) for r in rows), "Incomplete raw audit")
    out = {}
    for j, (method, width) in enumerate(BUDGETS.items()):
        observations = [r[j] for r in rows]
        require(all(type(v["patches"]) is int and type(v["scalars"]) is int
                    and (v["scalars"] > 0 or v["max_abs"] == 0)
                    and 0 <= v["patches"] <= width and v["patches"] <= v["scalars"] <= v["patches"]*768
                    and 0 <= v["max_abs"] < float("inf") for v in observations), "Invalid mismatch count")
        out[f"{method}/scalar_changes"] = sum(x["scalars"] for x in observations)
        out[f"{method}/patch_changes"] = sum(x["patches"] for x in observations)
        out[f"{method}/image_changes"] = sum(x["scalars"] > 0 for x in observations)
        out[f"{method}/max_abs"] = max(x["max_abs"] for x in observations)
    out["raw/changed_images"] = sum(any(v["scalars"] for v in row) for row in rows)
    out["raw/scalars"] = len(rows) * sum(BUDGETS.values()) * 768
    out["raw/comparisons"] = len(rows) * len(METHODS)
    return out


def checked_rows(rows, keys, sites):
    require(len(rows) == len(sites) == len(keys), "Incomplete supplemental projection shard")
    for row, key, layouts in zip(rows, keys, sites, strict=True):
        require(row["input_sha256"] == layout_hash([key], layouts), "Wrong raw recipient or layout")
        yield row["methods"]


def aggregate(root, info, keys, sites):
    records, proof = [], []
    for rank in range(4):
        shard = _read(root / f"raw-{rank}.json")
        require(shard["rank"] == rank and shard["identity"] == digest(info)
                and shard["order"] == layout_hash(keys[rank::4], sites[rank::4])
                and len(shard["observations"]) == len(keys[rank::4]), "Wrong raw shard or ordering")
        records.extend(checked_rows(shard["observations"], keys[rank::4], sites[rank::4]))
        proof.append(digest(shard))
    return dict(receipts=proof, metrics=summarize(records), chips=bindings(root))


def raw_audit(args, ctx):
    root, start = args.output, time.monotonic_ns()
    model, _, evaluation, _, _, cfg, _ = _prepare(args, ctx)
    with coordinated(ctx, "checking both historical full passes"):
        operators = verify_operators()
        require(len(args.passes) == 2, "Supply the accepted parity groups")
        passes, data = verify(args.archives, args.passes, MEASURED)
        require(cfg["commit"] != MEASURED, "Keep the supplemental audit separate")
        source, ref = data[args.seed]
        check_sources(source["config"], cfg)
        keys, sites = source["ids"], ref["sites"]
        require([r.id for r in evaluation] == keys and sites.shape == (2019, 8, 72), "Wrong raw audit data")
        host = digest(Path("/proc/sys/kernel/random/boot_id").read_text().strip())
        require(host == passes[0]["report"]["host"], "Different host boot")
    info = dict(commit=cfg["commit"], role="raw", world_size=4, seed=args.seed, updates=0, inference_batch=1,
                mode="projection-audit", measured=MEASURED, operators=operators,
                parity_sha256=[j["receipt"] for j in passes],
                probe_sha256=passes[args.seed-42]["config"]["probe_sha256"],
                checkpoints=cfg["checkpoints"], layouts=layout_hash(keys, sites), projection="WHC256")
    _open_output(root, info, False, ctx)
    with init_wandb_run(name=f"raw-projection-{args.seed}", job_type="dense-replay", device=ctx.device,
                        config=info, enabled=ctx.is_main, tags=["ade150", "pr52", "raw"]) as run:
        with coordinated(ctx, "comparing raw BF16 projections"):
            request = Replay(model, None, args.seed, ctx.device)
            rank = ctx.rank
            before = device_record(rank)
            results = audit_shard(request, evaluation[rank::4], sites[rank::4])
            require(device_record(rank) == before, "Changed TPU binding")
            write_json(root / f"chip-{rank}.json", before)
            write_json(root / f"raw-{rank}.json", dict(rank=rank, identity=digest(info), observations=results,
                       order=layout_hash(keys[rank::4], sites[rank::4])))
        _barrier(ctx)
        with coordinated(ctx, "checking audit coverage"):
            if ctx.is_main:
                report = aggregate(root, info, keys, sites)
                require(device_ids(report["chips"]) == device_ids(passes[0]["report"]["device"]["chips"]),
                        "Different physical binding")
                report.update(host=host, span=[start, time.monotonic_ns()])
                write_json(root / "scoring.json", report)
                result = dict(identity=digest(info), scoring_sha256=digest(report), wandb_id=run.id,
                              wandb_url=run.url, updates=0)
                run.log(report["metrics"])
                run.summary.update({**report["metrics"], **result})
                write_json(root / "metrics.json", dict(config=info, result=result, wandb_url=run.url, wandb_id=run.id))
    finish_distributed_run(ctx)
    with coordinated(ctx, "recording audit completion"):
        if ctx.is_main:
            write_json(root / "complete.json", result)
