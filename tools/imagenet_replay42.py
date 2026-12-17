"""Read-only four-rank paired inference on the completed H5 milestones."""

import argparse
import gc
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import time

import torch
import torch.distributed as dist

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lookwhere import imagenet_train as fit
from lookwhere.imagenet_pairs42 import score
from lookwhere.imagenet_recovery import _verified
from lookwhere.lookthere_model import _restore
from tools.imagenet_pair_stats42 import contingency, paired_counts
from tools.imagenet_summary42 import summarize
from tpu.rank_checkpoint import state_digest


FIT_COMMIT = "7c36289f318ac551893e6abca7d050617b5aa265"


def inputs(group, data):
    """Bind both weight files, sampling scalars and the signed training sources to the fit."""
    report = summarize(group, strict=True)
    train = group / "train"
    cfg = fit.config(data, "train", h5=True)
    if json.loads((train / "config.json").read_bytes()) != cfg:
        raise ValueError("Training inputs or signed code changed")
    index = json.loads((train / "recovery/latest.json").read_bytes())
    if index.pop("index_sha256", None) != state_digest(index):
        raise ValueError("Invalid recovery index digest")
    receipts = json.loads((train / "telemetry.json").read_bytes())["confirmed_milestones"]
    models = {}
    for name, epoch in (("warmup", 15), ("final", 35)):
        rows = report["validation"][epoch]
        desc = index["milestones"][name]
        if (receipts[name]["step"] != rows["step"] or rows["epoch"] != epoch
                or any(desc[k] != receipts[name][k] for k in ("temperature", "logit_offset", "sha256"))
                or desc["logit_offset"] != 3.0
                or desc["temperature"] != fit.schedule(rows["step"] - 1, h5=True)["temperature"]):
            raise ValueError(f"Invalid milestone receipt for {name}")
        models[name] = (desc, rows)
    commit = (group / "commit").read_text().strip()
    if commit != FIT_COMMIT:
        raise ValueError("Invalid training commit")
    return commit, cfg, models


def check_replay(metrics, expected):
    """Check logged correctness, losses and aggregate selection counts before pairing."""
    for key in ("images", "disjoint_images", "batches", "correct", "correct5", "fallback",
                "mean_k", "mean_capacity", "top1_pct", "top5_pct", "disjoint_top1_pct",
                "disjoint_top5_pct", "sparsity_pct", "disjoint_sparsity_pct", "ce", "disjoint_ce"):
        tolerance = 1e-6 if key.endswith("ce") else 1e-10
        if not math.isclose(metrics[key], expected[key], rel_tol=0, abs_tol=tolerance):
            raise ValueError(f"Replay differs from epoch {expected['epoch']} on {key}")


def restore(model, folder, name, desc):
    weights = _verified(folder / f"{name}.pt", desc["sha256"], load=True)
    _restore(model, weights)
    model.logit_offset = desc["logit_offset"]
    model.temperature = desc["temperature"]
    return model


def execute(args, ctx):
    if (ctx.backend != "tpu_dist" or ctx.world_size != 4 or ctx.device.type != "tpu"
            or fit.get_amp_dtype(ctx.device) != torch.bfloat16):
        raise RuntimeError("Expected a four-rank TPU job with BF16 autocast")
    start = time.perf_counter()
    fit.seed_all(fit.SEED, ctx.device)
    commit, cfg, endpoints = fit.collectively(ctx, lambda: inputs(args.group, args.data))
    overlap = fit.collectively(ctx, lambda: fit.validation_overlap(args.data))
    loader = fit.collectively(ctx, lambda: fit.make_loader(args.data, "val", ctx, 3))
    folder = args.group / "train/recovery"
    outcomes, hits = {}, {}
    model = fit.collectively(ctx, lambda: fit.build_model(args.weights)).to(ctx.device)
    for name, (desc, expected) in endpoints.items():
        fit.collectively(ctx, lambda: restore(model, folder, name, desc))
        metrics, rows = score(model, loader, ctx, dense=name == "warmup", overlap=overlap)
        fit.collectively(ctx, lambda: check_replay(metrics, expected))
        outcomes[name] = dict(epoch=expected["epoch"], sha256=desc["sha256"], metrics=metrics)
        hits[name] = rows

    def publish():
        if not ctx.is_main:
            return
        counts = contingency(hits["warmup"].numpy(), hits["final"].numpy(), overlap.numpy())
        result = dict(commit=commit, code_sha256=cfg["code_sha256"], val_digest=cfg["val_digest"],
                      seed=fit.SEED, resamples=20_000, endpoints=outcomes, contingency=counts,
                      comparisons=paired_counts(counts),
                      replay_seconds=time.perf_counter() - start)
        with (args.output / "pairs.json").open("x") as out:
            json.dump(result, out, indent=2, allow_nan=False)
            out.write("\n")

    fit.collectively(ctx, publish)


def verified_pairs(folder, group, summary):
    """Recompute all four intervals from 18 aggregate counts and reconcile both margins."""
    folder, group = Path(folder), Path(group)
    marker, file = folder / "pairs.ok", folder / "pairs.json"
    if (summary["status"] != "complete" or folder.is_symlink() or marker.is_symlink()
            or not marker.is_file() or not marker.stat().st_size or file.is_symlink()):
        raise ValueError("Require successful fit and four-rank replay launcher receipts")
    payload = file.read_bytes()
    if marker.read_bytes() != (hashlib.sha256(payload).hexdigest() + "\n").encode():
        raise ValueError("Replay digest differs from four-rank launcher receipt")
    result = json.loads(payload)
    cfg = json.loads((group / "train/config.json").read_bytes())
    index = json.loads((group / "train/recovery/latest.json").read_bytes())
    if (result["commit"] != FIT_COMMIT or (group / "commit").read_text().strip() != FIT_COMMIT
            or result["seed"] != cfg["seed"] or result["resamples"] != 20_000
            or index.pop("index_sha256", None) != state_digest(index) or index["completed"] != 350_350
            or any(result[k] != cfg[k] for k in ("code_sha256", "val_digest"))):
        raise ValueError("Replay and fit identities differ")
    table = result["contingency"]
    stats = paired_counts(table)
    if stats != result["comparisons"]:
        raise ValueError("Paired inference differs from published counts")
    checksums = {}
    for name, epoch, only in (("warmup", 15, "lost"), ("final", 35, "gained")):
        record = result["endpoints"][name]
        expected = summary["validation"][epoch]
        digest = index["milestones"][name]["sha256"]
        if not re.fullmatch("[0-9a-f]{64}", digest) or record["sha256"] != digest or record["epoch"] != epoch:
            raise ValueError("Unexpected paired checkpoint")
        checksums[name] = digest
        check_replay(record["metrics"], expected)
        for subset, prefix in (("official", ""), ("disjoint", "disjoint_")):
            for metric, row in stats[subset].items():
                expected_hits = round(expected[prefix + metric + "_pct"] * row["n"] / 100)
                if row["both"] + row[only] != expected_hits:
                    raise ValueError("Paired counts disagree with training validation")
    duration = result["replay_seconds"]
    if type(duration) not in (int, float) or not 0 < duration < math.inf:
        raise ValueError("Invalid replay duration")
    return dict(seed=fit.SEED, resamples=20_000, checkpoint_sha256=checksums, replay_seconds=duration,
                contingency=table, comparisons=stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("group", "data", "weights", "output"):
        parser.add_argument("--" + field, type=Path, required=True)
    args = parser.parse_args()
    ctx = fit.init_distributed()
    try:
        execute(args, ctx)
        torch.compiler.reset()
        gc.collect()
        fit.synchronize(ctx.device)
        dist.barrier()
        fit.synchronize(ctx.device)
        print(f"Completed ImageNet paired rank={ctx.rank}", flush=True)
    except BaseException:
        fit.cleanup_distributed()
        raise


if __name__ == "__main__":
    main()
