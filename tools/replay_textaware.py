"""Four-rank, training-split-only TextAware development replay. See docs/textaware-offline.md."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import re
import time

from PIL import Image
import torch
import torch.distributed as dist

import textaware  # noqa: F401  (adds lookwhere/ to sys.path)
from device_utils import (all_reduce_sum, amp_autocast, cleanup_distributed,
                          init_distributed, seed_all, synchronize)
from softwhere_experiment_utils import image_transform
from textaware.localized import fingerprint, read_pairs
from textaware.offline import evaluate_image, extract, prepare, selection
from textaware.pilot import digest
from textaware.pilot_restore import CAPTION_ARMS, pilot_spec, restore_pilot


def _write(path, record):
    with path.open("x", encoding="utf8") as f:
        json.dump(record, f, allow_nan=False, sort_keys=True, indent=2)
        f.write("\n")


def _require(ok, msg):
    if not ok:
        raise ValueError(msg)


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "root", "output", "pilot", "lookwhere-checkpoint"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--arms", nargs="+", choices=CAPTION_ARMS, default=list(CAPTION_ARMS))
    parser.add_argument("--seeds", type=int, nargs="+", choices=(42, 43), default=[42, 43])
    parser.add_argument("--budgets", type=int, nargs="+", choices=(16, 72, 128, 136), default=[72])
    parser.add_argument("--mode", choices=("smoke", "score", "profile"), required=True)
    parser.add_argument("--dense", action="store_true")
    args = parser.parse_args(argv)
    for values in (args.arms, args.seeds, args.budgets):
        _require(len(values) == len(set(values)), "Duplicate registration")
    _require(72 in args.budgets, "Include primary budget")
    _require(not args.output.exists() and not args.output.is_symlink(), "Use a fresh output directory")
    _require(not args.output.resolve().is_relative_to(args.pilot.resolve()), "Keep pilot immutable")
    if args.mode == "profile":
        _require(args.budgets == [72] and not args.dense, "Profile the 72-site prefill only")
    return args


def _panel(args):
    _require(digest(args.manifest) == args.manifest_sha256, "Manifest digest mismatch")
    # Check the only permitted source path before opening any images.
    for line in args.manifest.read_text().splitlines():
        row = json.loads(line)
        key = row["id"]
        _require(re.fullmatch(r"ADE_train_[0-9]{8}", key) and row.get("fresh") is False,
                 "Training-side development only")
        path = args.root / row["image"]
        _require(row["image"] == f"images/training/{key}.jpg"
                 and path.resolve() == args.root.resolve() / row["image"], "Invalid image path")
    rows = read_pairs(args.manifest, args.root)
    _require(len(rows) % 4 == 0 and digest(args.manifest) == args.manifest_sha256, "Incomplete image panel")
    return rows


def _consensus(info, ctx):
    key = hashlib.sha256(json.dumps(info, sort_keys=True).encode()).digest()
    values = torch.tensor(list(key), dtype=torch.int32, device=ctx.device)
    total = all_reduce_sum(values.clone()).cpu()
    _require(torch.equal(total, values.cpu() * ctx.world_size), "Inconsistent rank metadata")


def _crop(row, root, device):
    with Image.open(root / row["image"]) as im:
        _require(row["sha256"] == fingerprint(im), "Image content changed")
        return image_transform()(im.convert("RGB"))[None].to(device)


def _profile(model, processor, args, folder, row, seed, arm, ctx):
    from textaware.offline_profile import capture
    pixels = _crop(row, args.root, ctx.device).repeat(2, 1, 1, 1)
    prompts = prepare(processor, row["questions"], ctx.device)

    def prefill():
        with amp_autocast(ctx.device):
            prefix, maps = selection(model, prompts, pixels)
            _, _, visual = extract(model, pixels, prefix, maps, 72)
            model(**prompts, visual_tokens=visual, logits_to_keep=1,
                  use_cache=False, position_ids=(prompts["attention_mask"].cumsum(1) - 1).clamp_min(0))

    profile = argparse.Namespace(output=folder / "prefill", profile_phase="prefill", arm=arm, seed=seed)
    capture(profile, prefill, ctx.device, ctx.rank, ctx.world_size)


def _score(model, processor, args, folder, rows, seed, arm, ctx):
    shard = folder / f"rank-{ctx.rank}.jsonl"
    counts = dict(images=0, questions=0, decodes=0, parity=0, wall_s=0.)
    synchronize(ctx.device)
    start = time.perf_counter()
    with shard.open("x", encoding="utf8") as stream:
        for i in range(ctx.rank, len(rows), ctx.world_size):
            row = rows[i]
            tic = time.perf_counter()
            pixels = _crop(row, args.root, ctx.device)
            with amp_autocast(ctx.device):
                records, parity = evaluate_image(
                    model, processor, pixels, row["questions"], args.budgets,
                    smoke=args.mode == "smoke", dense=args.dense)
            synchronize(ctx.device)
            seconds = time.perf_counter() - tic
            event = dict(seed=seed, arm=arm, index=i, sha256=row["sha256"], questions=row["questions"],
                         seconds=seconds, results=records, parity=parity)
            stream.write(json.dumps(event, allow_nan=False) + "\n")
            stream.flush()
            counts["images"] += 1
            counts["questions"] += 2
            counts["decodes"] += len(records)
            counts["parity"] += int(parity is not None)
            if ctx.is_main and (counts["images"] == 1 or counts["images"] % 4 == 0):
                print(f"{arm}{seed} progress {counts['images']}/{len(rows)//4} per rank, {seconds:.3f}s")
    counts["wall_s"] = time.perf_counter() - start
    counts["sha256"] = digest(shard)
    _write(folder / f"rank-{ctx.rank}.json", counts)


def verify(folder: Path, registration: dict, rows):
    """On every readback, require the original image and both questions at their expected rank."""
    n = len(rows)
    arm = registration["arm"]
    per_image = 2 * (1 + int(registration["dense"]) +
                     len(registration["budgets"]) * (2 if arm in ("C", "D") else 1))
    shards, records = [], []
    for rank in range(4):
        p = folder / f"rank-{rank}.jsonl"
        receipt = json.loads((folder / f"rank-{rank}.json").read_text())
        lines = p.read_text().splitlines()
        _require(receipt["sha256"] == digest(p) and receipt["images"] == len(lines) == n // 4
                 and receipt["decodes"] == n // 4 * per_image, "Incomplete or corrupt shard")
        for i, line in zip(range(rank, n, 4), lines, strict=True):
            r = json.loads(line)
            _require((r["seed"], r["arm"], r["index"]) == (registration["seed"], arm, i)
                     and (r["questions"], r["sha256"]) == (rows[i]["questions"], rows[i]["sha256"])
                     and len(r["results"]) == per_image, "Unpaired or wrong shard")
            if registration["mode"] == "smoke":
                _require(r["parity"] == dict(ordered_sites=True, visual_embeddings=True,
                                             first_token_logits=True), "Parity check missing")
            records.append(r)
        shards.append(receipt)
    return shards, records


def run_one(args, seed, arm, rows, ctx):
    start = time.perf_counter()
    seed_all(seed, ctx.device)
    teacher_hash = digest(args.lookwhere_checkpoint)
    spec = pilot_spec(args, seed, arm, teacher_hash)
    checkpoint = digest(spec[1])
    model, processor = restore_pilot(spec, ctx.device)
    model.language_model.to(dtype=torch.bfloat16)
    model.eval()
    folder = args.output / f"{arm}{seed}"
    registration = dict(arm=arm, seed=seed, checkpoint_sha256=checkpoint, teacher_sha256=teacher_hash,
                        pilot_updates=128, horizon=2000, development_only=True,
                        image_count=len(rows), manifest_sha256=args.manifest_sha256,
                        budgets=args.budgets, mode=args.mode, dense=args.dense, world_size=4)
    _consensus(registration, ctx)
    if ctx.is_main:
        folder.mkdir(mode=0o700, parents=True, exist_ok=False)
        _write(folder / "registration.json", registration)
        print(f"Restored {arm}{seed} after {time.perf_counter()-start:.2f}s at 128 updates", flush=True)
    dist.barrier()
    if args.mode == "profile":
        _profile(model, processor, args, folder, rows[ctx.rank], seed, arm, ctx)
    else:
        _score(model, processor, args, folder, rows, seed, arm, ctx)
    dist.barrier()
    if ctx.is_main:
        receipt = dict(registration, elapsed_s=time.perf_counter() - start)
        if args.mode != "profile":
            shards, _ = verify(folder, registration, rows)
            receipt.update(max_shard_s=max(x["wall_s"] for x in shards), decodes=sum(x["decodes"] for x in shards))
        _require(digest(args.manifest) == args.manifest_sha256, "Manifest changed")
        _write(folder / "complete.json", receipt)
        print(f"Verified {arm}{seed} on all ranks after {receipt['elapsed_s']:.2f}s", flush=True)
    dist.barrier()


def main(argv=None):
    args = parse(argv)
    os.environ.update(HF_HUB_OFFLINE="1", WANDB_MODE="disabled")
    rows = _panel(args)
    ctx = init_distributed("tpu")
    try:
        _require(ctx.enabled and ctx.world_size == 4 and ctx.device.type == "tpu", "Require four TPU ranks")
        _consensus([args.arms, args.seeds, args.budgets, args.mode, str(args.output)], ctx)
        for seed in args.seeds:
            for arm in (args.arms if seed == 42 else reversed(args.arms)):
                run_one(args, seed, arm, rows, ctx)
                gc.collect()
        dist.barrier()
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
