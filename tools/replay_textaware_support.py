"""Frozen color-pair diagnostic. Require the completed localized K72 replay and its original guardrails."""
from argparse import Namespace
import json
import os
from pathlib import Path
import time

import torch
import torch.distributed as dist

import textaware  # noqa: F401
from device_utils import amp_autocast, cleanup_distributed, init_distributed, synchronize
from textaware import train
from textaware.evaluate import restore
from textaware.offline import extract, prepare, score_answers, selection
from textaware.pilot import digest
from textaware.region_protocol import configuration, require
from textaware.support_order import _raster, evaluate_pair
from tools.profile_textaware import _seal
from tools.replay_textaware import _consensus, _crop, _panel, _write
from tools.replay_textaware_regions import PANELS, verified
from tools.report_textaware_support import N, check_scores, complete, earlier, registration
from tools.textaware_recovery_audit import _sha
from tools.train_textaware_regions import parser


@torch.inference_mode()
def score(args, model, processor, reg, panel, reference, ctx):
    """All four ranks receive disjoint pairs. Never serialize prompts, images or label strings."""
    rank, output = ctx.rank, args.result
    if ctx.is_main:
        _write(output/"registration.json", reg)
    dist.barrier()
    synchronize(ctx.device)
    start = time.perf_counter()
    shard = output / f"rank-{rank}.jsonl"
    seen = 0
    with shard.open("xb") as stream:
        for i in range(rank, N, 4):
            item = panel[i]
            pixels = _crop(item, args.root, ctx.device)
            with amp_autocast(ctx.device):
                pair = evaluate_pair(model, processor, pixels, item["questions"])
            check_scores(pair, reference[i])
            row = dict(pair=pair, index=i, image_digest=item["sha256"], pair_digest=_sha(item["questions"]))
            stream.write(json.dumps(row, sort_keys=True, allow_nan=False).encode() + b"\n")
            seen += 1
    synchronize(ctx.device)
    elapsed = time.perf_counter() - start
    _write(output / f"rank-{rank}.json", dict(rank=rank, rows=seen, elapsed_s=elapsed,
                                              sha256=digest(shard), study_sha256=_sha(reg)))
    dist.barrier()
    if ctx.is_main:
        complete(output, reg, reference, start=start)
    dist.barrier()


@torch.inference_mode()
def profile(args, model, processor, reg, report, entry, expected, ctx):
    """Isolate two fixed recipient scores on precomputed raster media. No extraction or generation."""
    from wandb_xprof import XProfCapture

    pixels = _crop(entry, args.root, ctx.device).repeat(2, 1, 1, 1)
    pair = entry["questions"]
    prompts = prepare(processor, pair, ctx.device)
    with amp_autocast(ctx.device):
        prefix, maps = selection(model, prompts, pixels)
        _, sites, native = extract(model, pixels, prefix, maps, 72)
        raster = _raster(native, sites)
    info = dict(arm=args.trial, seed=args.seed, phase="raster_reference_score", world_size=4,
                warmup=3, active=5, optimizer_updates=0, updates_at_restore=args.stop, questions=2,
                checkpoint_sha256=reg["checkpoint_sha256"], manifest_sha256=reg["manifest_sha256"],
                selector_sha256=report["pilot"]["selector_sha256"], study_sha256=_sha(reg))
    _consensus(info, ctx)

    def run():
        with amp_autocast(ctx.device):
            return score_answers(model, processor.tokenizer, prompts, pair, raster)

    scores = []
    for _ in range(3):
        scores.append(run())
        synchronize(ctx.device)
    dist.barrier()
    label = f"textaware_{args.trial}_r{ctx.rank}"
    with XProfCapture(ctx.device, label, 8, enabled=True, start_step=3, active_steps=5,
                      profile_dir=args.result / f"rank-{ctx.rank}") as trace:
        for i in range(3, 8):
            with trace.step_context(i, label=label):
                scores.append(run())
    anchor = [(q["scores"]["MR"][0], q["tokens"][0]) for q in expected]
    require([q["sites"] for q in expected] == sites and all(s == anchor for s in scores),
            "Reordered score or sites changed during profile")
    synchronize(ctx.device)
    dist.barrier()
    if ctx.is_main:
        _seal(args.result, info)
    dist.barrier()


def main():
    p = parser()
    for option in ("receipt", "earlier", "result"):
        p.add_argument("--" + option, type=Path, required=True)
    p.add_argument("--mode", required=True, choices=("score", "profile"))
    args = p.parse_args()
    require(args.stop == 128 and args.result.name == args.trial + str(args.seed)
            and not args.result.exists() and not args.result.is_symlink(), "Fresh complete-pilot target required")
    for src in (args.pilot, args.panels, args.root, args.output, args.earlier, args.captions, args.receipt.parent):
        require(not args.result.resolve().is_relative_to(src.resolve()), "Refuse overlapping result root")
    os.environ.update(HF_HUB_OFFLINE="1", WANDB_MODE="disabled")
    settings = configuration(args)
    report, path = verified(args)
    reg = registration(args.trial, args.seed, report["checkpoint_sha256"], digest(args.lookwhere_checkpoint))
    manifest = args.panels / "color.jsonl"
    panel = _panel(Namespace(root=args.root, manifest=manifest, manifest_sha256=PANELS["color"]))
    require(len(panel) == N, "Wrong number of color pairs")
    reference = earlier(args.earlier, reg, panel)
    ctx = init_distributed("tpu")
    try:
        require(ctx.enabled and ctx.world_size == 4 and ctx.device.type == "tpu", "Need four TPU ranks")
        train.seed_all(args.seed, ctx.device)
        _consensus([reg, args.mode, str(args.result)], ctx)
        if ctx.is_main:
            args.result.mkdir(mode=0o700, parents=True)
        dist.barrier()
        settings.selector_head = None
        cfg = train.build_model_config(settings)
        model, processor = restore((cfg, path, report["pilot"], 8192, None), ctx.device)
        model.language_model.to(dtype=torch.bfloat16)
        model.eval()
        if args.mode == "score":
            score(args, model, processor, reg, panel, reference, ctx)
        else:
            anchor = complete(args.result.parent.parent / "score" / args.result.name, reg, reference)
            profile(args, model, processor, reg, report, panel[ctx.rank], anchor[ctx.rank], ctx)
        require(digest(path) == reg["checkpoint_sha256"] and digest(manifest) == reg["manifest_sha256"],
                "Source changed during replay")
    finally:
        cleanup_distributed()
    if ctx.is_main:
        print(f"Verified {args.trial}{args.seed} {args.mode} on four ranks")


if __name__ == "__main__":
    main()
