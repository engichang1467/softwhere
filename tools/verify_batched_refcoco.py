"""Diagnostic only. Compare native-order scalar and batched RefCOCO box decoding.

Use one host with four TPU workers, or one CPU for synthetic checks. Each
worker receives the same first pair and then disjoint additional pairs.
Timing is for decoding and both likelihoods on already projected media.
"""

import argparse
from contextlib import contextmanager
import gc
import json
import math
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import torch
import torch.distributed as dist

from textaware import refcoco_budget as budget
from textaware.batched_refcoco import LIMIT, decode_and_margin
from textaware.evaluate import checkpoint_spec, require_full_evaluation_reader, restore
from textaware.evaluate_refcoco import score
from textaware.refcoco import Frame, digest, iou, load_manifest, pixels, prompt
from device_utils import (all_reduce_sum, amp_autocast, cleanup_distributed, get_amp_dtype,
                          init_distributed, synchronize)
from tools.replay_textaware import _consensus, _write


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data-dir", "pilot", "lookwhere-checkpoint", "output"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--cache-dir")
    p.add_argument("--device", choices=("cpu", "tpu"), default="tpu")
    p.add_argument("--split", choices=("engineering", "development"), default="engineering")
    p.add_argument("--seed", type=int, choices=(42, 43), required=True)
    p.add_argument("--arms", nargs="+", choices=list("ACXBD"), required=True)
    p.add_argument("--update", type=int, required=True)
    p.add_argument("--trainable-precision", choices=("auto", "legacy", "fp32"), default="auto")
    p.add_argument("--pairs", type=int, default=1, help="Complete pairs per rank including the shared pair")
    p.add_argument("--budgets", nargs="+", type=int, choices=budget.BUDGETS, default=[72])
    p.add_argument("--prompt-width", type=int, default=128,
                   help="Fixed padded width, or maximum allowed width for unpadded candidates")
    p.add_argument("--candidate", choices=("fixed", "unpadded-native", "unpadded-cache"), default="fixed",
                   help="Unpadded variants group equal lengths, require exact B1 log scores and vary shapes")
    p.add_argument("--repeats", type=int, default=1, help="Timed repetitions after one warmup of each path")
    p.add_argument("--margin-atol", type=float, help="Optional maximum absolute margin difference in nats")
    args = p.parse_args(argv)
    if min(args.pairs, args.repeats, args.prompt_width, args.update) < 1:
        p.error("Use positive pair, repeat, width and update values")
    if (72 not in args.budgets or len(set(args.budgets)) != len(args.budgets)
            or len(set(args.arms)) != len(args.arms)):
        p.error("Use distinct arms and budgets including 72")
    if args.margin_atol is not None and not (0 <= args.margin_atol < math.inf):
        p.error("Invalid margin tolerance")
    if args.candidate != "fixed":
        if args.margin_atol not in (None, 0.0):
            p.error("Unpadded candidates require exact singleton scores")
        args.margin_atol = 0.0
    if any(args.output.resolve().is_relative_to(path.resolve()) for path in (args.pilot, args.data_dir)):
        p.error("Keep the smoke output outside the input directories")
    # Always verify the trained width before testing a smaller inference K.
    args.budgets = [72, *(k for k in args.budgets if k != 72)]
    return args


@contextmanager
def _phase(ctx):
    """Propagate errors before peers enter another timing barrier or exit."""
    failed = True
    try:
        yield
        failed = False
    finally:
        if ctx.enabled:
            status = torch.tensor([int(failed)], dtype=torch.int32, device=ctx.device)
            if all_reduce_sum(status).item() and not failed:
                raise RuntimeError("Another smoke rank failed")


def _panel(rows, split, count, rank, world):
    if split not in ("engineering", "development") or any(row["split"] != split for row in rows):
        raise ValueError("Invalid smoke split")
    needed = 1 + world*(count-1)
    if budget.panel_size(rows) < needed:
        raise ValueError("Insufficient complete pairs for the requested smoke")
    wanted = {0, *(1+rank+i*world for i in range(count-1))}
    pairs = ((row, indices) for row in rows for indices in row["pairs"])
    return [(row, indices) for i, (row, indices) in enumerate(pairs) if i in wanted]


@torch.inference_mode()
def _prepare(model, processor, root, pairs, k, device):
    """Use unmodified B1 prompts and ordered sites. Only decoder batching changes."""
    prompts, media, targets, foils, boxes = [], [], [], [], []
    resampler, encoder = model.resampler, model.vision_encoder
    for j, (row, indices) in enumerate(pairs):
        image = pixels(root, row)[None].to(device)
        frame = Frame(*row["size"])
        refs = [row["expressions"][i] for i in indices]
        budget.check_request(model, image, refs, k)
        previous = None
        for i, ref in enumerate(refs):
            cpu = prompt(processor, ref["text"])
            inputs = {key: value[None].to(device) for key, value in cpu.items()}
            pooled = None
            if model.config.selection_mode == "question_aware":
                pooled = model._pool_questions(inputs["input_ids"], inputs["question_mask"],
                                               inputs["attention_mask"], None, torch.ones(1, device=device))
            prefix, maps, _, _ = resampler.selection_maps(image, encoder, pooled)
            ids = budget.select(resampler, maps, k)
            if i and model.config.selection_mode == "image_only" and not torch.equal(previous, ids):
                raise ValueError("Image-only selection changed across prompts")
            previous = ids
            own = budget.extract(model, image, prefix, ids)
            if not j and k == 72:
                native = model(**inputs, pixel_values=image, use_cache=False)
                replay = model(**inputs, visual_tokens=own, use_cache=False)
                if not (torch.equal(native.patch_indices, ids) and torch.equal(native.image_hidden_states, own)
                        and torch.equal(native.logits[:, -1], replay.logits[:, -1])):
                    raise ValueError("Native K72 replay mismatch")
                del native, replay
            prompts.append(cpu)
            media.append(own)
            targets.append(frame.encode(ref["box"]))
            foils.append(frame.encode(refs[1-i]["box"]))
            boxes.append((frame, ref["box"]))
    return (model, processor.tokenizer, prompts, torch.cat(media), targets, foils), boxes


@torch.inference_mode()
def _scalar(model, tokenizer, prompts, visual, targets, foils):
    """Original uncached B1 greedy path, including suppression and EOS handling."""
    results = []
    for i, cpu in enumerate(prompts):
        inputs = {name: x[None].to(visual.device) for name, x in cpu.items()}
        own = visual[i:i+1]
        ids = model.generate(**inputs, visual_tokens=own, max_new_tokens=LIMIT, do_sample=False, use_cache=False)
        new = ids[0, inputs["input_ids"].size(1):]
        text = tokenizer.decode(new, skip_special_tokens=True)
        true = score(model, tokenizer, inputs, own, targets[i])
        foil = score(model, tokenizer, inputs, own, foils[i])
        results.append(dict(tokens=new.tolist(), text=text, at_limit=len(new) == LIMIT,
                            true_logp=true, foil_logp=foil, margin_nats=true-foil))
    return results


def _compare(reference, candidate, boxes, eos):
    """No text, tokens, box coordinates or individual image identities leave this check."""
    stops = set(eos if isinstance(eos, (list, tuple)) else [] if eos is None else [eos])
    result = dict(recipients=len(boxes), token_mismatches=0, text_mismatches=0, eos_mismatches=0,
                  limit_mismatches=0, box_mismatches=0, iou_mismatches=0, correct_mismatches=0,
                  preference_mismatches=0, scalar_eos=0, scalar_at_limit=0, scalar_valid=0,
                  scalar_tokens=0, batched_tokens=0, scalar_correct=0, batched_correct=0,
                  max_abs_iou=0., max_abs_margin_nats=0., max_abs_logp_nats=0.)
    for a, b, (frame, target) in zip(reference, candidate, boxes, strict=True):
        ends = []
        for row in (a, b):
            tokens = row["tokens"]
            if (not 0 < len(tokens) <= LIMIT or any(x in stops for x in tokens[:-1])
                    or (len(tokens) < LIMIT and tokens[-1] not in stops)
                    or row["at_limit"] != (len(tokens) == LIMIT)
                    or not math.isfinite(row["margin_nats"])
                    or row["margin_nats"] != row["true_logp"] - row["foil_logp"]):
                raise ValueError("Malformed token sequence or likelihood")
            ends.append((len(tokens), tokens[-1]) if tokens[-1] in stops else None)
        pred, other = frame.parse(a["text"]), frame.parse(b["text"])
        x, y = iou(pred[0], target), iou(other[0], target)
        result["scalar_eos"] += ends[0] is not None
        result["scalar_at_limit"] += a["at_limit"]
        result["scalar_valid"] += pred[0] is not None
        result["scalar_tokens"] += len(a["tokens"])
        result["batched_tokens"] += len(b["tokens"])
        result["scalar_correct"] += x >= .5
        result["batched_correct"] += y >= .5
        result["token_mismatches"] += a["tokens"] != b["tokens"]
        result["text_mismatches"] += a["text"] != b["text"]
        result["eos_mismatches"] += ends[0] != ends[1]
        result["limit_mismatches"] += a["at_limit"] != b["at_limit"]
        result["box_mismatches"] += pred != other
        result["iou_mismatches"] += x != y
        result["correct_mismatches"] += (x >= .5) != (y >= .5)
        result["max_abs_iou"] = max(result["max_abs_iou"], abs(x-y))
        left, right = a["margin_nats"], b["margin_nats"]
        result["preference_mismatches"] += ((left > 0)-(left < 0)) != ((right > 0)-(right < 0))
        result["max_abs_margin_nats"] = max(result["max_abs_margin_nats"], abs(left-right))
        result["max_abs_logp_nats"] = max(result["max_abs_logp_nats"], abs(a["true_logp"]-b["true_logp"]),
                                          abs(a["foil_logp"]-b["foil_logp"]))
    return result


def _timed(ctx, fn):
    synchronize(ctx.device)
    if ctx.enabled:
        dist.barrier()
        synchronize(ctx.device)
    start = perf_counter_ns()
    rows = fn()
    synchronize(ctx.device)
    return rows, (perf_counter_ns()-start)/1e9


def _probe(args, ctx, model, processor, pairs, k):
    with _phase(ctx):
        batch, boxes = _prepare(model, processor, args.data_dir, pairs, k, ctx.device)
        eos = model.generation_config.eos_token_id
        if args.candidate == "fixed":
            candidate = decode_and_margin
        else:
            from functools import partial
            from textaware.refcoco_unpadded import decode_and_margin as unpadded
            candidate = partial(unpadded, cached=args.candidate == "unpadded-cache")
        paths = dict(scalar=lambda: _scalar(*batch),
                     batched=lambda: candidate(*batch, prompt_width=args.prompt_width))
        warm = {name: run() for name, run in paths.items()}
        check = _compare(warm["scalar"], warm["batched"], boxes, eos)
    # Compare the common first pair in memory. Do not persist its fingerprint.
    with _phase(ctx):
        _consensus([warm[name][:2] for name in paths], ctx)
    timings = []
    for repeat in range(args.repeats):
        measured, seconds = {}, {}
        for name in (paths if repeat % 2 == 0 else reversed(paths)):
            with _phase(ctx):
                measured[name], seconds[name] = _timed(ctx, paths[name])
        with _phase(ctx):
            for name in paths:
                if measured[name] != warm[name]:
                    raise ValueError("Warm and timed results differ on the same path")
            timings.append(seconds)
    shard = dict(rank=ctx.rank, parity=check, seconds=timings)
    if args.candidate != "fixed":
        from textaware.refcoco_unpadded import groups
        sizes = [len(g) for g in groups(batch[2])]
        shard.update(candidate=args.candidate, generation_calls=len(sizes), singleton_calls=sizes.count(1))
    return shard


def _summary(shards, count, tolerance):
    if [r["rank"] for r in shards] != list(range(len(shards))) or not shards:
        raise ValueError("Missing or repeated rank")
    checks = [r["parity"] for r in shards]
    parity = {k: (max if k.startswith("max_") else sum)(r[k] for r in checks) for k in checks[0]}
    if any(r["recipients"] != 2*count for r in checks):
        raise ValueError("Incomplete smoke coverage")
    exact = all(not v for k, v in parity.items() if k.endswith("_mismatches") and k != "preference_mismatches")
    close = None if tolerance is None else parity["max_abs_margin_nats"] <= tolerance
    perf = {}
    for name in ("scalar", "batched"):
        elapsed = [max(t[name] for t in times) for times in zip(*(r["seconds"] for r in shards), strict=True)]
        if not elapsed or not all(math.isfinite(t[name]) and t[name] > 0 for r in shards for t in r["seconds"]):
            raise ValueError("Invalid smoke times")
        perf[name] = dict(slowest_rank_s=elapsed, recipients_per_s=parity["recipients"]/median(elapsed))
    return dict(parity=parity, exact_generation=exact, margin_within_atol=close, throughput=perf,
                passed=exact and close is not False)


def _load(args, ctx, arm, teacher, audit):
    spec = checkpoint_spec(args, args.seed, arm, teacher, update=args.update)
    protocol = spec[-1]
    require_full_evaluation_reader(protocol)
    # Regular fits may be checked on reserved engineering pairs. An overfit
    # engineering checkpoint can never enter the development diagnostic.
    if (protocol["dataset"] != "refcoco" or protocol["manifest"] != audit
            or (protocol["engineering"] and args.split != "engineering")):
        raise ValueError("Incompatible RefCOCO checkpoint or manifest")
    model, processor = restore(spec, ctx.device, precision=args.trainable_precision)
    dtypes = dict(embedding=str(model.get_input_embeddings().weight.dtype),
                  resampler=sorted({str(p.dtype) for p in model.resampler.parameters()}),
                  gates=sorted({str(p.dtype) for p in model.xattn_blocks.parameters()}),
                  marker=None if model.media_marker_delta is None else str(model.media_marker_delta.dtype))
    return model, processor, dict(checkpoint_sha256=digest(spec[1]), dtypes=dtypes,
                                  engineering_checkpoint=protocol["engineering"])


def main(argv=None):
    args = parse(argv)
    ctx = init_distributed(args.device)
    try:
        if (ctx.device.type != args.device or ctx.rank != ctx.local_rank
                or (args.device == "tpu" and (ctx.world_size != 4 or ctx.backend != "tpu_dist"))
                or (args.device == "cpu" and ctx.world_size != 1)):
            raise ValueError("Use four TPU ranks on one host or a single CPU")
        with _phase(ctx):
            audit = digest(args.data_dir/"audit.json")
            teacher = digest(args.lookwhere_checkpoint)
            pairs = _panel(load_manifest(args.data_dir, args.split), args.split, args.pairs, ctx.rank, ctx.world_size)
            if ctx.is_main:
                args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
            report = dict(status="diagnostic", split=args.split, seed=args.seed, update=args.update, arms=args.arms,
                          budgets=args.budgets, precision=args.trainable_precision, amp=str(get_amp_dtype(ctx.device)),
                          backend=ctx.device.type, ranks=ctx.world_size, audit=audit, teacher_sha256=teacher,
                          pairs_per_rank=args.pairs, unique_pairs=1+(args.pairs-1)*ctx.world_size,
                          repeats=args.repeats, prompt_width=args.prompt_width, margin_atol=args.margin_atol,
                          scope="matched decode, rendering and two box scores on projected media",
                          rate="replicated recipient work per median slowest-rank second",
                          warmups_per_path=1, training_k=72, results={})
        with _phase(ctx):
            if args.candidate != "fixed":
                report.update(candidate=args.candidate, prompt_width_is_limit=True, scores="singleton_uncached")
            _consensus([report, str(args.output.resolve())], ctx)
        for arm in args.arms:
            with _phase(ctx):
                model, processor, info = _load(args, ctx, arm, teacher, audit)
            with _phase(ctx):
                _consensus(info, ctx)
            for k in args.budgets:
                with amp_autocast(ctx.device):
                    shard = _probe(args, ctx, model, processor, pairs, k)
                with _phase(ctx):
                    shard.update(arm=arm, seed=args.seed, inference_k=k, checkpoint_sha256=info["checkpoint_sha256"])
                    _write(args.output/f"{arm}-{k}-rank{ctx.rank}.json", shard)
                with _phase(ctx):
                    if ctx.is_main:
                        shards = [json.loads((args.output/f"{arm}-{k}-rank{r}.json").read_text())
                                  for r in range(ctx.world_size)]
                        if any((r["arm"], r["seed"], r["inference_k"], r["checkpoint_sha256"], len(r["seconds"]))
                               != (arm, args.seed, k, info["checkpoint_sha256"], args.repeats) for r in shards):
                            raise ValueError("Mismatched smoke shards")
                        summary = _summary(shards, args.pairs, args.margin_atol)
                        if args.candidate != "fixed":
                            if any(r["candidate"] != args.candidate for r in shards):
                                raise ValueError("Mixed smoke candidates")
                            summary.update(generation_calls=sum(r["generation_calls"] for r in shards),
                                           singleton_calls=sum(r["singleton_calls"] for r in shards),
                                           exact_scores=summary["parity"]["max_abs_logp_nats"] == 0)
                            summary["passed"] &= summary["exact_scores"]
                        report["results"][f"{arm}/{k}"] = {**info, **summary}
                        print(arm, k, json.dumps(summary, allow_nan=False), flush=True)
            del model, processor
            gc.collect()
        with _phase(ctx):
            if ctx.is_main:
                report["passed"] = all(x["passed"] for x in report["results"].values())
                _write(args.output/"report.json", report)
                if not report["passed"]:
                    raise ValueError("Batched parity check failed. See aggregate report.")
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
