"""Native K72 RefCOCO decoding and optional frozen inference-budget replay."""

import argparse
import gc
import json
import math
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch

from textaware import refcoco_budget as budget
from textaware.config import LLM_NAMES, NEMOTRON, QWEN4B
from textaware.evaluate import checkpoint_spec, restore
from textaware.paired_stats import CONNECTORS, paired_intervals, plan_size
from textaware.refcoco import SPLITS, Frame, digest, iou, load_manifest, pixels, prompt
from textaware.refcoco_budget import inside
from device_utils import amp_autocast, resolve_device


def raster(media, ids):
    order = ids[0].argsort()
    result = media.index_select(1, order)
    if not torch.equal(result.index_select(1, order.argsort()), media):
        raise ValueError("Raster permutation changed visual features")
    return result


def score(model, tokenizer, inputs, visual, answer, *, prefill=None):
    ref = tokenizer(answer, add_special_tokens=False, return_tensors="pt")["input_ids"].to(inputs["input_ids"].device)
    ids = torch.cat((inputs["input_ids"], ref), dim=1)
    logits = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False,
                   visual_tokens=visual).logits
    if prefill is not None and (not ref.size(1) or logits.shape[:2] != (1, prefill + ref.size(1))):
        raise ValueError("Unexpected teacher-forced decoder length")
    logits = logits[:, -ref.size(1)-1:-1]
    value = logits.float().log_softmax(-1).gather(-1, ref.unsqueeze(-1)).sum().item()
    if not math.isfinite(value):
        raise ValueError("Nonfinite box score")
    return value


def decode(model, tokenizer, inputs, visual, frame, target, *, diagnostic=False, track_thinking=False):
    limit = 24
    with budget.decoder_lengths(model) if diagnostic else nullcontext() as lengths:
        ids = model.generate(**inputs, visual_tokens=visual, max_new_tokens=limit, do_sample=False, use_cache=False)
    new = ids[0, inputs["input_ids"].size(1):]
    text = tokenizer.decode(new, skip_special_tokens=True)
    prediction, error = frame.parse(text)
    overlap = iou(prediction, target)
    result = dict(valid=prediction is not None, iou=overlap, correct=overlap >= 0.5, at_limit=len(new) == limit,
                  bad_syntax=error == "syntax", bad_extent=error == "nonpositive_extent",
                  outside_image=error == "outside_image")
    if track_thinking:
        if not 0 < len(new) <= limit or not torch.equal(ids[:, :inputs["input_ids"].size(1)], inputs["input_ids"]):
            raise ValueError("Invalid engineering generation sequence")
        stops = getattr(getattr(model, "generation_config", None), "eos_token_id", ())
        if isinstance(stops, int):
            stops = (stops,)
        stops = stops or ()
        ended = new[-1].item() in stops
        if stops:
            body = new[:-1] if ended else new
            reserved = set(stops)
            if "<image>" in getattr(tokenizer, "additional_special_tokens", ()):
                reserved.add(tokenizer.convert_tokens_to_ids("<image>"))
            if (len(new) < limit and not ended) or any(i in reserved for i in body.tolist()):
                raise ValueError("Invalid engineering generation boundary")
        result.update(early_stop=ended and len(new) < limit, generated_tokens=len(new),
                      token_cutoff=not ended and len(new) == limit)
        raw_text = tokenizer.decode(new, skip_special_tokens=False)
        result["thinking_tag"] = "<think>" in raw_text or "</think>" in raw_text
    if diagnostic:
        prompt_tokens = inputs["input_ids"].size(1)
        if not 0 < len(new) <= limit or not torch.equal(ids[:, :prompt_tokens], inputs["input_ids"]):
            raise ValueError("Invalid uncached generation sequence")
        k = visual.size(1) if visual is not None else 0
        extra = k-1 if k and model.config.connector_type == "mlp" else 0
        prefill = prompt_tokens + extra
        if lengths != list(range(prefill, prefill+len(new))):
            raise ValueError("Unexpected uncached decoder lengths")
        result.update(prompt_tokens=prompt_tokens, generated_tokens=len(new),
                      visual_tokens=k, prefill_tokens=prefill)
    return result


@torch.inference_mode()
def evaluate(model, processor, image, row, refs, *, parity=False, inference_k=None, track_thinking=False):
    diagnostic = inference_k is not None
    if diagnostic:
        budget.check_request(model, image, refs, inference_k)
    frame, tok = Frame(*row["size"]), processor.tokenizer
    resampler, encoder = model.resampler, model.vision_encoder

    def inputs_for(ref, visual):
        return {k: v[None].to(image.device) for k, v in prompt(processor, ref["text"], visual=visual).items()}

    inputs = [inputs_for(ref, True) for ref in refs]
    selections = []
    for item in inputs:
        pooled = None
        if model.config.selection_mode == "question_aware":
            pooled = model._pool_questions(item["input_ids"], item["question_mask"], item["attention_mask"],
                                           None, torch.ones(1, device=image.device))
        prefix, maps, _, _ = resampler.selection_maps(image, encoder, pooled)
        if diagnostic:
            ids = budget.select(resampler, maps, inference_k)
        else:
            ids = resampler.select(maps, 72)
            if ids.shape != (1, 72) or len(set(ids[0].tolist())) != 72 or not ((0 <= ids) & (ids < 1369)).all():
                raise ValueError("Invalid K72 selection")
        selections.append((prefix, ids, maps))
    if diagnostic and not torch.equal(selections[0][0], selections[1][0]):
        raise ValueError("Low-resolution image prefix changed between recipients")
    if model.config.selection_mode == "image_only" and not torch.equal(selections[0][1], selections[-1][1]):
        raise ValueError("Image-only sites changed")

    for index, ref in enumerate(refs):
        item = inputs[index]
        prefix, ids, maps = selections[index]

        def extract(sites):
            if diagnostic:
                return budget.extract(model, image, prefix, sites)
            return resampler.extract_sites(image, encoder, prefix, sites)

        own = extract(ids)
        if parity:
            # Native always uses the training width, even for a smaller diagnostic.
            anchor_ids, anchor = ids, own
            if diagnostic and inference_k != budget.TRAINING_K:
                anchor_ids = budget.select(resampler, maps, budget.TRAINING_K)
                anchor = extract(anchor_ids)
            native = model(**item, pixel_values=image, use_cache=False)
            replay = model(**item, visual_tokens=anchor, use_cache=False)
            tolerance = dict(rtol=0, atol=0) if diagnostic else {}
            torch.testing.assert_close(native.patch_indices, anchor_ids)
            torch.testing.assert_close(native.image_hidden_states, anchor, **tolerance)
            torch.testing.assert_close(native.logits[:, -1], replay.logits[:, -1], **tolerance)
            del native, replay, anchor
        conditions = [("matched", item, own, ids)]
        if len(refs) == 2:
            donor = refs[1-index]
            other = selections[1-index][1]
            swapped = extract(other)
            conditions.extend([("swapped", item, swapped, other),
                               ("matched_raster", item, raster(own, ids), ids),
                               ("swapped_raster", item, raster(swapped, other), other),
                               ("text_only", inputs_for(ref, False), None, None)])
        for name, recipient, visual, sites in conditions:
            result = decode(model, tok, recipient, visual, frame, ref["box"], diagnostic=diagnostic,
                            track_thinking=track_thinking)
            if name == "matched":
                # A constant center box is a sanity check for the engineering overfit.
                w, h = row["size"]
                result["center_correct"] = iou((w/4, h/4, 3*w/4, 3*h/4), ref["box"]) >= 0.5
            if sites is not None and diagnostic:
                result.update(budget.geometry(frame, ref["box"], donor["box"], sites[0].tolist(),
                                              ids[0].tolist(), other[0].tolist()))
            elif sites is not None:
                selected = sites[0].tolist()
                count = inside(frame, ref["box"], selected)
                result.update(hit=count > 0, target_fraction=count/72,
                              padding_fraction=1-inside(frame, (0, 0, *row["size"]), selected)/72)
            if len(refs) == 2:
                length = result.get("prefill_tokens")
                true = score(model, tok, recipient, visual, frame.encode(ref["box"]), prefill=length)
                foil = score(model, tok, recipient, visual, frame.encode(donor["box"]), prefill=length)
                result.update(margin_nats=true-foil)
                if sites is not None and not diagnostic:
                    a, b = set(ids[0].tolist()), set(other[0].tolist())
                    result.update(donor_fraction=inside(frame, donor["box"], selected)/72,
                                  jaccard=len(a & b)/len(a | b))
            yield ref, name, result


def contrasts(scores, connector="mlp"):
    """Scores keyed by seed, arm and condition, each averaged within image."""
    baseline, aware = CONNECTORS[connector]
    effects = {}
    for seed in sorted({k[0] for k in scores}):
        own = scores[seed, aware, "matched"]
        effects[f"{seed}/{aware}-{baseline}"] = own - scores[seed, baseline, "matched"]
        effects[f"{seed}/{aware}-swap"] = own - scores[seed, aware, "swapped"]
    matrix = np.column_stack(list(effects.values()))
    intervals = paired_intervals(matrix, family=4)
    results = {}
    for (key, values), ci in zip(effects.items(), intervals, strict=True):
        # Squared image-mean differences are bounded by their absolute values.
        results[key] = dict(delta_pp=100*float(values.mean()), ci95_pp=(100*ci[:2]).tolist(),
                            adjusted_pp=(100*ci[2:]).tolist(),
                            planned_images_5pp=plan_size(np.abs(values), 0.05, family=4))
    return results


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data-dir", "pilot", "lookwhere-checkpoint", "output"):
        p.add_argument("--"+name, required=True, type=Path)
    p.add_argument("--split", choices=SPLITS[1:], default="development")
    p.add_argument("--update", type=int, required=True)
    p.add_argument("--seeds", type=int, nargs="+", choices=[42, 43], default=[42, 43])
    p.add_argument("--arms", nargs="+", choices=list("ABCDX"), default=list("ABCDX"))
    p.add_argument("--full", action="store_true", help="All expressions, native matched only")
    p.add_argument("--inference-k", type=int, choices=budget.BUDGETS,
                   help="Paired frozen diagnostic only. Recompute this many sites from a K72 checkpoint.")
    p.add_argument("--limit", type=int, help="Engineering image limit")
    p.add_argument("--device")
    p.add_argument("--cache-dir")
    args = p.parse_args(argv)
    diagnostic = args.inference_k is not None
    if diagnostic and (args.full or args.split not in ("engineering", "development")):
        p.error("--inference-k requires paired engineering or development data")
    if args.limit is not None and (args.split != "engineering" or args.limit < 1):
        p.error("Use a positive --limit on engineering only")
    if len(set(args.arms)) != len(args.arms) or len(set(args.seeds)) != len(args.seeds):
        p.error("Duplicate arms or seeds")
    device = resolve_device(args.device)
    rows = [r for r in load_manifest(args.data_dir, args.split) if args.full or r["pairs"]][:args.limit]
    if not rows:
        p.error("No eligible images")
    audit = digest(args.data_dir/"audit.json")
    teacher = digest(args.lookwhere_checkpoint)
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(split=args.split, images=len(rows), audit=audit, update=args.update, full=args.full,
                  checkpoints={}, means={}, status="diagnostic")
    if diagnostic:
        pairs = budget.panel_size(rows)
        report.update(training_k=budget.TRAINING_K, inference_k=args.inference_k,
                      quota_per_map=args.inference_k//4, pairs=pairs, recipients=2*pairs,
                      teacher_sha256=teacher, checks={}, matched_minus_swapped={})
    scores = {}
    common = None
    specs = {}
    for seed in args.seeds:
        for arm in args.arms:
            spec = checkpoint_spec(args, seed, arm, teacher, update=args.update)
            config, protocol = spec[0], spec[-1]
            if (protocol.get("dataset") != "refcoco" or protocol["manifest"] != audit
                    or protocol["engineering"] != (args.split == "engineering")):
                raise ValueError("RefCOCO dataset or split differs from training protocol")
            if config.llm_model_name in (LLM_NAMES[NEMOTRON], LLM_NAMES[QWEN4B]):
                if (args.split != "engineering" or args.limit != 1 or args.full or diagnostic
                        or args.seeds != [42] or sorted(args.arms) != list("ABCDX") or args.update != 2):
                    p.error("Engineering decoders require one engineering image and all five arms at update 2")
            if config.llm_model_name == LLM_NAMES[NEMOTRON]:
                report.update(code_revision=protocol["code_revision"],
                              trainable_precision=protocol["trainable_precision"])
                report.setdefault("layouts", {})[arm] = (
                    protocol["gated_layout"] if config.connector_type == "gated" else [])
            if args.split == "engineering":
                selector = spec[2]["selector_sha256"]
                if report.setdefault("selector_sha256", {}).setdefault(str(seed), selector) != selector:
                    raise ValueError("Inconsistent engineering selector across arms")
            settings = (config.llm_model_name, config.llm_revision,
                        {k: v for k, v in protocol.items() if k not in ("seed", "study_id")})
            if common is not None and settings != common:
                raise ValueError("Incompatible training protocols")
            common = settings
            specs[seed, arm] = spec
            report.update(llm_model_name=config.llm_model_name, llm_revision=config.llm_revision,
                          teacher_sha256=teacher, tokenizer=protocol.get("tokenizer", dict(
                              name=config.llm_model_name, revision=config.llm_revision)))
            report.setdefault("connectors", {})[arm] = config.connector_type
    for seed in args.seeds:
        for arm in args.arms:
            spec = specs[seed, arm]
            key = f"{seed}-{arm}"
            report["checkpoints"][key] = digest(spec[1])
            model, processor = restore(spec, device)
            metadata = {}
            if diagnostic:
                metadata = dict(training_k=budget.TRAINING_K, inference_k=args.inference_k,
                                seed=seed, arm=arm, update=args.update)
            totals = defaultdict(list)
            sizes = defaultdict(list)
            rows_path = args.output/f"{key}.jsonl"
            with rows_path.open("x") as stream, amp_autocast(device):
                for n, row in enumerate(rows):
                    image = pixels(args.data_dir, row)[None].to(device)
                    groups = [[i] for i in range(len(row["expressions"]))] if args.full else row["pairs"]
                    per_image = defaultdict(list)
                    for j, indices in enumerate(groups):
                        refs = [row["expressions"][i] for i in indices]
                        for ref, name, record in evaluate(model, processor, image, row, refs,
                                                          parity=n == j == 0, inference_k=args.inference_k,
                                                          track_thinking=args.split == "engineering"):
                            if name == "matched":
                                left, top, right, bottom = ref["box"]
                                area = (right-left)*(bottom-top)
                                size = "small" if area < 32**2 else "medium" if area < 96**2 else "large"
                                sizes[size].append(record["correct"])
                            for metric, value in record.items():
                                per_image[name, metric].append(value)
                            stream.write(json.dumps(dict(image_id=row["image_id"], sent_id=ref["sent_id"],
                                                         indices=indices, condition=name, **metadata, **record),
                                                    allow_nan=False)+"\n")
                        stream.flush()
                    for label, values in per_image.items():
                        if diagnostic:
                            totals[label].append(budget.mean_defined(values))
                        else:
                            totals[label].extend(values if args.full else [np.mean(values)])
            if diagnostic:
                budget.summarize(report, key, totals, digest(rows_path))
            else:
                report["means"][key] = {f"{k}/{m}": float(np.mean(v)) for (k, m), v in totals.items()}
            report.setdefault("matched_by_size", {})[key] = {
                size: dict(expressions=len(v), accuracy=float(np.mean(v))) for size, v in sizes.items()}
            for (condition, metric), values in totals.items():
                if metric == "correct":
                    scores[seed, arm, condition] = np.array(values, dtype=float)
            del model, processor
            gc.collect()
    if not diagnostic and not args.full and args.split != "engineering":
        # Keep the prespecified MLP decision independent of the secondary gated family.
        for connector, pair in CONNECTORS.items():
            if set(pair) <= set(args.arms):
                key = "contrasts" if connector == "mlp" else "gated_contrasts"
                report[key] = contrasts(scores, connector)
                report["bootstrap"] = dict(draws=20000, seed=42, family=4, unit="image",
                                           adjustment="per connector")
    if "contrasts" in report and "X" in args.arms:
        report["controls"] = {}
        for seed in args.seeds:
            donor = scores[seed, "X", "matched"] - scores[seed, "X", "swapped"]
            matched = scores[seed, "C", "matched"] - scores[seed, "C", "swapped"]
            sorted_effect = scores[seed, "C", "matched_raster"] - scores[seed, "C", "swapped_raster"]
            report["controls"][str(seed)] = dict(
                donor_swap_pp=100*float(donor.mean()),
                C_minus_X_swap_pp=100*float((matched-donor).mean()),
                C_raster_swap_pp=100*float(sorted_effect.mean()))
        if set(args.seeds) == {42, 43} and args.split == "development":
            passed = all(c["adjusted_pp"][0] > 0 for c in report["contrasts"].values())
            report["status"] = "review controls before validation" if passed else "hold"
    # A legacy shard merger cannot validate budget identity.
    filename = "budget_report.json" if diagnostic else "report.json"
    (args.output/filename).write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
