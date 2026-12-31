"""Frozen RefCOCO gated diagnostic. Only engineering and development are eligible.

All comparisons use the recipient's coordinates and free greedy Acc@0.5. The
true-minus-paired-box teacher-forced log likelihood is secondary. Wrong images
change the entire visual source, including the prefix, at *recipient-selected*
ordered sites. This tests the content available at those positions, not complete
removal of information about the recipient. Swapping sites also changes order.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
import gc
import json
import math
from pathlib import Path

import numpy as np
import torch

from device_utils import amp_autocast, resolve_device
from textaware.evaluate import checkpoint_spec, require_full_evaluation_reader, restore
from textaware.evaluate_refcoco import decode, raster, score
from textaware.flamingo import pathway_switch
from textaware.offline import check_sites
from textaware.refcoco import SIZE, Frame, digest, iou, load_manifest, pixels, prompt

# Media source, attention enabled, feed-forward enabled. Only text_only
# regenerates the prompt without the marker (the historical #68 baseline).
CONDITIONS = {
    "matched": ("own", True, True),
    "attention_only": ("own", True, False),
    "feedforward_only": ("own", False, True),
    "identity": ("own", False, False),
    "wrong_image": ("wrong", True, True),
    "swapped": ("other", True, True),
    "no_media": ("none", True, True),
    "text_only": ("none", True, True),
    "sham": ("sham", True, True),
    "swapped_attention_only": ("other", True, False),
    "swapped_feedforward_only": ("other", False, True),
    "swapped_identity": ("other", False, False),
    "wrong_image_attention_only": ("wrong", True, False),
    "wrong_image_feedforward_only": ("wrong", False, True),
    "wrong_image_identity": ("wrong", False, False),
}
NATIVE = {
    "matched": ("own", True, True),
    "swapped": ("other", True, True),
    "matched_raster": ("own_raster", True, True),
    "swapped_raster": ("other_raster", True, True),
    "text_only": ("none", True, True),
}
BUDGETS = (16, 32, 72)
METRICS = ("correct", "valid", "iou", "at_limit", "bad_syntax", "bad_extent", "outside_image", "margin_nats")


def donor_plan(rows):
    """Match on letterbox shape, break ties by digest. Never inspect targets or predictions.

    Adjacent pairs exchange images. If odd, the final three rotate. The returned
    group indices bind recipients and donors together during uncertainty estimation.
    """
    n = len(rows)
    if n < 2 or any(len({r[k] for r in rows}) != n for k in ("image_id", "sha256")):
        raise ValueError("Need at least two distinct paired photos without duplicates")
    order = sorted(range(n), key=lambda i: (rows[i]["size"][0] / rows[i]["size"][1], rows[i]["sha256"]))
    donors = np.empty(n, dtype=np.int64)
    group = np.empty(n, dtype=np.int64)
    for j in range(n // 2):
        idx = order[2*j:None if j == n//2 - 1 else 2*j+2]
        donors[idx] = idx[1:] + idx[:1]
        group[idx] = j
    return donors, group


@contextmanager
def physical_budget(model, budget):
    """Use fresh per-map NMS quotas for native forwards, including parity and prefill.

    Replay also passes K explicitly. The training config and weights remain unchanged.
    """
    if type(budget) is not int or budget not in BUDGETS or model.training:
        raise ValueError("Expected frozen evaluation at K16, K32 or K72")
    resampler = model.resampler
    previous = resampler.num_media_tokens
    try:
        resampler.num_media_tokens = budget
        yield
    finally:
        resampler.num_media_tokens = previous


def _select(model, image, inputs, budget=72, *, audit=False):
    pooled = None
    if model.config.selection_mode == "question_aware":
        pooled = model._pool_questions(inputs["input_ids"], inputs["question_mask"], inputs["attention_mask"],
                                       None, torch.ones(1, device=image.device))
    prefix, maps, _, _ = model.resampler.selection_maps(image, model.vision_encoder, pooled)
    if not torch.isfinite(maps).all().item():
        raise ValueError("Nonfinite selector maps")
    if audit:
        from textaware.refcoco_budget import select
        ids = select(model.resampler, maps, budget)
    else:
        ids = model.resampler.select(maps, budget)
    if ids.shape != (1, budget):
        raise ValueError("Wrong physical selection width")
    check_sites(ids[0].tolist(), budget)
    return prefix, ids


@torch.inference_mode()
def evaluate_pair(model, processor, image, row, refs, *, wrong_image, budget=72, parity=False):
    """Return two recipients' (#68 reference, condition, metrics) triples in memory.

    Only aggregate metrics may be exported. The caller binds distinct image
    identities. The sham goes through the same prefix and site replay as a donor.
    """
    if model.config.connector_type != "gated":
        raise ValueError("Expected a gated checkpoint")
    with physical_budget(model, budget):
        return _evaluate(model, processor, image, row, refs, wrong_image, budget, parity, CONDITIONS)


@torch.inference_mode()
def evaluate_native_pair(model, processor, image, row, refs, *, wrong_image=None, budget=72, parity=False):
    """Native matched, swapped, their raster controls and text-only at a physical K."""
    with physical_budget(model, budget):
        return _evaluate(model, processor, image, row, refs, None, budget, parity, NATIVE)


def prepare_pair(model, processor, image, row, refs, wrong_image, budget, parity, conditions, *, audit=False):
    """Private replay inputs shared by the reference and fixed-width decoders."""
    if model.training or conditions is CONDITIONS and model.config.connector_type != "gated":
        raise ValueError("Expected a frozen checkpoint compatible with the requested conditions")
    mode = model.config.selection_mode
    gated = conditions is CONDITIONS
    if mode not in ("image_only", "question_aware"):
        raise ValueError("Unexpected selector mode")
    if (len(refs) != 2 or refs[0]["text"].casefold() == refs[1]["text"].casefold()
            or iou(refs[0]["box"], refs[1]["box"]) >= 0.5):
        raise ValueError("Expected an eligible RefCOCO expression pair")
    if image.shape != (1, 3, SIZE, SIZE) or not image.is_floating_point() or not torch.isfinite(image).all().item():
        raise ValueError("Invalid recipient image")
    if gated and (wrong_image is None or image.shape != wrong_image.shape or image.device != wrong_image.device
                  or image.dtype != wrong_image.dtype or not torch.isfinite(wrong_image).all().item()
                  or torch.equal(image, wrong_image)):
        raise ValueError("Expected two distinct aligned image tensors")
    frame = Frame(*row["size"])
    resampler, encoder = model.resampler, model.vision_encoder
    prompts = [prompt(processor, r["text"], visual=True) for r in refs]
    inputs = [{k: v[None].to(image.device) for k, v in cpu.items()} for cpu in prompts]
    if audit:
        if (model.config.softwhere_topk_patches != 72 or model.num_media_tokens != budget
                or resampler.grid != 37 or resampler.distance != 2):
            raise ValueError("Expected a K72 checkpoint and fresh D2 selections on a 37x37 grid")
        from textaware.refcoco_budget import extract
    selections = [_select(model, image, item, budget, audit=audit) for item in inputs]
    if not torch.equal(selections[0][0], selections[1][0]):
        raise ValueError("Recipient prefix changed between questions")
    if mode == "image_only" and not torch.equal(selections[0][1], selections[1][1]):
        raise ValueError("Image-only selection changed between questions")

    def prefix_for(source):
        # Mirror SparseResampler.selection_maps, without computing any donor sites.
        with torch.autocast(source.device.type, enabled=False):
            return encoder.selector(source.float(), fp32_resize=True)["prefix_tokens"]

    if gated:
        wrong_prefix = prefix_for(wrong_image)
        sham_prefix = prefix_for(image)
        if not torch.equal(sham_prefix, selections[0][0]):
            raise ValueError("Sham prefix mismatch")
    results = []
    for i, ref in enumerate(refs):
        item = inputs[i]
        prefix, ids = selections[i]
        other_ids = selections[1-i][1]
        if audit:
            own = extract(model, image, prefix, ids)
            other = extract(model, image, prefix, other_ids)
        else:
            own = resampler.extract_sites(image, encoder, prefix, ids)
            other = resampler.extract_sites(image, encoder, prefix, other_ids)
        media = dict(own=own, none=None, other=other)
        if gated:
            media["wrong"] = resampler.extract_sites(wrong_image, encoder, wrong_prefix, ids)
            media["sham"] = resampler.extract_sites(image, encoder, sham_prefix, ids.clone())
        else:
            media.update(own_raster=raster(own, ids), other_raster=raster(other, other_ids))
        if own.shape != (1, budget, model.config.llm_hidden_size) or not all(
            t.shape == own.shape and torch.isfinite(t).all().item() for t in media.values() if t is not None
        ):
            raise ValueError("Invalid extracted visual tokens")
        if gated and not torch.equal(own, media["sham"]):
            raise ValueError("Sham changed recipient embeddings")
        if parity:
            native = model(**item, pixel_values=image, use_cache=False)
            replay = model(**item, visual_tokens=own, use_cache=False)
            torch.testing.assert_close(native.patch_indices, ids)
            torch.testing.assert_close(native.image_hidden_states, own)
            torch.testing.assert_close(native.logits[:, -1], replay.logits[:, -1])
            del native, replay
        results.append(dict(ref=ref, frame=frame, target=frame.encode(ref["box"]),
                            foil=frame.encode(refs[1-i]["box"]), same=torch.equal(ids, other_ids),
                            item=item, cpu=prompts[i], text=prompt(processor, ref["text"], visual=False),
                            media=media))
        if audit:
            results[-1]["sites"] = ids[0].tolist()
    return results


def _evaluate(model, processor, image, row, refs, wrong_image, budget, parity, conditions):
    tok = processor.tokenizer
    gated = conditions is CONDITIONS
    results = []
    for entry in prepare_pair(model, processor, image, row, refs, wrong_image, budget, parity, conditions):
        ref, frame, media = entry["ref"], entry["frame"], entry["media"]
        measured = {}
        for name, (source, attn, ff) in conditions.items():
            recipient = entry["item"]
            if name == "text_only":
                recipient = {k: v[None].to(image.device) for k, v in entry["text"].items()}
            visual = media[source]
            switch = pathway_switch(model, attention=attn, feedforward=ff) if gated else nullcontext()
            with switch:
                result = decode(model, tok, recipient, visual, frame, ref["box"])
                true = score(model, tok, recipient, visual, entry["target"])
                foil = score(model, tok, recipient, visual, entry["foil"])
                result["margin_nats"] = true - foil
            if not all(math.isfinite(v) for v in result.values()):
                raise ValueError("Nonfinite evaluation outcome")
            measured[name] = result
            results.append((ref, name, result))
        for left, right in invariants(conditions, entry["same"]):
            if measured[left] != measured[right]:
                raise ValueError(f"Pathway control mismatch: {left} vs {right}")
    return results


def invariants(names, same_sites):
    """All zero-attention cells must be independent of the source, per recipient."""
    if same_sites:
        yield "matched", "swapped"
        if "matched_raster" in names:
            yield "matched_raster", "swapped_raster"
        if "attention_only" in names:
            yield "attention_only", "swapped_attention_only"
    if "sham" in names:
        yield "matched", "sham"
        for role in ("identity", "feedforward_only"):
            for source in ("swapped", "wrong_image"):
                yield role, f"{source}_{role}"


def _image_means(model, processor, image, row, wrong_image, parity, budget=72):
    totals = np.zeros((len(CONDITIONS), len(METRICS)))
    seen = set()
    expressions = row["expressions"]
    for j, pair in enumerate(row["pairs"]):
        if (len(pair) != 2 or pair[0] == pair[1]
                or any(type(i) is not int or i in seen or not 0 <= i < len(expressions) for i in pair)):
            raise ValueError("Invalid or repeated expression index")
        seen.update(pair)
        refs = [expressions[i] for i in pair]
        records = evaluate_pair(model, processor, image, row, refs, wrong_image=wrong_image, budget=budget,
                                parity=parity and j == 0)
        expected = [(ref, name) for ref in refs for name in CONDITIONS]
        for (ref, name), (actual, label, result) in zip(expected, records, strict=True):
            if actual is not ref or label != name:
                raise ValueError("Unpaired recipient or condition")
            totals[list(CONDITIONS).index(name)] += [result[m] for m in METRICS]
    if not seen or not np.isfinite(totals).all():
        raise ValueError("Missing or invalid image outcomes")
    return totals / len(seen)


def _intervals(values, group):
    """Shared cluster bootstrap. Recompute the image denominator for odd-sized panels."""
    sizes = np.bincount(group)
    totals = np.zeros((len(sizes), values.shape[1]))
    np.add.at(totals, group, values)
    rng = np.random.Generator(np.random.PCG64(42))
    samples = np.empty((20_000, values.shape[1]))
    for start in range(0, len(samples), 200):
        idx = rng.integers(len(sizes), size=(200, len(sizes)))
        idx += len(sizes) * np.arange(200)[:, None]
        weights = np.bincount(idx.ravel(), minlength=200*len(sizes)).reshape(200, -1)
        samples[start:start+200] = (weights @ totals) / (weights @ sizes)[:, None]
    return np.quantile(samples, [.025, .975], axis=0).T


def summarize(scores, groups):
    """Aggregate equal-weight image means. Effects are paired within each training seed."""
    means, effects, correct = {}, {}, {}
    for key, values in scores.items():
        if values.shape != (len(groups), len(CONDITIONS), len(METRICS)) or not np.isfinite(values).all():
            raise ValueError("Incomplete condition matrix")
        means[key] = {name: dict(zip(METRICS, outcome.tolist(), strict=True))
                      for name, outcome in zip(CONDITIONS, values.mean(axis=0), strict=True)}
        acc = dict(zip(CONDITIONS, values[:, :, 0].T, strict=True))
        correct[key] = acc
        for label in CONDITIONS:
            if label != "matched":
                effects[f"{key}/matched-{label}"] = acc["matched"] - acc[label]
        for left, right in (("feedforward_only", "identity"), ("attention_only", "identity"),
                            ("no_media", "text_only"), ("feedforward_only", "no_media")):
            effects[f"{key}/{left}-{right}"] = acc[left] - acc[right]
        effects[f"{key}/residual_interaction"] = (
            acc["matched"] - acc["feedforward_only"] - acc["attention_only"] + acc["identity"]
        )
        for source in ("swapped", "wrong_image"):
            attention = acc[source+"_attention_only"]
            ff = acc[source+"_feedforward_only"]
            identity = acc[source+"_identity"]
            for role in ("attention_only", "feedforward_only", "identity"):
                effects[f"{key}/{role}-{source}_{role}"] = acc[role] - acc[source+"_"+role]
            effects[f"{key}/{source}_residual_interaction"] = acc[source] - ff - attention + identity
            effects[f"{key}/matched-{source}/ff_interaction"] = (
                acc["matched"] - acc[source] - acc["attention_only"] + attention
            )
    for seed in (42, 43):
        if {f"{seed}-B", f"{seed}-D"} <= set(scores):
            d, b = correct[f"{seed}-D"], correct[f"{seed}-B"]
            for label in CONDITIONS:
                effects[f"{seed}/D-B/{label}"] = d[label] - b[label]
            for label in ("wrong_image", "swapped", "feedforward_only", "attention_only", "no_media"):
                effects[f"{seed}/D-B/matched-{label}"] = (d["matched"]-d[label]) - (b["matched"]-b[label])
    matrix = 100 * np.column_stack(list(effects.values()))
    intervals = _intervals(matrix, groups) if len(np.unique(groups)) > 1 else [None] * len(effects)
    contrasts = {k: dict(delta_pp=float(column.mean()), ci95_pp=None if ci is None else ci.tolist())
                 for k, column, ci in zip(effects, matrix.T, intervals, strict=True)}
    return dict(means=means, contrasts=contrasts)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data-dir", "pilot", "lookwhere-checkpoint", "output"):
        p.add_argument("--"+name, required=True, type=Path)
    p.add_argument("--split", choices=("development", "engineering"), default="development")
    p.add_argument("--limit", type=int, help="Engineering photos only, at least two")
    p.add_argument("--update", type=int, required=True)
    p.add_argument("--budget", type=int, choices=BUDGETS, default=72)
    p.add_argument("--arms", choices=("B", "D"), nargs="+", default=["B", "D"])
    p.add_argument("--seeds", type=int, choices=(42, 43), nargs="+", default=[42, 43])
    p.add_argument("--device")
    p.add_argument("--cache-dir")
    args = p.parse_args(argv)
    if args.limit is not None and (args.split != "engineering" or args.limit < 2):
        p.error("Limit requires engineering and at least two images")
    if args.update < 1 or len(set(args.seeds)) != len(args.seeds) or len(set(args.arms)) != len(args.arms):
        p.error("Expected a positive update and distinct seeds and arms")
    if args.output.exists():
        p.error("Output must be a new directory")
    audit = digest(args.data_dir/"audit.json")
    rows = [r for r in load_manifest(args.data_dir, args.split) if r["pairs"]][:args.limit]
    if any(r["split"] != args.split for r in rows):
        raise ValueError("Unexpected split in paired manifest")
    donors, groups = donor_plan(rows)
    teacher = digest(args.lookwhere_checkpoint)
    specs, checkpoints, common = {}, {}, None
    for seed in args.seeds:
        for arm in args.arms:
            spec = checkpoint_spec(args, seed, arm, teacher, update=args.update)
            protocol = spec[-1]
            require_full_evaluation_reader(protocol)
            if (protocol.get("dataset") != "refcoco" or protocol["manifest"] != audit
                    or protocol["engineering"] != (args.split == "engineering")):
                raise ValueError("RefCOCO training audit or split mismatch")
            settings = {k: v for k, v in protocol.items() if k not in ("seed", "study_id")}
            if common is not None and settings != common:
                raise ValueError("Incompatible training protocols")
            common = settings
            key = f"{seed}-{arm}"
            specs[key] = spec
            checkpoints[key] = digest(spec[1])
    device = resolve_device(args.device)
    scores = {}
    for key, spec in specs.items():
        model, processor = restore(spec, device)
        image_means = []
        with torch.inference_mode(), amp_autocast(device):
            for n, row in enumerate(rows):
                image = pixels(args.data_dir, row)[None].to(device)
                wrong = pixels(args.data_dir, rows[donors[n]])[None].to(device)
                image_means.append(_image_means(model, processor, image, row, wrong, parity=n == 0, budget=args.budget))
        scores[key] = np.stack(image_means)
        del model, processor
        gc.collect()
    pairs = sum(len(r["pairs"]) for r in rows)
    report = dict(status="diagnostic", split=args.split, images=len(rows), pairs=pairs, recipients=2*pairs,
                  budget=args.budget, update=args.update, checkpoints=checkpoints, audit=audit, teacher=teacher,
                  primary="free_acc_at_iou_0.5", donor="adjacent_aspect_sha256_v1",
                  bootstrap=dict(unit="donor_group", groups=int(groups.max()+1), seed=42,
                                 draws=20_000 if groups.max() else 0, adjustment="nominal"),
                  **summarize(scores, groups))
    payload = json.dumps(report, indent=2, allow_nan=False)
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output/"report.json").open("x") as stream:
        stream.write(payload+"\n")
    print(payload)


if __name__ == "__main__":
    main()
