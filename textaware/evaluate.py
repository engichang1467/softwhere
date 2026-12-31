"""Native, uncached paired evaluation of TextAware pilot checkpoints."""

import argparse
import gc
import json
import math
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from textaware.config import DEFAULT_LLM, LLM_NAMES, NEMOTRON, REFCOCO_LLMS, decoder_identity, reject_retired
from textaware.data import FlamingoProcessor
from textaware.localized import fingerprint, normalize, read_pairs
from textaware.model import TextAwareForConditionalGeneration
from textaware.paired_stats import BUDGETS, CONNECTORS, analyze
from textaware.pilot import ARMS, digest
from textaware.precision import RESTORE_MODES
from textaware.train import build_model_config, load_trainable
from device_utils import amp_autocast, get_amp_dtype, load_state_dict_cpu, resolve_device
from softwhere_experiment_utils import image_transform


def prompt_inputs(tokenizer, options, question, device, visual=True):
    content = ("<image>\n" if visual else "") + question
    text = tokenizer.apply_chat_template([{"role": "user", "content": content}],
                                         add_generation_prompt=True, tokenize=False, **options)
    start = text.index(content) + len(content) - len(question)
    tokens = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True, return_tensors="pt")
    mask = [a >= start and b <= start + len(question) and bool(text[a:b].strip())
            for a, b in tokens["offset_mapping"][0].tolist()]
    if not any(mask):
        raise ValueError("Question has no usable tokens")
    return dict(input_ids=tokens["input_ids"].to(device), attention_mask=tokens["attention_mask"].to(device),
                question_mask=torch.tensor([mask], device=device))


def predict(model, tokenizer, prompt, answer, visual):
    """Greedy exact match and teacher-forced log P(reference | fixed prompt, sites)."""
    ids = prompt["input_ids"]
    generated = model.generate(**prompt, visual_tokens=visual, use_cache=False, do_sample=False, max_new_tokens=16)
    prediction = tokenizer.decode(generated[0, ids.size(1):], skip_special_tokens=True)
    ref = tokenizer(answer, add_special_tokens=False, return_tensors="pt")["input_ids"].to(ids.device)
    if not ref.numel():
        raise ValueError("Empty reference token sequence")
    full = torch.cat((ids, ref), dim=1)
    output = model(input_ids=full, attention_mask=torch.ones_like(full), visual_tokens=visual, use_cache=False)
    # Count backwards so the K-1 extra MLP positions cannot shift the answer.
    logits = output.logits[:, -ref.size(1)-1:-1].float()
    logp = logits.log_softmax(-1).gather(-1, ref.unsqueeze(-1)).sum().item()
    if not math.isfinite(logp):
        raise ValueError("Nonfinite reference log probability")
    return dict(prediction=prediction, correct=normalize(prediction) == normalize(answer),
                reference_logp=logp, reference_tokens=ref.numel())


@torch.inference_mode()
def evaluate_pair(model, processor, pixels, questions, budgets, dense=False):
    """Reuse the recipient's crop and prompt. Only ordered site IDs cross questions."""
    device = pixels.device
    aware = model.config.selection_mode == "question_aware"
    prompts, selections = [], []
    resampler, encoder = model.resampler, model.vision_encoder
    for q in questions:
        prompt = prompt_inputs(processor.tokenizer, processor.chat_options, q["question"], device)
        prompts.append(prompt)
        pooled = None
        if aware:
            pooled = model._pool_questions(prompt["input_ids"], prompt["question_mask"],
                                           prompt["attention_mask"], None, torch.ones(1, device=device))
        prefix, maps, _, _ = resampler.selection_maps(pixels, encoder, pooled)
        selections.append((prefix, {k: resampler.select(maps, k) for k in budgets}))
    if not aware and any(not torch.equal(selections[0][1][k], selections[1][1][k]) for k in budgets):
        raise RuntimeError("Image-only selection changed with the question")

    records = []
    for i, q in enumerate(questions):
        prefix, own = selections[i]
        target = set(q["target"])

        def measure(k, condition, ids, prompt):
            visual = None
            sites = []
            if ids is not None:
                sites = ids[0].tolist()
                if len(sites) != k or len(set(sites)) != k or min(sites) < 0 or max(sites) >= 1369:
                    raise ValueError("Invalid patch indices")
                visual = resampler.extract_sites(pixels, encoder, prefix, ids)
            result = predict(model, processor.tokenizer, prompt, q["answer"], visual)
            records.append(dict(question=i, budget=k, condition=condition, sites=sites,
                                hit=bool(target.intersection(sites)), **result))

        for k in budgets:
            measure(k, "matched" if aware else "image_only", own[k], prompts[i])
            if aware:
                measure(k, "swapped", selections[1-i][1][k], prompts[i])
        text = prompt_inputs(processor.tokenizer, processor.chat_options, q["question"], device, visual=False)
        measure(0, "question_only", None, text)
        if dense:
            measure(1369, "dense", torch.arange(1369, device=device)[None], prompts[i])
    return records


def require_full_evaluation_reader(protocol):
    """Only the bounded single-image scalar runner can use engineering decoders."""
    if any(protocol.get("llm_model_name") == LLM_NAMES[alias]
           for alias in REFCOCO_LLMS if alias != DEFAULT_LLM):
        raise ValueError(
            "Engineering decoder requires the one-image, five-arm scalar RefCOCO smoke check"
        )


def checkpoint_spec(args, seed, arm, teacher_hash, *, update=None):
    folder = args.pilot / f"seed-{seed}"
    protocol = json.loads((folder / "protocol.json").read_text())
    run = folder / f"seed-{seed}-{arm}"
    settings = json.loads((run / "config.json").read_text())["args"]
    reject_retired(settings["llm"])
    reject_retired(protocol.get("llm_model_name"))
    mode, connector = ARMS[arm]
    head_hash = digest(folder / "selector.pt")
    if (protocol["seed"] != seed or protocol["teacher"] != teacher_hash or settings["seed"] != seed
            or settings["arm"] != arm or settings["head_digest"] != head_hash
            or settings["selection_mode"] != mode or settings["connector_type"] != connector
            or settings["llm"] not in REFCOCO_LLMS
            or (settings["llm"] != DEFAULT_LLM and protocol.get("dataset") != "refcoco")):
        raise ValueError("Mismatched arm, seed, teacher or shared selector")
    # Different head counts can have identical weight shapes.
    if any(settings[k] != protocol[k] for k in ("xattn_heads", "xattn_head_dim", "cross_attn_every_n_layers")
           if k in protocol):
        raise ValueError("Checkpoint cross-attention configuration changed")
    if update is not None and not 1 <= update <= protocol["max_steps"]:
        raise ValueError("Requested update outside training schedule")
    steps = (update or protocol["max_steps"]) * protocol["grad_acc_steps"]
    checkpoint = run / f"checkpoint_{steps}.pt"
    settings.update(lookwhere_checkpoint=str(args.lookwhere_checkpoint), selector_head=None, cache_dir=args.cache_dir)
    config = build_model_config(argparse.Namespace(**settings))
    identity = decoder_identity(config)
    if (any(protocol.get(k) != identity.get(k) for k in ("llm_model_name", "tokenizer", *identity))
            or (settings["llm"] == NEMOTRON and settings.get("trainable_precision") != identity["trainable_precision"])):
        raise ValueError("Mismatched model or tokenizer protocol")
    if (config.llm_revision != protocol["llm_revision"] or config.num_foveal_tokens != 4
            or config.softwhere_nms_min_dist != 2 or config.softwhere_topk_patches != 72):
        raise ValueError("Expected the pinned four-map D2 pilot trained at 72 sites")
    identity = {"arm": arm, "seed": seed, "selector_sha256": head_hash}
    return config, checkpoint, identity, steps, protocol


def restore(spec, device, *, precision="auto", donor_prompt=False):
    """Cold restore without mutating the reusable pretrained-model spec."""
    config, checkpoint, identity, steps, protocol = spec
    # Construction fills text_config; reusing it would initialize an untrained LM.
    config = deepcopy(config)
    config.dtype = get_amp_dtype(device)
    state = load_state_dict_cpu(checkpoint)
    state.pop("optimizer", None)
    if state["step"] != steps:
        raise ValueError("Incomplete pilot checkpoint")
    if protocol.get("dataset") == "refcoco":
        schedule = state["schedule"]
        expected = decoder_identity(config)
        if config.llm_model_name == LLM_NAMES[NEMOTRON]:
            expected.update({k: protocol[k] for k in (
                "seed", "batch_size", "world_size", "max_seq_len", "sites", "maps", "distance", "variant",
                "aggregation", "xattn_heads", "xattn_head_dim", "cross_attn_every_n_layers",
            )})
            expected.update(updates=protocol["max_steps"], fixed_padding=True, connector=config.connector_type,
                            selection=config.selection_mode,
                            dtype=str(get_amp_dtype(protocol["device_type"])))
        if (any(schedule.get(k) != v for k, v in expected.items())
                or any(schedule.get(k) != protocol.get(k) for k in ("llm_model_name", "tokenizer"))
                or schedule.get("dataset") != "refcoco" or schedule["audit"] != protocol["manifest"]
                or schedule["teacher"] != protocol["teacher"] or schedule["engineering"] != protocol["engineering"]
                or schedule["arm"] != identity["arm"] or schedule["head"] != identity["selector_sha256"]
                or schedule["grad_acc_steps"] != protocol["grad_acc_steps"]):
            raise ValueError("Mismatched RefCOCO checkpoint")
    # Only the X training replay consumes a separate answer-free donor prompt.
    # Ordinary inference (including X) still supplies its own selection conditions.
    if donor_prompt:
        if identity["arm"] != "X" or protocol.get("dataset") != "refcoco":
            raise ValueError("Donor prompts require RefCOCO arm X")
        from textaware.region_model import RegionModel
        model = RegionModel(config)
    else:
        model = TextAwareForConditionalGeneration(config)
    processor = FlamingoProcessor(config)
    model.setup_tokenizer(processor.tokenizer)
    model.pilot = identity
    load_trainable(model, state, precision=precision)
    return model.to(device).eval(), processor


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("pilot", "manifest", "root", "lookwhere-checkpoint", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--primary", choices=CONNECTORS, required=True)
    p.add_argument("--both", action="store_true", help="Also evaluate the secondary connector")
    p.add_argument("--seeds", type=int, nargs="+", choices=(42, 43), default=[42, 43])
    p.add_argument("--budgets", type=int, nargs="+", choices=BUDGETS, default=list(BUDGETS))
    p.add_argument("--cache-dir")
    p.add_argument("--device")
    p.add_argument("--trainable-precision", choices=RESTORE_MODES, default="auto",
                   help="Preserve saved dtypes, explicitly replay legacy casts, or promote to FP32")
    p.add_argument("--dense", action="store_true", help="Also run all 1369 sites")
    plan = p.add_mutually_exclusive_group()
    plan.add_argument("--minimum-gain", type=float, help="Development effect size in fractions")
    plan.add_argument("--development", type=Path, help="Prior development report.json for confirmation")
    args = p.parse_args(argv)
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.budgets)) != len(args.budgets) or 72 not in args.budgets:
        p.error("Use distinct seeds and budgets including 72")
    if args.minimum_gain is not None and not 0 < args.minimum_gain < 1:
        p.error("--minimum-gain must be a fraction between 0 and 1")
    device = resolve_device(args.device)
    connectors = list(CONNECTORS) if args.both else [args.primary]
    specs, evidence = {}, {}
    teacher_hash = digest(args.lookwhere_checkpoint)
    reference = None
    for seed in args.seeds:
        for connector in connectors:
            for arm in CONNECTORS[connector]:
                spec = checkpoint_spec(args, seed, arm, teacher_hash)
                require_full_evaluation_reader(spec[-1])
                specs[seed, arm] = spec
                evidence[f"{seed}/{arm}"] = digest(spec[1])
                common = {k: v for k, v in spec[-1].items() if k not in ("study_id", "seed")}
                if reference is not None and common != reference:
                    raise ValueError("Pilot protocols differ across seeds")
                reference = common
    protocol = dict(primary=args.primary, seeds=args.seeds, budgets=args.budgets,
                    training=reference, primary_budget=72, bootstrap_seed=42, draws=20_000,
                    max_new_tokens=16, family_size=8, target_recall="any selected site in target",
                    checkpoints=evidence, teacher=teacher_hash, dense=args.dense,
                    minimum_gain=args.minimum_gain, device=device.type,
                    trainable_precision=args.trainable_precision)
    dev = json.loads(args.development.read_text()) if args.development else None
    if dev is not None:
        if (dev["primary"] != args.primary or dev["protocol"]["checkpoints"] != evidence
                or dev["protocol"].get("trainable_precision", "legacy") != args.trainable_precision
                or not dev.get("required_images") or dev["split"] != "development"):
            raise ValueError("Confirmation requires a matching powered development plan")
        protocol["development"] = digest(args.development)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "registration.json").open("x") as stream:
        json.dump(protocol, stream, indent=2)

    manifest_hash = digest(args.manifest)
    rows = read_pairs(args.manifest, args.root)
    images = [row["sha256"] for row in rows]
    if dev and set(images).intersection(dev["images"]):
        raise ValueError("Development and confirmation images overlap")
    scores, controls = {}, {}
    transform = image_transform()
    for (seed, arm), spec in specs.items():
        model, processor = restore(spec, device, precision=args.trainable_precision)
        with (args.output / f"{seed}-{arm}.jsonl").open("x") as stream:
            for index, row in enumerate(rows):
                with Image.open(args.root / row["image"]) as image:
                    if fingerprint(image) != row["sha256"]:
                        raise ValueError("Evaluation image changed")
                    pixels = transform(image.convert("RGB"))[None].to(device)
                with amp_autocast(device):
                    records = evaluate_pair(model, processor, pixels, row["questions"], args.budgets, args.dense)
                stream.write(json.dumps(dict(**row, results=records)) + "\n")
                for r in records:
                    key = (seed, arm, r["budget"], r["condition"])
                    if key not in scores:
                        scores[key] = np.full((len(rows), 2, 2), np.nan)
                    scores[key][index, r["question"]] = (r["hit"], r["correct"])
        del model, processor
        gc.collect()
    for (seed, arm, k, condition), values in scores.items():
        if condition in ("question_only", "dense"):
            controls[f"{seed}/{arm}/{condition}"] = float(values[:, :, 1].mean())
    reviewed = all(row.get("reviewed") is True and row.get("fresh") is True for row in rows)
    if digest(args.manifest) != manifest_hash:
        raise ValueError("Question set changed during evaluation")
    scheduled = reference["distill_steps"] == 600 and reference["max_steps"] == 2000
    report = analyze(scores, primary=args.primary, seeds=args.seeds, connectors=connectors, budgets=args.budgets,
                     images=images, development=dev, minimum_gain=args.minimum_gain, eligible=reviewed and scheduled)
    report.update(protocol=protocol, controls=controls, reviewed_and_fresh=reviewed,
                  manifest_sha256=manifest_hash, full_schedule=scheduled)
    with (args.output / "report.json").open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(f"{report['status']} on {len(rows)} paired images. Report in {args.output / 'report.json'}")


if __name__ == "__main__":
    main()
