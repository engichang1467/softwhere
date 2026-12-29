"""Isolated PR72 matched K72 generation captures on one four-chip host.

All ranks call profile once, outside scoring and any other owner loop. Supply
the same original 64-pair _prepare batch per rank in both jobs. The caller
binds the split, batch and checkpoint digest and owns the process group.
Compare capture.json's input_sha256 across jobs before comparing traces.
Check launcher exit and stderr for event loss separately. Keep traces private.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import re
from types import SimpleNamespace

import torch

from textaware import batched_refcoco as fixed


_ROWS, _WIDTH, _K = 128, 128, 72
_WARM, _ACTIVE = 3, 5


def _registration(model, entries, decoder):
    pilot = model.pilot
    arm, seed = pilot["arm"], pilot["seed"]
    if (decoder not in ("scalar", "fixed") or len(entries) != _ROWS
            or fixed.LIMIT != 24 or model.training or model.language_model.training
            or model.num_media_tokens != _K or model.config.softwhere_topk_patches != _K
            or model.config.selection_mode != "question_aware"
            or arm not in ("C", "D") or model.config.connector_type != {"C": "mlp", "D": "gated"}[arm]
            or type(seed) is not int or seed not in (42, 43)
            or not re.fullmatch("[0-9a-f]{64}", pilot["selector_sha256"])):
        raise ValueError("Expected a frozen C/D K72 pilot and one full matched decoder batch")
    return dict(arm=arm, seed=seed, selector_sha256=pilot["selector_sha256"],
                phase="decode", condition="matched", decoder=decoder, budget=_K,
                world_size=4, warmup=_WARM, active=_ACTIVE, max_new_tokens=fixed.LIMIT,
                recipients_per_step=1 if decoder == "scalar" else _ROWS,
                prompt_width=None if decoder == "scalar" else _WIDTH)


def _stage(model, processor, entries, decoder):
    """Prepare once. Hash all original companions, even for the scalar run."""
    table = model.get_input_embeddings().weight
    prompts = [entry["cpu"] for entry in entries]
    media = [entry["media"]["own"] for entry in entries]
    if any(m.shape != (1, _K, table.size(1)) or m.device != table.device
           or not m.is_floating_point() or m.dtype != media[0].dtype for m in media):
        raise ValueError("Invalid matched K72 media")
    visual = torch.cat(media)
    if not torch.isfinite(visual).all().item():
        raise ValueError("Nonfinite matched media")
    digest = hashlib.sha256(str((visual.dtype, tuple(visual.shape))).encode())
    digest.update(visual.detach().cpu().contiguous().view(torch.uint8).numpy())
    for item in prompts:
        if set(item) != {"input_ids", "attention_mask", "question_mask"}:
            raise ValueError("Expected prompt only")
        ids, mask, question = (item[k] for k in ("input_ids", "attention_mask", "question_mask"))
        if (any(x.device.type != "cpu" or x.shape != ids.shape for x in (ids, mask, question))
                or ids.ndim != 1 or not 0 < len(ids) <= _WIDTH or ids.dtype != torch.long
                or mask.dtype != torch.long or not mask.eq(1).all()
                or question.dtype != torch.bool or not question.any()
                or (ids < 0).any() or (ids >= len(table)).any()
                or ids.eq(model.image_token_id).sum() != 1):
            raise ValueError("Invalid unpadded matched prompt")
        digest.update(bytes([len(ids)]))
        for tensor in (ids, mask, question):
            digest.update(tensor.contiguous().numpy())

    if decoder == "scalar":
        inputs = {k: v[None].to(table.device) for k, v in prompts[0].items()}
        first = visual[:1]

        def step():
            return model.generate(**inputs, visual_tokens=first, max_new_tokens=fixed.LIMIT,
                                  do_sample=False, use_cache=False), None
    else:
        # Production packing runs once outside all markers. Discard answer tensors.
        ids, live, _, _, blocked, _ = fixed._pack(
            model, processor.tokenizer, prompts, visual, [e["target"] for e in entries],
            [e["foil"] for e in entries], _WIDTH)

        def step():
            # Match decode_and_margin through free generation only. Recreate
            # the prefix and empty KV cache on every iteration, including warmup.
            model._media_state = None
            fixed.clear_layer_conditioning(model.language_model)
            try:
                return fixed._greedy(model, fixed._prefix(model, ids, live, visual), blocked)
            finally:
                fixed.clear_layer_conditioning(model.language_model)
                model._media_state = None

    return step, digest.hexdigest()


def _validate(model, prompt, results, decoder, expected=None):
    """Check all eight repetitions after stopping the profiler. Export no IDs."""
    vocab = model.get_input_embeddings().weight.size(0)
    stops, suppressed = fixed._generation(model, vocab)
    baseline = None
    for ids, finite in results:
        if ids.dtype != torch.long or ids.ndim != 2:
            raise ValueError("Invalid generation tensor")
        ids = ids.cpu()
        if decoder == "scalar":
            start = len(prompt)
            if (ids.size(0) != 1 or not start < ids.size(1) <= start + fixed.LIMIT
                    or not torch.equal(ids[0, :start], prompt)
                    or ids.size(1) < start + fixed.LIMIT and int(ids[0, -1]) not in stops
                    or any(int(t) in stops for t in ids[0, start:-1])):
                raise ValueError("Invalid scalar prefix or stop")
            ids = ids[:, start:]
        elif ids.shape != (_ROWS, fixed.LIMIT) or not finite.item():
            raise ValueError("Invalid fixed generation or nonfinite logits")
        if ((ids < 0).any() or (ids >= vocab).any()
                or any(ids.eq(token).any() for token in suppressed)):
            raise ValueError("Invalid generated token")
        if baseline is not None and not torch.equal(ids, baseline):
            raise ValueError("Unstable repeated generation")
        baseline = ids
    if expected is not None:
        if baseline is None or len(baseline) != len(expected):
            raise ValueError("Incomplete replay comparison")
        for sequence, tokens in zip(baseline.tolist(), expected, strict=True):
            end = next((i for i, tok in enumerate(sequence, 1) if tok in stops), len(sequence))
            if sequence[:end] != tokens:
                raise ValueError("Profile output differs from the sealed replay")


@torch.inference_mode()
def _capture(model, processor, entries, decoder, folder, ctx, driver, label, expected, host_level,
             annotations_only):
    step, digest = _stage(model, processor, entries, decoder)
    results = []

    def generate():
        with driver.amp_autocast(ctx.device):
            results.append(step())

    for _ in range(_WARM):
        generate()
        driver.synchronize(ctx.device)
    name = f"{label}_r{ctx.rank}"
    with driver.XProfCapture(ctx.device, name, _WARM + _ACTIVE, enabled=True,
                             start_step=_WARM, active_steps=_ACTIVE, profile_dir=folder,
                             tpu_host_tracer_level=host_level, tpu_annotations_only=annotations_only) as trace:
        for i in range(_WARM, _WARM + _ACTIVE):
            with trace.step_context(i, label=name):
                generate()
    driver.synchronize(ctx.device)
    _validate(model, entries[0]["cpu"]["input_ids"], results, decoder, expected)
    driver._write(folder / "input.json", dict(rank=ctx.rank, sha256=digest))


def profile(model, processor, entries, *, decoder, output, ctx, driver, expected=None, host_level=2,
            annotations_only=False):
    """Return the verified capture on rank zero and None on peers. Never resume."""
    if not ctx.enabled or ctx.backend != "tpu_dist" or ctx.device.type != "tpu":
        raise ValueError("Expected a distributed TPU capture")
    with driver._together(ctx.device, "decoder profile setup"):
        if (ctx.world_size != 4 or not 0 <= ctx.rank < 4 or ctx.local_rank != ctx.rank
                or not isinstance(output, Path) or output.name in ("", "..")
                or output.exists() or output.is_symlink()):
            raise ValueError("Expected four local ranks and a fresh dedicated profile path")
        reg = _registration(model, entries, decoder)
        if annotations_only:
            reg["annotations_only"] = True
        identity = [reg, str(output.resolve()), host_level]
        driver.synchronize(ctx.device)
    driver._consensus(identity, ctx)
    label = f"textaware_{reg['arm']}"
    key = driver.fingerprint(reg)
    receipt = None
    with driver._workspace(SimpleNamespace(output=output, resume=False), ctx, reg) as turns:
        # Host handoffs keep other TPU ranks and collectives out of the trace.
        for rank in range(4):
            with driver.owner_turn(turns, rank, ctx.rank, key, timeout=86400) as owner:
                if owner:
                    _capture(model, processor, entries, decoder, output / f"rank-{rank}", ctx, driver,
                             label, expected, host_level, annotations_only)
        with driver._together(ctx.device, "decoder profile readback"):
            if ctx.is_main:
                if driver._read(output / "registration.json") != reg:
                    raise ValueError("Changed decoder profile registration")
                inputs = [driver._read(output / f"rank-{r}" / "input.json") for r in range(4)]
                if any(x["rank"] != r or not re.fullmatch("[0-9a-f]{64}", x["sha256"])
                       for r, x in enumerate(inputs)):
                    raise ValueError("Invalid rank input receipt")
                info = dict(reg, registration_sha256=key, input_sha256=driver.fingerprint(inputs))
                receipt = driver._seal(output, info, label)
    return receipt
