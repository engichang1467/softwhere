"""Opt-in frozen RefCOCO preparation for one batched decoder call.

Pass the unpadded cases from distributed_refcoco._cases inside _run_batch's
physical budget, inference and autocast contexts. Inputs are read-only. The sparse
cache dies with the call. The independent sham and both selections still run.
"""

from collections import OrderedDict
from functools import lru_cache

import torch

from textaware import refcoco_budget
from textaware.evaluate_refcoco import raster
from textaware.offline import check_sites
from textaware.refcoco import SIZE, Frame, iou, prompt


def resident_reader(read, device):
    """Wrap the driver's immutable CPU reader once per rank and score pass.

    Only host-verified images reach this layer. _cases adds the singleton
    dimension, and its same-device .to() becomes a no-op. Do not share the
    reader across panels, restores, resumed runs or standalone profiles.
    """
    @lru_cache(maxsize=8)
    def load(index):
        image = read(index)
        if (image.shape != (3, SIZE, SIZE) or image.device.type != "cpu"
                or image.dtype != torch.float32 or not torch.isfinite(image).all()):
            raise ValueError("Invalid host image")
        return image.to(device)

    return load


def _verify(entries, reference):
    """Check the full uncached parity case before allowing downstream decoding."""
    for got, want in zip(entries, reference, strict=True):
        if got.keys() != want.keys():
            raise ValueError("Unexpected reference fields")
        for key, value in got.items():
            if key not in ("media", "item", "cpu", "text"):
                if value != want[key]:
                    raise ValueError("Reference recipient or selection changed")
                continue
            if value.keys() != want[key].keys():
                raise ValueError("Missing reference condition")
            for name, tensor in value.items():
                target = want[key][name]
                if tensor is target:
                    continue
                if (tensor is None or target is None or tensor.dtype != target.dtype
                        or tensor.device != target.device or not torch.equal(tensor, target)):
                    raise ValueError("Uncached replay differs from reused inputs")


def prepare_batch(model, processor, cases, *, gated, audit=False, reference=None):
    """Return the same private entry list as concatenated prepare_pair calls.

    gated selects the pathway study (including donor/sham), not the connector
    of a native replay. reference(case) must run the original prepare_pair
    with the same audit setting whenever case["parity"] is true.
    """
    if (not torch.is_inference_mode_enabled() or model.training or not cases
            or (gated and model.config.connector_type != "gated")):
        raise ValueError("Expected a nonempty frozen inference batch with a compatible connector")
    k = cases[0]["budget"]
    enc, res = model.vision_encoder, model.resampler
    mode = model.config.selection_mode
    if (mode not in ("image_only", "question_aware") or k not in refcoco_budget.BUDGETS
            or model.config.softwhere_topk_patches != 72 or model.num_media_tokens != k
            or res.grid != 37 or res.distance != 2
            or any(type(c["budget"]) is not int or c["budget"] != k for c in cases)):
        raise ValueError("Expected a single active K16/K32/K72 budget on a K72 D2 checkpoint")
    if reference is None and any(c["parity"] for c in cases):
        raise ValueError("Parity requires independent uncached preparation")

    # Keep sources alive in cases. Key by object identity, role and ORDERED
    # sites, never by a buffer address, question, set or recipient position.
    cache = OrderedDict()
    checks = []

    def project(source, prefix, ids, ordered, donor=False):
        key = (id(source), donor, tuple(ordered))
        if key in cache:
            previous, value = cache[key]
            checks.append((previous == prefix).all())
            cache.move_to_end(key)
            return value
        if audit and not donor:
            media = refcoco_budget.extract(model, source, prefix, ids)
        else:
            media = res.extract_sites(source, enc, prefix, ids)
        validate(media)
        value = media, None if gated else raster(media, ids)
        cache[key] = prefix, value
        if len(cache) > 8:
            cache.popitem(last=False)
        return value

    def validate(media):
        if media.shape != (1, k, model.config.llm_hidden_size) or not media.is_floating_point():
            raise ValueError("Invalid projected media")
        checks.append(torch.isfinite(media).all())

    def prefix_for(source):
        with torch.autocast(source.device.type, enabled=False):
            return enc.selector(source.float(), fp32_resize=True)["prefix_tokens"]

    entries = []
    for case in cases:
        image, refs = case["image"], case["refs"]
        if (len(refs) != 2 or refs[0]["text"].casefold() == refs[1]["text"].casefold()
                or iou(refs[0]["box"], refs[1]["box"]) >= 0.5):
            raise ValueError("Invalid RefCOCO pair")
        if image.shape != (1, 3, SIZE, SIZE) or not image.is_floating_point():
            raise ValueError("Invalid recipient image")
        checks.append(torch.isfinite(image).all())
        if gated:
            wrong = case["wrong_image"]
            if (wrong is None or wrong.device != image.device or wrong.shape != image.shape
                    or wrong.dtype != image.dtype):
                raise ValueError("Invalid donor")
            checks.extend((torch.isfinite(wrong).all(), (image != wrong).any()))

        frame = Frame(*case["row"]["size"])
        prompts = [prompt(processor, r["text"], visual=True) for r in refs]
        inputs = [{key: t[None].to(image.device) for key, t in p.items()} for p in prompts]
        selections = []
        for item in inputs:
            pooled = None
            if mode == "question_aware":
                pooled = model._pool_questions(item["input_ids"], item["question_mask"], item["attention_mask"],
                                               None, torch.ones(1, device=image.device))
            prefix, maps, _, _ = res.selection_maps(image, enc, pooled)
            if audit:
                ids = refcoco_budget.select(res, maps, k)
            else:
                checks.append(torch.isfinite(maps).all())
                ids = res.select(maps, k)
            if ids.shape != (1, k) or ids.dtype != torch.long:
                raise ValueError("Invalid ordered selection")
            selections.append((prefix, ids))
        # One transfer for both recipients. Keep singleton NMS and extraction.
        sites = torch.cat([ids for _, ids in selections]).tolist()
        for ordered in sites:
            check_sites(ordered, k)
        same = sites[0] == sites[1]
        if mode == "image_only" and not same:
            raise ValueError("Image-only selection changed")
        checks.append((selections[0][0] == selections[1][0]).all())
        if gated:
            donor_prefix, sham_prefix = prefix_for(wrong), prefix_for(image)
            checks.append((sham_prefix == selections[0][0]).all())
        pair = []
        for i, ref in enumerate(refs):
            prefix, ids = selections[i]
            own, own_raster = project(image, prefix, ids, sites[i])
            other, other_raster = project(image, prefix, selections[1-i][1], sites[1-i])
            media = dict(own=own, none=None, other=other)
            if gated:
                media["wrong"], _ = project(wrong, donor_prefix, ids, sites[i], donor=True)
                # A copied sham would make the identity check tautological.
                sham = res.extract_sites(image, enc, sham_prefix, ids.clone())
                validate(sham)
                checks.append((sham == own).all())
                media["sham"] = sham
            else:
                media.update(own_raster=own_raster, other_raster=other_raster)
            entry = dict(ref=ref, frame=frame, target=frame.encode(ref["box"]),
                         foil=frame.encode(refs[1-i]["box"]), same=same, item=inputs[i],
                         cpu=prompts[i], text=prompt(processor, ref["text"], visual=False), media=media)
            if audit:
                entry["sites"] = sites[i]
            pair.append(entry)
        if case["parity"]:
            _verify(pair, reference(case))
        entries.extend(pair)
    # Fail before handing any input to the decoder, with one scalar sync.
    if not torch.stack(checks).all().item():
        raise ValueError("Nonfinite input, changed prefix, donor collision or failed independent sham")
    return entries
