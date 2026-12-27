"""Opt-in #74 timing shadow. Import explicitly, never patch the frozen runner.

The tokenizer must encode a string deterministically, unpadded, on the host
with special-token insertion disabled. Cache only within this recipient.
All full-prefix language calls remain singleton and uncached. The only
deferred device results are the independently reduced FP32 likelihoods.
"""

import math

import torch

from textaware import refcoco_donor_sites as ds


def _reference(tokenizer, answer, device, vocab):
    ds._require(isinstance(answer, str) and bool(answer.strip()), "Invalid answer string")
    encoded = tokenizer(answer, add_special_tokens=False, return_tensors="pt")
    ids = encoded["input_ids"]
    ds._require(
        isinstance(ids, torch.Tensor)
        and ids.device.type == "cpu"
        and ids.dtype == torch.long
        and ids.ndim == 2
        and ids.shape[0] == 1
        and ids.shape[1] > 0,
        "Expected a nonempty singleton host tokenization",
    )
    mask = encoded.get("attention_mask")
    if mask is not None:
        ds._require(
            isinstance(mask, torch.Tensor)
            and mask.device.type == "cpu"
            and mask.shape == ids.shape
            and torch.equal(mask, torch.ones_like(mask)),
            "Padded answer",
        )
    special = set(getattr(tokenizer, "all_special_ids", ()) or ())
    ds._require(
        all(0 <= i < vocab and i not in special for i in ids[0].tolist()),
        "Invalid or special answer token",
    )
    # Keep an independent host copy even if a tokenizer reuses its buffers.
    return ids.clone().to(device)


def _score_tensor(model, inputs, visual, ref):
    # Preserve evaluate_refcoco.score's call, slice, dtype and reduction.
    ids = torch.cat((inputs["input_ids"], ref), dim=1)
    logits = model(
        input_ids=ids,
        attention_mask=torch.ones_like(ids),
        use_cache=False,
        visual_tokens=visual,
    ).logits
    logits = logits[:, -ref.size(1) - 1 : -1]
    value = logits.float().log_softmax(-1).gather(-1, ref.unsqueeze(-1)).sum()
    ds._require(value.ndim == 0 and value.dtype == torch.float32, "Invalid score tensor")
    return value.detach()


@torch.inference_mode()
def deferred_measure(model, processor, entry, *, category_box=None, previous=None, anchor=False):
    """Match donor_sites.measure, reading all likelihood scalars once per entry."""
    ds._require(not model.training and not model.language_model.training, "Evaluation only")
    try:
        tok = processor.tokenizer
        vocab = model.get_input_embeddings().weight.size(0)
        stops, blocked = ds._generation(model, vocab)
        previous = {} if previous is None else previous
        ds._require(
            not previous or set(previous) == {"matched", "swapped", "wrong_image"},
            "Incomplete scalar reference",
        )
        extra = None if category_box is None else entry["frame"].encode(category_box)
        target, foil = entry["target"], entry["foil"]
        answers = tuple(dict.fromkeys((target, foil) if extra is None else (target, foil, extra)))
        references = {}
        predictions = {}
        pending = []
        for key in ds.CELLS:
            name = key.removesuffix("_raster")
            src = "sham" if name == "sham" else ds.SOURCES[name]
            visual = entry["media"][src + ("_raster" if name != key else "")]
            if key in previous and not anchor:
                pred = previous[key]
            else:
                pred = ds._decode(model, tok, entry, visual, stops, blocked)
                if key in previous:
                    ds._require(pred == previous[key], "Historical D anchor mismatch")
            predictions[key] = pred
            for answer in answers:
                if answer not in references:
                    references[answer] = _reference(tok, answer, entry["item"]["input_ids"].device, vocab)
                pending.append(_score_tensor(model, entry["item"], visual, references[answer]))

        values = torch.stack(pending).cpu().tolist()
        ds._require(
            len(values) == len(ds.CELLS) * len(answers)
            and all(math.isfinite(x) and x <= 0.0 for x in values),
            "Invalid teacher-forced log probability",
        )
        scores = {}
        for i, key in enumerate(ds.CELLS):
            start = i * len(answers)
            likelihood = dict(zip(answers, values[start : start + len(answers)], strict=True))
            scores[key] = dict(
                prediction=predictions[key],
                true=likelihood[target],
                foil=likelihood[foil],
                same_foil=likelihood.get(extra),
            )
        ds._require(scores["matched"] == scores["sham"], "Independent scalar sham failed")
        if entry["same"]:
            for suffix in ("", "_raster"):
                for a, b in (("matched", "swapped"), ("wrong_image", "wrong_swapped"),
                             ("blank", "blank_swapped")):
                    ds._require(scores[a + suffix] == scores[b + suffix], "Identical layouts changed scores")
        return scores
    finally:
        ds.clear_layer_conditioning(model.language_model)
        model._media_state = None
