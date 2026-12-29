"""Standalone, read-only scalar vs fixed-cache RefCOCO shadow audit.

Call audit_rank(model, processor, data, read, ...) once per rank on the same
driver.panel(...) tuple and frozen checkpoint. Pass the same pair batch size,
prompt width, budget, vision preparation flags and CPU image reader as scoring.
Call summarize(rank_reports) on the four resulting count dictionaries, separately
for EACH checkpoint and budget. The caller owns checkpoint/panel consensus,
synchronization and separate output roots. This helper has no file or network I/O.

The deterministic rank prefix is a sensitivity panel, not a random sample or an
equivalence test. Both directions of one pair per photo contribute equally.
Preserve all other rows in their original decoder batches, including tail pads.
No ranking, optimization, or mutation of scoring receipts. No official splits.
"""
from __future__ import annotations

from collections import Counter
from contextlib import nullcontext
import math
from typing import NamedTuple

import torch

from textaware.refcoco import Frame, iou


RANKS = 4
LIMIT = 24
_NATIVE = ("matched", "swapped", "matched_raster", "swapped_raster", "text_only")
_PATH = ("matched", "attention_only", "feedforward_only", "identity", "wrong_image", "swapped",
         "no_media", "text_only", "sham", "swapped_attention_only", "swapped_feedforward_only",
         "swapped_identity", "wrong_image_attention_only", "wrong_image_feedforward_only",
         "wrong_image_identity")
_NAMES = {"refcoco": _NATIVE, "pathways": _PATH}
_DECODE = ("correct", "invalid", "eos", "at_limit")
_FLAGS = ("tokens", "box", "iou", *_DECODE)


def _check(ok, message="Invalid shadow input"):
    if not ok:
        raise ValueError(message)


class Window(NamedTuple):
    """Private, zero-based offsets into original driver batches. Never export."""
    batch: int
    tasks: tuple[tuple[int, int], ...]
    offsets: tuple[int, ...]


def plan(data, *, split, rank, photos_per_rank, batch_size):
    """Plan only original batches containing the first pair of a selected photo.

    The seed and arm play no role. Apply the driver panel limit BEFORE this call.
    Require equal quotas on all four ranks. Reuse all original wrong-image donors.
    """
    _check(split in ("engineering", "development"), "Official and fit splits forbidden")
    _check(type(rank) is int and 0 <= rank < RANKS
           and all(type(v) is int and v > 0 for v in (batch_size, photos_per_rank)))
    rows, indices, donors, _ = data
    n = len(rows)
    _check(len(indices) >= RANKS * photos_per_rank and len(donors) == n
           and all(type(i) is int and 0 <= i < n for i in indices)
           and list(indices) == sorted(set(indices)), "Insufficient or misordered panel")
    _check(all(row["split"] == split and row["pairs"] for row in rows)
           and all(len({r[key] for r in rows}) == n for key in ("image_id", "sha256")),
           "Mixed split or duplicate source photos")
    _check(all(type(i) is int and i != j for j, i in enumerate(donors))
           and sorted(donors) == list(range(n)), "Invalid donor assignments")
    local = indices[rank::RANKS]
    wanted = set(local[:photos_per_rank])
    tasks = []
    for i in local:
        row = rows[i]
        used = set()
        for j, pair in enumerate(row["pairs"]):
            _check(len(pair) == 2 and pair[0] != pair[1]
                   and all(type(x) is int and 0 <= x < len(row["expressions"]) and x not in used for x in pair),
                   "Invalid or overlapping recipients")
            used.update(pair)
            tasks.append((i, j))
    windows = []
    for start in range(0, len(tasks), batch_size):
        batch = tuple(tasks[start:start+batch_size])
        offsets = tuple(t for t, (i, j) in enumerate(batch) if i in wanted and j == 0)
        if offsets:
            windows.append(Window(start//batch_size, batch, offsets))
    _check(sum(len(w.offsets) for w in windows) == photos_per_rank)
    return tuple(windows)


def _runtime():
    # Lazy: the offline plan and aggregation have no distributed runtime dependency.
    from textaware import distributed_refcoco
    from textaware.batched_refcoco import decode_and_margin
    return distributed_refcoco, decode_and_margin


def _prepare(driver, model, processor, cases, conditions, reuse_vision, record_geometry):
    def original(case):
        return driver.pathways.prepare_pair(model, processor, **case, conditions=conditions,
                                            audit=record_geometry)
    if reuse_vision:
        from textaware.refcoco_reuse import prepare_batch
        return prepare_batch(model, processor, cases, gated=conditions is driver.pathways.CONDITIONS,
                             audit=record_geometry, reference=original)
    return [e for case in cases for e in original(case)]


def _checked_entries(entries, cases, tasks, data, budget, model):
    _check(len(entries) == 2*len(tasks) == 2*len(cases), "Missing or padded preparation rows")
    for n, (i, j) in enumerate(tasks):
        row = data[0][i]
        frame = Frame(*row["size"])
        pair = row["pairs"][j]
        for side in range(2):
            entry = entries[2*n+side]
            ref = row["expressions"][pair[side]]
            other = row["expressions"][pair[1-side]]
            _check(entry["ref"] == ref and entry["frame"] == frame and entry["target"] == frame.encode(ref["box"])
                   and entry["foil"] == frame.encode(other["box"]), "Recipient or foil drift")
            _check(entry["media"]["none"] is None and all(
                v.ndim == 3 and v.shape[:2] == (1, budget) for key, v in entry["media"].items() if key != "none"),
                "Unexpected visual width")
            for key in ("cpu", "text"):
                p = entry[key]
                ids = p["input_ids"]
                _check(ids.device.type == "cpu" and ids.ndim == 1 and len(ids)
                       and p["attention_mask"].shape == ids.shape and p["attention_mask"].eq(1).all()
                       and int(ids.eq(model.image_token_id).sum()) == int(key == "cpu"), "Invalid shadow prompt")


def _prediction(tokens, tok, stops, blocked, entry, batched=None):
    _check(isinstance(tokens, list) and 1 <= len(tokens) <= LIMIT
           and all(type(t) is int and t >= 0 and t not in blocked for t in tokens)
           and not any(t in stops for t in tokens[:-1])
           and (len(tokens) == LIMIT or tokens[-1] in stops), "Malformed shadow generation")
    text = tok.decode(tokens, skip_special_tokens=True)
    if batched is not None:
        _check(text == batched["text"] and batched["at_limit"] is (len(tokens) == LIMIT),
               "Inconsistent decoder output")
    box, _ = entry["frame"].parse(text)
    overlap = iou(box, entry["ref"]["box"])
    _check(math.isfinite(overlap) and 0 <= overlap <= 1)
    return dict(tokens=tokens, box=box, iou=overlap, correct=overlap >= .5, invalid=box is None,
                eos=(len(tokens), tokens[-1]) if tokens[-1] in stops else None, at_limit=len(tokens) == LIMIT)


def _compare_batch(model, processor, entries, window, conditions, *, batch_size, prompt_width,
                   pathways, decode):
    """Decode all conditions independently. Never copy invariant outcomes."""
    tok = processor.tokenizer
    cfg = model.generation_config
    eos = cfg.eos_token_id
    stops = set(() if eos is None else (eos,) if type(eos) is int else eos)
    blocked = {model.image_token_id, *(getattr(cfg, "suppress_tokens", None) or [])}
    gated = conditions is pathways.CONDITIONS
    padded = entries + [entries[-1]]*(2*batch_size-len(entries))
    targets, foils = ([e[k] for e in padded] for k in ("target", "foil"))
    selected = [2*t+s for t in window.offsets for s in (0, 1)]
    device = model.get_input_embeddings().weight.device
    observed = {}
    for name, (source, attn, ff) in conditions.items():
        prompt = "text" if name == "text_only" else "cpu"
        prompts = [e[prompt] for e in padded]
        _check((source == "none") == (name in ("no_media", "text_only")), "Unexpected media source")
        visual = None if source == "none" else torch.cat([e["media"][source] for e in padded])
        context = pathways.pathway_switch(model, attention=attn, feedforward=ff) if gated else nullcontext()
        with context:
            # Both paths see the same prompt and exact post-extraction media.
            # no_media retains the marker and has no valid image slots.
            extra = {"marker_only": True} if name == "no_media" else {}
            outputs = decode(model, tok, prompts, visual, targets, foils, prompt_width=prompt_width, **extra)
            _check(len(outputs) == len(padded), "Incomplete fixed batch")
            pairs = []
            for j in selected:
                item = {k: v[None].to(device) for k, v in prompts[j].items()}
                media = None if visual is None else visual[j:j+1]
                ids = model.generate(**item, visual_tokens=media, max_new_tokens=LIMIT,
                                     do_sample=False, use_cache=False)
                _check(ids.ndim == 2 and ids.size(0) == 1, "Expected a single scalar output")
                length = item["input_ids"].size(1)
                _check(torch.equal(ids[:, :length], item["input_ids"]), "Scalar prefix drift")
                scalar = _prediction(ids[0, length:].tolist(), tok, stops, blocked, entries[j])
                batched = _prediction(outputs[j]["tokens"], tok, stops, blocked, entries[j], outputs[j])
                pairs.append((scalar, batched))
            observed[name] = pairs
    for j, entry_idx in enumerate(selected):
        for left, right in pathways.invariants(conditions, entries[entry_idx]["same"]):
            _check(observed[left][j] == observed[right][j], "Decoder pathway invariant failed")
    return observed


def _effects(study):
    result = {"matched_minus_swapped": {"matched": 1, "swapped": -1}}
    if study == "refcoco":
        result["raster_swap"] = {"matched_raster": 1, "swapped_raster": -1}
        result["native_minus_raster_swap"] = dict(matched=1, swapped=-1, matched_raster=-1, swapped_raster=1)
    else:
        result["matched_minus_wrong_image"] = dict(matched=1, wrong_image=-1)
        result["attention_x_feedforward"] = dict(matched=1, attention_only=-1, feedforward_only=-1, identity=1)
        result["swap_x_feedforward"] = dict(matched=1, swapped=-1, attention_only=-1, swapped_attention_only=1)
        result["no_media_minus_text"] = dict(no_media=1, text_only=-1)
    return result


def _accumulate(observed, conditions, effects, study):
    """Two recipient rows per photo. Keep totals only, including cancellations."""
    n = len(observed["matched"])
    _check(n and n % 2 == 0 and all(len(v) == n for v in observed.values()))
    for i in range(0, n, 2):
        for name, rows in observed.items():
            out = conditions[name]
            pair = rows[i:i+2]
            for scalar, batched in pair:
                for prefix, pred in (("scalar", scalar), ("batched", batched)):
                    out[prefix+"_predictions"] += 1
                    out[prefix+"_iou_sum"] += pred["iou"]
                    for flag in _DECODE:
                        out[prefix+"_"+flag] += int(bool(pred[flag]))
                out["absolute_iou_sum"] += abs(batched["iou"] - scalar["iou"])
                out["scalar_only_correct"] += int(scalar["correct"] and not batched["correct"])
                out["batched_only_correct"] += int(batched["correct"] and not scalar["correct"])
            for flag in _FLAGS:
                different = sum(a[flag] != b[flag] for a, b in pair)
                out[flag+"_mismatches"] += different
                out[flag+"_mismatch_photos"] += int(bool(different))
            out["net_correct_changed_photos"] += int(sum(b["correct"]-a["correct"] for a, b in pair) != 0)
        for name, coefficients in _effects(study).items():
            out = effects[name]
            def value(side, key):
                return sum(weight * observed[c][j][side][key]
                           for c, weight in coefficients.items() for j in (i, i+1))
            scalar, batched = value(0, "correct"), value(1, "correct")
            out["scalar_net"] += scalar
            out["batched_net"] += batched
            out["scalar_iou_net"] += value(0, "iou")
            out["batched_iou_net"] += value(1, "iou")
            out["absolute_photo_drift_sum"] += abs(batched-scalar)
            out["changed_photos"] += int(scalar != batched)
            out["sign_reversal_photos"] += int(scalar*batched < 0)


def _binding(model, data):
    """Private digest for merging ranks only. Never included in summarize()."""
    import hashlib
    import json

    rows, ids, donors, _ = data
    panel = [[rows[i]["sha256"], rows[donors[i]]["sha256"],
              [rows[i]["expressions"][j]["sent_id"] for pair in rows[i]["pairs"] for j in pair]]
             for i in ids]
    return hashlib.sha256(json.dumps([getattr(model, "pilot", None), panel], sort_keys=True).encode()).hexdigest()


@torch.inference_mode()
def audit_rank(model, processor, data, read, *, split, rank, photos_per_rank, batch_size,
               study="refcoco", budget=72, prompt_width=128, record_geometry=False, reuse_vision=False):
    """Standalone callback. No collective, launch, model restore, timer or output directory.

    data is the unmodified result of distributed_refcoco.panel. read(i) is a
    caller-owned, verified CPU image reader for data[0][i]. Requires the same
    integrated runtime modules as batched scoring. Never call from a scoring
    batch, and never overwrite or append to the original scoring receipts.
    """
    windows = plan(data, split=split, rank=rank, photos_per_rank=photos_per_rank, batch_size=batch_size)
    _check(study in _NAMES and type(budget) is int and budget in (16, 32, 72)
           and type(prompt_width) is int and prompt_width > 0 and not model.training
           and type(reuse_vision) is type(record_geometry) is bool and (not record_geometry or study == "refcoco"))
    driver, decode = _runtime()
    paths = driver.pathways
    definitions = paths.CONDITIONS if study == "pathways" else paths.NATIVE
    _check(tuple(definitions) == _NAMES[study], "Unexpected decoder conditions")
    _check(model.config.softwhere_topk_patches == 72 and model.num_media_tokens == 72
           and (study != "pathways" or model.config.connector_type == "gated"), "Expected frozen K72 pilot")
    device = model.get_input_embeddings().weight.device
    if reuse_vision:
        from textaware.refcoco_reuse import resident_reader
        read = resident_reader(read, device)
    conditions = {name: Counter() for name in definitions}
    effects = {name: Counter() for name in _effects(study)}
    for w in windows:
        cases = driver._cases(data, w.tasks, read, device, parity=w.batch == 0, budget=budget)
        with paths.physical_budget(model, budget), driver.amp_autocast(device):
            entries = _prepare(driver, model, processor, cases, definitions, reuse_vision, record_geometry)
            _checked_entries(entries, cases, w.tasks, data, budget, model)
            observed = _compare_batch(model, processor, entries, w, definitions, batch_size=batch_size,
                                      prompt_width=prompt_width, pathways=paths, decode=decode)
            _accumulate(observed, conditions, effects, study)
            del entries, observed, cases
    _check(all(c["scalar_predictions"] == c["batched_predictions"] == 2*photos_per_rank
               for c in conditions.values()))
    return dict(rank=rank, binding=_binding(model, data), split=split, study=study, budget=budget,
                batch_size=batch_size, photos_per_rank=photos_per_rank, prompt_width=prompt_width,
                record_geometry=record_geometry, reuse_vision=reuse_vision, batches=len(windows),
                conditions={k: dict(v) for k, v in conditions.items()}, effects={k: dict(v) for k, v in effects.items()})


def _sum_checked(rows, keys):
    result = Counter()
    for row in rows:
        _check(set(row) == set(keys), "Invalid aggregate keys")
        for k, v in row.items():
            _check((type(v) in (int, float) and math.isfinite(v)) if "iou_" in k and
                   (k.endswith("_sum") or k.endswith("_net")) else type(v) is int,
                   "Invalid aggregate value")
            result[k] += v  # Counter addition via + would discard zero/negative totals.
    return dict(result)


def summarize(rank_reports):
    """Combine four matching private rank receipts. Return public-safe counts only.

    All differences are batched minus scalar. A contrast's difference in
    differences is (batched matched - batched swapped) minus the same scalar
    gap, in percentage points. Its deterministic bound uses the sum of paired
    correctness disagreement rates on these audited recipients only.
    """
    shards = list(rank_reports)
    _check(len(shards) == RANKS and all(type(r["rank"]) is int for r in shards)
           and sorted(r["rank"] for r in shards) == list(range(RANKS)), "Need four distinct ranks")
    shards.sort(key=lambda r: r["rank"])
    ref = shards[0]
    config = ("binding", "split", "study", "budget", "batch_size", "photos_per_rank", "prompt_width",
              "record_geometry", "reuse_vision")
    _check(all(all(r[k] == ref[k] for k in config) for r in shards), "Mixed shadow panels or settings")
    study = ref["study"]
    _check(study in _NAMES and ref["split"] in ("development", "engineering")
           and type(ref["budget"]) is int and ref["budget"] in (16, 32, 72)
           and all(type(ref[k]) is int and ref[k] > 0 for k in ("prompt_width", "batch_size"))
           and isinstance(ref["binding"], str) and len(ref["binding"]) == 64)
    quota = ref["photos_per_rank"]
    _check(type(quota) is int and quota > 0)
    photos, recipients = RANKS*quota, 2*RANKS*quota
    terms = _effects(study)
    keys = {p+"_"+key for p in ("scalar", "batched") for key in ("predictions", "iou_sum", *_DECODE)}
    keys.update(k+"_"+tail for k in _FLAGS for tail in ("mismatches", "mismatch_photos"))
    keys.update(("absolute_iou_sum", "scalar_only_correct", "batched_only_correct", "net_correct_changed_photos"))
    effects = {}
    conditions = {}
    for r in shards:
        _check(set(r["conditions"]) == set(_NAMES[study]) and set(r["effects"]) == set(terms))
    for name in _NAMES[study]:
        counts = [r["conditions"][name] for r in shards]
        out = _sum_checked(counts, keys)
        for c in counts:
            _check(c["scalar_predictions"] == c["batched_predictions"] == 2*quota
                   and all(0 <= v <= 2*quota for v in c.values())
                   and c["correct_mismatches"] == c["scalar_only_correct"] + c["batched_only_correct"]
                   and c["scalar_correct"]-c["batched_correct"] == c["scalar_only_correct"]-c["batched_only_correct"])
            _check(c["net_correct_changed_photos"] <= c["correct_mismatch_photos"])
            for mode in ("scalar", "batched"):
                _check(c[mode+"_correct"] + c[mode+"_invalid"] <= 2*quota
                       and c[mode+"_eos"] + c[mode+"_at_limit"] >= 2*quota)
            for f in _FLAGS:
                changed = c[f+"_mismatch_photos"]
                _check(changed <= quota and changed <= c[f+"_mismatches"] <= 2*changed)
        out.update(correct_drift_pp=100*(out["batched_correct"]-out["scalar_correct"])/recipients,
                   mean_abs_iou=out["absolute_iou_sum"]/recipients)
        conditions[name] = out
    for name, weights in terms.items():
        out = _sum_checked((r["effects"][name] for r in shards),
                           ("scalar_net", "batched_net", "scalar_iou_net", "batched_iou_net",
                            "absolute_photo_drift_sum", "changed_photos", "sign_reversal_photos"))
        for mode in ("scalar", "batched"):
            for r in shards:
                stored = r["effects"][name]
                values = r["conditions"]
                _check(stored[mode+"_net"] == sum(w*values[c][mode+"_correct"] for c, w in weights.items()))
                iou_net = sum(w*values[c][mode+"_iou_sum"] for c, w in weights.items())
                _check(math.isclose(stored[mode+"_iou_net"], iou_net, abs_tol=quota*1e-12))
            out[mode+"_pp"] = 100*out[mode+"_net"]/recipients
        bound = sum(abs(w)*conditions[c]["correct_mismatches"] for c, w in weights.items())
        drift = out["batched_net"]-out["scalar_net"]
        _check(abs(drift) <= out["absolute_photo_drift_sum"] <= bound
               and out["changed_photos"] <= out["absolute_photo_drift_sum"]
               and 0 <= out["sign_reversal_photos"] <= out["changed_photos"] <= photos)
        out.update(difference_in_differences_pp=100*drift/recipients,
                   mean_abs_photo_drift_pp=100*out["absolute_photo_drift_sum"]/recipients,
                   disagreement_bound_pp=100*bound/recipients,
                   mean_iou_gap_drift=(out["batched_iou_net"]-out["scalar_iou_net"])/recipients)
        effects[name] = out
    return dict(photos=photos, recipients=recipients, conditions=conditions, effects=effects)
