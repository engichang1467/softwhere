"""Bounded K72 diagnostics at the first *token* disagreement of two verified decodes.

Only the caller's recipient is summarized. No generated or reference IDs, logits,
images, paths, or per-layer arrays leave trace(). The caller owns checkpoint pins,
AMP and exclusive access to the restored eval model. No decoding scores are replaced.
"""
from __future__ import annotations

from contextlib import contextmanager

import torch
from torch.nn import functional as F

from textaware import batched_refcoco as fixed
from textaware.flamingo import FlamingoLayer, clear_layer_conditioning


def _require(ok, error):
    if not ok:
        raise ValueError(error)


@contextmanager
def _isolated(model):
    """A preceding parity check may have populated the wrapper's media state."""
    lm = model.language_model
    previous = model._media_state
    layers = [(m, (m.media, m.text_time, m.media_valid, m.media_bias))
              for m in lm.modules() if isinstance(m, FlamingoLayer)]
    try:
        model._media_state = None
        clear_layer_conditioning(lm)
        yield
    finally:
        clear_layer_conditioning(lm)
        for layer, values in layers:
            layer.condition(*values)
        model._media_state = previous


def _inputs(model, processor, entries, condition, index, batch_size, width):
    _require(condition in ("matched", "swapped") and type(batch_size) is int and 1 <= batch_size <= 64
             and type(width) is int and width > 0 and 0 < len(entries) <= 2 * batch_size
             and len(entries) % 2 == 0 and type(index) is int and 0 <= index < len(entries),
             "Invalid recipient or physical batch")
    lm = model.language_model
    connector = model.config.connector_type
    pilot = getattr(model, "pilot", None)
    _require(not model.training and not lm.training and connector in ("mlp", "gated")
             and lm.config.model_type == "qwen3" and set(lm.config.layer_types) == {"full_attention"}
             and lm.config._attn_implementation in ("sdpa", "eager")
             and all(b._pathways == (True, True) for b in model.xattn_blocks)
             and (pilot is None or (pilot["arm"] == ("C" if connector == "mlp" else "D")
                                    and pilot["seed"] in (42, 43))), "Expected a frozen native C or D fit")
    table = model.get_input_embeddings().weight
    vocab, hidden = table.shape
    pad, marker = processor.tokenizer.pad_token_id, model.image_token_id
    _require(type(pad) is int and pad != marker and 0 <= pad < vocab
             and width + (71 if connector == "mlp" else 0) + fixed.LIMIT - 1 <= lm.config.max_position_embeddings,
             "Invalid padding or context capacity")
    source = "own" if condition == "matched" else "other"
    # Pack only prompts and projected media. No access to box strings or targets.
    tokens = torch.full((2 * batch_size, width), pad, dtype=torch.long)
    live = torch.zeros_like(tokens, dtype=torch.bool)
    media = []
    for i, entry in enumerate(entries):
        p = entry["cpu"]
        _require(set(p) == {"input_ids", "attention_mask", "question_mask"}
                 and all(t.device.type == "cpu" for t in p.values()), "Expected prompt-only CPU tensors")
        ids, mask, q = p["input_ids"], p["attention_mask"], p["question_mask"]
        _require(ids.ndim == 1 and 0 < ids.numel() <= width and ids.dtype == torch.long
                 and ids.shape == mask.shape == q.shape and mask.eq(1).all() and q.dtype == torch.bool
                 and q.any() and not (q & ids.eq(marker)).any() and ids.eq(marker).sum() == 1
                 and ids.min() >= 0 and ids.max() < vocab, "Invalid prompt or expression span")
        tokens[i, -len(ids):] = ids
        live[i, -len(ids):] = True
        v = entry["media"][source]
        _require(v.shape == (1, 72, hidden) and v.device == table.device and v.is_floating_point()
                 and (not media or v.dtype == media[0].dtype), "Expected uniform K72 projected media")
        media.append(v)
    missing = len(tokens) - len(entries)
    if missing:
        tokens[len(entries):] = tokens[len(entries)-1]
        live[len(entries):] = live[len(entries)-1]
    visual = torch.cat(media + [media[-1]] * missing)
    _require(torch.isfinite(visual).all().item(), "Nonfinite media")
    return tokens.to(table.device), live.to(table.device), visual


def _first(scalar, batched, vocab, stops, suppressed):
    for seq in (scalar, batched):
        _require(type(seq) is list and 0 < len(seq) <= fixed.LIMIT
                 and all(type(t) is int and 0 <= t < vocab and t not in suppressed for t in seq)
                 and not any(t in stops for t in seq[:-1])
                 and (seq[-1] in stops or len(seq) == fixed.LIMIT), "Invalid generation or EOS boundary")
    # A proper prefix cannot end early without a shared EOS.
    return next((j for j, (a, b) in enumerate(zip(scalar, batched), 1) if a != b), 0)


def _prefix(model, ids, live, visual):
    """Compare with an independent count of physical padding and live positions."""
    prefix = fixed._prefix(model, ids, live, visual)
    text, mask, positions, media, time = prefix
    extra = 71 if model.config.connector_type == "mlp" else 0
    width = ids.shape[1] + extra
    axis = torch.arange(width, device=ids.device)[None]
    expected = axis - (~live).long().sum(1, keepdim=True)
    checks = [(mask == (expected >= 0)).all(), (positions == expected.clamp_min(0)).all()]
    if not extra:
        checks.extend((media[1].all(), (time == ids.eq(model.image_token_id).long().cumsum(-1)).all()))
    _require(text.shape[:2] == mask.shape == positions.shape == expected.shape
             and torch.stack(checks).all().item(), "Invalid visual expansion, positions or conditioning")
    return prefix


def _snapshot(cache, index, start, end, span):
    """Copy only this recipient's live prefix before the next in-place cache write."""
    layers = cache.layers
    _require(layers and all(t is not None and t.ndim == 4 and t.size(2) == span
                            for layer in layers for t in (layer.keys, layer.values)), "Invalid cache layout")
    lengths = torch.stack([layer.cumulative_length for layer in layers])
    _require((lengths == end).all().item(), "Static cache cursor drift")
    tensors = [t[index, :, start:end, :] for layer in layers for t in (layer.keys, layer.values)]
    return torch.stack(tensors).cpu()


def _causal_row(kwargs, row, pad, end, span, kind):
    """Check the effective allowed keys for the probe, including all prefill queries."""
    mask = kwargs["attention_mask"]["full_attention"][row, 0].detach().cpu()
    pos = kwargs["position_ids"][row].detach().cpu()
    count = kwargs["inputs_embeds"].shape[1]
    _require(0 <= pad < end <= span and count in (1, end)
             and mask.shape == (count, span) and pos.shape == (count,), "Invalid attention dimensions")
    slots = torch.arange(span)
    q = torch.arange(end - count, end)
    expected = (q[:, None] == slots) | ((slots >= pad) & (slots <= q[:, None]))
    if kind == "eager":
        _require(mask.is_floating_point(), "Expected additive attention")
        expected = torch.zeros_like(mask).masked_fill(~expected, torch.finfo(mask.dtype).min)
    else:
        _require(kind == "sdpa" and mask.dtype == torch.bool, "Unrecognized attention policy")
    _require(torch.equal(expected, mask) and torch.equal(pos, (q - pad).clamp_min(0)),
             "Unexpected live key, causal boundary or position")


def _endpoints(model, item, visual, prefix, blocked, index, step, pad, scalar, batched, stops, fixed_batch):
    """Observe the actual scalar generate and fixed greedy calls, before suppression."""
    lm = model.language_model
    selected = []
    snapshot = None
    width = prefix[0].size(1)
    span = width + fixed.LIMIT - 1

    def capture(_lm, _args, kwargs, output):
        nonlocal snapshot
        if len(selected) >= step:
            return
        # Clone only one row. A view here would retain a full batch of vocabulary logits.
        selected.append(output.logits[row, -1].detach().clone())
        if cached:
            _causal_row(kwargs, row, pad, width + len(selected) - 1, span, lm.config._attn_implementation)
        if len(selected) != step:
            return
        end = width + step - 1
        pos = kwargs.get("position_ids")
        if cached:
            _require(kwargs["use_cache"] is True and pos.ndim == 2
                     and pos[row, -1].item() == end - pad - 1, "Wrong incremental position")
            snapshot = _snapshot(kwargs["cache"], row, pad, end, span)
        else:
            expected = end - pad
            mask = kwargs.get("attention_mask")
            _require(kwargs.get("cache") is None and not kwargs.get("use_cache")
                     and kwargs["inputs_embeds"].shape[:2] == (1, expected)
                     and (mask is None or (mask.shape == (1, expected) and mask.eq(1).all().item()))
                     and (pos is None or torch.equal(pos, torch.arange(expected, device=visual.device)[None])),
                     "Wrong native prefix positions or mask")

    row, cached = 0, False
    with lm.register_forward_hook(capture, with_kwargs=True):
        result = model.generate(**item, visual_tokens=visual[index:index+1], max_new_tokens=fixed.LIMIT,
                                do_sample=False, use_cache=False)
        length = item["input_ids"].size(1)
        _require(result.size(0) == 1 and torch.equal(result[:, :length], item["input_ids"])
                 and result[0, length:].tolist() == scalar and len(selected) == step, "Scalar replay drift")
        native = torch.stack(selected).float().cpu()
        selected.clear()
        row, cached = index, True
        tokens, finite = fixed._greedy(model, prefix, blocked)
        def emitted(seq):
            stop = next((j for j, tok in enumerate(seq, 1) if tok in stops), fixed.LIMIT)
            return seq[:stop]

        _require(finite.item() and emitted(tokens[index].tolist()) == batched
                 and len(selected) == step and snapshot is not None, "Fixed replay drift")
        if fixed_batch is not None:
            _require([emitted(seq) for seq in tokens.tolist()] == fixed_batch, "Companion replay drift")
        original = torch.stack(selected).float().cpu()
    clear_layer_conditioning(lm)
    _require(native.shape == original.shape == (step, blocked.numel()) and torch.isfinite(native).all(),
             "Invalid endpoint logits")
    # Keep real companion prefixes, including post-EOS tokens as computed by the fixed decoder.
    return native, original, tokens[:, :step-1], snapshot


def _manual(model, prefix, index, *, span=None, pad=0, incremental_width=None):
    """Force the same observed history even if this control would choose differently.

    Uncached uses the current length, fresh static uses that same full query
    with the original capacity, and singleton incremental uses one new query
    per step. All three project just the final position.
    """
    text, live, positions, media, time = prefix
    lm = model.language_model
    end = text.size(1)
    capacity = span if span is not None else end
    cache = None if span is None else fixed.StaticCache(config=lm.config, max_cache_len=span)
    axis = torch.arange(capacity, device=text.device)
    keys = axis[None, None, None, :]
    queries = axis[:end][None, None, :, None]
    allowed = ((keys <= queries) & F.pad(live.bool(), (0, capacity-end))[:, None, None, :]) | (keys == queries)
    first = incremental_width or end
    _require(0 < first <= end <= capacity
             and torch.equal(allowed[:, 0, -1, :end], live.bool())
             and (capacity == end or not allowed[:, 0, -1, end:].any().item()), "Wrong live attention keys")
    for stop in range(first, end+1):
        start = 0 if stop == first else stop-1
        fixed._condition(lm, media, time[:, start:stop])
        result = lm(inputs_embeds=text[:, start:stop],
                    attention_mask=fixed._mask(allowed[:, :, start:stop], text, lm),
                    position_ids=positions[:, start:stop], cache=cache,
                    use_cache=cache is not None, logits_to_keep=1)
        logits = result.logits[index, -1].float().cpu() if stop == end else None
        del result
    clear_layer_conditioning(lm)
    snapshot = None
    if cache is not None and incremental_width is None:
        snapshot = _snapshot(cache, index, pad, end, span)
    return logits, snapshot


def _geometry_probes(model, full_ids, full_live, visual, index, pad, batch, single, scores, blocked):
    """Secondary no-cache probes on the same forced prefix, after primary scoring.

    The reference for each contrast uses the same projection and explicit
    mask. A row permutation moves complete rows, including generated history.
    Only the masked-embedding test changes content within the target row.
    """
    count = len(full_ids)
    row = slice(index, index+1)
    out = dict(has_padding=int(pad > 0))

    def compare(name, ref, trial):
        _require(torch.isfinite(trial).all(), "Nonfinite geometry score")
        out[name+"_max_abs"] = float((ref.double() - trial.double()).abs()[~blocked].max())
        out[name+"_flip"] = int(ref.masked_fill(blocked, -torch.inf).argmax()
                                != trial.masked_fill(blocked, -torch.inf).argmax())

    repeated, _ = _manual(model, batch, index)
    compare("repeat", scores["batch"], repeated)
    if pad:
        text, mask, pos, media, time = single
        # Alter only the finite embedding values behind the same mask.
        filler = torch.full_like(text, 0.125)
        changed = torch.where(mask.bool()[..., None], text, filler)
        _require(torch.equal(text[:, pad:], changed[:, pad:]) and not torch.equal(text, changed),
                 "Invalid masked embedding control")
        perturbed, _ = _manual(model, (changed, mask, pos, media, time), 0)
        compare("pad_content", scores["padded"], perturbed)

    def replicas(t):
        return t.expand(count, *t.shape[1:]).contiguous()

    copies = replicas(visual[row])
    same = _prefix(model, replicas(full_ids[row]), replicas(full_live[row]), copies)
    cloned, _ = _manual(model, same, index)
    compare("padded_width", scores["padded"], cloned)
    compare("companions", cloned, scores["batch"])
    del same
    short = _prefix(model, replicas(full_ids[row, pad:]), replicas(full_live[row, pad:]), copies)
    short_logits, _ = _manual(model, short, index)
    compare("unpadded_width", scores["unpadded"], short_logits)
    del short

    def rotate(x):
        half = count // 2
        return torch.cat((x[half:], x[:half]))

    moved = (index + count // 2) % count
    permuted = _prefix(model, rotate(full_ids), rotate(full_live), rotate(visual))
    _require(all(torch.equal(t[index], u[moved]) for t, u in zip(batch[:3], permuted[:3])),
             "Permutation changed the recipient")
    shifted, _ = _manual(model, permuted, moved)
    compare("row_rotation", scores["batch"], shifted)
    return out


def _controls(model, ids, live, visual, index, pad, history, geometry=None, blocked=None):
    # These calls never project all query positions to the full vocabulary.
    span = ids.size(1) + (71 if model.config.connector_type == "mlp" else 0) + fixed.LIMIT - 1
    full_ids = torch.cat((ids, history), dim=1) if history.size(1) else ids
    full_live = F.pad(live, (0, history.size(1)), value=True) if history.size(1) else live
    row = slice(index, index+1)
    short_ids = full_ids[row, pad:].contiguous()
    short_live = full_live[row, pad:].contiguous()
    one = visual[row]
    width = span - fixed.LIMIT + 1
    scores = {}
    # Bridge from native generate to the explicit 4-D mask. Same wrapper,
    # no generation helper, one output projection and no cache.
    scores["last"] = model(input_ids=short_ids, attention_mask=short_live.long(), visual_tokens=one,
                           use_cache=False, logits_to_keep=1).logits[0, -1].float().cpu()
    model._media_state = None
    short = _prefix(model, short_ids, short_live, one)
    single = _prefix(model, full_ids[row], full_live[row], one)
    _require(torch.equal(single[0][:, pad:], short[0]), "Padding changed live embeddings")
    scores["unpadded"], _ = _manual(model, short, 0)
    scores["padded"], _ = _manual(model, single, 0)
    scores["single_kv"], _ = _manual(model, single, 0, span=span, incremental_width=width)
    batch = _prefix(model, full_ids, full_live, visual)
    _require(torch.equal(batch[0][row], single[0]), "Batching changed embeddings")
    scores["batch"], _ = _manual(model, batch, index)
    # Tight cache keeps exactly the same physical key width as the no-cache call.
    # Adding future slots is a separate change even when fully masked.
    scores["tight"], _ = _manual(model, batch, index, span=batch[0].size(1), pad=pad)
    scores["fresh"], snapshot = _manual(model, batch, index, span=span, pad=pad)
    if geometry is not None:
        geometry.update(_geometry_probes(model, full_ids, full_live, visual, index, pad, batch, single,
                                         scores, blocked))
    return scores, snapshot


def _cache_deltas(fresh, incremental):
    _require(fresh.shape == incremental.shape and fresh.dtype == incremental.dtype
             and torch.isfinite(fresh).all() and torch.isfinite(incremental).all(), "Invalid live KV state")
    out = {}
    # Consecutive key/value pairs for each layer. Positions here exclude left pads.
    for i, kind in enumerate(("key", "value")):
        x, y = fresh[i::2], incremental[i::2]
        diff = x != y
        layers = diff.flatten(1).any(1)
        out[kind + "_changed"] = int(diff.sum())
        out[kind + "_max_abs"] = float((x.double() - y.double()).abs().max())
        out[kind + "_first_layer"] = int(layers.long().argmax()) + 1 if layers.any() else 0
    return out


_EDGES = {
    "wrapper": ("scalar", "last"),
    "mask": ("last", "unpadded"),
    "padding": ("unpadded", "padded"),
    "batching": ("padded", "batch"),
    "static": ("batch", "fresh"),
    "cache_only": ("batch", "tight"),
    "capacity": ("tight", "fresh"),
    "incremental": ("fresh", "fixed"),
    "cached_batching": ("single_kv", "fixed"),
    "singleton_cache": ("padded", "single_kv"),
    "batch_cache": ("batch", "fixed"),
    "endpoint": ("scalar", "fixed"),
}


def _summarize(scores, blocked, left, right):
    """Top-two gap and signed scalar-choice minus fixed-choice advantage, in logits."""
    keep = ~blocked.cpu()
    _require(keep.sum() >= 2, "Need two eligible choices")
    result, winners = {}, {}
    for path, x in scores.items():
        _require(x.shape == keep.shape and torch.isfinite(x).all(), "Invalid frontier logits")
        allowed = x.double().masked_fill(~keep, -torch.inf)
        winners[path] = int(allowed.argmax())
        top = allowed.topk(2).values
        result[path+"_margin"] = float(top[0] - top[1])
        result[path+"_advantage"] = float(allowed[left] - allowed[right])
        result[path+"_scalar_win"] = int(winners[path] == left)
        result[path+"_fixed_win"] = int(winners[path] == right)
    _require(winners["scalar"] == left and winners["fixed"] == right, "Greedy choice or suppression drift")
    for key, (a, b) in _EDGES.items():
        result[key+"_flip"] = int(winners[a] != winners[b])
        result[key+"_max_abs"] = float((scores[a].double() - scores[b].double()).abs()[keep].max())
    return result


@torch.inference_mode()
def trace(model, processor, entries, condition, scalar_tokens, fixed_tokens, *,
          index=0, batch_size=64, prompt_width=128, fixed_batch=None):
    """Localize the first decision change with an original complete K72 companion batch.

    batch_size counts pairs. index selects a real recipient before tail duplication.
    Supply full generated suffixes through first EOS (inclusive) or 24 tokens.
    The caller supplies AMP. Agreement returns only diverged=step=0, without a
    replay. Otherwise step and first_logit_step are one-based. Comparisons cover
    eligible logits on the common history only. *_flip records a local argmax
    change, not a causal decomposition. Fresh vs incremental also changes query
    shape. The wrapper bridge includes the last-only vocabulary projection.
    Each *_margin is top-1 minus top-2. Each *_advantage is the scalar winner
    logit minus the fixed winner logit. KV counts exclude pad and future slots.
    When supplied, fixed_batch is the sealed through-stop output for each
    row of a full companion batch. No comparison is possible after EOS.
    All outputs are finite numeric scalars, with no token identities.
    """
    ids, live, visual = _inputs(model, processor, entries, condition, index, batch_size, prompt_width)
    vocab = model.get_input_embeddings().weight.size(0)
    stops, suppressed = fixed._generation(model, vocab)
    step = _first(scalar_tokens, fixed_tokens, vocab, stops, suppressed)
    result = dict(diverged=int(bool(step)), step=step)
    if not step:
        return result

    if fixed_batch is not None:
        _require(len(fixed_batch) == len(entries) == 2 * batch_size and fixed_batch[index] == fixed_tokens,
                 "Wrong companion batch")
        result["fixed_rows_verified"] = len(fixed_batch)
    left, right = scalar_tokens[step-1], fixed_tokens[step-1]
    p = entries[index]["cpu"]
    pad = prompt_width - p["input_ids"].numel()
    item = {k: v[None].to(ids.device) for k, v in p.items()}
    blocked = torch.zeros(vocab, dtype=torch.bool)
    blocked[suppressed] = True
    with _isolated(model):
        prefix = _prefix(model, ids, live, visual)
        native, original, history, incremental = _endpoints(
            model, item, visual, prefix, blocked.to(ids.device), index, step, pad, scalar_tokens, fixed_tokens, stops, fixed_batch)
        del prefix
        scores, fresh = _controls(model, ids, live, visual, index, pad, history,
                                  result if fixed_batch is not None else None, blocked)
        scores.update(scalar=native[-1], fixed=original[-1])
        result.update(_summarize(scores, blocked, left, right))
        result.update(_cache_deltas(fresh, incremental))
        changed = ((native != original) & ~blocked).any(1)
        _require(changed[-1].item(), "No visible logit change at divergence")
        kind = model.language_model.config._attn_implementation
        result.update(cached_mask_steps=step, attention_sdpa=int(kind == "sdpa"),
                      attention_eager=int(kind == "eager"))
        result.update(first_logit_step=int(changed.long().argmax())+1,
                      scalar_eos=int(left in stops), fixed_eos=int(right in stops))
    return result


@torch.inference_mode()
def repeat_prefill(model, processor, entries, *, batch_size=64, prompt_width=128):
    """Test for persistent gated state with a matched, swapped, matched sequence.

    First recipient with distinct projected tensors, in the original physical
    batch. Check exact prefill logits and all live cached layers. No extra
    observation enters the decoder comparison or the bootstrap.
    """
    _require(model.config.connector_type == "gated", "Require a gated reader")
    idx = next((i for i, e in enumerate(entries)
                if not torch.equal(e["media"]["own"], e["media"]["other"])), None)
    if idx is None:
        return dict(distinct_media=False)
    sites = tuple(entries[idx]["sites"])
    _require(len(set(sites)) == len(sites) == 72, "Invalid repeat geometry")
    pad = prompt_width - len(entries[idx]["cpu"]["input_ids"])
    samples = []
    with _isolated(model):
        for cond in ("matched", "swapped", "matched"):
            ids, active, visual = _inputs(model, processor, entries, cond, idx, batch_size, prompt_width)
            batch = _prefix(model, ids, active, visual)
            obs = _manual(model, batch, idx, span=prompt_width+fixed.LIMIT-1, pad=pad)
            _require(all(torch.isfinite(x).all() for x in obs), "Nonfinite repeat observation")
            samples.append(obs)
    one, two, three = samples
    return dict(distinct_media=True, same_sites=sites == tuple(entries[idx]["sites"]),
                repeated_logits=torch.equal(one[0], three[0]),
                repeated_keys=torch.equal(one[1][::2], three[1][::2]),
                repeated_values=torch.equal(one[1][1::2], three[1][1::2]),
                intervening_logits_changed=not torch.equal(one[0], two[0]))
