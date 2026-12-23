"""Offline CPU audit of the six localized input streams before training.

Supply the training launcher's seven paths and --preflight, a separate
private directory. Seeds, trial order and the 128-update stop are fixed.
All caption positions use the same processor and are decoded once across
arms. Each localized position is fetched and collated independently in all
three arms. No model is constructed and no distributed backend is started.

answer_tokens counts labels != -100, matching RegionPlan.count (including
the chat suffix). content_tokens uses the original answer character span.
Rank input digests bind the ordered prepared tensors, including CPU pixels.
No raw rows, token IDs, paths or images are written to the report.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from functools import partial
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import monotonic

import torch
from torch.utils.data import DataLoader

from tools.verify_textaware_inputs import _conversation, _spans

TRIALS = ("LA", "LC", "LX")
BASE = ("input_ids", "attention_mask", "question_mask", "labels", "pixel_values")
EXTRA = tuple("selector_" + k for k in BASE[:3])
WIDTH, STEPS, RANKS = 128, 8192, 4
KINDS = ("caption", "fit_color", "fit_relation", "region", "all")


class AuditError(ValueError):
    """Safe aggregate failure category."""


def _check(ok, message):
    if not ok:
        raise AuditError(message)


def _utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _reference(tok, prompt, answer):
    """Independent untruncated reference, including the exact question mask."""
    user = dict(role="user", content=prompt)
    opts = dict(tokenize=False, enable_thinking=False)
    prefix = tok.apply_chat_template([user], add_generation_prompt=True, **opts)
    text = tok.apply_chat_template([user, dict(role="assistant", content=answer)],
                                   add_generation_prompt=False, **opts)
    settings = dict(add_special_tokens=False, truncation=False, padding=False)
    pid = tok(prefix, **settings)["input_ids"]
    full = tok(text, return_offsets_mapping=True, **settings)
    ids, offsets = full["input_ids"], full["offset_mapping"]
    marker, special = tok.convert_tokens_to_ids("<image>"), set(tok.all_special_ids)
    spans, problem = _spans(prompt, answer, prefix, text, pid, ids, offsets, marker, special)
    _check(problem is None and len(ids) <= WIDTH and spans["answer"] > 0, "Invalid full sequence")
    start = prefix.index(prompt.strip())
    end = start + len(prompt.strip())
    q = [j < len(pid) and start <= l < r <= end and bool(text[l:r].strip()) and token not in special
         for j, (token, (l, r)) in enumerate(zip(ids, offsets, strict=True))]
    _check(sum(q) == spans["question"] > 0, "Invalid question span")

    def pad(values, fill):
        return torch.tensor([values + [fill] * (WIDTH - len(values))])

    base = dict(input_ids=pad(ids, tok.pad_token_id), attention_mask=pad([1] * len(ids), 0),
                question_mask=pad(q, False), labels=pad([-100] * len(pid) + ids[len(pid):], -100))
    selector = dict(selector_input_ids=pad(pid, tok.pad_token_id),
                    selector_attention_mask=pad([1] * len(pid), 0),
                    selector_question_mask=base["question_mask"])
    return base, selector, (len(ids), spans["supervised"], spans["answer"])


def _same(actual, expected):
    return all(actual[k].dtype == v.dtype and torch.equal(actual[k], v) for k, v in expected.items())


def _update(h, fields, data):
    for name in fields:
        t = data[name]
        h.update(t.contiguous().numpy())


def _verify_batch(plans, key, batches, reference, donor, hashes):
    """Only the LX local selector may differ before LA drops selector arguments."""
    local = isinstance(key, tuple)
    base, own, _ = reference
    _check((donor is not None) == local, "Missing or unexpected donor")
    if local:
        _check(not torch.equal(own["selector_input_ids"][own["selector_question_mask"]],
                               donor["selector_input_ids"][donor["selector_question_mask"]]),
               "Selector intervention has identical question tokens")
    pix = batches["LC"]["pixel_values"]
    _check(pix.shape == (1, 3, 518, 518) and pix.dtype == torch.float32 and torch.isfinite(pix).all(),
           "Invalid transformed image")
    recipient = hashlib.sha256()
    _update(recipient, BASE, batches["LC"])
    for trial in TRIALS:
        batch = dict(batches[trial])
        selector = donor if local and trial == "LX" else own
        _check(set(batch) == set(BASE + EXTRA) and _same(batch, selector), "Selector prompt mismatch")
        plans[trial].prepare(batch, key)
        fields = BASE if trial == "LA" else BASE + EXTRA
        _check(set(batch) == set(fields) and _same(batch, base) and torch.equal(batch["pixel_values"], pix)
               and (trial == "LA" or _same(batch, selector)), "Recipient or selector changed")
        hashes[trial].update(recipient.digest())
        if trial != "LA":
            _update(hashes[trial], EXTRA, batch)


def _add(counts, kind, lengths):
    length, supervised, content = lengths
    _check(0 < content <= supervised < length <= WIDTH, "Invalid answer counts")
    for k in (kind, "all") if kind == "caption" else (kind, "region", "all"):
        row = counts[k]
        row["examples"] += 1
        row["answer_tokens"] += supervised
        row["content_tokens"] += content
        row["max_length"] = max(row["max_length"], length)


def _validate_order(keys, historical):
    _check(len(keys) == len(historical) == STEPS, "Incomplete stream")
    for i, key in enumerate(keys):
        if i % 4 == 3:
            _check(type(key) is tuple and len(key) == 2 and all(type(x) is int for x in key)
                   and key[0] >= 0 and key[1] in (0, 1), "Invalid region cadence")
        else:
            _check(type(key) is int and key == historical[i], "Historical caption order changed")


def _order(shards, pairs):
    """Mirror bind_orders' rank-ordered uint8 all-reduce without a process group."""
    from textaware.region_protocol import fingerprint

    _check(len(shards) == RANKS and all(len(s) == STEPS for s in shards), "Incomplete ranks")
    captions, counts = set(), Counter()
    for i, keys in enumerate(zip(*shards, strict=True)):
        if i % 4 == 3:
            _check(len(set(keys)) == 4 and len({k[0] for k in keys}) == 2
                   and all(0 <= p < pairs and (p, 1-q) in keys for p, q in keys), "Unpaired region batch")
            counts.update(keys)
        else:
            captions.update(keys)
    _check(len(captions) == 3 * STEPS and len(counts) == pairs * 2
           and max(counts.values()) - min(counts.values()) <= 1, "Imbalanced stream")
    rank_sha = [fingerprint(s) for s in shards]
    _check(len(set(rank_sha)) == RANKS, "Repeated rank")
    combined = hashlib.sha256(b"".join(bytes.fromhex(x) for x in rank_sha)).hexdigest()
    return rank_sha, combined, dict(min=min(counts.values()), max=max(counts.values()))


def _rank(opts, configs, rank):
    from textaware.data import AlignmentDataset, FlamingoProcessor
    from textaware.mixed_regions import MixedRegions, collate_mixed, _FIT, VALID
    from textaware.region_protocol import RegionPlan, fit_rows
    from textaware.train import build_model_config, epoch_indices

    torch.set_num_threads(1)
    seed = opts.seed
    rows = fit_rows(opts.panels)
    historical = epoch_indices(VALID, 0, rank, RANKS, seed)[:STEPS]
    plans, loaders, tokenizers = {}, {}, []
    for trial in TRIALS:
        args = configs[trial]
        cfg = build_model_config(args)
        proc = FlamingoProcessor(cfg)
        proc.question_aware = True
        tok = proc.tokenizer
        tok.add_special_tokens({"additional_special_tokens": [cfg.image_token]})
        tokenizers.append((tok.pad_token_id, tok.convert_tokens_to_ids(cfg.image_token), len(tok)))
        captions = AlignmentDataset(proc, args.data_dir, args.max_seq_len + 1)
        plan = plans[trial] = RegionPlan(trial, seed, opts.panels, opts.root)
        dataset = MixedRegions(captions, rows, plan.root, seed=plan.seed, rank=rank,
                               world_size=RANKS, swap=plan.trial == "LX")
        stream = dataset.indices(0)[:STEPS]
        _validate_order(stream, historical)
        if trial == "LA":
            keys = stream
        _check(stream == keys, "Arm schedules differ")
        collate = partial(collate_mixed, pad_token_id=tok.pad_token_id, length=WIDTH)
        sampler = keys if trial == "LC" else keys[3::4]
        loaders[trial] = iter(DataLoader(dataset, batch_size=1, sampler=sampler,
                                         collate_fn=collate, num_workers=0))
        if trial == "LC":
            source, tokenizer = captions.dataset, tok
    _check(len(set(tokenizers)) == 1, "Tokenizer mismatch")
    bank = {(i, j): _reference(tokenizer, "<image>\n" + q["question"], q["answer"])
            for i, row in enumerate(rows) for j, q in enumerate(row["questions"])}
    hashes = {t: hashlib.sha256() for t in TRIALS}
    counts = {k: Counter() for k in KINDS}
    updates = [Counter() for _ in range(STEPS // 64)]
    for i, (key, batch) in enumerate(zip(keys, loaders["LC"], strict=True)):
        batches = {t: batch for t in TRIALS}
        if isinstance(key, tuple):
            for trial in ("LA", "LX"):
                batches[trial] = next(loaders[trial])
            pair, question = key
            ref, donor = bank[key], bank[pair, 1-question][1]
            kind = "fit_color" if pair < _FIT[0][0] else "fit_relation"
        else:
            turns, problem = _conversation(source[key])
            _check(problem is None, "Invalid caption conversation")
            ref, donor = _reference(tokenizer, *turns), None
            kind = "caption"
        _verify_batch(plans, key, batches, ref, donor, hashes)
        _add(counts, kind, ref[2])
        updates[i // 64]["caption" if kind == "caption" else "region"] += ref[2][1]
        if (i + 1) % 2048 == 0 and rank == 0:
            print(f"UTC {_utc()} seed {seed} rank zero checked {i+1} steps", flush=True)
    _check(all(next(it, None) is None for it in loaders.values()), "Unconsumed input")
    return keys, counts, updates, {t: h.hexdigest() for t, h in hashes.items()}


def _aggregate(results, pairs):
    from textaware.region_protocol import fingerprint

    streams, totals, updates, inputs = zip(*results, strict=True)
    rank_hashes, order, repeats = _order(streams, pairs)
    counts = {}
    for kind in KINDS:
        counts[kind] = {key: sum(t[kind][key] for t in totals)
                        for key in ("examples", "answer_tokens", "content_tokens")}
        counts[kind]["max_length"] = max(t[kind]["max_length"] for t in totals)
        row = counts[kind]
        _check(0 < row["examples"] <= row["content_tokens"] <= row["answer_tokens"]
               and 0 < row["max_length"] <= WIDTH, "Invalid totals")
    _check([counts[k]["examples"] for k in ("all", "caption", "region")] ==
           [4 * STEPS, 3 * STEPS, STEPS], "Wrong mixture totals")
    for key in ("examples", "answer_tokens", "content_tokens"):
        _check(counts["caption"][key] + counts["region"][key] == counts["all"][key]
               and counts["fit_color"][key] + counts["fit_relation"][key] == counts["region"][key],
               "Unreconciled counts")
    by_update = {k: [sum(r[k] for r in step) for step in zip(*updates, strict=True)]
                 for k in ("caption", "region")}
    _check(all(len(arr) == STEPS // 64 and sum(arr) == counts[k]["answer_tokens"]
               and min(arr) > 0 for k, arr in by_update.items()), "Update counts disagree")
    prepared = {t: [h[t] for h in inputs] for t in TRIALS}
    _check(all(len(set(h.values())) == 3 for h in inputs), "Indistinguishable arm inputs")
    return dict(rank_order_sha256=rank_hashes, order_sha256=order, counts=counts,
                per_question_exposures=repeats, supervised_by_update=by_update,
                rank_input_sha256=prepared, inputs_sha256=fingerprint(prepared))


def _settings(argv, seed):
    from tools.train_textaware_regions import parser
    from textaware.region_protocol import configuration, MICROSTEPS
    from textaware.config import QWEN3_REVISION
    from textaware.train import build_model_config

    configs = {}
    for trial in TRIALS:
        p = parser()
        p.allow_abbrev = False
        opts = p.parse_args([*argv, "--trial", trial, "--seed", str(seed), "--stop", "128"])
        args = configs[trial] = configuration(opts, device="cpu")
        cfg = build_model_config(args)
        _check(MICROSTEPS == STEPS == args.stop_after_updates * args.grad_acc_steps
               and args.max_steps == 2000 and args.batch_size == RANKS and args.num_workers == 0
               and args.max_seq_len == WIDTH and args.fixed_padding and args.grad_acc_steps == 64
               and cfg.image_token == "<image>" and cfg.llm_revision == QWEN3_REVISION
               and cfg.selection_mode == ("image_only" if trial == "LA" else "question_aware")
               and cfg.connector_type == "mlp" and cfg.softwhere_topk_patches == 72,
               "Unexpected localized protocol")
    _check(len({a.head_digest for a in configs.values()}) == 1, "Wrong shared head")
    return opts, configs


def _run(argv):
    from textaware.mixed_regions import _FIT, CAPTION_SHA256
    from textaware.region_protocol import fingerprint
    from textaware.config import QWEN3_REVISION

    start = monotonic()
    result = dict(start_utc=_utc(), trials=TRIALS, updates=128, steps_per_rank=STEPS,
                  fit_sha256=fingerprint(_FIT), caption_sha256=CAPTION_SHA256,
                  tokenizer_revision=QWEN3_REVISION, seeds={})
    torch.set_num_threads(1)
    settings = [_settings(argv, seed) for seed in (42, 43)]
    print(f"UTC {_utc()} six configurations verified", flush=True)
    with ProcessPoolExecutor(max_workers=8, mp_context=multiprocessing.get_context("spawn")) as pool:
        jobs = {opts.seed: [pool.submit(_rank, opts, configs, rank) for rank in range(RANKS)]
                for opts, configs in settings}
        for seed, tasks in jobs.items():
            result["seeds"][str(seed)] = _aggregate([t.result() for t in tasks], sum(n for n, _ in _FIT))
    result["inputs_sha256"] = fingerprint({s: rec["inputs_sha256"] for s, rec in result["seeds"].items()})
    result.update(end_utc=_utc(), elapsed_s=round(monotonic() - start, 3))
    return result


def main(argv=None):
    start = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    start.add_argument("--preflight", required=True, type=Path)
    args, rest = start.parse_known_args(argv)
    _check(not any(x.split("=")[0] in ("--seed", "--trial", "--stop") for x in rest)
           and all(x.strip() for x in rest), "Pass only the seven training paths")
    _check(os.getenv("SOFTWHERE_BACKEND") == "cpu" and os.getenv("TORCH_DEVICE_BACKEND_AUTOLOAD") == "0"
           and os.getenv("HF_HUB_OFFLINE") == "1" and os.getenv("WANDB_MODE") == "disabled",
           "Offline CPU settings required")
    out = args.preflight
    _check(out != Path(".") and not out.is_symlink(), "Invalid preflight directory")
    out.mkdir(mode=0o700, exist_ok=True)
    _check(not out.stat().st_mode & 0o077 and not (out / "inputs.json").exists(),
           "Use an empty private report destination")
    with TemporaryDirectory(dir=out) as scratch:
        os.environ.update(HF_HOME=scratch, HF_DATASETS_CACHE=scratch + "/arrow", TMPDIR=scratch,
                          HF_DATASETS_OFFLINE="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
                          HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false")
        result = _run(rest)
    path = out / "inputs.json"
    with open(path, "x", encoding="utf-8", opener=lambda name, flags: os.open(name, flags, 0o600)) as f:
        json.dump(result, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    _check(json.loads(path.read_bytes()) == dict(result, trials=list(TRIALS)), "Receipt mismatch")
    print(json.dumps(dict(utc=result["end_utc"], elapsed_s=result["elapsed_s"],
                          inputs_sha256=result["inputs_sha256"],
                          receipt_sha256=hashlib.sha256(path.read_bytes()).hexdigest())), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        import traceback
        frame = traceback.extract_tb(exc.__traceback__)[-1]
        safe = str(exc) if isinstance(exc, AuditError) else type(exc).__name__
        safe += f" in {frame.name} at line {frame.lineno}"
        print(f"Preflight rejected ({safe})", file=sys.stderr)
        raise SystemExit(1) from None
