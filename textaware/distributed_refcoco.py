"""Serialized four-rank, single-host diagnostic on RefCOCO development or engineering.

Run with torchrun, one process per chip. The score output directory is private.
Only report.json is aggregate. Registration and atomic per-batch receipts permit
explicit --resume with the same panel, decoder, sources and batch size.

A batch callable receives (model, processor, cases). Each case contains kwargs
for evaluate_pathways.evaluate_pair, with singleton device images. It returns
one ordered list of (ref, condition, metrics) per case. The final batch can be
short. Keep the same recipient object or an equal copy. No padding rows may be
returned. The driver never exports individual prompts, boxes or generations.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
import fcntl
from functools import lru_cache, partial
import gc
import importlib
import inspect
import json
import math
import os
from pathlib import Path
import re
import tempfile

import numpy as np
import torch

from device_utils import amp_autocast, cleanup_distributed, init_distributed, seed_all, synchronize
from lookwhere.dense_audit import digest as fingerprint
from lookwhere.dense_hybrid_latency import owner_turn
from textaware import evaluate_pathways as pathways
from textaware import evaluate_refcoco as native
from textaware.evaluate import checkpoint_spec, require_full_evaluation_reader, restore
from textaware.offline_profile import _seal, _together
from textaware.refcoco import digest, iou, load_manifest, pixels, prompt
from tools.replay_textaware import _consensus
from wandb_xprof import XProfCapture


RANKS = 4
NATIVE = tuple(pathways.NATIVE)
METRICS = pathways.METRICS
# The residual equations have no visual input when attention is disabled.
# Check this on the first full computation after each restore before any reuse.
REPEAT = {f"{source}_{role}": role for source in ("swapped", "wrong_image")
          for role in ("feedforward_only", "identity")}


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data-dir", "pilot", "lookwhere-checkpoint", "output"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--update", type=int, required=True)
    p.add_argument("--budget", type=int, choices=pathways.BUDGETS, default=72,
                   help="One physical NMS and extraction width per registered output directory")
    p.add_argument("--study", choices=("pathways", "refcoco"), default="pathways")
    p.add_argument("--mode", choices=("score", "profile"), default="score")
    p.add_argument("--profile-phase", choices=("prefill", "batch"), default="prefill")
    p.add_argument("--split", choices=("development", "engineering"), default="development")
    p.add_argument("--arms", nargs="+", choices=list("ABCDX"))
    p.add_argument("--seeds", nargs="+", type=int, choices=(42, 43), default=[42, 43])
    p.add_argument("--limit", type=int, help="Hash-ranked diagnostic recipient image count, at least four")
    p.add_argument("--batch-size", type=int, default=1, help="Expression pairs per call, two recipients per pair")
    p.add_argument("--decoder", help="batched for fixed-width decode_and_margin, or textaware.module:decode_batch")
    p.add_argument("--prompt-width", type=int, default=128, help="Fixed padded text width for --decoder batched")
    p.add_argument("--record-geometry", action="store_true", help="Keep private per-recipient budget receipts")
    p.add_argument("--resume", action="store_true", help="Verify and reuse complete score batches")
    p.add_argument("--parallel-score", action="store_true", help="Score disjoint batches on all ranks concurrently")
    p.add_argument("--reuse-vision", action="store_true", help="Check then reuse identical ordered projections")
    p.add_argument("--scalar-shadow", action="store_true",
                   help="Separate batched protocol. Measure scalar drift on first ranked pair per shard")
    p.add_argument("--cache-dir")
    p.add_argument("--device")
    args = p.parse_args(argv)
    if not args.arms:
        args.arms = list("BD" if args.study == "pathways" else "ACX")
    if args.study == "pathways" and not set(args.arms) <= {"B", "D"}:
        p.error("Pathway switches require gated B/D")
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.arms)) != len(args.arms):
        p.error("Duplicate seed or arm")
    if args.update <= 0 or args.batch_size <= 0 or (args.limit is not None and args.limit < RANKS):
        p.error("Invalid update, batch size or diagnostic limit")
    if args.mode == "profile" and (args.resume or len(args.seeds)*len(args.arms) != 1):
        p.error("Each standalone profile needs one seed, one arm and a fresh directory")
    if args.mode == "profile" and args.profile_phase == "prefill" and args.batch_size != 1:
        p.error("Prefill profiles cover one matched recipient. Use --profile-phase batch for full decoder batches")
    if args.mode != "profile" and args.profile_phase != "prefill":
        p.error("Select a profiling phase only in profile mode")
    if args.prompt_width <= 0:
        p.error("Prompt width must be positive")
    if args.decoder == "textaware.batched_refcoco:decode_and_margin":
        args.decoder = "batched"
    if args.record_geometry and (args.study != "refcoco" or args.mode != "score" or args.decoder != "batched"):
        p.error("Geometry capture requires a batched RefCOCO score run")
    if args.decoder and args.decoder != "batched" and not re.fullmatch(r"textaware[.][a-zA-Z_]\w*:[a-zA-Z_]\w*", args.decoder):
        p.error("Use batched or a textaware module with a named batch decoder")
    if args.parallel_score and args.mode != "score":
        p.error("Keep hardware captures isolated")
    if (args.reuse_vision or args.scalar_shadow) and args.decoder != "batched":
        p.error("Shadow and projection reuse require --decoder batched")
    if args.scalar_shadow and args.mode == "profile" and args.profile_phase != "batch":
        p.error("Scalar shadow is a batch-level check")
    if not args.output.name or args.output.is_symlink() or args.output.exists() != args.resume:
        p.error("Require a new output directory or an explicit resume of existing scores")
    for src in (args.data_dir, args.pilot, args.lookwhere_checkpoint, args.cache_dir):
        if src and args.output.resolve().is_relative_to(Path(src).resolve()):
            p.error("Keep the output separate from immutable inputs")
    return args


def panel(rows, split, limit=None):
    """Bind donors on the entire eligible split BEFORE limiting or sharding."""
    if split not in ("development", "engineering") or any(r["split"] != split for r in rows):
        raise ValueError("Unexpected split")
    rows = [r for r in rows if r["pairs"]]
    donors, groups = pathways.donor_plan(rows)
    n = len(rows) if limit is None else limit
    if not RANKS <= n <= len(rows):
        raise ValueError("Insufficient eligible paired images for requested panel")
    selected = range(len(rows))
    if limit is not None:
        order = sorted(selected, key=lambda i: fingerprint(["refcoco-diagnostic-v1", rows[i]["sha256"]]))
        selected = sorted(order[:n])
    indices = list(selected)
    for i in indices:
        seen = set()
        for pair in rows[i]["pairs"]:
            if (len(pair) != 2 or pair[0] == pair[1]
                    or any(type(j) is not int or j in seen or not 0 <= j < len(rows[i]["expressions"])
                           for j in pair)):
                raise ValueError("Overlapping or invalid pairs")
            seen.update(pair)
    # Retain all eligible rows for wrong-image retrieval, even for a restricted diagnostic.
    return rows, indices, donors.tolist(), np.unique(groups[indices], return_inverse=True)[1]


def batches(data, rank, size):
    rows, indices, _, _ = data
    tasks = [(i, j) for i in indices[rank::RANKS] for j in range(len(rows[i]["pairs"]))]
    return [tasks[k:k+size] for k in range(0, len(tasks), size)]


def _cases(data, tasks, read, device, parity, budget=72):
    rows, _, donors, _ = data
    resident = {}

    def load(i):
        if i not in resident:
            resident[i] = read(i).unsqueeze(0).to(device)
        return resident[i]

    cases = []
    for i, j in tasks:
        row = rows[i]
        refs = [row["expressions"][idx] for idx in row["pairs"][j]]
        cases.append(dict(image=load(i), wrong_image=load(donors[i]), row={"size": row["size"]},
                          refs=refs, budget=budget, parity=parity and not cases))
    return cases


def decode_batch(model, processor, cases):
    """Reference implementation of the adapter contract."""
    return [pathways.evaluate_pair(model, processor, **case) for case in cases]


def native_batch(model, processor, cases):
    return [pathways.evaluate_native_pair(model, processor, **case) for case in cases]


def _metric(entry, output):
    """Use the #68 strict box codec. Discard tokens, text and reference scores here."""
    if (not all(math.isfinite(output[k]) for k in ("true_logp", "foil_logp", "margin_nats"))
            or output["margin_nats"] != output["true_logp"] - output["foil_logp"]
            or not 1 <= len(output["tokens"]) <= 24 or output["at_limit"] != (len(output["tokens"]) == 24)):
        raise ValueError("Invalid batched decoder result")
    box, error = entry["frame"].parse(output["text"])
    overlap = iou(box, entry["ref"]["box"])
    return dict(valid=box is not None, correct=overlap >= 0.5, iou=overlap, at_limit=output["at_limit"],
                bad_syntax=error == "syntax", bad_extent=error == "nonpositive_extent",
                outside_image=error == "outside_image", margin_nats=output["margin_nats"])


def _greedy(model, item, media):
    ids = model.generate(**item, visual_tokens=media, max_new_tokens=24, do_sample=False, use_cache=False)
    return ids[0, item["input_ids"].size(1):].tolist()


def _empty_with_marker(model, tok, entry):
    """Exact scalar fallback for decoders predating marker-only media masking."""
    item = entry["item"]
    tokens = _greedy(model, item, None)
    true = native.score(model, tok, item, None, entry["target"])
    foil = native.score(model, tok, item, None, entry["foil"])
    return dict(tokens=tokens, text=tok.decode(tokens, skip_special_tokens=True), at_limit=len(tokens) == 24,
                true_logp=true, foil_logp=foil, margin_nats=true-foil)


def _batched(model, processor, cases, args, decode, *, reuse=False):
    """Native singleton selections, then one static two-recipient decoder batch per condition.

    Padding repeats a valid recipient. It is never scored or committed, and
    does not affect which pairs are selected. Compare tokens before discarding.
    """
    gated = args.study == "pathways"
    if reuse and (not gated or any(c["parity"] for c in cases)):
        raise ValueError("Invariant reuse requires an earlier checked pathway batch")
    conditions = pathways.CONDITIONS if gated else pathways.NATIVE
    tok = processor.tokenizer
    capture = getattr(args, "record_geometry", False)
    extra = {"audit": True} if capture else {}
    def reference(c):
        return pathways.prepare_pair(model, processor, conditions=conditions, **extra, **c)

    if getattr(args, "reuse_vision", False):
        from textaware.refcoco_reuse import prepare_batch
        entries = prepare_batch(model, processor, cases, gated=gated, audit=capture, reference=reference)
    else:
        entries = [e for c in cases for e in reference(c)]
    count = len(entries)
    if not 0 < count <= 2*args.batch_size:
        raise ValueError("Invalid decoder batch length")
    padded = entries + [entries[-1]]*(2*args.batch_size-count)
    targets = [e["target"] for e in padded]
    foils = [e["foil"] for e in padded]
    visuals = {source: torch.cat([e["media"][source] for e in padded]) if source != "none" else None
               for source in entries[0]["media"]}
    raw = {}
    for name, (source, attn, ff) in conditions.items():
        if reuse and name in REPEAT:
            raw[name] = raw[REPEAT[name]]
            continue
        switch = pathways.pathway_switch(model, attention=attn, feedforward=ff) if gated else nullcontext()
        with switch:
            prompts = [e["text" if name == "text_only" else "cpu"] for e in padded]
            options = dict(prompt_width=args.prompt_width)
            if name == "no_media":
                if "marker_only" not in inspect.signature(decode).parameters:
                    raw[name] = [_empty_with_marker(model, tok, e) for e in entries]
                    continue
                options["marker_only"] = True
            output = decode(model, tok, prompts, visuals[source], targets, foils, **options)
            if len(output) != len(padded):
                raise ValueError("Decoder returned an incomplete or enlarged batch")
            raw[name] = output[:count]
            shadow = getattr(args, "scalar_shadow", False)
            if name == "matched" or (name == "swapped" and shadow):
                for j, entry in enumerate(entries):
                    if cases[j//2]["parity"]:
                        baseline = _greedy(model, entry["item"], entry["media"][source])
                        if shadow:
                            item = _disagreement(entry, tok, baseline, output[j])
                            cases[j//2].setdefault("shadow", {}).setdefault(name, []).append(item)
                        elif baseline != output[j]["tokens"]:
                            raise ValueError("Batched matched tokens differ from scalar generation")
    records = [[] for _ in cases]
    for j, entry in enumerate(entries):
        for left, right in pathways.invariants(conditions, entry["same"]):
            if raw[left][j] != raw[right][j]:
                raise ValueError(f"Batched token or score mismatch: {left} vs {right}")
        for name in conditions:
            records[j//2].append((entry["ref"], name, _metric(entry, raw[name][j])))
        if capture:
            from textaware.refcoco_details import detail
            metrics = {key: item for _, key, item in records[j//2][-len(conditions):]}
            cases[j//2].setdefault("details", []).append(detail(entry, entries[j ^ 1], metrics, args.budget))
    return records


def _adapter(args):
    if not args.decoder:
        return decode_batch if args.study == "pathways" else native_batch
    if args.decoder == "batched":
        from textaware.batched_refcoco import decode_and_margin

        def batched(model, processor, cases, *, reuse=False):
            return _batched(model, processor, cases, args, decode_and_margin, reuse=reuse)

        return batched
    module, name = args.decoder.split(":")
    fn = getattr(importlib.import_module(module), name)
    inspect.signature(fn).bind(None, None, [])
    return fn


def _outcomes(records, cases, names, arm, *, reduce=True):
    """Validate each paired recipient before reducing to private pair means."""
    result = []
    for case, paired in zip(cases, records, strict=True):
        sides = []
        for (ref, name), (actual, label, metrics) in zip(
            ((r, k) for r in case["refs"] for k in names), paired, strict=True
        ):
            if ref != actual or name != label:
                raise ValueError("Unexpected recipient or condition order")
            row = [metrics[k] for k in METRICS]
            correct, valid, overlap, limit, syntax, extent, outside, margin = row
            if (any(type(v) not in (bool, int, float) or not math.isfinite(v) for v in row)
                    or any(v not in (0, 1) for v in (correct, valid, limit, syntax, extent, outside))
                    or valid + syntax + extent + outside != 1 or not 0 <= overlap <= 1
                    or (not valid and overlap != 0) or correct != (overlap >= 0.5)):
                raise ValueError("Invalid free-decoding outcome")
            sides.append(row)
        values = np.array(sides, dtype=np.float64).reshape(2, len(names), len(METRICS))
        for left, right in pathways.invariants(names, arm in ("A", "B")):
            if not np.array_equal(values[:, names.index(left)], values[:, names.index(right)]):
                raise ValueError(f"Pathway control mismatch: {left} vs {right}")
        result.append((values.mean(axis=0) if reduce else values).tolist())
    return result


def _write(path, value):
    """Interrupted writes leave an uncommitted temporary, never a partial receipt."""
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        json.dump(value, stream, allow_nan=False, sort_keys=True)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(stream.name, path)


def _read(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("Missing or unsafe receipt")
    return json.loads(path.read_text())


def _register(args, data, decoder):
    audit = digest(args.data_dir/"audit.json")
    teacher = digest(args.lookwhere_checkpoint)
    specs, hashes, checkpoints, common = {}, {}, {}, None
    for seed in args.seeds:
        for arm in args.arms:
            spec = checkpoint_spec(args, seed, arm, teacher, update=args.update)
            protocol = spec[-1]
            require_full_evaluation_reader(protocol)
            if (protocol.get("dataset") != "refcoco" or protocol["manifest"] != audit
                    or protocol["engineering"] != (args.split == "engineering")):
                raise ValueError("Wrong training split or dataset audit")
            settings = {k: v for k, v in protocol.items() if k not in ("study_id", "seed")}
            if common is not None and common != settings:
                raise ValueError("Incompatible training schedules")
            common = settings
            tag = f"{seed}-{arm}"
            specs[tag] = spec
            checkpoints[tag] = digest(spec[1])
            hashes[tag] = fingerprint([checkpoints[tag], spec[2], spec[3], protocol])
    rows, indices, donors, _ = data
    source = [digest(inspect.getfile(inspect.unwrap(f))) for f in (main, decoder, pathways.evaluate_pair, native.evaluate,
                                                  restore, load_manifest, pathways.pathway_switch)]
    if args.decoder == "batched":
        from textaware.batched_refcoco import decode_and_margin
        source.append(digest(inspect.getfile(inspect.unwrap(decode_and_margin))))
    here = Path(__file__).resolve().parent
    source.extend(digest(here/name) for name in ("model.py", "config.py", "vision.py", "train.py",
                                                "pilot.py", "data.py", "offline.py", "paired_stats.py"))
    source.extend(digest(here.parent/"lookwhere"/name) for name in ("patch_selection.py", "modeling.py",
                                                                   "stage2_model.py", "device_utils.py"))
    source.append(digest(here / "precision.py"))
    if getattr(args, "record_geometry", False):
        source.extend(digest(here / name) for name in ("refcoco_details.py", "refcoco_budget.py"))
    protocol = dict(reuse_vision=bool(getattr(args, "reuse_vision", False)),
                    scalar_shadow=bool(getattr(args, "scalar_shadow", False)),
                    parallel_score=bool(getattr(args, "parallel_score", False)))
    if protocol["reuse_vision"]:
        source.append(digest(here / "refcoco_reuse.py"))
    reg = dict(**protocol, record_geometry=getattr(args, "record_geometry", False), study=args.study, mode=args.mode, phase=args.profile_phase if args.mode == "profile" else None,
               world_size=RANKS, split=args.split, limit=args.limit, images=len(indices), budget=args.budget,
               audit=audit, teacher=teacher, update=args.update, batch_size=args.batch_size,
               decoder=args.decoder or decoder.__name__, prompt_width=args.prompt_width,
               tags=list(specs), code=fingerprint(source),
               checkpoints=checkpoints, specs=hashes,
               panel=fingerprint([[i, rows[i]["sha256"], donors[i], rows[i]["pairs"]] for i in indices]),
               pairs=sum(len(rows[i]["pairs"]) for i in indices))
    return reg, specs


@contextmanager
def _workspace(args, ctx, reg):
    """One torchrun job may own this private directory. Never reuse turn receipts."""
    output = args.output
    descriptor = None
    try:
        with _together(ctx.device, "registration"):
            if ctx.is_main:
                if not args.resume:
                    output.mkdir(mode=0o700, parents=True)
                descriptor = os.open(output, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
                fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
                record = output/"registration.json"
                if args.resume:
                    if _read(record) != reg:
                        raise ValueError("Refusing to mix registrations on resume")
                else:
                    _write(record, reg)
                # All following owner handoffs are host-only, including profiling.
                attempt = len(list(output.glob("turn-*")))
                (output/f"turn-{attempt:06d}").mkdir(mode=0o700)
        yield max(output.glob("turn-*"))
    finally:
        if descriptor is not None:
            os.close(descriptor)


def _part(path, binding, shape):
    record = _read(path)
    if type(record.get("reuse")) is not bool or record["sha256"] != fingerprint(
        [binding, record["values"], record["reuse"]]
    ):
        raise ValueError("Mismatched or damaged score batch")
    values = np.asarray(record["values"], dtype=float)
    if values.shape != shape or not np.isfinite(values).all():
        raise ValueError("Invalid score batch")
    return values, record["reuse"]


def _parts(root, reg, tag, rank, data):
    folder = root/tag/f"rank-{rank}"
    if folder.is_symlink() or folder.parent.is_symlink():
        raise ValueError("Unexpected symlink in score directory")
    work = batches(data, rank, reg["batch_size"])
    parts = [(folder/f"batch-{j:06d}.json", fingerprint([reg, tag, rank, j, tasks]), tasks)
             for j, tasks in enumerate(work)]
    if set(folder.glob("*.json")) - {p for p, _, _ in parts}:
        raise ValueError("Unexpected extra score batch")
    return parts


def _conditions(reg):
    return tuple(pathways.CONDITIONS) if reg["study"] == "pathways" else NATIVE


def _run_batch(model, processor, cases, decoder, device):
    budget = cases[0]["budget"]
    if budget not in pathways.BUDGETS or any(c["budget"] != budget for c in cases):
        raise ValueError("Mixed or unsupported physical budgets")
    width = pathways.physical_budget(model, budget) if budget != 72 else nullcontext()
    with width, torch.inference_mode(), amp_autocast(device):
        return [list(pair) for pair in decoder(model, processor, cases)]


def _details(path, binding, values, reg, payload=None):
    if not reg.get("record_geometry"):
        return
    from textaware.refcoco_details import validate
    side = path.with_suffix(".details")
    if payload is not None:
        _write(side, dict(binding=binding, payload=payload, sha256=fingerprint([binding, payload])))
    validate(_read(side), binding, values, _conditions(reg), METRICS, reg["budget"])


def _disagreement(entry, tok, baseline, generated):
    """Compare unpadded singleton decoding without publishing token IDs or text."""
    if not 1 <= len(baseline) <= 24:
        raise ValueError("Invalid scalar shadow length")
    boxes = [entry["frame"].parse(t)[0] for t in
             (tok.decode(baseline, skip_special_tokens=True), generated["text"])]
    x, y = (iou(b, entry["ref"]["box"]) for b in boxes)
    return dict(tokens=baseline != generated["tokens"], box=boxes[0] != boxes[1],
                correct=(x >= .5) != (y >= .5), abs_iou=abs(x-y))


def _shadow(path, binding, payload=None):
    dest = path.with_suffix(".shadow")
    if payload is not None:
        _write(dest, dict(pairs=payload, sha256=fingerprint([binding, payload])))
    record = _read(dest)
    pairs = record["pairs"]
    if record["sha256"] != fingerprint([binding, pairs]) or set(pairs) != {"matched", "swapped"}:
        raise ValueError("Scalar shadow binding or conditions changed")
    for rows in pairs.values():
        if len(rows) != 2:
            raise ValueError("Missing shadow recipient")
        for row in rows:
            if (set(row) != {"tokens", "box", "correct", "abs_iou"}
                    or any(type(row[k]) is not bool for k in ("tokens", "box", "correct"))
                    or not 0 <= row["abs_iou"] <= 1):
                raise ValueError("Invalid shadow comparison")
    return pairs


def _score(args, ctx, tag, spec, data, reg, decoder, read):
    rank, names = ctx.rank, _conditions(reg)
    if reg.get("reuse_vision"):
        from textaware.refcoco_reuse import resident_reader
        read = resident_reader(read, ctx.device)
    work = _parts(args.output, reg, tag, rank, data)
    work[0][0].parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    model = None
    reused = 0
    for j, (path, binding, tasks) in enumerate(work):
        if path.exists() or path.is_symlink():
            if not args.resume:
                raise ValueError("Unexpected preexisting batch")
            values, _ = _part(path, binding, (len(tasks), len(names), len(METRICS)))
            _details(path, binding, values, reg)
            if reg.get("scalar_shadow") and j == 0:
                _shadow(path, binding)
            reused += 1
        else:
            first = model is None
            if first:
                seed_all(int(tag[:2]), ctx.device)
                model, processor = restore(spec, ctx.device)
            cases = _cases(data, tasks, read, ctx.device, parity=first, budget=reg["budget"])
            reuse = not first and reg.get("decoder") == "batched" and reg["study"] == "pathways"
            call = partial(decoder, reuse=True) if reuse else decoder
            records = _run_batch(model, processor, cases, call, ctx.device)
            synchronize(ctx.device)
            values = _outcomes(records, cases, names, tag[-1])
            if reg.get("record_geometry"):
                _details(path, binding, values, reg, [c["details"] for c in cases])
            if reg.get("scalar_shadow") and j == 0:
                _shadow(path, binding, cases[0]["shadow"])
            _write(path, dict(sha256=fingerprint([binding, values, reuse]), values=values, reuse=reuse))
            del cases, records
        if j == 0 or (j+1) % 25 == 0 or j+1 == len(work):
            print(f"{tag} rank {rank} batches {j+1}/{len(work)} reused {reused}", flush=True)


def _merge(root, data, reg):
    rows, indices, _, groups = data
    names = _conditions(reg)
    scores = {}
    copies = 0
    shadow = {}
    for tag in reg["tags"]:
        expected = {f"rank-{r}" for r in range(RANKS)}
        if {p.name for p in (root/tag).glob("rank-*")} != expected:
            raise ValueError("Incomplete or duplicate rank coverage")
        per_image = {i: [] for i in indices}
        for rank in range(RANKS):
            for number, (path, binding, tasks) in enumerate(_parts(root, reg, tag, rank, data)):
                values, reused = _part(path, binding, (len(tasks), len(names), len(METRICS)))
                _details(path, binding, values, reg)
                if reg.get("scalar_shadow") and number == 0:
                    shadow.setdefault(tag, []).append(_shadow(path, binding))
                if reused:
                    if number == 0 or reg["study"] != "pathways" or reg["decoder"] != "batched":
                        raise ValueError("Unexpected invariant reuse")
                    copies += 2 * len(tasks) * len(REPEAT)
                for (i, j), mean in zip(tasks, values, strict=True):
                    if j != len(per_image[i]):
                        raise ValueError("Repeated or skipped pair")
                    per_image[i].append(mean)
        if any(len(per_image[i]) != len(rows[i]["pairs"]) for i in indices):
            raise ValueError("Incomplete image coverage")
        scores[tag] = np.stack([np.mean(per_image[i], axis=0) for i in indices])
    if reg["study"] == "pathways":
        result = pathways.summarize(scores, groups)
        unit, clusters = "donor_group", len(np.unique(groups))
    else:
        means = {tag: {name: dict(zip(METRICS, v.tolist(), strict=True))
                       for name, v in zip(names, s.mean(0), strict=True)} for tag, s in scores.items()}
        acc = {(int(tag[:2]), tag[-1], name): s[:, j, 0]
               for tag, s in scores.items() for j, name in enumerate(names)}
        arms = {key[-1] for key in scores}
        result = dict(means=means, contrasts={k: native.contrasts(acc, k) for k, v in native.CONNECTORS.items()
                                            if set(v) <= arms})
        unit, clusters = "image", len(indices)
    if shadow:
        result["scalar_shadow"] = {
            tag: {
                name: dict(recipients=2*RANKS, **{
                    field: sum(row[field] for group in groups_ for row in group[name])
                    for field in ("tokens", "box", "correct", "abs_iou")})
                for name in ("matched", "swapped")}
            for tag, groups_ in shadow.items()}
    outcomes = 2*reg["pairs"]*len(names)*len(scores)
    return dict(status="diagnostic", study=reg["study"], split=reg["split"], limit=reg["limit"],
                source_images=len(set(indices).union(data[2][i] for i in indices)),
                update=reg["update"], budget=reg["budget"], checkpoints=reg["checkpoints"], audit=reg["audit"],
                registration_sha256=fingerprint(reg), images=len(indices), pairs=reg["pairs"],
                recipients=2*reg["pairs"], outcomes=outcomes, decodes=outcomes-copies, invariant_copies=copies,
                bootstrap=dict(unit=unit, clusters=clusters, draws=20000, seed=42), **result)


@torch.inference_mode()
def _profile(args, ctx, tag, spec, data, reg, decoder, read):
    """Stage once. Repeat one rank-local input. Never mix traces with score receipts."""
    rank, device = ctx.rank, ctx.device
    tasks = batches(data, rank, reg["batch_size"])[0]
    if len(tasks) != reg["batch_size"]:
        raise ValueError("Insufficient pairs for a full profile batch")
    seed_all(int(tag[:2]), device)
    model, processor = restore(spec, device)
    cases = _cases(data, tasks, read, device, parity=False, budget=reg["budget"])
    if args.profile_phase == "prefill":
        # Exactly one native matched recipient, including visual selection and extraction.
        item = cases[0]
        inputs = {k: v[None].to(device) for k, v in
                  prompt(processor, item["refs"][0]["text"], visual=True).items()}

        def step():
            width = pathways.physical_budget(model, reg["budget"]) if reg["budget"] != 72 else nullcontext()
            with width, amp_autocast(device):
                result = model(**inputs, pixel_values=item["image"], use_cache=False, logits_to_keep=1)
                if result.patch_indices.shape != (1, reg["budget"]):
                    raise ValueError("Profile selected an unexpected number of patches")
                return result.logits[:, -1]
    else:
        def step():
            return _run_batch(model, processor, cases, decoder, device)

    label = f"textaware_{tag[-1]}_r{rank}"
    results = []
    for _ in range(3):
        results.append(step())
        synchronize(device)
    with XProfCapture(device, label, 8, enabled=True, start_step=3, active_steps=5,
                      profile_dir=args.output / f"rank-{rank}") as trace:
        for i in range(3, 8):
            with trace.step_context(i, label=label):
                results.append(step())
    synchronize(device)
    if args.profile_phase == "prefill":
        if not torch.isfinite(results[0]).all().item() or not all(torch.equal(x, results[0]) for x in results[1:]):
            raise ValueError("Unstable profiled logits")
    else:
        verified = [_outcomes(x, cases, _conditions(reg), tag[-1], reduce=False) for x in results]
        if any(x != verified[0] for x in verified[1:]):
            raise ValueError("Unstable profiled batch")


def run(args, ctx):
    if (not ctx.enabled or ctx.world_size != RANKS or ctx.rank != ctx.local_rank
            or ctx.device.type != "tpu" or ctx.backend != "tpu_dist"):
        raise ValueError("Expected one standalone four-rank TorchTPU host")
    decoder = _adapter(args)
    data = panel(load_manifest(args.data_dir, args.split), args.split, args.limit)
    reg, specs = _register(args, data, decoder)
    _consensus([reg, str(args.output.resolve()), args.resume], ctx)

    @lru_cache(maxsize=8)
    def read(i):
        return pixels(args.data_dir, data[0][i])

    with _workspace(args, ctx, reg) as turns:
        key = fingerprint(reg)
        for index, (tag, spec) in enumerate(specs.items()):
            if reg.get("parallel_score"):
                # This path owns disjoint score files. Never overlap XProf sessions.
                with _together(ctx.device, f"parallel scoring {tag}"):
                    _score(args, ctx, tag, spec, data, reg, decoder, read)
                    gc.collect()
                    synchronize(ctx.device)
                continue
            for rank in range(RANKS):
                with owner_turn(turns, index*RANKS+rank, ctx.rank, key, timeout=86400) as owner:
                    if owner:
                        handler = _profile if args.mode == "profile" else _score
                        handler(args, ctx, tag, spec, data, reg, decoder, read)
                        gc.collect()
                        synchronize(ctx.device)
        with _together(ctx.device, "readback"):
            if ctx.is_main:
                if digest(args.data_dir/"audit.json") != reg["audit"] or _read(args.output/"registration.json") != reg:
                    raise ValueError("Source registration changed")
                if any(digest(spec[1]) != reg["checkpoints"][tag] for tag, spec in specs.items()):
                    raise ValueError("Checkpoint changed during replay")
                if args.mode == "profile":
                    tag, = reg["tags"]
                    info = dict(arm=tag[-1], seed=int(tag[:2]), phase="prefill" if args.profile_phase == "prefill"
                                else "offline", world_size=RANKS, warmup=3, active=5, budget=reg["budget"],
                                registration_sha256=key,
                                recipients_per_step=1 if args.profile_phase == "prefill" else 2*args.batch_size)
                    _seal(args.output, info, f"textaware_{tag[-1]}")
                else:
                    result = _merge(args.output, data, reg)
                    output = args.output/"report.json"
                    if output.exists() or output.is_symlink():
                        if not args.resume or _read(output) != result:
                            raise ValueError("Existing aggregate differs")
                    else:
                        _write(output, result)
                print(f"Verified {args.study} {args.mode} across four ranks", flush=True)


def main(argv=None):
    args = parse(argv)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", WANDB_MODE="disabled")
    ctx = init_distributed(args.device)
    try:
        run(args, ctx)
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
