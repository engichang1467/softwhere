"""Compare two RefCOCO v1 runs at the same AdamW boundaries.

Use identical shared selector, horizon, data and save cadence (save the pause
in both runs). --pause and --update count optimizer updates. Give --logs and
--exit-files in full, prefix, continuation order for a verified restart.
Without those receipts this is a state comparison only. Batch fingerprints
reconstruct the expected sampler indices, not observed worker reads.

CPU by default. The optional --accelerator pass cold-loads one model at a
time and checks a single training-only engineering prompt, without scoring
its target. JSON excludes sample contents, token IDs and local paths.
"""
from __future__ import annotations

import gc
import hashlib
import json
import os
import re
import sys
from pathlib import Path
from types import SimpleNamespace

if __name__ == "__main__":
    os.environ.update(HF_HUB_OFFLINE="1", WANDB_MODE="disabled")
    if not any(arg.split("=")[0] == "--accelerator" for arg in sys.argv[1:]):
        os.environ.update(SOFTWHERE_BACKEND="cpu", TORCH_DEVICE_BACKEND_AUTOLOAD="0", TPU_VISIBLE_CHIPS="")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from textaware import refcoco
from tools import check_refcoco_precision as audit
from tools import textaware_recovery_audit as rec
from tools.textaware_recovery_audit import _bytes, _check, _sha


def _rows(root, p, arm):
    split = "engineering" if p["engineering"] else "fit"
    count = audit._cursor(p, 0, root / "audit.json")["alignment_rows"]
    # Only construct the index. No __getitem__, image decoding or tokenization.
    alignment = refcoco.Alignment(None, root, p["max_seq_len"], arm=arm, split=split)
    rows = alignment.images.rows
    _check(len(rows) == p["examples"] and 2 * sum(len(row["pairs"]) for row in rows) == count,
           "alignment_manifest")
    offset = 0
    for index, row in enumerate(rows):
        for i, j in row["pairs"]:
            _check(type(i) is type(j) is int and i != j and 0 <= min(i, j)
                   and max(i, j) < len(row["expressions"]), "invalid_pair")
            _check(alignment.indices[offset:offset + 2] == [(index, i, j), (index, j, i)], "pair_order")
            offset += 2
    _check(len(alignment) == offset == count, "alignment_size")
    _check(rec._file(root / "audit.json") == p["manifest"], "manifest_changed")
    return alignment.indices


def _batches(p, rows, pause, end):
    """Independent linear permutation, with DistributedSampler stripes and dropped tails."""
    n = len(rows)
    batch, acc, world = p["batch_size"], p["grad_acc_steps"], p["world_size"]
    batches = n // batch
    _check(batches > 0, "empty_epoch")
    result = {}
    for update in sorted({1, pause, pause + 1, end, end + 1}):
        if update > p["max_steps"]:
            continue
        first = (update - 1) * acc
        ids = []
        last_epoch = None
        for micro in range(first, first + acc):
            epoch, pos = divmod(micro, batches)
            if epoch != last_epoch:
                order = torch.randperm(n, generator=torch.Generator().manual_seed(p["seed"] + epoch))
                last_epoch = epoch
            ids.extend(order[pos * batch:(pos + 1) * batch].tolist())
        sampler = rec._indices(dict(p, examples=n), update - 1)
        _check((sampler["epoch"], sampler["microbatch_in_epoch"]) == divmod(first, batches)
               and len(ids) == sampler["images"] == p["effective_batch"]
               and sampler["global_sha256"] == _sha(ids)
               and sampler["rank_sha256"] == [_sha(ids[r::world]) for r in range(world)]
               and sampler["first_microbatch_sha256"] == _sha(ids[:batch]), "sampler_disagreement")
        result[str(update)] = dict(
            sampler, last_microbatch_sha256=_sha(ids[-batch:]),
            first_pairs_sha256=_sha([p["manifest"], [rows[i] for i in ids[:batch]]]),
            last_pairs_sha256=_sha([p["manifest"], [rows[i] for i in ids[-batch:]]]),
        )
    return result


def _inventory(ctx, pause, end):
    run, p = ctx[:2]
    args = rec._json(run / "config.json")["args"]
    stop, save = args["stop_after_updates"], args["save_steps"]
    _check(type(save) is int and save > 0 and (stop is None or type(stop) is int and stop > 0)
           and min(stop or p["max_steps"], p["max_steps"]) == end, "execution_limit")
    points = sorted({*range(save, end, save), end})
    _check(pause in points, "save_pause_in_both_runs")
    _check({f"checkpoint_{u * p['grad_acc_steps']}.pt" for u in points}
           == {path.name for path in run.glob("checkpoint_*.pt")}, "checkpoint_inventory")
    return points


def _history(ctx, pause, end, resumed):
    run, p, _, _, _, cadence, _ = ctx
    lines = (run / "metrics.jsonl").read_bytes().splitlines(keepends=True)
    _check(len(lines) == end and lines[-1].endswith(b"\n"), "history_length")
    rows = []
    for i, line in enumerate(lines, 1):
        row = json.loads(line, object_pairs_hook=rec._object)
        # The auditor validates all fields and gate/probe values at checkpoints.
        _check(row["train/step"] == i and 0 < row["train/text_length"] <= p["max_seq_len"]
               and "train/diversity_loss" in row, "history_row")
        probes = i == 1 or (i % cadence == 0 if cadence else resumed and i == pause + 1)
        _check(("probe/answer_head_grad" in row) == probes, "history_probes")
        if i in (1, end) or resumed and i == pause:
            _check(row["train/parameter_delta_l2"] > 0, "missing_update_delta")
        # Boundary-only parameter deltas and a launch-only probe (no periodic
        # cadence) need not exist in the uninterrupted run at interior steps.
        rows.append({k: v for k, v in row.items()
                     if (k.startswith("train/") and k != "train/peak_allocated_bytes"
                         and (k != "train/parameter_delta_l2" or i in (1, end)))
                     or (k.startswith("probe/") and (cadence or i == 1))})
    return rows


def _distinct(paths):
    _check(len({(s.st_dev, s.st_ino) for s in (Path(f).stat() for f in paths)}) == len(paths),
           "reused_artifact")


def _saved_path(value, run, step):
    # Logs may use paths relative to the trainer's working directory.
    file = run / f"checkpoint_{step}.pt"
    recorded = Path(value)
    if recorded.is_absolute() or recorded.exists():
        return recorded.resolve() == file.resolve()
    return len(recorded.parts) >= 4 and recorded.parts[-4:] == file.parts[-4:]


def _launches(logs, exits, runs, p, n, pause, end, histories):
    if logs is None:
        _check(exits is None, "missing_logs")
        return None
    _check(len(logs) == 3 and (exits is None or len(exits) == 3), "launch_count")
    _distinct([*logs, *(exits or [])])
    if exits is not None:
        _check(all(Path(f).read_text().strip() == "0" for f in exits), "launch_exit")
    acc = p["grad_acc_steps"]
    evidence = []
    for i, (path, start, stop) in enumerate(zip(logs, (0, 0, pause), (end, pause, end), strict=True)):
        run = runs[int(i > 0)]
        content = Path(path).read_bytes()
        log = content.decode(errors="replace")
        _check(not re.search(r"SLICE_FAILURE|Traceback|SIGSEGV|core dumped|ChildFailedError", log, re.I),
               "launch_failure")
        header = rf"run {re.escape(run.name)} on tpu(?::\d+)? x4, per-rank batch {p['batch_size']//4}\b"
        starts = list(re.finditer(header, log))
        saves = list(re.finditer(r"saved ([^\n\r]*?checkpoint_(\d+)\.pt)\s*$", log, re.M))
        resumes = list(re.finditer(r"resumed ([^\n\r]*?checkpoint_(\d+)\.pt) at micro-step (\d+), "
                                   r"master origin (\S+)", log))
        _check(len(starts) == len(saves) == 1
               and len(resumes) == len(re.findall(r"\bresumed .*? at micro-step ", log)) == int(i == 2)
               and _saved_path(saves[0][1], run, stop * acc),
               "launch_boundary")
        steps = list(re.finditer(r"epoch (\d+) step (\d+) loss (\S+)", log))
        _check([int(m[2]) for m in steps] == list(range(start + 1, stop + 1))
               and starts[0].start() < steps[0].start() <= steps[-1].start() < saves[0].start(),
               "launch_updates")
        if i == 2:
            resume, = resumes
            _check(starts[0].start() < resume.start() < steps[0].start()
                   and int(resume[2]) == int(resume[3]) == pause * acc and resume[4] == "fresh"
                   and Path(resume[1]).parent == Path(saves[0][1]).parent
                   and resume[1] == prefix_path, "wrong_resume")
        elif i == 1:
            prefix_path = saves[0][1]
        for m in steps:
            u = int(m[2])
            _check(int(m[1]) == (u * acc - 1) // (n // p["batch_size"])
                   and m[3] == format(histories[int(i > 0)][u - 1]["train/loss"], ".4f"),
                   "launch_metrics")
        evidence.append(dict(first=start + 1, last=stop, log_sha256=hashlib.sha256(content).hexdigest()))
    return dict(segments=evidence, exits_verified=exits is not None)


def _point(contexts, update):
    left, right = [audit._snapshot(*ctx, update=update, require_v1=True) for ctx in contexts]
    a, b = left[0], right[0]
    _check(a["origin"] == b["origin"] == "fresh", "nonfresh_master")
    weight = a["tensors_sha256"] == b["tensors_sha256"]
    optimizer = a["optimizer_sha256"] == b["optimizer_sha256"]
    scheduler = a["scheduler_sha256"] == b["scheduler_sha256"]
    fields = ("checkpoint_sha256", "tensors_sha256", "optimizer_sha256", "scheduler_sha256",
              "metrics_sha256", "optimizer_step_counts", "next_lr")
    result = dict(updates=update, microbatches=a["microbatches"], elements=a["elements"],
                  leaves=a["optimizer_states"], weights_exact=weight, optimizer_exact=optimizer,
                  scheduler_exact=scheduler, exact=weight and optimizer and scheduler,
                  uninterrupted={k: a[k] for k in fields}, resumed={k: b[k] for k in fields})
    if not result["exact"]:
        result["drift"] = audit._drift(left, right)
    return result


def _check_sites(sites):
    _check(sites.shape == (1, 72) and sites.dtype in (torch.int32, torch.int64)
           and 0 <= int(sites.min()) and int(sites.max()) < 1369, "site_range")
    xy = torch.stack((sites[0] // 37, sites[0] % 37), dim=-1)
    blocked = (xy[:, None] - xy[None, :]).abs().amax(-1) < 2
    _check(int(blocked.sum()) == 72, "site_spacing")


def _tokens(ids, prompt, eos, vocab):
    length = prompt.size(1)
    _check(ids.ndim == 2 and ids.size(0) == 1 and ids.dtype == torch.long
           and torch.equal(ids[:, :length], prompt), "generation_prefix")
    new = ids[0, length:].tolist()
    stops = [eos] if type(eos) is int else eos
    _check(isinstance(stops, (tuple, list)) and stops and all(type(i) is int and 0 <= i < vocab for i in stops)
           and 1 <= len(new) <= 24 and all(0 <= i < vocab for i in new)
           and all(i not in stops for i in new[:-1]) and (new[-1] in stops or len(new) == 24), "generation_eos")
    return new, new[-1] in stops


@torch.inference_mode()
def _cold(spec, device, seed, digest, row, pixels):
    from device_utils import amp_autocast, seed_all, synchronize
    from textaware.evaluate import restore

    seed_all(seed, device)
    model, processor = restore(spec, device, precision="auto")
    leaves = {part + "." + k: t for part in ("resampler", "xattn_blocks")
              for k, t in getattr(model, part).state_dict().items()}
    if model.media_marker_delta is not None:
        leaves[audit._MARKER] = model.media_marker_delta
    _check(model.restored_precision == {k.partition(".")[0]: "torch.float32" for k in leaves}
           and _sha({k: rec._tensor(t.detach().cpu()) for k, t in leaves.items()}) == digest,
           "installed_masters")
    ref = row["expressions"][row["pairs"][0][0]]
    prompt = refcoco.prompt(processor, ref["text"])
    inputs = {k: v[None].to(device) for k, v in prompt.items()}
    with amp_autocast(device):
        out = model(**inputs, pixel_values=pixels[None].to(device), use_cache=False)
        sites = out.patch_indices.detach().cpu()
        logits = out.logits[:, -1].detach().cpu().clone()
        visual = out.image_hidden_states
        del out
        generated = model.generate(**inputs, visual_tokens=visual, max_new_tokens=24,
                                   do_sample=False, use_cache=False).cpu()
    synchronize(device)
    _check_sites(sites)
    _check(not torch.any(generated[:, prompt["input_ids"].numel():] == model.image_token_id), "generated_marker")
    _check(logits.ndim == 2 and logits.shape[0] == 1 and logits.is_floating_point()
           and bool(logits.isfinite().all()), "first_logits")
    eos = model.generation_config.eos_token_id
    if eos is None:
        eos = processor.tokenizer.eos_token_id
    tokens, stopped = _tokens(generated, prompt["input_ids"][None], eos, logits.size(1))
    return dict(prompt={k: v.tolist() for k, v in prompt.items()}, sites=sites,
                logits=logits, tokens=tokens, stopped=stopped, eos=eos)


def _parity(a, b):
    x, y = a["logits"], b["logits"]
    _check(a["prompt"] == b["prompt"] and a["eos"] == b["eos"] and x.shape == y.shape, "inference_inputs")
    checks = dict(first_logits_exact=rec._tensor(x) == rec._tensor(y),
                  ordered_sites_exact=torch.equal(a["sites"], b["sites"]),
                  generated_tokens_exact=a["tokens"] == b["tokens"],
                  eos_exact=a["stopped"] == b["stopped"] and
                  (not a["stopped"] or len(a["tokens"]) == len(b["tokens"])))
    return dict(checks, exact=all(checks.values()), first_logits_max_abs=float((x.double() - y.double()).abs().max()),
                generated_lengths=[len(r["tokens"]) for r in (a, b)], reached_eos=[r["stopped"] for r in (a, b)])


def _accelerator(roots, data, arm, p, point, accelerator, teacher, cache_dir):
    from device_utils import get_amp_dtype, resolve_device
    from textaware.evaluate import checkpoint_spec

    _check(accelerator in ("tpu", "cuda") and int(os.environ.get("WORLD_SIZE", "1")) == 1,
           "single_process_only")
    _check(teacher is not None and rec._file(Path(teacher)) == p["teacher"], "teacher_hash")
    _check(rec._file(data / "audit.json") == p["manifest"], "engineering_manifest")
    row = next(r for r in refcoco.load_manifest(data, "engineering") if r["pairs"])
    _check(rec._file(data / "audit.json") == p["manifest"], "manifest_changed")
    _check((data / row["image"]).resolve().is_relative_to(data.resolve()), "engineering_image")
    pixels = refcoco.pixels(data, row)
    device = resolve_device(accelerator)
    _check(device.type == accelerator and get_amp_dtype(device) == torch.bfloat16, "device_precision")
    samples = []
    for root, side in zip(roots, ("uninterrupted", "resumed"), strict=True):
        args = SimpleNamespace(pilot=root, lookwhere_checkpoint=teacher, cache_dir=cache_dir)
        spec = checkpoint_spec(args, p["seed"], arm, p["teacher"], update=point["updates"])
        _check(rec._file(spec[1]) == point[side]["checkpoint_sha256"], "changed_checkpoint")
        samples.append(_cold(spec, device, p["seed"], point[side]["tensors_sha256"], row, pixels))
        gc.collect()
    return dict(_parity(*samples), device=accelerator, engineering_prompts=1, installed_masters_exact=True)


def compare(uninterrupted, resumed, data_dir, seed, arm, pause, update, *,
            logs=None, exit_files=None, accelerator=None, lookwhere_checkpoint=None, cache_dir=None):
    """Compare saved states and optionally verify a controlled launch split and cold inference."""
    _check(type(seed) is int and seed in (42, 43) and arm in audit._ARMS
           and type(pause) is type(update) is int and 0 < pause < update, "arguments")
    roots = Path(uninterrupted), Path(resumed)
    data = Path(data_dir)
    _distinct(roots)
    contexts, distill = zip(*(audit._context(root, seed, arm) for root in roots), strict=True)
    runs = [ctx[0] for ctx in contexts]
    _, p, _, _, schedule, cadence, mode = contexts[0]
    other = contexts[1]
    _check(_bytes([p, schedule, cadence, mode]) == _bytes([other[1], *other[4:]])
           and mode == "fp32" and p["world_size"] == 4 and p["device_type"] == "tpu"
           and update <= p["max_steps"], "unmatched_protocol")
    if distill[0] != distill[1]:
        # Identical serialized bytes are sufficient but unnecessary.
        states = [rec._snapshot(run.parent / "distill.pt", p, "S", p["distill_steps"])[0] for run in runs]
        _check(all(states[0][key] == states[1][key] for key in
                   ("tensors_sha256", "optimizer_sha256", "scheduler_sha256")), "different_stage_one")
    rows = _rows(data, p, arm)
    n = len(rows)
    points = _inventory(contexts[0], pause, update)
    _check(points == _inventory(other, pause, update), "save_cadence")
    _distinct([f for run in runs for f in [run, run / "metrics.jsonl", *run.glob("checkpoint_*.pt")]])
    histories = [_history(ctx, pause, update, bool(i)) for i, ctx in enumerate(contexts)]
    launches = _launches(logs, exit_files, runs, p, n, pause, update, histories)
    differences = [u for u, (a, b) in enumerate(zip(*histories, strict=True), 1) if _bytes(a) != _bytes(b)]
    snapshots = [_point(contexts, u) for u in points]
    for side in ("uninterrupted", "resumed"):
        _check(snapshots[points.index(pause)][side]["tensors_sha256"] != snapshots[-1][side]["tensors_sha256"],
               "no_post_pause_movement")
    samples = p["effective_batch"]
    exact = all(r["exact"] for r in snapshots) and not differences
    proof = launches is not None and launches["exits_verified"]
    report = dict(seed=seed, arm=arm, world_size=4, master_version=1, horizon=p["max_steps"],
                  pause=pause, updates=update, microbatches=update*p["grad_acc_steps"],
                  pause_microbatches=pause*p["grad_acc_steps"], global_batch=p["batch_size"],
                  effective_batch=samples, effective_samples=update*samples, samples_before_pause=pause*samples,
                  samples_after_pause=(update-pause)*samples, per_rank_samples=update*samples//4,
                  alignment_rows=n, engineering=p["engineering"],
                  schedule_sha256=_sha(schedule), protocol_sha256=_sha(p),
                  manifest_sha256=p["manifest"], selector_sha256=schedule["head"], distill_sha256=list(distill),
                  sampler_reconstructed=_batches(p, rows, pause, update), checkpoints=snapshots,
                  history_differences=len(differences), first_history_difference=next(iter(differences), None),
                  history_sha256=[_sha(rows) for rows in histories], launches=launches, pause_verified=proof,
                  state_exact=exact, inference=None, passed=exact and proof)
    if accelerator is not None:
        _check(report["passed"], "verify_restart_before_inference")
        report["inference"] = _accelerator(roots, data, arm, p, snapshots[-1], accelerator,
                                            lookwhere_checkpoint, cache_dir)
        report["passed"] = report["inference"]["exact"]
    return report


def main(argv=None):
    parser = rec._Parser(description=__doc__, allow_abbrev=False)
    for name in ("uninterrupted", "resumed", "data-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=(42, 43), required=True)
    parser.add_argument("--arm", choices=tuple(audit._ARMS), required=True)
    for name in ("pause", "update"):
        parser.add_argument("--" + name, type=int, required=True)
    for name in ("logs", "exit-files"):
        parser.add_argument("--" + name, type=Path, nargs=3, metavar=("FULL", "PREFIX", "CONTINUATION"))
    parser.add_argument("--accelerator", choices=("tpu", "cuda"))
    parser.add_argument("--lookwhere-checkpoint", type=Path)
    parser.add_argument("--cache-dir")
    try:
        report = compare(**vars(parser.parse_args(argv)))
        payload = json.dumps(report, sort_keys=True, allow_nan=False)
    except Exception as exc:
        print(json.dumps(dict(passed=False, error=str(exc) if isinstance(exc, rec.Invalid) else "invalid_artifact")))
        return 1
    print(payload)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
