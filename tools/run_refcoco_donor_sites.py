"""Opt-in historical UNC K72 donor x recipient-site replay (#74).

--preflight checks the original receipts, code, and four fits without model calls.
--smoke scores the first pair per original rank. --full requires --smoke-root.
Scoring is for one four-rank job with unpadded, uncached singleton generation.
Use distinct private roots per phase. Share only the independent aggregate report.

CPU preflight:
    python -m tools.run_refcoco_donor_sites --preflight --data-dir DATA --scores K72
        --replay PRIMARY --donor-replay DONOR --pilot PILOT --lookwhere-checkpoint TEACHER
        --cache-dir CACHE --categories MAP --categories-sha256 PIN

Full scoring requires an authenticated category map and a same-category pair.
The smoke root must use the same category inputs. Both directions for each
rank's first pair must exactly reproduce all 13 smoke observations.

Scoring, using the same inputs and the existing four-rank launcher:
    ./tpu/run_tpu_dist.sh -m tools.run_refcoco_donor_sites --smoke --output SMOKE ...
    ./tpu/run_tpu_dist.sh -m tools.run_refcoco_donor_sites --full --smoke-root SMOKE --output FULL ...
Supply --resume only to continue the identical registration. An anchor conflict
requires a separate diagnosis and a new workspace. Preserve the failed attempt.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import fcntl
from functools import lru_cache
import gc
from importlib.metadata import version
import os
from pathlib import Path

from tools import report_refcoco_donor_sites as audit
from tools.verify_refcoco_decoder import _check, _fp


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    audit.source_args(parser)
    for key in ("pilot", "lookwhere-checkpoint"):
        parser.add_argument("--"+key, required=True, type=Path)
    parser.add_argument("--cache-dir")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--smoke-root", type=Path)
    parser.add_argument("--pairs-per-batch", type=int, default=4,
                        help="Receipt chunk size (1..64). Decoder batch size is always one.")
    parser.add_argument("--resume", action="store_true")
    mode = parser.add_mutually_exclusive_group(required=True)
    for flag in ("preflight", "smoke", "full"):
        mode.add_argument("--"+flag, action="store_true")
    args = parser.parse_args(argv)
    if args.full != (args.smoke_root is not None):
        parser.error("Supply --smoke-root exactly for --full")
    if args.preflight == (args.output is not None) or (args.preflight and args.resume):
        parser.error("Supply --output only for scoring, with --resume only on recovery")
    if (args.categories is None) != (args.categories_sha256 is None):
        parser.error("Provide --categories and --categories-sha256 together")
    if args.full and not args.categories:
        parser.error("Full scoring requires --categories and --categories-sha256")
    if not 1 <= args.pairs_per_batch <= 64:
        parser.error("Use 1..64 pairs per receipt")
    return args


def check_paths(args):
    roots = [args.scores, args.replay, args.donor_replay]
    if args.smoke_root is not None:
        roots.append(args.smoke_root)
    for i, path in enumerate(roots):
        audit.private(path, True)
        _check(all(not (path.resolve().is_relative_to(r.resolve()) or
                        r.resolve().is_relative_to(path.resolve())) for r in roots[:i]),
               "Overlapping source roots")
    out = args.output
    if out is not None:
        _check(out.name not in ("", "..") and not out.is_symlink() and out.exists() == args.resume
               and not any(p.is_symlink() for p in out.parents), "Expected a new private output or explicit resume")
        if args.resume:
            audit.private(out, True)
        for src in (*roots, args.data_dir, args.lookwhere_checkpoint, args.pilot,
                    args.cache_dir, args.categories):
            if src is not None:
                x, y = out.resolve(), Path(src).resolve()
                _check(not (x.is_relative_to(y) or y.is_relative_to(x)), "Output overlaps an input")
    return roots


def lock_inputs(roots, stack):
    for root in roots:
        fd = os.open(root, os.O_DIRECTORY | os.O_RDONLY | os.O_NOFOLLOW)
        stack.callback(os.close, fd)
        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)


def bind_models(args, driver, panel):
    """Rebuild the #71 code fingerprint in its original mode, without scoring."""
    from tools.run_refcoco_shadow import _settings

    original = panel.source
    settings = _settings(args, args.scores, original)
    settings.arms = ["B", "D"]
    settings.seeds = [42, 43]
    data = driver.panel(panel.rows, "development")
    _check(data[2] == panel.donors and data[3].tolist() == panel.groups.tolist(), "Donor assignment drift")
    actual, specs = driver._register(settings, data, driver._adapter(settings))
    expected = dict(original, tags=actual["tags"])
    for name in ("checkpoints", "specs"):
        expected[name] = {tag: original[name][tag] for tag in audit.TAGS}
    _check(set(specs) == set(audit.TAGS) == set(actual["tags"])
           and _fp(actual) == _fp(expected), "Changed #71 source, panel, schedule or frozen checkpoints")
    return data, specs


def registration(args, panel, versions):
    witness = overlap = None
    if args.full:
        _check(audit.category_support(panel) > 0, "No eligible same-category pairs for the full control")
        root = args.smoke_root
        smoke = audit.read(root/"registration.json")
        expected = audit.registration(panel, True, smoke["pairs_per_batch"], versions)
        _check(_fp(smoke) == _fp(expected), "Smoke protocol or inputs changed")
        complete, _ = audit.summarize_archive(root, panel, smoke)
        witness = _fp(complete)
        overlap = complete["overlap"]
        _check(_fp(audit.read(root/"complete.json")) == witness, "Smoke failed or changed")
    return audit.registration(panel, args.smoke, args.pairs_per_batch, versions, witness, overlap)


def score_tasks(driver, ds, model, processor, read, panel, data, tag, tasks, first):
    """Both directions retain original coordinates. Recheck #72's exact D anchors."""
    device = model.get_input_embeddings().weight.device
    cases = driver._cases(data, tasks, read, device, parity=first, budget=72)
    rows = []
    with driver.amp_autocast(device):
        entries = ds.prepare_donor_batch(model, processor, cases)
        _check(len(entries) == len(tasks)*2, "Incomplete preparation")
        for k, entry in enumerate(entries):
            i, j = tasks[k//2]
            s = k % 2
            ids, previous = panel.history[tag, i, j, s]
            other = panel.history[tag, i, j, 1-s][0]
            row, target, foil, extra = audit.target_info(panel, i, j, s)
            _check(entry["sites"] == ids and entry["paired_sites"] == other and
                   entry["ref"] == target and entry["frame"].encode(target["box"]) == entry["target"] and
                   entry["frame"].encode(foil["box"]) == entry["foil"] and
                   (entry["frame"].width, entry["frame"].height) == tuple(row["size"]),
                   "Recipient frame, layout or answer drift")
            anchor = previous is not None and i//4 < 8 and j == 0
            cells = ds.measure(model, processor, entry, previous=previous, anchor=anchor,
                               category_box=None if extra is None else extra["box"])
            rows.append(dict(key=[i, j, s], donor=panel.donors[i], layouts=_fp([ids, other]),
                             anchor=anchor, cells=cells))
    driver.synchronize(device)
    return rows


def commit_batch(driver, path, key, panel, tag, tasks, compute, *, resume):
    """Refuse overwrites, verify both new and recovered receipts, retain bad controls."""
    _check(not path.is_symlink(), "Linked receipt")
    if path.exists():
        _check(resume, "Unexpected existing batch")
        audit.load_batch(path, key, panel, tag, tasks, set(), set())
        return False
    try:
        rows = compute()
        audit.validate_rows(panel, tag, tasks, rows, set(), set())
    except (ValueError, AssertionError):
        driver._write(path.with_name("conflict-"+path.name), dict(binding=key))
        raise
    driver._write(path, dict(binding=key, rows=rows, sha256=_fp([key, rows])))
    audit.load_batch(path, key, panel, tag, tasks, set(), set())
    return True


def check_progress(root, panel, reg, work, rank):
    _check(not any(root.glob("*/rank-*/conflict-*")), "Unresolved control conflict. Preserve this attempt.")
    for tag in audit.TAGS:
        folder = root/tag/f"rank-{rank}"
        _check(not (root/tag).is_symlink() and not folder.is_symlink(), "Unsafe rank path")
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        audit.private(folder, True)
        remaining = set(folder.glob("*.json"))
        for n, tasks in enumerate(work[rank]):
            path, key = audit.paths(root, reg, tag, rank, n, tasks)
            if path in remaining:
                previous = audit.load_batch(path, key, panel, tag, tasks, set(), set())
                if n == 0:
                    audit.check_overlap(reg, tag, rank, previous)
                remaining.remove(path)
            elif (root/"complete.json").exists():
                raise ValueError("Missing batch in a completed run")
        _check(not remaining, "Unknown recovery receipt")


def run(args, driver, ctx):
    from textaware import refcoco_donor_sites as ds
    from textaware.refcoco_reuse import resident_reader

    _check(ctx.enabled and ctx.world_size == 4 and ctx.rank == ctx.local_rank
           and ctx.device.type == "tpu" and ctx.backend == "tpu_dist", "Expected one four-rank TPU job")
    device, rank, root = ctx.device, ctx.rank, args.output
    with ExitStack() as stack:
        with driver._together(device, "donor inputs"):
            roots = check_paths(args)
            if ctx.is_main:
                lock_inputs(roots, stack)
            panel = audit.inputs(args)
            data, specs = bind_models(args, driver, panel)
            versions = {key: version(key) for key in ("torch", "transformers", "torch-tpu", "libtpu")}
            reg = registration(args, panel, versions)
            _check(tuple(ds.CELLS) == audit.CELLS, "Changed intervention layout")
            work = audit.plan(panel, args.smoke, args.pairs_per_batch)
        driver._consensus([reg, str(root.resolve()), args.resume], ctx)
        with driver._workspace(args, ctx, reg):
            with driver._together(device, "donor recovery"):
                check_progress(root, panel, reg, work, rank)
                if ctx.is_main:
                    print("Registration SHA256", _fp(reg), flush=True)
            for tag in audit.TAGS:
                with driver._together(device, "donor restore"):
                    driver.seed_all(int(tag[:2]), device)
                    model, processor = driver.restore(specs[tag], device, precision="auto")
                    _check(model.pilot == specs[tag][2] and not model.training and
                           model.config.connector_type == "gated" and
                           model.config.selection_mode == ("image_only" if tag.endswith("B") else "question_aware")
                           and model.config.softwhere_topk_patches == model.num_media_tokens == 72,
                           "Wrong frozen reader")
                    if ctx.is_main:
                        _check(driver.digest(specs[tag][1]) == reg["sources"]["checkpoints"][tag] and
                               driver.digest(args.lookwhere_checkpoint) == reg["sources"]["teacher"],
                               "Reader or teacher drift")
                    read = resident_reader(lru_cache(maxsize=8)(
                        lambda i: driver.pixels(args.data_dir, panel.rows[i])), device)
                first = True
                for n in range(max(map(len, work))):
                    with driver._together(device, "donor batch"):
                        if n >= len(work[rank]):
                            continue
                        tasks = work[rank][n]
                        path, key = audit.paths(root, reg, tag, rank, n, tasks)
                        def compute():
                            rows = score_tasks(driver, ds, model, processor, read, panel, data, tag, tasks, first)
                            if n == 0:
                                audit.check_overlap(reg, tag, rank, rows)
                            return rows

                        fresh = commit_batch(driver, path, key, panel, tag, tasks, compute,
                                             resume=args.resume)
                        first = first and not fresh
                        print(f"{tag} rank={rank} batch={n+1}/{len(work[rank])} fresh={int(fresh)}", flush=True)
                with driver._together(device, "donor release"):
                    del model, processor, read
                    gc.collect()
                    driver.synchronize(device)
            with driver._together(device, "seal donor evidence"):
                if ctx.is_main:
                    latest = audit.inputs(args)
                    bind_models(args, driver, latest)
                    _check(_fp(registration(args, latest, versions)) == _fp(reg), "Inputs changed during scoring")
                    seal, _ = audit.summarize_archive(root, latest, reg)
                    path = root/"complete.json"
                    if path.exists() or path.is_symlink():
                        _check(_fp(audit.read(path)) == _fp(seal), "Changed completion seal")
                    else:
                        driver._write(path, seal)
                    print("Complete SHA256", _fp(seal), flush=True)


def main(argv=None):
    args = parse(argv)
    os.umask(0o077)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", WANDB_MODE="disabled")
    import torch
    from textaware import distributed_refcoco as driver

    if args.preflight:
        with ExitStack() as stack:
            lock_inputs(check_paths(args), stack)
            panel = audit.inputs(args)
            bind_models(args, driver, panel)
            count = audit.category_support(panel)
            print("Input fingerprint", _fp(panel.pins), "same-category pairs", count)
            _check(count > 0, "Missing category mapping or no same-category pairs. Full replay blocked.")
        return
    ctx = driver.init_distributed("tpu")
    try:
        with torch.inference_mode():
            run(args, driver, ctx)
    finally:
        driver.cleanup_distributed()


if __name__ == "__main__":
    main()
