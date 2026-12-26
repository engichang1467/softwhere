"""Complete four-chip replay of the two K72 decoders for the four registered fits.

Only use the original development receipts. Never publish batch files, input
identities, generated sequences or reference boxes. This program makes no
network calls and does not change a model or the source score directories.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from functools import lru_cache
import gc
import importlib.metadata
import math
import os
from pathlib import Path
import time

import torch

from tools import refcoco_shadow_panel as panel
from tools import run_refcoco_shadow as source


TAGS = ("42-C", "43-C", "42-D", "43-D")
CONDITIONS = ("matched", "swapped")
ENDPOINTS = ("scalar", "fixed")
SOURCE_SHA256 = "a78ae6e8fa8206cc8ceb5a5e1ccef1a38a9d885b7b304d652b92ba288cd796c3"
REPORT_SHA256 = "4d49e00b3bd4b481f4f87031fe0fc8d2274425030b35c28fa67955bfd196c269"


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("data-dir", "pilot", "lookwhere-checkpoint", "scores", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--cache-dir")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true",
                        help="Only the first pair in the original first batch per rank and fit")
    return parser.parse_args(argv)


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def setup(args, driver, rank, locks):
    """Rebuild the parent registration and validate it against the sealed score tree."""
    root = args.scores
    require(driver.digest(root / "registration.json") == SOURCE_SHA256 and
            driver.digest(root / "report.json") == REPORT_SHA256, "Unrecognized #71 source")
    # Reuse the source validator for its original one-pair witness, not the
    # prefix planner for the experiment. The four full shards have unequal sizes.
    args.runs = [root]
    args.arms, args.seeds, args.photos_per_rank = ["C", "D"], [42, 43], 1
    parent, data, specs = source._prepare(args, driver, rank, locks)
    reg = source._read(root / "registration.json")
    require(reg["split"] == "development" and reg["study"] == "refcoco" and
            reg["limit"] is None and reg["update"] == 128 and reg["budget"] == 72 and
            reg["batch_size"] == 64 and reg["prompt_width"] == 128 and
            reg["reuse_vision"] and reg["record_geometry"] and reg["parallel_score"] and
            reg["images"] == len(data[1]) == 1538 and set(specs) == set(TAGS),
            "Require the full registered K72 development study")
    work = [driver.batches(data, r, 64) for r in range(4)]
    tasks = [t for shard in work for batch in shard for t in batch]
    require(len(set(tasks)) == len(tasks) == reg["pairs"] == 5068, "Missing or duplicate pairs")
    require(all(t[0] % 4 == r for r, shard in enumerate(work) for b in shard for t in b),
            "Changed rank assignment")
    versions = {k: importlib.metadata.version(k) for k in ("transformers", "torch", "torch-tpu", "libtpu")}
    job = dict(schema="k72-decoders-v1", source=parent["sha256"], source_registration=SOURCE_SHA256,
               source_report=REPORT_SHA256, code=driver.digest(Path(__file__)), versions=versions,
               smoke=args.smoke, conditions=list(CONDITIONS), checkpoints={t: reg["checkpoints"][t] for t in TAGS},
               tasks=driver.fingerprint(work), batch_counts=[len(shard) for shard in work],
               pairs=4 if args.smoke else len(tasks), budget=72, prompt_width=128, pairs_per_batch=64)
    return job, parent, data, specs, reg, work


def prepare_entries(driver, model, processor, data, read, tasks, first, details):
    cases = driver._cases(data, tasks, read, driver_device(model), parity=first, budget=72)
    entries = panel._prepare(driver, model, processor, cases, driver.pathways.NATIVE, True, True)
    panel._checked_entries(entries, cases, tasks, data, 72, model)
    require(len(details) == len(tasks), "Mismatched parent batch")
    for j, entry in enumerate(entries):
        original = details[j // 2][j % 2]["sites"]
        require(len(original) == len(set(original)) == 72 and
                all(type(i) is int and 0 <= i < 1369 for i in original) and
                list(entry["sites"]) == original, "Ordered K72 selection drift")
    return entries


def driver_device(model):
    return model.get_input_embeddings().weight.device


def compare(model, processor, entries, tasks, batch_number, driver, smoke):
    """Use exact parent decoding for both endpoints, including the original tail layout."""
    from textaware.batched_refcoco import decode_and_margin

    offsets = (0,) if smoke else tuple(range(len(tasks)))
    window = panel.Window(batch_number, tuple(tasks), offsets)
    definitions = {c: driver.pathways.NATIVE[c] for c in CONDITIONS}
    observed = panel._compare_batch(model, processor, entries, window, definitions, batch_size=64,
                                    prompt_width=128, pathways=driver.pathways, decode=decode_and_margin)
    rows = []
    for j, (photo, pair) in enumerate(tasks[:len(offsets)]):
        for side in range(2):
            row = dict(photo=photo, pair=pair, side=side)
            for name in CONDITIONS:
                row[name] = dict(zip(ENDPOINTS, observed[name][2*j + side], strict=True))
            rows.append(row)
    return rows


def validate(rows, tasks):
    """Reject hidden duplicates, padding and invalid metric encodings even on resume."""
    require(len(rows) == 2*len(tasks), "Wrong number of recipients")
    for n, row in enumerate(rows):
        key = tuple(row[k] for k in ("photo", "pair", "side"))
        require(all(type(x) is int for x in key) and key == (*tasks[n//2], n % 2),
                "Recipient order changed")
        for condition in CONDITIONS:
            require(set(row[condition]) == set(ENDPOINTS), "Missing endpoint")
            for pred in row[condition].values():
                tokens, box, overlap = pred["tokens"], pred["box"], pred["iou"]
                require(isinstance(tokens, list) and 1 <= len(tokens) <= 24 and
                        all(type(t) is int and t >= 0 for t in tokens) and
                        pred["at_limit"] is (len(tokens) == 24), "Invalid token sequence")
                require((pred["eos"] is None and len(tokens) == 24) or
                        pred["eos"] in ((len(tokens), tokens[-1]), [len(tokens), tokens[-1]]),
                        "Invalid stop marker")
                require(type(overlap) in (int, float) and 0 <= overlap <= 1 and
                        pred["correct"] is (overlap >= 0.5) and pred["invalid"] is (box is None) and
                        ((box is None and overlap == 0) or
                         (isinstance(box, list) and len(box) == 4 and all(math.isfinite(x) for x in box)
                          and 0 <= box[0] < box[2] and 0 <= box[1] < box[3])), "Invalid box or metric")


def read_batch(driver, path, binding, tasks):
    record = source._read(path)
    require(record["binding"] == binding and
            record["sha256"] == driver.fingerprint([binding, record["rows"]]), "Batch digest mismatch")
    validate(record["rows"], tasks)
    return record["rows"]


def paths(driver, root, job, tag, rank, batch, tasks):
    path = root / tag / f"rank-{rank}" / f"batch-{batch:06d}.json"
    return path, driver.fingerprint([job, tag, rank, batch, tasks])


def replay_batch(driver, args, job, data, model, processor, read, tag, rank, batch, tasks, first):
    path, key = paths(driver, args.output, job, tag, rank, batch, tasks)
    scored_tasks = tasks[:1] if args.smoke else tasks
    if path.exists() or path.is_symlink():
        require(args.resume, "Unexpected preexisting batch")
        read_batch(driver, path, key, scored_tasks)
        return False
    detail = args.scores / tag / f"rank-{rank}" / f"batch-{batch:06d}.details"
    original = source._read(detail)["payload"]
    with driver.amp_autocast(driver_device(model)):
        entries = prepare_entries(driver, model, processor, data, read, tasks, first, original)
        rows = compare(model, processor, entries, tasks, batch, driver, args.smoke)
    driver.synchronize(driver_device(model))
    validate(rows, scored_tasks)
    driver._write(path, dict(binding=key, rows=rows, sha256=driver.fingerprint([key, rows])))
    read_batch(driver, path, key, scored_tasks)
    return True


def seal(driver, root, job, work):
    counts = {}
    for tag in TAGS:
        digests = []
        total = 0
        for rank, batches in enumerate(work):
            rank_dir = root / tag / f"rank-{rank}"
            source._private(rank_dir, directory=True)
            todo = batches[:1] if job["smoke"] else batches
            require(len(list(rank_dir.glob("batch-*.json"))) == len(todo), "Unexpected batch count")
            for i, tasks in enumerate(todo):
                path, key = paths(driver, root, job, tag, rank, i, tasks)
                rows = read_batch(driver, path, key, tasks[:1] if job["smoke"] else tasks)
                total += len(rows)
                digests.append(driver.digest(path))
        require(total == 2*job["pairs"], "Incomplete checkpoint")
        counts[tag] = dict(recipients=total, sha256=driver.fingerprint(digests))
    result = dict(registration=driver.fingerprint(job), cells=counts, smoke=job["smoke"],
                  paired_judgments=2*sum(x["recipients"] for x in counts.values()))
    target = root / "complete.json"
    if not target.exists() and not target.is_symlink():
        driver._write(target, result)
    require(source._read(target) == result, "Invalid completion seal")
    return result


@torch.inference_mode()
def run(args, driver, ctx):
    from textaware.refcoco_reuse import resident_reader

    device, rank = ctx.device, ctx.rank
    require(ctx.enabled and ctx.world_size == 4 and ctx.rank == ctx.local_rank
            and device.type == "tpu" and ctx.backend == "tpu_dist", "Require one four-chip TPU host")
    with ExitStack() as locks:
        with driver._together(device, "source audit"):
            job, parent, data, specs, reg, work = setup(args, driver, rank, locks)
        driver._consensus([job, str(args.output.resolve()), args.resume], ctx)
        with driver._workspace(args, ctx, job):
            for tag in TAGS:
                with driver._together(device, "restore"):
                    driver.seed_all(int(tag[:2]), device)
                    model, processor = driver.restore(specs[tag], device)
                    require(model.pilot == specs[tag][2] and not model.training and
                            model.config.softwhere_topk_patches == model.num_media_tokens == 72 and
                            model.config.selection_mode == "question_aware", "Unexpected checkpoint")
                    if ctx.is_main:
                        require(driver.digest(specs[tag][1]) == reg["checkpoints"][tag] and
                                driver.digest(args.lookwhere_checkpoint) == reg["teacher"],
                                "Changed checkpoint or teacher during restore")
                    folder = args.output / tag / f"rank-{rank}"
                    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
                    for directory in (folder.parent, folder):
                        source._private(directory, directory=True)
                    read = resident_reader(lru_cache(maxsize=8)(
                        lambda i: driver.pixels(args.data_dir, data[0][i])), device)
                first = True
                for j in range(1 if args.smoke else max(map(len, work))):
                    # Empty ranks still participate, including the uneven last batch.
                    with driver._together(device, f"{tag} batch {j}"):
                        if j >= len(work[rank]):
                            continue
                        started = time.monotonic()
                        tasks = work[rank][j]
                        fresh = replay_batch(driver, args, job, data, model, processor, read,
                                             tag, rank, j, tasks, first)
                        first = first and not fresh
                        print(f"{tag} rank={rank} batch={j+1}/{len(work[rank])} "
                              f"pairs={1 if args.smoke else len(tasks)} fresh={int(fresh)} "
                              f"seconds={time.monotonic()-started:.3f}", flush=True)
                with driver._together(device, "release"):
                    del model, processor, read
                    gc.collect()
                    driver.synchronize(device)
            with driver._together(device, "seal"):
                if ctx.is_main:
                    source._recheck(args, driver, parent, specs)
                    result = seal(driver, args.output, job, work)
                    print("Paired judgments", result["paired_judgments"], flush=True)


def main(argv=None):
    args = parse(argv)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", WANDB_MODE="disabled")
    from textaware import distributed_refcoco as driver

    ctx = driver.init_distributed("tpu")
    try:
        run(args, driver, ctx)
    finally:
        driver.cleanup_distributed()


if __name__ == "__main__":
    main()
