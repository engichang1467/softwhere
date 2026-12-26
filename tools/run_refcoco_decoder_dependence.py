"""Frozen D42/D43 scalar image-dependence controls at the registered K72 coordinates.

Use the development split only. The earlier fixed-cache pathway receipts have
pair means, not directed box coordinates. The original K72 run supplies directed
sites. This follow-up never changes the primary replay or its acceptance gate.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import fcntl
import gc
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import torch

from tools import refcoco_decoder_dependence as stats
from tools import run_refcoco_decoder as primary
from tools import run_refcoco_decoder_probes as probes
from tools.run_refcoco_decoder import panel, require, source


REG70 = "92c6d0783f2d3b5afb27dab01456c1fc98c9a9f9484658348f5a3b3fd1668826"
SUMMARY70 = "497148437e9f03018effd5fb21b91472f6a9777fbf18923c83d517c7fbbed473"


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for key in ("data-dir", "pilot", "lookwhere-checkpoint", "scores", "replay", "pathways", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--cache-dir")
    parser.add_argument("--registration-sha256", required=True)
    parser.add_argument("--resume", action="store_true")
    parser.set_defaults(smoke=False)
    return parser.parse_args(argv)


def old_scores(args, driver, ctx, stack, base, data):
    """Bind the original #70 donor, order, code, prompt width and checkpoints."""
    root = args.pathways
    source._private(root, directory=True)
    for name in ("replay", "output", "scores"):
        probes.require_disjoint(root, getattr(args, name))
    if ctx.is_main:
        fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        stack.callback(os.close, fd)
        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
    require(driver.digest(root/"registration.json") == REG70 and
            driver.digest(root/"report.json") == SUMMARY70, "Changed pathway source")
    old = source._read(root/"registration.json")
    require(old["study"] == "pathways" and not old["record_geometry"] and
            all(old[key] == base[key] for key in
                ("teacher", "audit", "split", "limit", "panel", "images", "pairs", "budget",
                 "batch_size", "prompt_width", "decoder", "reuse_vision", "world_size",
                 "update", "scalar_shadow", "parallel_score")) and
            all(old[key][tag] == base[key][tag] for tag in stats.TAGS for key in ("checkpoints", "specs")),
            "Mismatched pathway protocol")
    if ctx.rank == 1:
        options = source._settings(args, root, old)
        actual, _ = driver._register(options, data, driver._adapter(options))
        require(driver.fingerprint(actual) == driver.fingerprint(old) and
                driver.fingerprint(driver._merge(root, data, old)) ==
                driver.fingerprint(source._read(root/"report.json")), "Changed #70 scores")
    stats.check_groups(data[3], data[2])
    return old


def _decode(driver, model, processor, entries, tasks, number, name, offsets):
    """Use #71 endpoints. Evaluate the one requested native pathway independently."""
    from textaware.batched_refcoco import decode_and_margin

    options = driver.pathways.CONDITIONS[name]
    require(options == ("wrong" if name == "wrong_image" else "own", True, True),
            "Unexpected pathway state")
    selected = {name: options}

    def local_invariants(names, same):
        # The complete-panel sham and same-site checks run in prepare() below.
        # Both sides of any *additional* comparison must be in this single call.
        return ((a, b) for a, b in driver.pathways.invariants(names, same)
                if a in names and b in names)

    subset = SimpleNamespace(CONDITIONS=selected, pathway_switch=driver.pathways.pathway_switch,
                             invariants=local_invariants)
    window = panel.Window(number, tuple(tasks), tuple(offsets))
    return panel._compare_batch(model, processor, entries, window, selected, batch_size=64, prompt_width=128,
                                pathways=subset, decode=decode_and_margin)[name]


def prepare(driver, model, processor, data, read, tasks, original, previous, first):
    cases = driver._cases(data, tasks, read, primary.driver_device(model), parity=first, budget=72)
    entries = panel._prepare(driver, model, processor, cases, driver.pathways.CONDITIONS, True, True)
    panel._checked_entries(entries, cases, tasks, data, 72, model)
    require(len(entries) == len(previous) == 2*len(original), "Changed companion layout")
    # The original light sham check compares an independent extraction to own.
    # Recheck final media here and require original matched/swapped agreement
    # on any recipient whose selected sites coincide.
    checks = []
    for i, (entry, row) in enumerate(zip(entries, previous, strict=True)):
        sites = entry["sites"]
        require(list(sites) == original[i//2][i%2]["sites"] and len(set(sites)) == 72,
                "Pathway geometry drift")
        require(not entry["same"] or row["matched"] == row["swapped"],
                "Failed original same-site control")
        media = entry["media"]
        checks.append((media["sham"] == media["own"]).all())
        checks.append(torch.isfinite(media["wrong"]).all())
    require(torch.stack(checks).all().item(), "Invalid donated media or failed sham")
    return entries


def anchors_for(data, rank):
    return frozenset(data[1][rank::4][:8])


def validate_anchors(driver, previous, offsets, outputs):
    require(len(outputs) == 2*len(offsets), "Incomplete matched anchors")
    witness = []
    for j, preds in enumerate(outputs):
        obs = dict(zip(primary.ENDPOINTS, preds, strict=True))
        original = previous[2*offsets[j//2] + j%2]["matched"]
        # Immediate EOS metadata may be a tuple before JSON serialization.
        require(driver.fingerprint(obs) == driver.fingerprint(original), "Matched replay anchor changed")
        witness.append(obs)
    return driver.fingerprint(witness)


def compare_pair_means(matched, wrong, expected, names):
    for k, predictions in (("matched", matched), ("wrong_image", wrong)):
        if k == "wrong_image" and wrong is None:
            continue
        require(len(predictions) == 2*len(expected), "Unexpected recipient count")
        fixed = [p["fixed"] for p in predictions]
        values = np.array([[p["correct"], not p["invalid"], p["iou"], p["at_limit"]]
                           for p in fixed], dtype=np.float64).reshape(-1, 2, 4).mean(axis=1)
        old = np.asarray(expected)[:, names.index(k), :4]
        require(np.allclose(values, old, atol=[0., 0., 1e-12, 0.], rtol=0),
                "Historical fixed pair mean mismatch")


def reconcile(driver, args, old, data, tag, rank, number, tasks, previous, wrong, *, token_sets=None):
    """Recompute the scalar and fixed boxes' success metrics against recipient targets."""
    from tools.verify_refcoco_decoder import _prediction

    historical_key = driver.fingerprint([old, tag, rank, number, tasks])
    path = args.pathways/tag/f"rank-{rank}"/f"batch-{number:06d}.json"
    names = tuple(driver.pathways.CONDITIONS)
    require(tuple(driver.METRICS[:4]) == ("correct", "valid", "iou", "at_limit") and
            "wrong_image" not in driver.REPEAT and "matched" not in driver.REPEAT,
            "Unexpected metric order or repeated condition")
    expected, reused = driver._part(path, historical_key, (len(tasks), len(names), len(driver.METRICS)))
    require(not reused or number > 0, "Unexpected first-batch reuse")
    compare_pair_means([r["matched"] for r in previous], wrong, expected, names)
    if wrong is None:
        return
    totals = []
    stops, ordinary = token_sets or (set(), set())
    for k, (row, donor) in enumerate(zip(previous, wrong, strict=True)):
        i, j = tasks[k//2]
        photo = data[0][i]
        require((row["photo"], row["pair"], row["side"]) == (i, j, k%2)
                and set(donor) == set(primary.ENDPOINTS), "Changed outcome binding")
        box = photo["expressions"][photo["pairs"][j][k%2]]["box"]
        for d in primary.ENDPOINTS:
            _prediction(donor[d], box, photo["size"], stops, ordinary)
            _prediction(row["matched"][d], box, photo["size"], stops, ordinary)
        require(donor["scalar"]["tokens"] != donor["fixed"]["tokens"] or
                donor["scalar"]["box"] == donor["fixed"]["box"], "Same tokens with different boxes")
        totals.append([int(pred["correct"]) for d in primary.ENDPOINTS
                       for pred in (row["matched"][d], donor[d])])
    return totals


def batch(driver, args, job, old, data, reg, tag, rank, n, tasks, model, processor, read, first):
    prior_path, key = primary.paths(driver, args.replay, job, tag, rank, n, tasks)
    previous = primary.read_batch(driver, prior_path, key, tasks)
    path, binding = primary.paths(driver, args.output, reg, tag, rank, n, tasks)
    anchors = anchors_for(data, rank)
    offsets = [j for j, (i, p) in enumerate(tasks) if i in anchors and p == 0]
    fresh = not (path.exists() or path.is_symlink())
    if fresh:
        details = source._read(args.scores/tag/f"rank-{rank}"/f"batch-{n:06d}.details")["payload"]
        with driver.amp_autocast(primary.driver_device(model)):
            entries = prepare(driver, model, processor, data, read, tasks, details, previous, first)
            same = _decode(driver, model, processor, entries, tasks, n, "matched", offsets) if offsets else []
            try:
                anchor_hash = validate_anchors(driver, previous, offsets, same)
            except ValueError:
                driver._write(path.with_suffix(f".anchor-conflict-{time.time_ns()}"),
                              dict(binding=binding, offsets=offsets, observed=same))
                raise
            donor = _decode(driver, model, processor, entries, tasks, n, "wrong_image", range(len(tasks)))
        driver.synchronize(primary.driver_device(model))
        predictions = [dict(zip(primary.ENDPOINTS, pair, strict=True)) for pair in donor]
        payload = dict(verified_anchors=2*len(offsets), anchor_sha256=anchor_hash,
                       predictions=json.loads(json.dumps(predictions, allow_nan=False)))
        receipt = dict(binding=binding, record=payload, sha256=driver.fingerprint([binding, payload]))
        try:
            reconcile(driver, args, old, data, tag, rank, n, tasks, previous, payload["predictions"])
        except (ValueError, TypeError, KeyError):
            driver._write(path.with_suffix(f".comparison-conflict-{time.time_ns()}"), receipt)
            raise
        driver._write(path, receipt)
    else:
        require(args.resume, "Unexpected donor receipt")
    load_batch(driver, path, binding, offsets, args, old, data, tag, rank, n, tasks, previous)
    return fresh


def load_batch(driver, path, binding, offsets, args, old, data, tag, rank, number, tasks, previous, *,
               token_sets=None):
    receipt = source._read(path)
    payload = receipt["record"]
    anchors = [previous[2*i+side]["matched"] for i in offsets for side in (0, 1)]
    require(receipt["binding"] == binding and receipt["sha256"] == driver.fingerprint([binding, payload])
            and payload["verified_anchors"] == len(anchors) and
            payload["anchor_sha256"] == driver.fingerprint(anchors), "Invalid matched or donor receipt")
    return reconcile(driver, args, old, data, tag, rank, number, tasks, previous, payload["predictions"],
                     token_sets=token_sets)


def reject_conflicts(root):
    # A retry must not bury an earlier failed binding. Preserve the failed
    # attempt unchanged and require separate diagnosis and a fresh workspace.
    for kind in ("anchor", "comparison"):
        require(next(root.glob(f"*/rank-*/batch-*.{kind}-conflict-*"), None) is None,
                "Prior donor control conflict. Review it before any new run.")


def precheck(driver, args, job, old, data, work, rank):
    for tag in stats.TAGS:
        for n, tasks in enumerate(work[rank]):
            prior, key = primary.paths(driver, args.replay, job, tag, rank, n, tasks)
            previous = primary.read_batch(driver, prior, key, tasks)
            reconcile(driver, args, old, data, tag, rank, n, tasks, previous, None)


def seal(driver, args, job, old, data, reg, work):
    reject_conflicts(args.output)
    cells, digests = {}, {}
    token_sets = (set(), set())
    for tag in stats.TAGS:
        count = np.zeros(stats.PHOTOS, dtype=int)
        scores = np.zeros((stats.PHOTOS, 4))
        hashes = []
        for rank, shard in enumerate(work):
            anchors = anchors_for(data, rank)
            verified = 0
            folder = args.output / tag / f"rank-{rank}"
            require(len(list(folder.glob("batch-*.json"))) == len(shard), "Unexpected donor file count")
            for n, tasks in enumerate(shard):
                prior, k = primary.paths(driver, args.replay, job, tag, rank, n, tasks)
                previous = primary.read_batch(driver, prior, k, tasks)
                path, key = primary.paths(driver, args.output, reg, tag, rank, n, tasks)
                offsets = [j for j, (i,p) in enumerate(tasks) if i in anchors and p == 0]
                totals = load_batch(driver, path, key, offsets, args, old, data, tag, rank, n, tasks, previous,
                                    token_sets=token_sets)
                verified += 2*len(offsets)
                for row, values in zip(previous, totals, strict=True):
                    count[row["photo"]] += 1
                    scores[row["photo"]] += values
                hashes.append(driver.digest(path))
            require(verified == 16, "Incomplete anchors")
        require(count.tolist() == [2*len(row["pairs"]) for row in data[0]] and count.sum() == 10136,
                "Incomplete donor panel")
        cells[tag] = scores / count[:, None]
        digests[tag] = driver.fingerprint(hashes)
    report = stats.analyze(cells, data[3], data[2])
    report.update(registration_sha256=driver.fingerprint(reg), replay_sha256=reg["replay"],
                  donor_sha256=digests, anchors_per_fit=64, pairs_per_fit=5068,
                  matched_anchors_reproduced=True, fixed_pair_means_reproduced=True)
    if (args.output/"complete.json").exists():
        require(source._read(args.output/"complete.json") == report, "Report drift")
    else:
        driver._write(args.output/"complete.json", report)


@torch.inference_mode()
def run(args, driver, ctx):
    require(ctx.enabled and ctx.backend == "tpu_dist" and ctx.device.type == "tpu" and
            ctx.world_size == 4 and ctx.local_rank == ctx.rank, "Require a four-chip host")
    device, rank = ctx.device, ctx.rank
    with ExitStack() as stack:
        with driver._together(device, "donor registration"):
            job, parent, data, specs, base, work = primary.setup(args, driver, rank, stack)
            digest = probes.validate_replay(args, driver, job, work, ctx, stack)
            old = old_scores(args, driver, ctx, stack, base, data)
            reject_conflicts(args.output)
            precheck(driver, args, job, old, data, work, rank)
            reg = dict(schema="k72-donors-v1", replay=digest, pathways=REG70, summary=SUMMARY70,
                       anchors_per_rank=8, fits=list(stats.TAGS), group_sha256=driver.fingerprint(data[3].tolist()),
                       code=[driver.digest(Path(f)) for f in (__file__, stats.__file__, probes.__file__)])
        driver._consensus([reg, args.resume, str(args.output.resolve())], ctx)
        with driver._workspace(args, ctx, reg):
            for tag in stats.TAGS:
                with driver._together(device, "restore frozen D"):
                    model, processor, read = probes.restore(args, driver, ctx, tag, specs, data, base)
                    folder = args.output/tag/f"rank-{rank}"
                    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
                    source._private(folder, directory=True)
                first = True
                for n in range(max(map(len, work))):
                    with driver._together(device, "donor replay"):
                        if n < len(work[rank]):
                            start = time.monotonic()
                            tasks = work[rank][n]
                            fresh = batch(driver, args, job, old, data, reg, tag, rank, n, tasks,
                                          model, processor, read, first)
                            first = first and not fresh
                            print(f"{tag} rank={rank} batch={n+1}/{len(work[rank])} pairs={len(tasks)} "
                                  f"fresh={int(fresh)} seconds={time.monotonic()-start:.3f}", flush=True)
                with driver._together(device, "release"):
                    del read, model, processor
                    gc.collect()
                    driver.synchronize(device)
            with driver._together(device, "verify donor records"):
                if ctx.is_main:
                    source._recheck(args, driver, parent, specs)
                    seal(driver, args, job, old, data, reg, work)
                    print("Verified 20,272 matched-donor recipient comparisons per decoder", flush=True)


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
