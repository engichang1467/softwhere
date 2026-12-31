"""Locked, four-rank, evaluation-only driver for the separate variance cohort."""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import time
import uuid
import resource
import subprocess
import re

from tools.refclef_variance_cohort import (
    BLOCKS, DECISION, PROTOCOL, canonical, commit, disjoint, validate_geometry,
)
from tools.refclef_variance_stats import READERS, check, combine, reader_scales, checked_scales
from textaware.refcoco import digest

SELECTORS = {
    "42-B": "a6b66f12ca0851514d0fb603988337f113aa9a98b01a61022477796dff7e79b7",
    "43-B": "6ec446f181567d27d2337a2e5f03cb3db1061e9cd2c63f0d5d84cb46fbb41071",
}


def atomic(path, data):
    """Link only a fully flushed file. Every committed block is immutable."""
    tmp = path.with_name("." + uuid.uuid4().hex)
    with tmp.open("xb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    try:
        os.link(tmp, path)
        fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        tmp.unlink()


def checked_inputs(args):
    pins = json.loads(args.pins.read_bytes())
    check(digest(args.pins) == args.pins_sha256, "wrong external pin")
    for name in ("cohort", "exclusions", "checks"):
        check(digest(args.roster/(name+".json")) == pins[name], "frozen input changed")
    panel = json.loads((args.roster/"cohort.json").read_bytes())
    bans = json.loads((args.roster/"exclusions.json").read_bytes())
    rows = panel["blocks"]
    check(panel["decision"] == bans["decision"] == DECISION and panel["schema"] == PROTOCOL
          and panel["purpose"] == "variance_only" and panel["role"] == "80-primary-singletons"
          and panel["scientific_release"] is False and panel["training"] is False
          and len(rows) == BLOCKS and pins["exclusions"] == panel["exclusions"]
          and len(bans["groups"]) == len(set(bans["groups"])) == BLOCKS*2
          and {"fit", "confirmation", "gate76", "gate80"} <= set(bans["forbid"]), "invalid pilot")
    for pair in rows:
        validate_geometry(*pair)
    disjoint([(x["group_id"], y["group_id"]) for x, y in rows], bans["groups"], set())
    return rows


def source_guard(revision):
    root = Path(__file__).resolve().parents[1]
    check(re.fullmatch("[0-9a-f]{40}", revision) is not None, "invalid revision")
    subprocess.run(["git", "diff", "--quiet", revision, "--", "textaware", "tools", "lookwhere",
                    "tpu/run_tpu_dist.sh"], cwd=root, check=True)
    # Tracked source must exist in the commit, even for a new module.
    files = ("tools/run_refclef_variance.py", "tools/refclef_variance_cohort.py",
             "tools/refclef_variance_stats.py", "textaware/variance_cells.py",
             "tools/run_refcoco_menu.py", "textaware/refcoco_menu.py", "textaware/model.py")
    for name in files:
        blob = subprocess.check_output(["git", "show", revision+":"+name], cwd=root)
        check(blob == (root/name).read_bytes(), "source binding changed")


def assemble(shards):
    check(set(shards) == {0, 1, 2, 3}, "rank missing")
    for rank, partial in shards.items():
        check(set(partial) == set(range(rank, BLOCKS, 4)), "incomplete or foreign rank")
    return [shards[i % 4][i] for i in range(BLOCKS)]


def memory_reduce(local, ctx):
    """Only a validated, coarsened reader summary may leave volatile memory."""
    import torch
    from device_utils import all_reduce_sum
    check(set(local) == set(range(ctx.rank, BLOCKS, 4)), "rank shortfall")
    matrix = [[0, 0, 0, 0] for _ in range(BLOCKS)]
    for index, values in local.items():
        matrix[index] = [1, *values]
    combined = all_reduce_sum(torch.tensor(matrix, dtype=torch.int32, device=ctx.device))
    gathered = combined.detach().cpu().tolist()
    combined.zero_()
    check(all(x[0] == 1 for x in gathered), "rank collision or omission")
    rows = assemble({r: {i: gathered[i][1:] for i in range(r, BLOCKS, 4)} for r in range(4)})
    return reader_scales(rows)


def weights(model, device):
    import torch
    from textaware.precision import _leaves
    from textaware.refcoco_menu import tensor_sha

    leaves = _leaves(model)
    check(not model.training and not model.language_model.training and len(leaves) == 103
          and sum(p.numel() for p in leaves.values()) == 265937022, "reader changed")
    result = {}
    for name, p in leaves.items():
        check(p.dtype == torch.float32 and p.device.type == device.type and p.grad is None,
              "non-frozen state")
        result[name] = tensor_sha(p.detach())
    return commit(result)


def registration(args, reader, runtime, tag, theta):
    from tools.run_refcoco_menu import CHECKPOINTS
    from tools.audit_refcoco_replication import TEACHER, QWEN

    check(reader["checkpoint"] == CHECKPOINTS[tag] and reader["selector"] == SELECTORS[tag]
          and reader["teacher"] == TEACHER and reader["revision"] == QWEN
          and reader["update"] == 128 and runtime["amp"] == "torch.bfloat16", "reader pin drift")
    return commit([PROTOCOL, args.pins_sha256, args.revision, reader, runtime, tag, theta, 4])


def commit_once(path, record):
    if path.exists():
        check(not path.is_symlink() and path.read_bytes() == canonical(record), "conflicting summary")
    else:
        atomic(path, canonical(record))


def restore_summary(path, reg):
    item = json.loads(path.read_bytes())
    check(not path.is_symlink() and set(item) == {"registration", "scales", "layouts", "integrity"}
          and item["registration"] == reg and item["integrity"] ==
          commit([reg, item["scales"], item["layouts"]]), "invalid postflight receipt")
    item["scales"] = checked_scales(item["scales"])
    return item


def coordinated_restore(path, reg, resume, ctx, driver):
    """Decide once per rank. A failed or inconsistent read must stop every peer."""
    with driver._together(ctx.device, "summary lookup"):
        present = path.exists()
    driver._consensus([present, resume], ctx)
    if not present:
        return None
    with driver._together(ctx.device, "summary restore"):
        check(resume, "explicit resume required")
        item = restore_summary(path, reg)
        fingerprint = commit(item)
    driver._consensus(fingerprint, ctx)
    return item


def score_reader(args, ctx, tag, pairs):
    import torch
    from device_utils import synchronize
    from textaware import distributed_refcoco as driver
    from textaware.review_panel import decoded
    from textaware.refcoco import Frame
    from textaware.variance_cells import evaluate_block
    from tools.run_refcoco_menu import _restore, _runtime

    d, rank = ctx.device, ctx.rank
    with driver._together(d, "reader verification"):
        args.reader = tag
        model, proc, reader = _restore(args, d)
        before = weights(model, d)
        reg = registration(args, reader, _runtime(model, proc, d), tag, before)
        bank = args.bank.read_bytes()
    driver._consensus(reg, ctx)
    path = args.output / (tag + "-validated.json")
    restored = coordinated_restore(path, reg, args.resume, ctx, driver)
    if restored is not None:
        return restored

    local, layouts = {}, []
    for turn, i in enumerate(range(rank, BLOCKS, 4)):
        with driver._together(d, "sealed block"):
            started = time.monotonic()
            rows = pairs[i]
            tensors = [Frame(*p["size"]).pixels(decoded(p, bank))[None].to(d) for p in rows]
            values, anchors = evaluate_block(model, proc, rows, tensors)
            if turn == 0:
                check((values, anchors) == evaluate_block(model, proc, rows, tensors),
                      "scalar anchor drift")
            synchronize(d)
            layouts.append(commit([[a[0], a[1], a[2], [item[0] for item in a[6]]] for a in anchors]))
            local[i] = values
            del values, anchors, tensors
            print(json.dumps(dict(rank=rank, reader=tag, blocks=turn+1,
                                  elapsed=round(time.monotonic()-started, 2))), flush=True)
    with driver._together(d, "postflight"):
        source_guard(args.revision)
        check(before == weights(model, d), "parameter mutation")
        check(set(local) == set(range(rank, BLOCKS, 4)), "block missing")
    with driver._together(d, "dispersion"):
        scales = checked_scales(memory_reduce(local, ctx))
        local.clear()
    driver._consensus(scales, ctx)
    # Each rank contributes one fingerprint of ordered layouts only.
    from device_utils import all_reduce_sum
    pins = torch.zeros(4, 32, dtype=torch.int32)
    pins[rank] = torch.tensor(list(bytes.fromhex(commit(layouts))), dtype=torch.int32)
    layout = commit(all_reduce_sum(pins.to(d)).cpu().tolist())
    result = dict(registration=reg, scales=scales, layouts=layout,
                  integrity=commit([reg, scales, layout]))
    driver._consensus(result, ctx)
    with driver._together(d, "reader checkpoint"):
        if ctx.is_main:
            commit_once(path, result)
    return result


def main():
    import torch
    from device_utils import init_distributed, cleanup_distributed
    from textaware import distributed_refcoco as driver

    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    check(len(Path("/proc/swaps").read_text().splitlines()) <= 1, "disable swap for RAM-only evaluation")
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for k in ("pilot", "lookwhere-checkpoint", "cache-dir", "pins", "roster", "bank",
              "output"):
        parser.add_argument("--"+k, required=True, type=Path)
    parser.add_argument("--pins-sha256", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    ctx = init_distributed("tpu")
    try:
        check(ctx.world_size == 4 and ctx.backend == "tpu_dist" and ctx.device.type == "tpu"
              and ctx.rank == ctx.local_rank, "four TPU ranks required")
        with driver._together(ctx.device, "cohort verification"):
            pairs = checked_inputs(args)
            source_guard(args.revision)
            check(not args.output.is_symlink() and args.output.is_dir()
                  and not args.output.stat().st_mode & 0o077 and len(args.revision) == 40,
                  "invalid results area")
        driver._consensus([args.revision, args.pins_sha256, str(args.output.resolve()), args.resume], ctx)
        regs = {}
        for tag in READERS:
            regs[tag] = score_reader(args, ctx, tag, pairs)
            gc.collect()
        with driver._together(ctx.device, "aggregate readback"):
            if ctx.is_main:
                check(len({z["layouts"] for z in regs.values()}) == 1, "reader layout drift")
                for tag in READERS:
                    check(canonical(restore_summary(args.output/(tag+"-validated.json"),
                                                    regs[tag]["registration"])) == canonical(regs[tag]),
                          "readback mismatch")
                report = combine({k: v["scales"] for k, v in regs.items()})
                commit_once(args.output/"dispersion.json", report)
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
