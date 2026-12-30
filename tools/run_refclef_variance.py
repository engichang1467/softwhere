"""Locked, four-rank, evaluation-only driver for the separate variance cohort."""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import time
import uuid

from tools.refclef_variance_cohort import (
    BLOCKS, DECISION, PROTOCOL, canonical, commit, disjoint, validate_geometry,
)
from tools.refclef_variance_stats import READERS, check, summarize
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


def keyfile(path):
    from cryptography.fernet import Fernet
    check(not path.is_symlink() and path.stat().st_mode & 0o077 == 0
          and path.stat().st_uid == os.geteuid(), "insecure receipt key")
    return Fernet(path.read_bytes())


def save_block(path, box, binding, values, sites):
    # Authenticated encryption also protects low-entropy sufficient statistics.
    data = canonical(dict(binding=binding, delta=values, layouts=sites))
    check(len(data) <= 256, "unexpected receipt size")
    atomic(path, box.encrypt(data.ljust(256)))


def restore_block(path, box, binding):
    check(not path.is_symlink(), "linked receipt")
    item = json.loads(box.decrypt(path.read_bytes()))
    x = item["delta"]
    check(item["binding"] == binding and len(x) == 3 and
          all(type(v) is int and abs(v) <= limit for v, limit in zip(x, (4, 2, 2), strict=True))
          and len(item["layouts"]) == 64, "stale or invalid receipt")
    return x, item["layouts"]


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


def receipt_path(root, tag, index):
    check(tag in READERS and type(index) is int and 0 <= index < BLOCKS, "bad block identity")
    return root / f"{tag}-{index:03d}.bin"


def registration(args, reader, runtime, tag, theta):
    from tools.run_refcoco_menu import CHECKPOINTS
    from tools.audit_refcoco_replication import TEACHER, QWEN

    check(reader["checkpoint"] == CHECKPOINTS[tag] and reader["selector"] == SELECTORS[tag]
          and reader["teacher"] == TEACHER and reader["revision"] == QWEN
          and reader["update"] == 128 and runtime["amp"] == "torch.bfloat16", "reader pin drift")
    return commit([PROTOCOL, args.pins_sha256, args.revision, reader, runtime, tag, theta, 4])


def collect(root, box, reg_by_reader):
    out = {}
    site_ids = {}
    expected = {receipt_path(root, tag, i) for tag in READERS for i in range(BLOCKS)}
    check(set(root.glob("*.bin")) == expected, "incomplete or unexpected receipts")
    for tag in READERS:
        reg = reg_by_reader[tag]
        data = []
        for i in range(BLOCKS):
            delta, layout = restore_block(receipt_path(root, tag, i), box, commit([reg, i]))
            check(site_ids.setdefault(i, layout) == layout, "reader-specific control drift")
            data.append(delta)
        out[tag] = data
    return out


def score_reader(args, ctx, tag, pairs, box):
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
    # A rank owns both directions. Every rank enters each synchronization point.
    for turn, i in enumerate(range(rank, BLOCKS, 4)):
        with driver._together(d, "sealed block"):
            path, binding = receipt_path(args.output, tag, i), commit([reg, i])
            if path.exists():
                check(args.resume, "existing block")
                restore_block(path, box, binding)
            else:
                started = time.monotonic()
                rows = pairs[i]
                tensors = [Frame(*p["size"]).pixels(decoded(p, bank))[None].to(d) for p in rows]
                values, anchors = evaluate_block(model, proc, rows, tensors)
                if turn == 0:
                    check((values, anchors) == evaluate_block(model, proc, rows, tensors),
                          "scalar anchor drift")
                synchronize(d)
                # Only ordered layout identity is retained, never generated tokens.
                layouts = commit([[a[0], a[1], a[2], [item[0] for item in a[6]]] for a in anchors])
                save_block(path, box, binding, values, layouts)
                del values, anchors, tensors
                print(json.dumps(dict(rank=rank, reader=tag, blocks=turn+1,
                                      elapsed=round(time.monotonic()-started, 2))), flush=True)
    with driver._together(d, "postflight"):
        check(before == weights(model, d), "parameter mutation")
    return reg


def main():
    import torch
    from device_utils import init_distributed, cleanup_distributed
    from textaware import distributed_refcoco as driver

    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for k in ("pilot", "lookwhere-checkpoint", "cache-dir", "pins", "roster", "bank",
              "output", "receipt-key"):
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
            box = keyfile(args.receipt_key)
            check(not args.output.is_symlink() and args.output.is_dir()
                  and not args.output.stat().st_mode & 0o077 and len(args.revision) == 40,
                  "invalid results area")
        driver._consensus([args.revision, args.pins_sha256, str(args.output.resolve()), args.resume], ctx)
        regs = {}
        for tag in READERS:
            regs[tag] = score_reader(args, ctx, tag, pairs, box)
            gc.collect()
        with driver._together(ctx.device, "aggregate readback"):
            if ctx.is_main:
                report = summarize(collect(args.output, box, regs))
                atomic(args.output/"registration.json", canonical(regs))
                atomic(args.output/"dispersion.json", canonical(report))
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
