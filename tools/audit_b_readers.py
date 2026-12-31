"""Cold-load the two pinned Issue #80 B readers without scoring or training.

Use the original pilot tree and an already populated, trusted offline Qwen cache.
This process has no panel or output directory argument and writes no checkpoint.
"""

from __future__ import annotations

import argparse
from hashlib import file_digest
import json
import math
import os
from pathlib import Path


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def _sha(path: Path) -> str:
    _require(path.is_file() and not path.is_symlink(), "Missing or linked recovery input")
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _history(path: Path) -> str:
    """Reject torn, duplicate or speculative metrics without trimming the original."""
    from textaware.train import _unique_fields

    pin = _sha(path)
    raw = path.read_bytes()
    rows = raw.split(b"\n")
    _require(len(rows) == 129 and not rows[-1], "Expected 128 complete journal entries")
    for step, line in enumerate(rows[:-1], 1):
        record = json.loads(line, object_pairs_hook=_unique_fields)
        _require(isinstance(record, dict) and type(record.get("train/step")) is int
                 and record["train/step"] == step and all(
                     type(v) in (int, float) and math.isfinite(v) for v in record.values()),
                 "Invalid journal entry")
    _require(_sha(path) == pin, "Journal changed")
    return pin


def _parameters(model, state: dict, device) -> tuple[int, int]:
    """Read back one installed FP32 parameter at a time."""
    import torch

    from textaware.precision import _leaves, _saved
    from textaware.train import check_pilot_update

    precision = state["trainable_precision"]
    leaves = _leaves(model)
    _require(not model.training and precision["version"] == 1 and precision["master"] == "fp32"
             and precision["origin"] == "fresh" and list(leaves) == precision["names"],
             "Wrong model mode, precision or parameter order")
    _require(state["step"] == 512 and state["grad_acc_steps"] == 4, "Wrong step")
    opt = state["optimizer"]
    check_pilot_update(opt, state["lr_scheduler"], 128)
    _require(len(opt["param_groups"]) == 1
             and opt["param_groups"][0]["params"] == list(range(len(leaves))),
             "Wrong optimizer parameter order")
    for i, (key, param) in enumerate(leaves.items()):
        original = _saved(state, key)
        _require(param.device.type == device.type and param.dtype == original.dtype == torch.float32
                 and torch.isfinite(original).all().item() and torch.equal(param.detach().cpu(), original),
                 "Installed trainable differs from checkpoint")
        row = opt["state"][i]
        for name in ("exp_avg", "exp_avg_sq"):
            moment = row[name]
            _require(moment.dtype == torch.float32 and moment.shape == original.shape
                     and torch.isfinite(moment).all().item()
                     and (name == "exp_avg" or (moment >= 0).all().item()), "Invalid AdamW moment")
    return len(leaves), sum(p.numel() for p in leaves.values())


def audit(args: argparse.Namespace, seed: int, device) -> dict:
    import torch

    from tools.audit_refcoco_replication import QWEN, TEACHER
    from tools.run_refcoco_menu import CHECKPOINTS, TRAIN_AUDIT, _restore

    tag = f"{seed}-B"
    _require(tag in CHECKPOINTS, "Unknown reader")
    folder = args.pilot / f"seed-{seed}"
    arm = folder / f"seed-{tag}"
    path = arm / "checkpoint_512.pt"
    checkpoint = _sha(path)
    _require(checkpoint == CHECKPOINTS[tag] and _sha(args.lookwhere_checkpoint) == TEACHER,
             "Reader or teacher hash mismatch")
    history = _history(arm / "metrics.jsonl")
    protocol, config = folder / "protocol.json", arm / "config.json"
    selector = folder / "selector.pt"
    hashes = [_sha(p) for p in (protocol, config, selector)]
    p = json.loads(protocol.read_text())
    a = json.loads(config.read_text())["args"]
    fields = dict(seed=seed, dataset="refcoco", batch_size=64, grad_acc_steps=4, max_steps=2000,
                  xattn_heads=8, xattn_head_dim=64, cross_attn_every_n_layers=4)
    _require(all(p[k] == a[k] == v for k, v in fields.items())
             and p["device_type"] == "tpu" and p["world_size"] == 4 and p["effective_batch"] == 256
             and p["sites"] == 72 and p["maps"] == 4 and p["distance"] == 2 and p["distill_steps"] == 600
             and p["teacher"] == TEACHER and p["manifest"] == TRAIN_AUDIT and p["llm_revision"] == QWEN
             and p["engineering"] is False and a["engineering"] is False and a["fixed_padding"] is True
             and a["arm"] == "B" and a["selection_mode"] == "image_only" and a["connector_type"] == "gated"
             and a["trainable_precision"] == "fp32" and a["head_digest"] == hashes[2],
             "Unexpected pilot provenance")
    run = argparse.Namespace(**vars(args), reader=tag)
    model, _, identity = _restore(run, device)
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    schedule = state["schedule"]
    _require(state["pilot"] == dict(arm="B", seed=seed, selector_sha256=hashes[2])
             and schedule["seed"] == seed and schedule["batch_size"] == 64
             and schedule["world_size"] == 4 and schedule["dtype"] == "torch.bfloat16"
             and identity["checkpoint"] == checkpoint and identity["selector"] == hashes[2],
             "Checkpoint metadata mismatch")
    tensors, elements = _parameters(model, state, device)
    _require(_sha(path) == checkpoint and _sha(args.lookwhere_checkpoint) == TEACHER
             and [_sha(p) for p in (protocol, config, selector)] == hashes
             and _sha(arm / "metrics.jsonl") == history, "Recovery inputs changed")
    return dict(reader=tag, tensors=tensors, elements=elements, journal=history,
                journal_updates=128, microstep=512, master="fp32", **identity)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("pilot", "cache-dir", "lookwhere-checkpoint"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "tpu"), required=True)
    args = parser.parse_args(argv)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", WANDB_MODE="disabled",
                      HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1")
    import torch
    import textaware  # noqa: F401  (make the repository device utilities available)
    from device_utils import cleanup_distributed, init_distributed

    ctx = init_distributed(args.device)
    try:
        _require(ctx.device.type == args.device and ctx.world_size == (4 if args.device == "tpu" else 1),
                 "Expected one CPU worker or four TPU ranks")
        with torch.no_grad():
            readers = [audit(args, seed, ctx.device) for seed in (42, 43)]
        _require(readers[0]["selector"] != readers[1]["selector"], "Reused selector")
        print(json.dumps(dict(rank=ctx.rank, world_size=ctx.world_size, device=args.device,
                              readers=readers, training_updates=0, real_photos=0,
                              generations=0, released=False), sort_keys=True), flush=True)
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
