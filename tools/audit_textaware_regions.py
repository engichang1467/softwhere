"""CPU-only audit of one localized development checkpoint and its committed history.

Use the training CLI plus --receipt. The metrics digest covers the exact
newline-terminated bytes through the requested update. A later resume may
replace config.json and append rows. The settings digest normalizes that
single mutable stop field back to the requested boundary.

The launch already verifies the historical controls. Here the signed-off
control receipt pins the shared selector and stack size. Order is rebuilt
without samples. Initialization is a recorded pre-update digest, checked
across saved identities. For a fixed seed and stop, compare tokens_sha256
across all three arms. It covers the ordered per-update counts of caption
answers, localized answers and total unpadded text tokens. This cannot
establish token content or prove the actual execution of a swap.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys

if __name__ == "__main__":
    os.environ.update(SOFTWHERE_BACKEND="cpu", TORCH_DEVICE_BACKEND_AUTOLOAD="0",
                      WANDB_MODE="disabled", HF_HUB_OFFLINE="1")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from textaware import train
from textaware.mixed_regions import CAPTION_SHA256, VALID, _FIT, _batches
from textaware.pilot_restore import _receipt
from textaware.region_protocol import BOUNDARIES, FIT, MICROSTEPS, TRIALS, fingerprint
from tools import textaware_pilot_report as report
from tools import textaware_recovery_audit as recovery
from tools.profile_textaware import _file
from tools.textaware_recovery_audit import _bytes, _check, _sha
from tools.train_textaware_regions import parser


def _order(seed):
    """Replicate bind_orders over the complete planned prefix, even at stop 1."""
    ranks = [train.epoch_indices(VALID, 0, rank, 4, seed)[:MICROSTEPS] for rank in range(4)]
    batches = _batches(sum(n for n, _ in _FIT), seed)
    for i in range(3, MICROSTEPS, 4):
        for keys, key in zip(ranks, next(batches), strict=True):
            keys[i] = key
    hashes = [bytes.fromhex(fingerprint(keys)) for keys in ranks]
    _check(len(set(hashes)) == 4, "rank_order")
    return hashlib.sha256(b"".join(hashes)).hexdigest()


def _settings(opts, run, selector_path, selector):
    """Recreate the pre-construction config without loading any pretrained model."""
    cfg = recovery._json(_file(run / "config.json"))
    arm = TRIALS[opts.trial]
    stop = cfg["args"]["stop_after_updates"]
    _check(type(stop) is int and stop in BOUNDARIES and opts.stop <= stop, "declared_stop")
    args = train.parse_args([
        "--dataset", "llava-pretrain",
        "--data-dir", str(opts.captions), "--arms", arm, "--device", "tpu",
        "--cache-dir", str(opts.cache_dir), "--lookwhere-checkpoint", str(opts.lookwhere_checkpoint),
        "--output-dir", str(opts.output.resolve()), "--seed", str(opts.seed), "--wandb-mode", "disabled",
        "--fixed-padding", "--check-answer-every", "32", "--stop-after-updates", str(stop),
        "--batch-size", "4", "--grad-acc-steps", "64", "--max-seq-len", "128", "--num-workers", "0",
        "--save-steps", "32", "--num-foveal-tokens", "4", "--topk-patches", "72", "--nms-min-dist", "2",
    ])
    args.selection_mode, args.connector_type = recovery.ARMS[arm]
    args.arm, args.trial, args.resume = arm, opts.trial, run.name
    args.wandb_id = "offline-" + run.name
    args.selector_head, args.head_digest = str(selector_path), selector
    model = train.build_model_config(args)
    model.dtype = torch.bfloat16
    init = cfg["pilot"]["init_sha256"]
    _check(isinstance(init, str) and re.fullmatch("[a-f0-9]{64}", init) and int(init, 16), "init_digest")
    pilot = dict(arm=arm, seed=opts.seed, trial=opts.trial, selector_sha256=selector,
                 recipe="region-1in4-v1", order_sha256=_order(opts.seed), fit_sha256=fingerprint(_FIT),
                 init_sha256=init)
    expected_args = vars(args).copy()
    # Archived localized runs predate both RefCOCO flags. Hash the original schema.
    if "dataset" not in cfg["args"] and "engineering" not in cfg["args"]:
        del expected_args["dataset"], expected_args["engineering"]
    expected = dict(args=expected_args, model_config=model.to_dict(), pilot=pilot)
    _check(_bytes(cfg) == _bytes(json.loads(json.dumps(expected, default=str))), "region_config")
    if arm == "C":
        other = "LC" if opts.trial == "LX" else "LX"
        peer = opts.output / f"{other}{opts.seed}" / "config.json"
        if peer.exists():
            peer_pilot = recovery._json(_file(peer))["pilot"]
            _check(_bytes(peer_pilot) == _bytes(dict(pilot, trial=other)), "paired_initialization")
    cfg["args"]["stop_after_updates"] = opts.stop
    schedule = {k: vars(args)[k] for k in ("seed", "batch_size", "grad_acc_steps", "max_seq_len",
                "fixed_padding", "lr", "weight_decay", "warmup_ratio", "max_grad_norm", "diversity_loss_weight")}
    schedule.update(updates=args.max_steps, dtype=str(model.dtype), world_size=4)
    return pilot, model, schedule, stop, _sha(cfg)


def _checkpoint(run, updates, pilot, model, schedule, head, control):
    micro = updates * schedule["grad_acc_steps"]
    state, checksum = recovery._load(_file(run / f"checkpoint_{micro}.pt"))
    fixed = dict(step=micro, grad_acc_steps=schedule["grad_acc_steps"], pilot=pilot, schedule=schedule,
                 llm_model_name=model.llm_model_name, llm_revision=model.llm_revision,
                 xattn_blocks={}, media_marker_delta=None, scaler={})
    _check(set(state) == set(fixed) | {"resampler", "optimizer", "lr_scheduler"}
           and _bytes({k: state[k] for k in fixed}) == _bytes(fixed), "checkpoint_identity")
    first = run / "checkpoint_64.pt"
    if updates > 1 and first.exists():
        # Read only metadata from the optional pause after the first update.
        prior = torch.load(_file(first), weights_only=True, map_location="meta", mmap=True)
        _check(_bytes(prior["pilot"]) == _bytes(pilot) and prior["step"] == 64
               and _bytes(prior["schedule"]) == _bytes(schedule), "first_boundary")
    tensors = state["resampler"]
    v, h = model.vision_hidden_size, model.llm_hidden_size
    shapes = {"head." + k: tuple(t.shape) for k, t in head.items()}
    shapes.update({"project.linear_1.weight": (h, v), "project.linear_1.bias": (h,),
                   "project.linear_2.weight": (h, h), "project.linear_2.bias": (h,)})
    if pilot["arm"] == "C":
        shapes["question_projection.weight"] = (v, h)
    _check(list(tensors) == list(shapes) and len(tensors) == control["tensors"], "parameter_order")
    _check(all(t.dtype == torch.float32 and tuple(t.shape) == shapes[k] for k, t in tensors.items()),
           "parameter_layout")
    elements = sum(t.numel() for t in tensors.values())
    _check(elements == control["elements"], "parameter_count")
    hashes = {k: recovery._tensor(t) for k, t in tensors.items()}
    _check(set(state["optimizer"]) == {"param_groups", "state"}, "optimizer_fields")
    optimizer = recovery._optimizer(schedule, state, updates, schedule["updates"], tensors)
    change = recovery._changes(head, {k: tensors["head." + k] for k in head}, "S")
    _check(change["changed_elements"] > 0, "unchanged_selector")
    return dict(checkpoint_sha256=checksum, microbatches=micro, updates=updates, elements=elements,
                tensors_sha256=_sha(hashes), schedule_sha256=_sha(schedule), head_vs_shared=change, **optimizer)


def _history(path, opts, declared, checkpoint):
    lines = _file(path).read_bytes().split(b"\n")
    _check(lines.pop() == b"" and opts.stop <= len(lines) <= declared and len(lines) in BOUNDARIES,
           "history_boundary")
    digest = hashlib.sha256()
    tokens = []
    probes = 0
    for i, line in enumerate(lines, 1):
        row = report._decode(line.decode("utf-8"))
        split = {}
        for part, count in (("caption", 192), ("region", 64)):
            for key in ("ce", "kl", "answer_tokens"):
                value = row.pop(f"train/{part}_{key}", None)
                _check(report._numeric(value), "invalid_split_metric")
                split[part, key] = value
            n = split[part, "answer_tokens"]
            _check(n == int(n) and count <= n <= count * 126, "answer_tokens")
            _check(split[part, "ce"] >= 0 and split[part, "kl"] >= -1e-5, "split_loss")
        # Reuse the exact caption-pilot whitelist, objective, cadence, LR and timing checks.
        _, probe, _ = report._row(row, opts.seed, TRIALS[opts.trial], i, {"max_seq_len": 128}, 32)
        _check(row["train/trainable_parameters"] == checkpoint["elements"] and row["train/grad_norm"] > 0,
               "gradient_or_trainable_count")
        text = row["train/text_length"] * 256
        answers = split["caption", "answer_tokens"] + split["region", "answer_tokens"]
        _check(text == int(text) and answers + 2 * 256 <= text, "impossible_token_accounting")
        for key, total in (("ce", "ce_loss"), ("kl", "spatial_kl")):
            mean = .75 * split["caption", key] + .25 * split["region", key]
            _check(math.isclose(mean, row["train/" + total], abs_tol=1e-6, rel_tol=1e-5), "mix_weighting")
        if i <= opts.stop:
            tokens.append((int(split["caption", "answer_tokens"]), int(split["region", "answer_tokens"]), int(text)))
            digest.update(line + b"\n")
            probes += int(probe is not None)
        if i == opts.stop:
            _check(row["train/lr"] == checkpoint["next_lr"], "checkpoint_history_lr")
    return dict(metrics_sha256=digest.hexdigest(), probes=probes, tokens_sha256=_sha(tokens),
                caption_answer_tokens=sum(row[0] for row in tokens), region_answer_tokens=sum(row[1] for row in tokens))


def audit(opts):
    """Return a path-free, JSON-safe receipt for one registered training boundary."""
    _check(type(opts.seed) is int and opts.seed in (42, 43) and opts.trial in TRIALS
           and type(opts.stop) is int and opts.stop in BOUNDARIES, "trial_boundary")
    run = opts.output / f"{opts.trial}{opts.seed}"
    _check(run.is_dir() and not run.is_symlink(), "run_directory")
    for name, (_, pin) in zip(FIT, _FIT, strict=True):
        _check(recovery._file(_file(opts.panels / f"{name}.jsonl")) == pin, "fit_source")
    control = _receipt(opts.pilot, opts.seed, TRIALS[opts.trial])
    selector_path = opts.pilot.resolve(strict=True) / f"seed-{opts.seed}" / "selector.pt"
    head, selector = recovery._load(_file(selector_path))
    _check(control["selector_sha256"] == selector and control["manifest_sha256"] == CAPTION_SHA256
           and control["teacher_sha256"] == report.FIXED["teacher"], "shared_sources")
    pilot, model, schedule, declared, settings = _settings(opts, run, selector_path, selector)
    checkpoint = _checkpoint(run, opts.stop, pilot, model, schedule, head, control)
    history = _history(run / "metrics.jsonl", opts, declared, checkpoint)
    return dict(pilot=pilot, settings_sha256=settings, control_sha256=_sha(control),
                horizon=schedule["updates"], **checkpoint, **history)


def main(argv=None):
    cli = parser()
    cli.description = __doc__
    cli.allow_abbrev = False
    cli.add_argument("--receipt", type=Path, required=True)
    opts = cli.parse_args(argv)
    try:
        result = audit(opts)
        payload = _bytes(result) + b"\n"
        opts.receipt.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with open(opts.receipt, "xb", opener=lambda path, flags: os.open(path, flags, 0o600)) as stream:
            stream.write(payload)
    except Exception as exc:
        print(json.dumps({"error": str(exc) if isinstance(exc, recovery.Invalid) else "invalid_region_evidence"}))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
