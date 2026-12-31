"""Offline D3 reader candidate audit. Never fits, instantiates a model or issues clearance."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
from types import SimpleNamespace

import torch

from textaware.config import LLM_NAMES, QWEN4B, QWEN4B_REVISION, decoder_identity
from textaware.precision import _saved
from textaware.train import _unique_fields, check_pilot_update
from tools.audit_b_readers import _history, _sha

SEEDS = (42, 43)
UPDATES = 128
NAME = LLM_NAMES[QWEN4B]
PINNED = decoder_identity(SimpleNamespace(llm_model_name=NAME,
                                        llm_revision=QWEN4B_REVISION, image_token="<image>"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(), object_pairs_hook=_unique_fields)


def receipt(path, expected):
    require(path.absolute() == path.resolve() and _sha(path) == expected, "file identity mismatch")


def plan(protocol, config, seed, pins):
    """Check the update cap independently of a filename or the old recipe."""
    require(seed in SEEDS and type(seed) is int, "unexpected seed")
    for field in ("teacher", "manifest", "selector", "protocol", "config", "history", "checkpoint"):
        require(isinstance(pins[field], str) and re.fullmatch("[a-f0-9]{64}", pins[field]),
                "invalid commitment")
    require(len(set(pins.values())) == len(pins), "ambiguous commitments")
    expected = dict(**PINNED, llm_revision=QWEN4B_REVISION, teacher=pins["teacher"],
                    manifest=pins["manifest"], seed=seed, device_type="tpu", world_size=4,
                    engineering=False, dataset="refcoco", sites=72, maps=4, distance=2,
                    variant="v10", aggregation="max", max_steps=UPDATES, max_seq_len=128,
                    cross_attn_every_n_layers=4)
    for field, value in expected.items():
        require(type(protocol.get(field)) is type(value) and protocol[field] == value,
                "wrong reader protocol")
    for k in ("batch_size", "grad_acc_steps", "distill_steps", "xattn_heads", "xattn_head_dim"):
        require(type(protocol[k]) is int and protocol[k] > 0, "invalid sizing")
    require(protocol["batch_size"] % protocol["world_size"] == 0 and
            protocol["effective_batch"] == protocol["batch_size"] * protocol["grad_acc_steps"],
            "inconsistent global batch")
    for k in ("seed", "dataset", "max_steps", "max_seq_len", "batch_size", "grad_acc_steps",
              "distill_steps", "xattn_heads", "xattn_head_dim", "cross_attn_every_n_layers",
              "lr", "weight_decay", "warmup_ratio", "max_grad_norm"):
        require(config[k] == protocol[k], "config drift")
    require(config["arm"] == "B" and config["connector_type"] == "gated"
            and config["selection_mode"] == "image_only" and config["llm"] == QWEN4B
            and config["trainable_precision"] == "fp32" and config["head_digest"] == pins["selector"]
            and config.get("diversity_loss_weight") == 0 and config["fixed_padding"] is True and config["engineering"] is False,
            "not a D3 B candidate")
    require(config.get("num_foveal_tokens") in (None,4) and config.get("topk_patches") in (None,72)
            and config["nms_min_dist"] == 2 and config["softwhere_variant"] == "v10"
            and config["softwhere_agg"] == "max", "selector configuration drift")
    return UPDATES * protocol["grad_acc_steps"]


def check_config(saved, protocol):
    resolved = dict(llm_model_name=NAME, llm_revision=QWEN4B_REVISION, num_foveal_tokens=4,
                    softwhere_topk_patches=72, softwhere_nms_min_dist=2, softwhere_variant="v10",
                    softwhere_agg="max", selection_mode="image_only", connector_type="gated",
                    trainable_precision="fp32", cross_attn_every_n_layers=4,
                    xattn_num_heads=protocol["xattn_heads"], xattn_head_dim=protocol["xattn_head_dim"])
    require(all(saved.get(k) == v for k, v in resolved.items()), "resolved model drift")


def check_terminal(protocol, opt, scheduler):
    lr = protocol["lr"]
    require(math.isfinite(lr) and lr > 0 and 0 <= protocol["warmup_ratio"] < 1, "bad schedule")
    warm = int(UPDATES * protocol["warmup_ratio"])
    if warm:
        require(scheduler.get("_milestones") == [warm] and len(scheduler["_schedulers"]) == 2,
                "warmup mismatch")
        linear, cosine = scheduler["_schedulers"]
        require(linear["total_iters"] == warm and linear["start_factor"] == 1e-8/lr
                and linear["end_factor"] == 1 and linear["base_lrs"] == [lr], "linear schedule")
    else:
        require("_schedulers" not in scheduler, "unexpected warmup")
        cosine = scheduler
    require(cosine["T_max"] == cosine["last_epoch"] == UPDATES-warm
            and cosine["base_lrs"] == [lr] and cosine["eta_min"] == lr*.01
            and cosine["_last_lr"] == [lr*.01] == scheduler["_last_lr"], "cosine schedule")
    group = opt["param_groups"][0]
    require(group["betas"] == (.9, .999) and group["eps"] == 1e-8
            and group["weight_decay"] == protocol["weight_decay"] and group["amsgrad"] is False
            and group["maximize"] is False and group["initial_lr"] == lr, "AdamW settings drift")


def logged_rate(step, protocol):
    peak = protocol["lr"]
    warm = int(UPDATES*protocol["warmup_ratio"])
    if step < warm:
        return 1e-8 + (peak-1e-8)*step/warm
    cosine = .5*(1+math.cos(math.pi*(step-warm)/(UPDATES-warm)))
    return peak*.01 + peak*.99*cosine


def check_log(path, cadence, terminal, protocol):
    require(cadence is None or (type(cadence) is int and cadence > 0), "probe cadence")
    for line in path.read_text().splitlines():
        entry = json.loads(line, object_pairs_hook=_unique_fields)
        require({"train/step", "train/loss", "train/grad_norm", "train/lr",
                 "train/trainable_parameters", "train/visual_length"} <= entry.keys()
                and entry["train/visual_length"] == 72 and entry["train/grad_norm"] >= 0
                and entry["train/trainable_parameters"] > 0, "invalid core metrics")
        i = entry["train/step"]
        require(math.isclose(entry["train/lr"], logged_rate(i, protocol), rel_tol=1e-8, abs_tol=1e-14),
                "learning rate history")
        if i in (1, UPDATES):
            require(entry.get("train/parameter_delta_l2", 0) > 0, "no parameter change")
        if i == 1 or (cadence and i % cadence == 0):
            require(entry.get("probe/attention_gate", 0) > 0
                    and entry.get("probe/answer_head_grad", 0) > 0, "inactive probe")
        if cadence:
            need = entry["train/step"] == 1 or entry["train/step"] % cadence == 0
            probes = {k for k in entry if k.startswith("probe/")}
            require(probes == ({"probe/attention_gate","probe/answer_head_grad"} if need else set()),
                    "probe history")
    require(entry["train/lr"] == terminal, "terminal rate drift")


def verify_state(state, protocol, seed, pins):
    """Check recovery metadata and all stored FP32 trainables and AdamW moments."""
    accumulation = protocol["grad_acc_steps"]
    require(type(state["step"]) is int and type(state["grad_acc_steps"]) is int
            and state["step"] == UPDATES * accumulation and state["grad_acc_steps"] == accumulation
            and state["llm_model_name"] == NAME and state["llm_revision"] == QWEN4B_REVISION
            and state["pilot"] == dict(arm="B", seed=seed, selector_sha256=pins["selector"]),
            "checkpoint boundary mismatch")
    schedule = state["schedule"]
    expected = dict(**PINNED, dtype="torch.bfloat16", arm="B", seed=seed, engineering=False,
                    selection="image_only", audit=pins["manifest"], head=pins["selector"],
                    fixed_padding=True, updates=UPDATES)
    for k in ("teacher", "world_size", "batch_size", "grad_acc_steps", "dataset", "max_seq_len",
              "sites", "maps", "distance", "aggregation", "variant", "lr", "weight_decay",
              "warmup_ratio", "max_grad_norm"):
        expected[k] = protocol[k]
    require(schedule.get("diversity_loss_weight") == 0, "unexpected diversity objective")
    require(all(type(schedule.get(k)) is type(v) and schedule[k] == v for k, v in expected.items()),
            "changed checkpoint schedule")
    prec = state["trainable_precision"]
    require(type(prec["version"]) is int and (prec["version"], prec["master"], prec["origin"]) == (1, "fp32", "fresh"),
            "missing or promoted FP32 masters")
    names = prec["names"]
    gates = {f"xattn_blocks.{i}.{gate}_gate" for i in range(9) for gate in ("attn", "ff")}
    require(gates.issubset(names) and len(set(names)) == len(names) and names[-1] == "media_marker_delta"
            and any(n.startswith("resampler.") for n in names), "missing connector or selector")
    order = [f"{part}.{key}" for part in ("resampler", "xattn_blocks") for key in state[part]
             ] + ["media_marker_delta"]
    require(names == order, "parameter order mismatch")
    opt = state["optimizer"]
    check_pilot_update(opt, state["lr_scheduler"], UPDATES)
    require(len(opt["param_groups"]) == 1 and
            opt["param_groups"][0]["params"] == list(range(len(names))), "optimizer order")
    check_terminal(protocol, opt, state["lr_scheduler"])
    require(all(type(i) is int for i in opt["state"])
            and all(type(i) is int for i in opt["param_groups"][0]["params"]), "noninteger ID")
    signature = []
    for i, name in enumerate(names):
        row = opt["state"][i]
        require(set(row) == {"step", "exp_avg", "exp_avg_sq"} and torch.is_tensor(row["step"])
                and row["step"].ndim == 0 and row["step"].dtype in (torch.float32, torch.float64)
                and row["step"].item() == UPDATES, "AdamW step or keys")
        tensor = _saved(state, name)
        require(tensor.dtype == torch.float32 and torch.isfinite(tensor).all()
                and tensor.numel() > 0, "invalid master")
        for key in ("exp_avg", "exp_avg_sq"):
            moment = opt["state"][i][key]
            require(moment.shape == tensor.shape and moment.dtype == torch.float32
                    and torch.isfinite(moment).all() and (key == "exp_avg" or (moment >= 0).all()),
                    "invalid optimizer moment")
        signature.append((name, tuple(tensor.shape), str(tensor.dtype)))
    return signature


def audit_one(root, seed, pins):
    base = root / f"seed-{seed}"
    arm = base / f"seed-{seed}-B"
    files = dict(protocol=base/"protocol.json", selector=base/"selector.pt",
                 config=arm/"config.json", history=arm/"metrics.jsonl")
    for key, path in files.items():
        receipt(path, pins[key])
    protocol = read(files["protocol"])
    config = read(files["config"])
    steps = plan(protocol, config["args"], seed, pins)
    check_config(config["model_config"], protocol)
    require(_history(files["history"]) == pins["history"], "journal mismatch")
    files["checkpoint"] = arm / f"checkpoint_{steps}.pt"
    receipt(files["checkpoint"], pins["checkpoint"])
    for filename in arm.glob("checkpoint_*.pt"):
        matched = re.fullmatch(r"checkpoint_([1-9][0-9]*)\.pt", filename.name)
        require(matched and int(matched[1]) <= steps, "unexpected checkpoint after cap")
    state = torch.load(files["checkpoint"], weights_only=True, mmap=True, map_location="cpu")
    signature = verify_state(state, protocol, seed, pins)
    check_log(files["history"], config["args"]["check_answer_every"], state["lr_scheduler"]["_last_lr"][0], protocol)
    for key, path in files.items():
        receipt(path, pins[key])
    return {k: v for k, v in protocol.items() if k not in ("seed", "study_id")}, signature


def verify_pair(pins):
    require(set(pins) == {"42", "43"}, "require exactly two readers")
    for field in ("teacher", "manifest"):
        require(pins["42"][field] == pins["43"][field], "source mismatch")
    for field in ("checkpoint", "protocol", "config", "selector", "history"):
        require(pins["42"][field] != pins["43"][field], "duplicate seed evidence")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for arg in ("pilot", "teacher", "audit", "pins"):
        parser.add_argument("--"+arg, required=True, type=Path)
    parser.add_argument("--pins-sha256", required=True)
    args = parser.parse_args(argv)
    receipt(args.pins, args.pins_sha256)
    pins = read(args.pins)
    verify_pair(pins)
    receipt(args.teacher, pins["42"]["teacher"])
    receipt(args.audit, pins["42"]["manifest"])
    results = [audit_one(args.pilot, seed, pins[str(seed)]) for seed in SEEDS]
    require(results[0] == results[1], "reader configurations or tensor counts differ")
    print(json.dumps(dict(artifact_checks=True, installed=False, seeds=SEEDS, updates=UPDATES,
                          master_tensors_each=len(results[0][1]), training=False, release=False)))


if __name__ == "__main__":
    main()
