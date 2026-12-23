"""CPU-only TextAware pilot receipt, with no model, data loader or network.

Use the directory containing seed-N. S is distill.pt (optimizer updates).
An arm is checkpoint_{update * grad_acc_steps}.pt (microbatches). Previous
must be an earlier saved checkpoint file of that same stage. Explicit manifest
arguments bind an independent receipt. Otherwise verify the recorded digest
against distillation only, never follow paths embedded in private config.
Index hashes cover compact JSON arrays of zero-based positions in sampler order.
They predict the next update, not what a resumed job actually consumed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import warnings

if __name__ == "__main__":
    os.environ.update(SOFTWHERE_BACKEND="cpu", TORCH_DEVICE_BACKEND_AUTOLOAD="0",
                      HF_HUB_OFFLINE="1", WANDB_MODE="disabled", TPU_VISIBLE_CHIPS="")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from textaware.config import LLM_NAMES, QWEN3_REVISION
from textaware.train import build_lr_scheduler, check_pilot_update, epoch_indices

ARMS = {"A": ("image_only", "mlp"), "C": ("question_aware", "mlp"),
        "B": ("image_only", "gated"), "D": ("question_aware", "gated")}


class Invalid(ValueError):
    """Messages are fixed audit categories safe to disclose."""


def _check(ok, reason):
    if not ok:
        raise Invalid(reason)


def _object(items):
    result = dict(items)
    _check(len(items) == len(result), "duplicate_json_key")
    return result


def _json(path):
    return json.loads(path.read_bytes(), object_pairs_hook=_object)


def _bytes(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def _sha(value):
    return hashlib.sha256(_bytes(value)).hexdigest()


def _file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _load(path):
    with path.open("rb") as stream:
        before = os.fstat(stream.fileno())
        state = torch.load(stream, map_location="cpu", weights_only=True)
        stream.seek(0)
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        after = path.stat()
        _check(os.path.samestat(before, after) and before.st_ctime_ns == after.st_ctime_ns,
               "checkpoint_changed")
    return state, digest


def _tensor(t):
    _check(isinstance(t, torch.Tensor) and t.device.type == "cpu" and t.layout == torch.strided
           and t.is_floating_point() and t.numel() > 0, "tensor_type")
    flat = t.detach().contiguous().reshape(-1)
    for part in flat.split(1 << 20):
        _check(bool(torch.isfinite(part).all()), "nonfinite_tensor")
    h = hashlib.sha256(_bytes([str(t.dtype), list(t.shape)]))
    h.update(memoryview(flat.view(torch.uint8).numpy()))
    return h.hexdigest()


def _tree(value):
    if isinstance(value, torch.Tensor):
        return {"tensor_sha256": _tensor(value)}
    if isinstance(value, dict):
        return {k: _tree(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_tree(v) for v in value]
    if isinstance(value, float):
        _check(math.isfinite(value), "nonfinite_scalar")
    return value


def _protocol(folder, seed):
    p = _json(folder / "protocol.json")
    study = p.pop("study_id")
    _check(re.fullmatch("[a-f0-9]{32}", study) and p["seed"] == seed and seed in (42, 43), "identity")
    for name in ("manifest", "teacher"):
        _check(re.fullmatch("[a-f0-9]{64}", p[name]), "input_digest")
    _check(p["llm_revision"] == QWEN3_REVISION and p["device_type"] in ("cpu", "cuda", "tpu")
           and (p["sites"], p["maps"], p["distance"]) == (72, 4, 2)
           and p["aggregation"] in ("max", "mean", "logsumexp") and p["variant"] in ("v10", "v11"),
           "pilot_model")
    for key in ("examples", "batch_size", "grad_acc_steps", "effective_batch", "max_steps", "distill_steps",
                "world_size", "max_seq_len", "cross_attn_every_n_layers", "xattn_heads", "xattn_head_dim"):
        _check(type(p[key]) is int and p[key] > 0, "protocol_integer")
    _check(p["examples"] >= p["batch_size"] and p["batch_size"] % p["world_size"] == 0
           and p["effective_batch"] == p["batch_size"] * p["grad_acc_steps"], "batch")
    _check(0 <= p["warmup_ratio"] < 1 and p["lr"] > 0 and p["max_grad_norm"] > 0
           and p["weight_decay"] >= 0, "optimizer_protocol")
    _bytes(p)
    return p, study


def _indices(p, update):
    # Both stages trim DistributedSampler to full global batches before resuming.
    world = p["world_size"]
    local = p["batch_size"] // world
    batches = p["examples"] // p["batch_size"]
    acc = p["grad_acc_steps"]
    first, skip = divmod(update * acc, batches)
    per_rank = []
    for rank in range(world):
        epoch, cursor, left = first, skip, acc
        indices = []
        while left:
            order = epoch_indices(p["examples"], epoch, rank, world, p["seed"])
            take = min(left, batches - cursor)
            indices.extend(order[cursor * local:(cursor + take) * local])
            left -= take
            epoch, cursor = epoch + 1, 0
        _check(len(indices) == acc * local, "rank_cursor")
        per_rank.append(indices)
    global_order = [i for group in zip(*per_rank, strict=True) for i in group]
    _check(len(global_order) == p["effective_batch"], "incomplete_update")
    return dict(epoch=first, microbatch_in_epoch=skip, images=len(global_order),
                rank_sha256=[_sha(ids) for ids in per_rank], global_sha256=_sha(global_order),
                first_microbatch_sha256=_sha(global_order[:p["batch_size"]]))


def _optimizer(p, state, update, total, tensors):
    opt = state["optimizer"]
    schedule = state["scheduler" if "head" in state else "lr_scheduler"]
    check_pilot_update(opt, schedule, update)
    group, = opt["param_groups"]
    _check(group["params"] == list(range(len(tensors)))
           and all(type(i) is int for i in group["params"]), "parameter_order")
    # Replay only scheduler arithmetic, with one empty CPU parameter and no gradients.
    dummy = torch.optim.AdamW([torch.empty(0)], lr=p["lr"], weight_decay=p["weight_decay"])
    reference = build_lr_scheduler(dummy, total, p["warmup_ratio"], p["lr"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        for _ in range(update):
            reference.step()
    _check(_bytes(schedule) == _bytes(reference.state_dict()), "scheduler_state")
    expected = dummy.state_dict()["param_groups"][0]
    _check(_bytes(dict(group, params=[0])) == _bytes(expected), "adamw_group")
    for i, tensor in enumerate(tensors.values()):
        moment = opt["state"][i]
        _check(set(moment) == {"step", "exp_avg", "exp_avg_sq"}
               and torch.is_tensor(moment["step"]) and moment["step"].ndim == 0, "adamw_keys")
        for name in ("exp_avg", "exp_avg_sq"):
            m = moment[name]
            _check(m.shape == tensor.shape and m.dtype == tensor.dtype, "adamw_shape")
        _check(bool((moment["exp_avg_sq"] >= 0).all()), "second_moment")
    return dict(optimizer_sha256=_sha(_tree(opt)), scheduler_sha256=_sha(schedule),
                next_lr=group["lr"], optimizer_states=len(tensors))


def _snapshot(path, p, stage, expected, *, config=None, selector=None, head=None, pinned=False):
    state, file_hash = _load(path)
    fields = ({"head", "scheduler", "protocol"} if stage == "S" else
              {"lr_scheduler", "grad_acc_steps", "scaler", "pilot", "llm_model_name", "llm_revision",
               "resampler", "xattn_blocks", "media_marker_delta"})
    if stage != "S" and "schedule" in state:
        fields.add("schedule")
    _check(set(state) == fields | {"step", "optimizer"}, "checkpoint_fields")
    step = state["step"]
    factor = 1 if stage == "S" else p["grad_acc_steps"]
    total = p["distill_steps" if stage == "S" else "max_steps"]
    _check(type(step) is int and step > 0 and step % factor == 0, "optimizer_boundary")
    update = step // factor
    _check(update <= total and (expected is None or update == expected), "wrong_update")
    if stage == "S":
        _check(_bytes(state["protocol"]) == _bytes(p), "distillation_protocol")
        tensors = state["head"]
        current_head = tensors
    else:
        identity = dict(arm=stage, seed=p["seed"], selector_sha256=selector)
        _check(state["pilot"] == identity and state["grad_acc_steps"] == factor
               and state["llm_model_name"] == LLM_NAMES["qwen3"]
               and state["llm_revision"] == QWEN3_REVISION, "arm_identity")
        if config["fixed_padding"] or "schedule" in state or (pinned and expected is not None):
            _check(_bytes(state.get("schedule")) == _bytes(config), "alignment_schedule")
        tensors = dict(state["resampler"])
        _check(all(k.startswith(("head.", "project.")) or k == "question_projection.weight"
                   for k in tensors), "resampler_keys")
        current_head = {k[5:]: t for k, t in tensors.items() if k.startswith("head.")}
        _check(current_head.keys() == head.keys() and all(
            t.shape == head[k].shape and t.dtype == head[k].dtype for k, t in current_head.items()), "head_layout")
        _check(any(k.startswith("project.") for k in tensors)
               and ("question_projection.weight" in tensors) == (stage in "CD"), "projector")
        blocks, delta = state["xattn_blocks"], state["media_marker_delta"]
        _check(bool(blocks) == (stage in "BD") == (delta is not None), "gated_layout")
        tensors.update({"xattn_blocks." + k: v for k, v in blocks.items()})
        if delta is not None:
            tensors["media_marker_delta"] = delta
    _check(tensors, "empty_parameters")
    hashes = {k: _tensor(t) for k, t in tensors.items()}
    head_hash = _sha({k: hashes[k if stage == "S" else "head." + k] for k in current_head})
    info = dict(update=update, microbatches=update * p["grad_acc_steps"], horizon=total,
                checkpoint_sha256=file_hash, tensors_sha256=_sha(hashes), head_sha256=head_hash,
                tensors=len(tensors), elements=sum(t.numel() for t in tensors.values()),
                **_optimizer(p, state, update, total, tensors))
    if stage != "S":
        info["scaler_sha256"] = _sha(_tree(state["scaler"]))
        info["head_vs_shared"] = _changes(head, current_head, "S")
    return info, tensors


def _settings(folder, p, study, stage, selector):
    cfg = _json(folder / "config.json")
    args, model = cfg["args"], cfg["model_config"]
    mode, connector = ARMS[stage]
    _check(args["arm"] == stage and args["selection_mode"] == mode and args["connector_type"] == connector
           and args["wandb_id"] == f"{study}-{stage}" and args["head_digest"] == selector
           and args["llm"] == "qwen3" and args["diversity_loss_weight"] == 0, "arm_config")
    keys = ("seed", "batch_size", "grad_acc_steps", "lr", "weight_decay", "warmup_ratio", "max_grad_norm",
            "max_seq_len")
    _check(all(args[k] == p[k] for k in (*keys, "max_steps", "distill_steps",
                                         "cross_attn_every_n_layers", "xattn_heads", "xattn_head_dim")),
           "config_protocol")
    _check(model["llm_revision"] == p["llm_revision"] and model["llm_model_name"] == LLM_NAMES["qwen3"]
           and model["num_foveal_tokens"] == p["maps"] and model["softwhere_topk_patches"] == p["sites"]
           and model["softwhere_nms_min_dist"] == p["distance"] and model["softwhere_variant"] == p["variant"]
           and model["softwhere_agg"] == p["aggregation"] and model["selection_mode"] == mode
           and model["connector_type"] == connector, "model_config")
    dtype = str(model.get("dtype", model.get("torch_dtype"))).removeprefix("torch.")
    _check(dtype in ("float32", "bfloat16", "float16") and type(args["fixed_padding"]) is bool, "precision")
    schedule = dict(updates=p["max_steps"], dtype="torch." + dtype, fixed_padding=args["fixed_padding"],
                world_size=p["world_size"], diversity_loss_weight=args["diversity_loss_weight"],
                    **{k: p[k] for k in keys})
    return schedule, bool(args.get("stop_after_updates"))


def _changes(before, after, stage):
    _check(before.keys() == after.keys(), "previous_keys")
    changed = elements = 0
    squares = []
    by_part = {}
    for key, x in before.items():
        y = after[key]
        _check(x.shape == y.shape and x.dtype == y.dtype, "previous_layout")
        part = "head" if stage == "S" else key.split(".", 1)[0]
        _check(part in ("head", "project", "question_projection", "xattn_blocks", "media_marker_delta"),
               "unknown_component")
        n = 0
        for old, new in zip(x.reshape(-1).split(1 << 20), y.reshape(-1).split(1 << 20), strict=True):
            n += int(torch.count_nonzero(old != new))
            squares.append(float((old.double() - new.double()).square().sum()))
        by_part[part] = by_part.get(part, 0) + n
        elements += n
        changed += int(n > 0)
    return dict(changed_tensors=changed, changed_elements=elements, changed_by_part=by_part,
                delta_l2=math.sqrt(math.fsum(squares)))


def audit(root: Path, seed: int, stage: str, update: int, previous: Path | None = None, *,
          manifest: Path | None = None, manifest_sha256: str | None = None,
          input_summary: Path | None = None) -> dict:
    """Validate the requested snapshot and optionally compare an earlier same-stage file."""
    _check(type(seed) is int and seed in (42, 43) and stage in ("S", *ARMS)
           and type(update) is int and update > 0, "arguments")
    folder = root / f"seed-{seed}"
    p, study = _protocol(folder, seed)
    if manifest is not None:
        _check(_file(manifest) == p["manifest"], "manifest_bytes")
    if manifest_sha256 is not None:
        _check(manifest_sha256 == p["manifest"], "manifest_digest")
    if input_summary is not None:
        report = _json(input_summary)
        lengths = report["lengths"]["valid_full"]
        _check(report["valid_sha256"] == p["manifest"] and report["valid"] == p["examples"] == lengths["count"]
               and report["tokenizer_revision"] == p["llm_revision"]
               and 0 < lengths["max"] <= p["max_seq_len"], "input_summary")
    s_update = update if stage == "S" else p["distill_steps"]
    distill, head = _snapshot(folder / "distill.pt", p, "S", s_update)
    shared = folder / "selector.pt"
    selector = None
    if s_update == p["distill_steps"]:
        weights, selector = _load(shared)
        _check(_sha({k: _tensor(v) for k, v in weights.items()}) == distill["head_sha256"], "selector")
    else:
        _check(not shared.exists(), "premature_selector")
    kwargs = {}
    if stage == "S":
        info, tensors = distill, head
    else:
        arm = folder / f"seed-{seed}-{stage}"
        config, pinned = _settings(arm, p, study, stage, selector)
        kwargs = dict(config=config, selector=selector, head=head, pinned=pinned)
        current = arm / f"checkpoint_{update * p['grad_acc_steps']}.pt"
        info, tensors = _snapshot(current, p, stage, update, **kwargs)

    result = dict(seed=seed, stage=stage, world_size=p["world_size"], examples=p["examples"], **info,
                  input_summary_checked=input_summary is not None,
                  protocol_sha256=_sha(p), manifest_sha256=p["manifest"], teacher_sha256=p["teacher"],
                  manifest_bytes_checked=manifest is not None, manifest_digest_checked=manifest_sha256 is not None,
                  selector_sha256=selector, distill_sha256=distill["checkpoint_sha256"],
                  next_update=_indices(p, update) if update < info["horizon"] else None)
    if previous is not None:
        prior, values = _snapshot(previous, p, stage, None, **kwargs)
        _check(prior["update"] < update, "previous_order")
        delta = _changes(values, tensors, stage)
        _check(delta["changed_elements"] > 0, "unchanged_weights")
        result["previous"] = dict(**prior, **delta)
    return result


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        raise Invalid("arguments")


def main(argv=None):
    parser = _Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=(42, 43), required=True)
    parser.add_argument("--stage", choices=("S", *ARMS), required=True)
    parser.add_argument("--update", "--expected-update", type=int, required=True)
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--manifest-sha256")
    parser.add_argument("--input-summary", type=Path, help="Aggregate from verify_textaware_inputs")
    try:
        result = audit(**vars(parser.parse_args(argv)))
        payload = json.dumps(result, sort_keys=True, allow_nan=False)
    except Exception as exc:
        print(json.dumps({"error": str(exc) if isinstance(exc, Invalid) else "invalid_checkpoint_or_receipt"}))
        return 1
    print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
