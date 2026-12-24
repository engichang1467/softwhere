"""Read-only RefCOCO alignment checkpoint audit. No forward pass or data rows.

--root contains seed-N. Updates are AdamW boundaries. --manifest is the optional
aggregate audit.json, never an image manifest. --previous-update measures temporal
movement. --reference-root compares a separate run at the SAME update. Exact
state equality excludes timings, file serialization and run names. The legacy
cast is a counterfactual unversioned BF16 load, not measured inference drift.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sys
from collections import Counter
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(SOFTWHERE_BACKEND="cpu", TORCH_DEVICE_BACKEND_AUTOLOAD="0",
                      HF_HUB_OFFLINE="1", WANDB_MODE="disabled", TPU_VISIBLE_CHIPS="")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from textaware.config import LLM_NAMES
from textaware.flamingo import GatedCrossAttentionBlock
from textaware.refcoco import FORMAT
from tools import textaware_recovery_audit as recovery
from tools.textaware_recovery_audit import _bytes, _check, _sha

_ARMS = {**recovery.ARMS, "X": ("question_aware", "mlp")}
_VISION, _HIDDEN, _LAYERS = 768, 2048, 28  # DINOv2-B and the pinned Qwen3-1.7B
_MARKER = "media_marker_delta"


def _settings(run, p, study, arm, selector):
    cfg = recovery._json(run / "config.json")
    args, model = cfg["args"], cfg["model_config"]
    mode, connector = _ARMS[arm]
    keys = ("seed", "batch_size", "grad_acc_steps", "lr", "weight_decay", "warmup_ratio",
            "max_grad_norm", "max_seq_len")
    expected = {k: p[k] for k in (*keys, "max_steps", "distill_steps", "cross_attn_every_n_layers",
                                   "xattn_heads", "xattn_head_dim", "dataset", "engineering")}
    expected.update(arm=arm, head_digest=selector, llm="qwen3", selection_mode=mode, connector_type=connector,
                    wandb_id=f"{study}-{arm}", fixed_padding=True, diversity_loss_weight=0.0)
    _check(_bytes({k: args[k] for k in expected}) == _bytes(expected), "run_config")
    fields = dict(selection_mode=mode, connector_type=connector, train_media_token_embedding=arm in "BD",
                  llm_model_name=LLM_NAMES["qwen3"], llm_revision=p["llm_revision"], llm_hidden_size=_HIDDEN,
                  vision_hidden_size=_VISION, resampler_type="softwhere", num_foveal_tokens=p["maps"],
                  softwhere_nms_min_dist=p["distance"], softwhere_topk_patches=p["sites"],
                  softwhere_variant=p["variant"], softwhere_agg=p["aggregation"],
                  cross_attn_every_n_layers=p["cross_attn_every_n_layers"],
                  xattn_num_heads=p["xattn_heads"], xattn_head_dim=p["xattn_head_dim"], xattn_ff_mult=4)
    _check(_bytes({k: model[k] for k in fields}) == _bytes(fields)
           and model.get("dtype", model.get("torch_dtype")) in ("bfloat16", "torch.bfloat16")
           and args.get("trainable_precision") == model.get("trainable_precision")
           and args.get("trainable_precision") in (None, "fp32"), "model_config")
    cadence = args["check_answer_every"]
    _check(cadence is None or type(cadence) is int and cadence > 0, "probe_cadence")
    schedule = dict(updates=p["max_steps"], dtype="torch.bfloat16", fixed_padding=True, world_size=p["world_size"],
                    diversity_loss_weight=0.0, **{k: p[k] for k in keys}, dataset="refcoco",
                    engineering=p["engineering"], arm=arm, audit=p["manifest"], teacher=p["teacher"],
                    selection=mode, head=selector, sites=p["sites"], maps=p["maps"], distance=p["distance"],
                    aggregation=p["aggregation"], variant=p["variant"])
    return schedule, cadence, args.get("trainable_precision")


def _head(p):
    from modeling import TokenLearnerSelectorHead

    with torch.device("meta"):
        return TokenLearnerSelectorHead(_VISION, variant=p["variant"], agg=p["aggregation"],
                                        sr_mode="conv", sr_ratio=4).state_dict()


def _layout(p, arm, head):
    # Derive the full optimizer ordering independently of the saved key order.
    shapes = {"resampler.head." + k: t.shape for k, t in head.items()}
    h, v = _HIDDEN, _VISION
    if arm in "BD":
        shapes.update({"resampler.project.weight": (h, v), "resampler.project.bias": (h,)})
    else:
        for i, width in ((1, v), (2, h)):
            shapes[f"resampler.project.linear_{i}.weight"] = (h, width)
            shapes[f"resampler.project.linear_{i}.bias"] = (h,)
    if arm in "CDX":
        shapes["resampler.question_projection.weight"] = (v, h)
    if arm in "BD":
        with torch.device("meta"):
            block = GatedCrossAttentionBlock(h, h, heads=p["xattn_heads"], dim_head=p["xattn_head_dim"])
        for i, _ in enumerate(range(0, _LAYERS, p["cross_attn_every_n_layers"])):
            shapes.update({f"xattn_blocks.{i}.{k}": t.shape for k, t in block.named_parameters()})
        shapes[_MARKER] = (h,)
    return shapes


def _delta(pairs):
    """Exact numeric change counts and FP64 norms. Keep temporary casts bounded."""
    changed = count = 0
    maximum = 0.
    squares = []
    for a, b in pairs:
        for x, y in zip(a.reshape(-1).split(1 << 19), b.reshape(-1).split(1 << 19), strict=True):
            diff = x.double() - y.double()
            changed += int(torch.count_nonzero(diff))
            count += diff.numel()
            maximum = max(maximum, diff.abs().max().item())
            squares.append(diff.square().sum().item())
    norm = math.sqrt(math.fsum(squares))
    _check(math.isfinite(norm), "nonfinite_delta")
    return dict(elements=count, changed=changed, max_abs=maximum, l2=norm)


def _casts(tensors):
    # Sparse resampler is always FP32. Legacy constructor narrows gates,
    # FFNs, attention projections and the input marker to the compute dtype.
    cast = [t for k, t in tensors.items() if not k.startswith("resampler.")]
    stats = _delta((x, x.bfloat16()) for t in cast for x in t.reshape(-1).split(1 << 19))
    stats["retyped"] = sum(t.numel() for t in cast if t.dtype != torch.bfloat16)
    return dict(auto_retyped=0, fp32_promoted=sum(t.numel() for t in cast if t.dtype != torch.float32),
                legacy_bf16=stats)


def _gates(tensors):
    return {kind: [v for k, v in tensors.items() if k.endswith(f".{kind}_gate")] for kind in ("attn", "ff")}


def _gate_stats(tensors):
    result = {}
    for kind, values in _gates(tensors).items():
        if values:
            x = torch.cat(values)
            result[kind] = dict(count=x.numel(), max_abs=x.abs().max().item(),
                                max_abs_tanh=x.tanh().abs().max().item(),
                                legacy_raw=_delta([(x, x.bfloat16())]),
                                legacy_tanh=_delta([(x.tanh(), x.bfloat16().tanh())]))
    return result


def _history(run, p, arm, cadence, info, tensors):
    digest = hashlib.sha256()
    probes = clipped = 0
    gates = _gates(tensors)
    with (run / "metrics.jsonl").open("rb") as stream:
        for step in range(1, info["updates"] + 1):
            line = stream.readline()
            _check(line.endswith(b"\n"), "incomplete_metrics")
            digest.update(line)
            row = json.loads(line, object_pairs_hook=recovery._object)
            _check(all(type(x) in (float, int) and math.isfinite(x) for x in row.values())
                   and type(row["train/step"]) is int and row["train/step"] == step
                   and row["train/visual_length"] == 72 and row["train/trainable_parameters"] == info["elements"]
                   and row["train/decoder_length"] == p["max_seq_len"] + (0 if arm in "BD" else 71)
                   and row["train/grad_norm"] >= 0 and row["train/ce_loss"] >= 0
                   and row["train/spatial_kl"] >= -1e-5 and math.isclose(
                       row["train/loss"], row["train/ce_loss"] + row["train/spatial_kl"],
                       rel_tol=1e-5, abs_tol=1e-6), "invalid_metrics")
            if step == 1 or "train/parameter_delta_l2" in row:
                _check(row["train/parameter_delta_l2"] > 0, "optimizer_no_change")
            clipped += row["train/grad_norm"] > p["max_grad_norm"]
            actual = {key for key in row if key.startswith("probe/")}
            expected = set()
            periodic = (step % cadence == 0) if cadence else bool(actual)
            if step == 1 or periodic:
                expected.add("probe/answer_head_grad")
                if arm in "CDX":
                    expected.add("probe/answer_question_grad")
                if arm in "BD":
                    expected.add("probe/attention_gate")
            _check(expected == actual and all(row[k] > 0 for k in actual), "answer_probe")
            probes += bool(actual)
            for kind, values in gates.items():
                for i, gate in enumerate(values):
                    value = row[f"train/gates/{kind}_layer_{i*p['cross_attn_every_n_layers']}"]
                    _check(0 <= value <= 1, "gate_range")
                    if step == info["updates"]:
                        tol = 2**-7 if gate.dtype == torch.bfloat16 else 2e-6
                        _check(math.isclose(value, abs(math.tanh(gate.item())), rel_tol=tol, abs_tol=1e-12),
                               "gate_history")
    _check(row["train/lr"] == info["next_lr"], "history_lr")
    if "probe/attention_gate" in row:
        _check(row["probe/attention_gate"] == info["gates"]["attn"]["max_abs"], "raw_gate")
    return dict(metrics_sha256=digest.hexdigest(), probes=probes, clipped_updates=clipped)


def _snapshot(run, p, arm, head, schedule, cadence, mode, *, update, require_v1, history=True):
    _check(type(update) is int and 1 <= update <= p["max_steps"], "wrong_update")
    micro = update * p["grad_acc_steps"]
    path = run / f"checkpoint_{micro}.pt"
    # Memory-map the three large FP32 stacks (masters + AdamW moments).
    before = path.stat()
    state = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    checksum = recovery._file(path)
    fixed = dict(step=micro, grad_acc_steps=p["grad_acc_steps"], schedule=schedule, scaler={},
                 llm_model_name=LLM_NAMES["qwen3"], llm_revision=p["llm_revision"],
                 pilot=dict(arm=arm, seed=p["seed"], selector_sha256=schedule["head"]))
    versioned = "trainable_precision" in state
    other = {"resampler", "xattn_blocks", _MARKER, "optimizer", "lr_scheduler"}
    _check(set(state) == set(fixed) | other | ({"trainable_precision"} if versioned else set())
           and _bytes({k: state[k] for k in fixed}) == _bytes(fixed), "checkpoint_identity")
    shapes = _layout(p, arm, head)
    tensors = {part+"."+k: t for part in ("resampler", "xattn_blocks") for k, t in state[part].items()}
    if state[_MARKER] is not None:
        tensors[_MARKER] = state[_MARKER]
    _check(list(tensors) == list(shapes) and all(t.shape == shapes[k] for k, t in tensors.items()), "layout")
    low = state[_MARKER].dtype if arm in "BD" else torch.float32
    _check(low in (torch.float32, torch.bfloat16)
           and all(t.dtype == (torch.float32 if k.startswith("resampler.") else low)
                   for k, t in tensors.items()), "storage")
    origin = "unversioned"
    _check(versioned or not require_v1, "expected_v1")
    if versioned:
        origin = state["trainable_precision"]["origin"]
        expected = dict(version=1, master="fp32", origin=origin, names=list(shapes))
        _check(origin in ("fresh", "promoted", "unversioned-fp32") and low == torch.float32
               and mode == "fp32" and _bytes(state["trainable_precision"]) == _bytes(expected), "v1_record")
    hashes = {k: recovery._tensor(v) for k, v in tensors.items()}
    opt = state["optimizer"]
    _check(set(opt) == {"state", "param_groups"} and all(type(i) is int for i in opt["state"]), "adamw_fields")
    summary = recovery._optimizer(p, state, update, p["max_steps"], tensors)
    moments = [opt["state"][i] for i in range(len(tensors))]
    _check(all(m["step"].dtype in (torch.float32, torch.float64) for m in moments), "step_precision")
    counts = Counter(int(m["step"].item()) for m in moments)
    _check(counts == {update: len(tensors)}, "step_counts")
    info = dict(updates=update, microbatches=micro, version=int(versioned), origin=origin,
                checkpoint_sha256=checksum, tensors_sha256=_sha(hashes), elements=sum(t.numel() for t in tensors.values()),
                optimizer_step_counts=dict(counts), **summary, casts=_casts(tensors), gates=_gate_stats(tensors))
    if history:
        info.update(_history(run, p, arm, cadence, info, tensors))
    after = path.stat()
    _check(os.path.samestat(before, after) and before.st_ctime_ns == after.st_ctime_ns, "changed_checkpoint")
    return info, tensors, moments


def _context(root, seed, arm):
    folder = Path(root) / f"seed-{seed}"
    p, study = recovery._protocol(folder, seed)
    _check(p["dataset"] == "refcoco" and type(p["engineering"]) is bool, "not_refcoco")
    distill, head = recovery._snapshot(folder / "distill.pt", p, "S", p["distill_steps"])
    shared, selector = recovery._load(folder / "selector.pt")
    expected_head = _head(p)
    _check(list(shared) == list(head) == list(expected_head)
           and all(t.dtype == torch.float32 and t.shape == expected_head[k].shape for k, t in head.items())
           and _sha({k: recovery._tensor(v) for k, v in shared.items()}) == distill["head_sha256"], "selector")
    run = folder / f"seed-{seed}-{arm}"
    settings = _settings(run, p, study, arm, selector)
    return (run, p, arm, head, *settings), distill["checkpoint_sha256"]


def _drift(first, last):
    a, old, m = first
    _, new, n = last
    _check(list(old) == list(new), "drift_layout")
    result = dict(updates=a["updates"], checkpoint_sha256=a["checkpoint_sha256"],
                  weights=_delta(zip(old.values(), new.values(), strict=True)),
                  retyped_elements=sum(t.numel() for k, t in old.items() if t.dtype != new[k].dtype))
    for field in ("exp_avg", "exp_avg_sq"):
        result[field] = _delta((x[field], y[field]) for x, y in zip(m, n, strict=True))
    for kind, gates in _gates(old).items():
        if gates:
            other = _gates(new)[kind]
            result[kind] = _delta(zip(gates, other, strict=True))
            result[kind + "_tanh"] = _delta((x.tanh(), y.tanh()) for x, y in zip(gates, other, strict=True))
    return result


def _cursor(p, update, manifest):
    # Stage 1 has one row per photo. Stage 2 has both directions per pair.
    if manifest is None:
        return None
    data = Path(manifest).read_bytes()
    _check(hashlib.sha256(data).hexdigest() == p["manifest"], "manifest_digest")
    report = json.loads(data, object_pairs_hook=recovery._object)
    split = report["splits"]["engineering" if p["engineering"] else "fit"]
    pairs = split["pairs"]
    _check(report["format"] == FORMAT and split["images"] == p["examples"]
           and type(pairs) is int and 2 * pairs >= p["batch_size"], "alignment_count")
    cursor = recovery._indices(dict(p, examples=2*pairs), update) if update < p["max_steps"] else None
    return dict(alignment_rows=2*pairs, next_update=cursor)


def _previous(ctx, current, previous_update, result, *, history):
    info = current[0]
    update = info["updates"]
    if previous_update is not None:
        _check(type(previous_update) is int and 0 < previous_update < update, "previous_order")
        before = _snapshot(*ctx, update=previous_update, require_v1=False, history=history)
        prior = before[0]
        if prior["version"]:
            _check(info["version"] and info["origin"] == prior["origin"], "changed_master_origin")
        elif info["version"]:
            _check(info["origin"] != "fresh", "changed_master_origin")
        _check(prior["casts"]["fp32_promoted"] >= info["casts"]["fp32_promoted"], "master_downgrade")
        result["previous"] = _drift(before, current)


def audit_checkpoint(checkpoint, seed, arm, update, *, previous_update=None, require_v1=False,
                     checkpoint_sha256=None, teacher_sha256=None):
    """Standalone check of explicitly named checkpoint files only.

    Uses the #68 K72/Qwen3 topology. Cannot authenticate run configuration,
    history, data order, or the original selector against separate files.
    """
    _check(type(seed) is int and seed in (42, 43) and arm in _ARMS
           and type(update) is int and update > 0, "arguments")
    path = Path(checkpoint)
    schedule = torch.load(path, map_location="cpu", weights_only=True, mmap=True)["schedule"]
    _check(schedule["dataset"] == "refcoco" and type(schedule["engineering"]) is bool
           and schedule["arm"] == arm and schedule["seed"] == seed and schedule["fixed_padding"] is True
           and (schedule["sites"], schedule["maps"], schedule["distance"]) == (72, 4, 2)
           and schedule["variant"] in ("v10", "v11") and schedule["aggregation"] in ("max", "mean", "logsumexp")
           and schedule["selection"] == _ARMS[arm][0] and schedule["dtype"] == "torch.bfloat16"
           and schedule["diversity_loss_weight"] == 0 and schedule["max_grad_norm"] > 0
           and schedule["lr"] > 0 and schedule["weight_decay"] >= 0 and 0 <= schedule["warmup_ratio"] < 1
           and all(type(schedule[k]) is int and schedule[k] > 0 for k in (
               "batch_size", "world_size", "grad_acc_steps", "updates", "max_seq_len"))
           and schedule["batch_size"] % schedule["world_size"] == 0
           and all(re.fullmatch("[a-f0-9]{64}", schedule[k]) for k in ("head", "teacher", "audit")),
           "refcoco_schedule")
    _check(path.name == f"checkpoint_{update * schedule['grad_acc_steps']}.pt", "checkpoint_filename")
    _check(teacher_sha256 is None or schedule["teacher"] == teacher_sha256, "teacher_digest")
    head = _head(schedule)
    p = dict(schedule, llm_revision=recovery.QWEN3_REVISION, max_steps=schedule["updates"],
             cross_attn_every_n_layers=4, xattn_heads=8, xattn_head_dim=64)
    ctx = (path.parent, p, arm, head, schedule, None, "fp32")
    current = _snapshot(*ctx, update=update, require_v1=require_v1, history=False)
    info = current[0]
    _check(checkpoint_sha256 is None or info["checkpoint_sha256"] == checkpoint_sha256, "checkpoint_digest")
    result = dict(scope="checkpoint_only", run_evidence_checked=False, seed=seed, arm=arm, engineering=p["engineering"],
                  schedule_sha256=_sha(schedule), world_size=p["world_size"],
                  effective_batch=p["batch_size"] * p["grad_acc_steps"], horizon=p["max_steps"], **info)
    _previous(ctx, current, previous_update, result, history=False)
    _bytes(result)
    return result


def audit(root, seed, arm, update, *, previous_update=None, require_v1=False, manifest=None,
          checkpoint_sha256=None, teacher_sha256=None, reference_root=None, require_identical=False):
    """Aggregate-only JSON. Reference differences are measured in stored parameter units."""
    _check(type(seed) is int and seed in (42, 43) and arm in _ARMS
           and (reference_root is not None or not require_identical), "arguments")
    ctx, distill = _context(root, seed, arm)
    run, p, _, _, schedule, cadence, _ = ctx
    _check(teacher_sha256 is None or p["teacher"] == teacher_sha256, "teacher_digest")
    current = _snapshot(*ctx, update=update, require_v1=require_v1)
    info = current[0]
    _check(checkpoint_sha256 is None or info["checkpoint_sha256"] == checkpoint_sha256, "checkpoint_digest")
    result = dict(scope="run", run_evidence_checked=True, seed=seed, arm=arm, engineering=p["engineering"],
                  protocol_sha256=_sha(p),
                  selector_sha256=schedule["head"], distill_sha256=distill,
                  manifest_sha256=p["manifest"], teacher_sha256=p["teacher"],
                  world_size=p["world_size"], effective_batch=p["effective_batch"], horizon=p["max_steps"],
                  sampler=_cursor(p, update, manifest), **info)
    _previous(ctx, current, previous_update, result, history=True)
    if reference_root is not None:
        other, _ = _context(reference_root, seed, arm)
        name = f"checkpoint_{info['microbatches']}.pt"
        _check(not (run/name).samefile(other[0]/name) and _bytes(p) == _bytes(other[1])
               and schedule == other[4] and cadence == other[5], "reference_identity")
        reference = _snapshot(*other, update=update, require_v1=require_v1)
        exact = all(reference[0][k] == info[k] for k in (
            "version", "origin", "tensors_sha256", "optimizer_sha256", "scheduler_sha256"))
        result["reference"] = dict(exact_state=exact, **_drift(reference, current))
        _check(exact or not require_identical, "reference_drift")
    _bytes(result)  # Reject non-finite reports even when called without the CLI.
    return result


def main(argv=None):
    parser = recovery._Parser(description=__doc__, allow_abbrev=False)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--root", type=Path)
    source.add_argument("--checkpoint", type=Path, help="Only check the named file and optional previous boundary")
    parser.add_argument("--seed", type=int, choices=(42, 43), required=True)
    parser.add_argument("--arm", choices=tuple(_ARMS), required=True)
    parser.add_argument("--update", type=int, required=True)
    parser.add_argument("--previous-update", type=int)
    parser.add_argument("--require-v1", action="store_true")
    parser.add_argument("--manifest", type=Path, help="Optional preparation audit.json for the alignment cursor")
    parser.add_argument("--checkpoint-sha256")
    parser.add_argument("--teacher-sha256")
    parser.add_argument("--reference-root", type=Path)
    parser.add_argument("--require-identical", action="store_true")
    try:
        opts = vars(parser.parse_args(argv))
        if opts["checkpoint"] is not None:
            for k in ("root", "manifest", "reference_root", "require_identical"):
                _check(not opts.pop(k), "checkpoint_only_arguments")
            result = audit_checkpoint(**opts)
        else:
            del opts["checkpoint"]
            result = audit(**opts)
    except Exception as exc:
        # Never surface filenames, unexpected keys, pickled error strings or config values.
        print(json.dumps({"error": str(exc) if isinstance(exc, recovery.Invalid) else "invalid_checkpoint"}))
        return 1
    print(_bytes(result).decode())
    return 0


if __name__ == "__main__":
    sys.exit(main())
