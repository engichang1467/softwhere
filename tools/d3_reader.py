"""Issue #131. Code-pinned D3 preparation and separate cold verification.

An unapproved checkout can print the proposed protocol, and nothing else.
This module never scores photographs or grants gate eligibility.
"""
from __future__ import annotations

import argparse
from contextvars import ContextVar
import math
import hashlib
import json
import os
from pathlib import Path

import torch

from textaware import train
from textaware.config import QWEN4B, QWEN4B_MARKER, QWEN4B_REVISION, QWEN4B_TEMPLATE_SHA256
from textaware.d3 import ReaderPin
from textaware.precision import _leaves, _saved
from textaware.refcoco import digest, load_manifest
from tools import audit_d3_candidates as audit
from tools.diagnose_qwen4b import verify_snapshot

# A future reviewed change must pin the canonical plan here. A command-line
# hash, a private file or an environment variable cannot authorize a fit.
APPROVED_PLAN = None
AUDIT = "363db62b2077d500db8fd3f08950192fd0b721093b03ddeff7c42e40fdd5b08d"
TEACHER = "14c6bc607aca099e54ae717c4707f76b89b5552259e2bb586c87c53f0442aea1"
OPTIONS = dict(dataset="refcoco", llm=QWEN4B, device="tpu", engineering=False,
               arms=["B"], connector_type="gated", selection_mode="image_only",
               trainable_precision="fp32", fixed_padding=True, max_seq_len=128,
               num_foveal_tokens=4, topk_patches=72, nms_min_dist=2,
               softwhere_variant="v10", softwhere_agg="max",
               cross_attn_every_n_layers=4, xattn_heads=8, xattn_head_dim=64,
               distill_steps=600, max_steps=128, save_steps=32, check_answer_every=32,
               batch_size=4, grad_acc_steps=64, lr=1e-4, weight_decay=0.0,
               warmup_ratio=0.03, max_grad_norm=1.0, diversity_loss_weight=0.0,
               wandb_mode="offline")


def canonical(record):
    return json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)


def recipe():
    return dict(version=1, options=OPTIONS, seeds=list(audit.SEEDS), teacher=TEACHER,
                manifest=AUDIT, revision=QWEN4B_REVISION, template=QWEN4B_TEMPLATE_SHA256,
                fit_images=15262, fit_pairs=46717, precision="torch.bfloat16",
                world_size=4, purpose="isolated-reader-preparation-only")


def commitment():
    return hashlib.sha256(canonical(recipe()).encode()).hexdigest()


def authorized(seed):
    audit.require(APPROVED_PLAN == commitment(), "D3 preparation disabled pending review")
    audit.require(type(seed) is int and seed in audit.SEEDS, "wrong D3 seed")
    audit.require(os.environ.get("HF_HUB_OFFLINE")=="1" and
                  os.environ.get("TRANSFORMERS_OFFLINE")=="1", "offline model cache required")
    return APPROVED_PLAN


# The execution guard binds one validated, four-rank invocation. A user-
# provided Namespace alone cannot enable an optimizer or a cold restore.
_ACTIVE = ContextVar("d3_execution", default=None)


def consensus(ctx, fields):
    """Compare fixed-length digests across workers without gathering any path strings."""
    key = hashlib.sha256(canonical(fields).encode()).digest()
    local = torch.tensor(list(key), device=ctx.device, dtype=torch.int32)
    total = train.all_reduce_sum(local.clone())
    same = torch.equal(total.cpu(), local.cpu()*ctx.world_size)
    votes = train.all_reduce_sum(local.new_tensor(int(same)))
    audit.require(same and votes.item()==ctx.world_size, "rank commitment mismatch")


def guard(args, ctx, *, alignment=False):
    approval = authorized(args.seed)
    topology(ctx)
    active = _ACTIVE.get()
    audit.require(active is not None and active[0]=="prepare" and active[1] is ctx
                  and getattr(args,"d3_approval",None)==approval, "missing D3 preparation context")
    expected = json.loads(active[2])
    if alignment:
        folder = Path(expected["output_dir"])/f"seed-{args.seed}"
        head = folder/"selector.pt"
        record = audit.read(folder/"protocol.json")
        expected.update(arm="B", selector_head=str(head), head_digest=digest(head),
                        output_dir=str(folder), resume=f"{folder.name}-B",
                        wandb_id=f"{record['study_id']}-B")
    audit.require(canonical(vars(args))==canonical(expected), "unbound D3 execution")
    consensus(ctx,expected)


def validate_restart(state, *, alignment, live_head=None):
    """Verify optimizer and LR policy before allowing either stage to resume."""
    total = OPTIONS["max_steps" if alignment else "distill_steps"]
    scale = OPTIONS["grad_acc_steps"] if alignment else 1
    raw_step = state["step"]
    audit.require(type(raw_step) is int and 0 < raw_step <= total*scale and raw_step%scale==0,
                  "invalid resume step")
    step = raw_step//scale
    if alignment:
        precision = state.get("trainable_precision") or {}
        audit.require(precision.get("origin")=="fresh" and precision.get("master")=="fp32"
                      and type(precision.get("version")) is int and precision["version"]==1,
                      "require fresh FP32 masters")
        names = precision["names"]
        audit.require(bool(names) and len(set(names))==len(names), "bad master names")
        values = [_saved(state, key) for key in names]
    else:
        order = state.get("head_order")
        audit.require(order and list(state["head"])==order, "unbound distillation order")
        if live_head is not None:
            actual = list(live_head.named_parameters())
            audit.require([k for k,_ in actual]==order and all(
                state["head"][k].shape==v.shape and v.dtype==torch.float32 for k,v in actual),
                "live distillation order or shape")
        values = [state["head"][k] for k in order]
    audit.require(bool(values) and all(t.dtype==torch.float32 and torch.isfinite(t).all()
                                     for t in values), "invalid FP32 restart tensor")
    opt = state["optimizer"]
    sched = state["lr_scheduler" if alignment else "scheduler"]
    train.check_pilot_update(opt,sched,step)
    audit.require(len(opt["param_groups"])==1, "unexpected parameter groups")
    group = opt["param_groups"][0]
    lr = OPTIONS["lr"]
    defaults = dict(initial_lr=lr, betas=(.9,.999), eps=1e-8, weight_decay=OPTIONS["weight_decay"],
                    amsgrad=False, maximize=False, foreach=None, capturable=False,
                    differentiable=False, fused=None, decoupled_weight_decay=True)
    audit.require(all(k in group and type(group[k]) is type(v) and group[k]==v
                      for k,v in defaults.items()) and group["params"]==list(range(len(values))),
                  "AdamW policy mismatch")
    audit.require(all(type(i) is int for i in group["params"])
                  and all(type(i) is int for i in opt["state"]), "invalid optimizer IDs")
    for i, value in enumerate(values):
        row = opt["state"][i]
        audit.require(set(row)=={"step","exp_avg","exp_avg_sq"}
                      and torch.is_tensor(row["step"]) and row["step"].ndim==0
                      and row["step"].dtype in (torch.float32,torch.float64)
                      and row["step"].item()==step, "bad AdamW state")
        for key in ("exp_avg","exp_avg_sq"):
            moment = row[key]
            audit.require(moment.shape==value.shape and moment.dtype==torch.float32
                          and torch.isfinite(moment).all()
                          and (key=="exp_avg" or (moment>=0).all()), "bad AdamW moment")

    warm = int(total*OPTIONS["warmup_ratio"])
    audit.require(sched["_milestones"]==[warm] and len(sched["_schedulers"])==2, "warmup drift")
    linear, cosine = sched["_schedulers"]
    audit.require(linear["base_lrs"]==[lr] and linear["total_iters"]==warm
                  and linear["start_factor"]==1e-8/lr and linear["end_factor"]==1
                  and linear["last_epoch"]==min(step,warm-1), "linear mismatch")
    audit.require(cosine["base_lrs"]==[lr] and cosine["T_max"]==total-warm
                  and cosine["eta_min"]==lr*.01 and cosine["last_epoch"]==max(step-warm,-1),
                  "cosine mismatch")
    expected = (1e-8+(lr-1e-8)*step/warm if step<warm else
                lr*.01 + lr*.99*.5*(1+math.cos(math.pi*(step-warm)/(total-warm))))
    current = linear if step<warm else cosine
    audit.require(current["_last_lr"]==sched["_last_lr"] and
                  math.isclose(group["lr"],expected,rel_tol=1e-8,abs_tol=1e-14), "LR mismatch")


def inputs(data, teacher, cache):
    audit.require(teacher.name=="lookwhere_dinov2.pt", "wrong LookWhere filename")
    audit.receipt(teacher, TEACHER)
    audit.receipt(data/"audit.json", AUDIT)
    fingerprint = audit.read(data/"audit.json")["splits"]["fit"]["sha256"]
    audit.receipt(data/"fit.jsonl", fingerprint)
    records = load_manifest(data, "fit")
    audit.require(len(records)==recipe()["fit_images"]
                  and len({r["image_id"] for r in records})==len(records)
                  and sum(len(r["pairs"]) for r in records)==recipe()["fit_pairs"],
                  "fit roster drift")
    verify_snapshot(cache/"models--Qwen--Qwen3-4B-Instruct-2507"/"snapshots"/QWEN4B_REVISION)
    return fingerprint


def options(data, teacher, cache, output, seed, approval, fit):
    # Share argument definitions only. The ordinary CLI keeps its full 4B smoke guards.
    args = train._argument_parser().parse_args(["--data-dir", str(data)])
    vars(args).update(**json.loads(canonical(OPTIONS)), output_dir=str(output), lookwhere_checkpoint=str(teacher),
                      cache_dir=str(cache), seed=seed, arm=None, d3_approval=approval,
                      fit_digest=fit)
    return args


def topology(ctx):
    audit.require(ctx.enabled and ctx.world_size==4 and ctx.device.type=="tpu"
                  and 0 <= ctx.rank < 4 and ctx.rank==ctx.local_rank
                  and train.get_amp_dtype(ctx.device)==torch.bfloat16, "require four local BF16 TPU ranks")


def validate_preparation(args, ctx):
    """Repeat authorization at dispatch, before opening the first dataset."""
    approval = authorized(args.seed)
    topology(ctx)
    data, teacher, cache, output = map(Path, (args.data_dir, args.lookwhere_checkpoint,
                                              args.cache_dir, args.output_dir))
    expected = options(data, teacher, cache, output, args.seed, approval, args.fit_digest)
    audit.require(canonical(vars(args))==canonical(vars(expected)), "D3 configuration drift")
    audit.require(output.is_absolute() and output==output.resolve(), "ambiguous output root")
    folder = output/f"seed-{args.seed}"
    audit.require(folder.resolve()==folder and (not folder.exists() or (folder/"protocol.json").is_file()),
                  "incomplete or redirected seed directory")
    if folder.exists():
        record = audit.read(folder/"protocol.json")
        audit.require(record.get("d3_approval")==approval and record.get("fit_digest")==args.fit_digest
                      and record["seed"]==args.seed, "unrelated recovery directory")


def verify_fit_digest(args):
    actual = inputs(Path(args.data_dir),Path(args.lookwhere_checkpoint),Path(args.cache_dir))
    audit.require(actual==args.fit_digest, "wrong fit split")


def check_fit_partition(dataset, rank, world):
    """Validate every directed fit answer exactly once, without decoding pixels."""
    audit.require(len(dataset)==2*recipe()["fit_pairs"], "wrong fit pair count")
    for index in range(rank,len(dataset),world):
        dataset.tokens(index)


def preflight(args, ctx):
    # All ranks must agree before any rank starts distillation. A bounded
    # collective shares the verdict. Never put example contents in errors.
    error = None
    try:
        verify_fit_digest(args)
        from textaware.data import FlamingoProcessor
        from textaware.refcoco import Alignment

        processor = FlamingoProcessor(train.build_model_config(args))
        tok = processor.tokenizer
        tok.add_special_tokens({"additional_special_tokens":["<image>"]})
        audit.require(not processor.chat_options and
                      tok.encode("<image>",add_special_tokens=False)==[QWEN4B_MARKER]
                      and hashlib.sha256(tok.chat_template.encode()).hexdigest()==QWEN4B_TEMPLATE_SHA256,
                      "unapproved tokenizer")
        fit = Alignment(processor,args.data_dir,args.max_seq_len,"B","fit")
        check_fit_partition(fit,ctx.rank,ctx.world_size)
    except Exception as exc:
        error = type(exc).__name__
    vote = torch.tensor(int(error is None),device=ctx.device,dtype=torch.int32)
    passed = train.all_reduce_sum(vote)
    audit.require(error is None and passed.item()==ctx.world_size,
                  f"D3 preflight failed ({error or 'peer rank'})")


def installed(model, state, device):
    audit.require(not model.training, "expected evaluation mode")
    # Distributed TPU contexts can omit the local device index. Resolve it on
    # this rank rather than trusting the installed parameter to identify itself.
    device = torch.empty((),device=device).device
    leaves = _leaves(model)
    audit.require(list(leaves)==state["trainable_precision"]["names"], "installed trainable order")
    for name, parameter in leaves.items():
        source = _saved(state,name)
        audit.require(parameter.device==device and parameter.dtype==source.dtype==torch.float32
                      and torch.equal(parameter.detach().cpu(), source), "cold restore mismatch")


def prepare(ns):
    approval = authorized(ns.seed)
    audit.require((os.getenv("WORLD_SIZE"), os.getenv("LOCAL_WORLD_SIZE"))==("4","4"),
                  "require one four-rank launcher")
    fingerprint = audit.read(ns.data/"audit.json")["splits"]["fit"]["sha256"]
    args = options(ns.data, ns.teacher, ns.cache, ns.output, ns.seed, approval, fingerprint)
    ctx = train.init_distributed(args.device)
    try:
        from textaware.pilot import run_pilot
        topology(ctx)
        consensus(ctx,vars(args))
        ticket = _ACTIVE.set(("prepare",ctx,canonical(vars(args))))
        try:
            run_pilot(args,ctx)
        finally:
            _ACTIVE.reset(ticket)
    finally:
        train.cleanup_distributed()


def candidate(ns, seed, pins, fit):
    """Audit the untrusted file bundle before constructing any reader."""
    audit.require(pins["teacher"]==TEACHER and pins["manifest"]==AUDIT, "wrong sources")
    signature = audit.audit_one(ns.output, seed, pins)
    folder = ns.output/f"seed-{seed}"
    protocol = audit.read(folder/"protocol.json")
    config = audit.read(folder/f"seed-{seed}-B"/"config.json")["args"]
    audit.require(protocol.get("d3_approval")==APPROVED_PLAN and protocol.get("fit_digest")==fit
                  and protocol["examples"]==recipe()["fit_images"], "unapproved training record")
    expected = dict(**OPTIONS, seed=seed, arm="B", d3_approval=APPROVED_PLAN, fit_digest=fit)
    audit.require(canonical({k:config[k] for k in expected})==canonical(expected), "changed recipe")
    pin = ReaderPin(seed, audit.NAME, QWEN4B_REVISION, QWEN4B_TEMPLATE_SHA256,
                    pins["checkpoint"], pins["selector"], TEACHER, pins["protocol"],
                    "B", audit.UPDATES, False)
    pin.check()
    return signature


def cold(ns, seed, pins, fit, ctx):
    approval = authorized(seed)
    topology(ctx)
    active = _ACTIVE.get()
    audit.require(active is not None and active[0]=="verify" and active[1] is ctx
                  and active[2][str(seed)]==canonical(pins) and active[3]==fit
                  and active[4]==ns.output, "missing verified D3 context")
    consensus(ctx, dict(approval=approval, seed=seed, pins=pins, fit=fit, root=str(ns.output)))
    from textaware.evaluate import checkpoint_spec, restore

    args = argparse.Namespace(pilot=ns.output, lookwhere_checkpoint=ns.teacher, cache_dir=str(ns.cache))
    spec = checkpoint_spec(args, seed, "B", TEACHER, update=audit.UPDATES)
    config, path, identity, steps, protocol = spec
    audit.require(config.text_config is None and steps==protocol["grad_acc_steps"]*audit.UPDATES
                  and identity["selector_sha256"]==pins["selector"], "cold spec mismatch")
    audit.receipt(path,pins["checkpoint"])
    state = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
    audit.require(state["schedule"].get("d3_approval")==APPROVED_PLAN
                  and state["schedule"].get("fit_digest")==fit, "recovery recipe mismatch")
    validate_restart(state,alignment=True)
    model, _ = restore(spec,ctx.device,precision="fp32")
    installed(model,state,ctx.device)
    audit.receipt(path,pins["checkpoint"])


def verify(ns):
    authorized(audit.SEEDS[0])
    audit.require((os.getenv("WORLD_SIZE"), os.getenv("LOCAL_WORLD_SIZE"))==("4","4"),
                  "require one four-rank launcher")
    audit.require(ns.pins and ns.pins_sha256, "require independent pair digest")
    audit.receipt(ns.pins,ns.pins_sha256)
    pins = audit.read(ns.pins)
    audit.verify_pair(pins)
    fit = inputs(ns.data,ns.teacher,ns.cache)
    signatures = [candidate(ns, seed, pins[str(seed)], fit) for seed in audit.SEEDS]
    audit.require(signatures[0]==signatures[1], "incompatible reader pair")
    ctx = train.init_distributed("tpu")
    try:
        topology(ctx)
        consensus(ctx,dict(protocol=APPROVED_PLAN,output=str(ns.output), fit=fit,
                           receipts=ns.pins_sha256, readers=pins))
        ticket = _ACTIVE.set(("verify",ctx,{s:canonical(v) for s,v in pins.items()},fit,ns.output))
        try:
            for seed in audit.SEEDS:
                cold(ns,seed,pins[str(seed)],fit,ctx)
        finally:
            _ACTIVE.reset(ticket)
        from textaware.pilot import barrier
        barrier(ctx)
        if ctx.is_main:
            print(canonical(dict(installed_readers=2, scientific_release=False)))
    finally:
        train.cleanup_distributed()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("mode", choices=("plan", "prepare", "verify"), default="plan", nargs="?")
    for k in ("data", "cache", "teacher", "output", "pins"):
        p.add_argument("--"+k, type=Path)
    p.add_argument("--seed", type=int, choices=audit.SEEDS)
    p.add_argument("--pins-sha256")
    ns = p.parse_args(argv)
    if ns.mode=="plan":
        print(canonical(dict(recipe=recipe(), sha256=commitment(),
                             enabled=APPROVED_PLAN==commitment(), scientific_release=False)))
        return
    authorized(ns.seed if ns.mode=="prepare" else audit.SEEDS[0])
    if not all([ns.data,ns.cache,ns.teacher,ns.output]):
        p.error("missing required private inputs")
    if ns.mode=="prepare":
        if ns.pins or ns.pins_sha256:
            p.error("readback arguments are for verify only")
        prepare(ns)
    else:
        if ns.seed is not None:
            p.error("cold restore requires both seeds")
        verify(ns)


if __name__=="__main__":
    # The pilot imports this module by name. Share one ContextVar on -m launches.
    from tools.d3_reader import main as entrypoint
    entrypoint()
