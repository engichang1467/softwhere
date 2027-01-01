"""Reader-only Qwen3-4B fit. Independent of the joint D3 optimizer and selector training."""

from __future__ import annotations

import argparse
import math
import os
import time
from contextlib import nullcontext
from functools import partial
from hashlib import sha256
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from textaware import train
from textaware.config import QWEN4B_REVISION, QWEN4B_TEMPLATE_SHA256
from textaware.refcoco import Alignment, Frame, digest, load_manifest, pixels, prompt
from tools import d3_reader as d3
from tools.audit_d3_candidates import receipt, require
from tools.reader_fit_only import FIT

VERSION = "reader-only-b-v1"
SOURCES = {
    42: (
        "7ebd107d4393b7d43c5f3cf657f8b49f8dd91e631c0d2ffc9104a0d61364bfdd",
        "a6b66f12ca0851514d0fb603988337f113aa9a98b01a61022477796dff7e79b7",
    ),
    43: (
        "57a0dee13283278ab56b45890e7edf501599cf356a1b680ea44a54126c1eb207",
        "6ec446f181567d27d2337a2e5f03cb3db1061e9cd2c63f0d5d84cb46fbb41071",
    ),
}
STEPS, ACC, WORLD = 128, 64, 4
CHECKS = (1, 2, 32, 64, 96, STEPS)


def sha(record):
    return sha256(d3.canonical(record).encode()).hexdigest()


def policy(seed):
    require(type(seed) is int and seed in SOURCES, "unregistered seed")
    return dict(
        schema=VERSION,
        seed=seed,
        arm="B",
        name=d3.audit.NAME,
        revision=QWEN4B_REVISION,
        template=QWEN4B_TEMPLATE_SHA256,
        audit=d3.AUDIT,
        fit=FIT,
        source_protocol=SOURCES[seed][0],
        teacher=d3.TEACHER,
        frozen_head=SOURCES[seed][1],
        distill_steps=0,
        maps=4,
        sites=72,
        distance=2,
        variant="v10",
        aggregation="max",
        selection="image_only",
        connector="gated",
        xattn=[4, 8, 64],
        dtype="bfloat16",
        masters="fresh-fp32",
        objective="answer-ce",
        optimizer="AdamW",
        lr=1e-4,
        decay=0.0,
        clip=1.0,
        warmup=0.03,
        world=WORLD,
        batch=4,
        accumulation=ACC,
        updates=STEPS,
        length=128,
    )


def inputs(ns):
    seed = ns.seed
    plan = policy(seed)
    require(
        os.environ.get("HF_HUB_OFFLINE") == "1" and os.environ.get("TRANSFORMERS_OFFLINE") == "1",
        "offline cache required",
    )
    require(d3.inputs(ns.data, ns.teacher, ns.cache) == FIT, "wrong approved fit split")
    root = ns.heads / f"seed-{seed}"
    head = root / "selector.pt"
    receipt(head, plan["frozen_head"])
    receipt(root / "protocol.json", plan["source_protocol"])
    source = d3.audit.read(root / "protocol.json")
    expected = dict(
        seed=seed,
        teacher=d3.TEACHER,
        manifest=d3.AUDIT,
        sites=72,
        maps=4,
        distance=2,
        variant="v10",
        aggregation="max",
        distill_steps=600,
        examples=15262,
    )
    require(all(source[k] == v for k, v in expected.items()), "legacy selector provenance")
    return head


def check_rows(records):
    seen = set()
    for row in records:
        key = row["image_id"]
        require(
            row["split"] == "fit"
            and row["image"] == f"images/COCO_train2014_{key:012}.jpg"
            and key not in seen,
            "fit partition collision",
        )
        seen.add(key)
    require(len(seen) == 15262 and sum(len(r["pairs"]) for r in records) == 46717, "incomplete fit")


def fingerprint(module):
    parts = []
    for k, t in module.state_dict().items():
        cpu = t.detach().contiguous().cpu()
        require(cpu.dtype == torch.float32 and torch.isfinite(cpu).all(), "bad frozen head")
        parts.append((k, list(cpu.shape), sha256(cpu.numpy().tobytes()).hexdigest()))
    return sha(parts)


def bind(model):
    """Build the optimizer membership by object identity. Nothing else can train."""
    require(
        model.config.selection_mode == "image_only"
        and model.resampler.question_projection is None
        and model.config.connector_type == "gated"
        and model.media_marker_delta is not None,
        "wrong reader",
    )
    model.requires_grad_(False)
    model.resampler.head.eval()
    model.vision_encoder.eval()
    named = {}
    for prefix, block in (
        ("resampler.project", model.resampler.project),
        ("xattn_blocks", model.xattn_blocks),
    ):
        for key, tensor in block.named_parameters():
            named[prefix + "." + key] = tensor
    named["media_marker_delta"] = model.media_marker_delta
    require(len(set(map(id, named.values()))) == len(named), "aliased reader parameter")
    protected = {
        id(p)
        for obj in (
            model.resampler.head,
            model.vision_encoder,
            model.language_model.get_input_embeddings(),
        )
        for p in obj.parameters()
    }
    require(protected.isdisjoint(map(id, named.values())), "selector in optimizer")
    for t in named.values():
        require(t.dtype == torch.float32 and t.grad is None, "fresh FP32 trainables required")
        t.requires_grad_(True)
    return named


def boundary(model, named, optimizer):
    params = [p for g in optimizer.param_groups for p in g["params"]]
    require(list(map(id, params)) == list(map(id, named.values())), "optimizer drift")
    require(set(map(id, optimizer.state)).issubset(set(map(id, params))), "unexpected moments")
    require(
        {id(p) for p in model.parameters() if p.requires_grad} == set(map(id, params)),
        "unapproved parameter",
    )
    require(
        not model.resampler.head.training
        and all(p.grad is None and not p.requires_grad for p in model.resampler.head.parameters()),
        "selector participation",
    )


def model_inputs(ns, head):
    args = d3.options(ns.data, ns.teacher, ns.cache, ns.output, ns.seed, None, FIT)
    args.selector_head = str(head)
    # Only use the model configuration factory. Never dispatch the joint pilot.
    cfg = train.build_model_config(args)
    require(
        cfg.llm_revision == QWEN4B_REVISION
        and cfg.selection_mode == "image_only"
        and cfg.num_foveal_tokens == 4
        and cfg.softwhere_topk_patches == 72
        and cfg.softwhere_nms_min_dist == 2
        and cfg.trainable_precision == "fp32"
        and cfg.connector_type == "gated"
        and cfg.cross_attn_every_n_layers == 4
        and cfg.xattn_num_heads == 8
        and cfg.xattn_head_dim == 64,
        "architecture drift",
    )
    cfg.dtype = torch.bfloat16
    return cfg


def check_suffix(item, target, answer, tokenizer):
    count = target.numel()
    require(
        1 <= count <= 24
        and torch.equal(item["input_ids"][-count:], target)
        and item["labels"][:-count].eq(-100).all()
        and target.tolist() == tokenizer.encode(answer + "<|im_end|>\n", add_special_tokens=False)
        and tokenizer.eos_token_id in target.tolist()
        and tokenizer.decode(target, skip_special_tokens=True).strip() == answer,
        "supervised suffix drift",
    )


def token_audit(ns):
    """Check both directed answer boundaries for all fit pairs. No model, images or training."""
    from textaware.data import FlamingoProcessor

    head = inputs(ns)
    processor = FlamingoProcessor(model_inputs(ns, head))
    tokenizer = processor.tokenizer
    tokenizer.add_special_tokens({"additional_special_tokens": ["<image>"]})
    require(
        not processor.chat_options
        and tokenizer.encode("<image>", add_special_tokens=False) == [d3.QWEN4B_MARKER]
        and sha256(tokenizer.chat_template.encode()).hexdigest() == QWEN4B_TEMPLATE_SHA256,
        "tokenizer drift",
    )
    data = Alignment(processor, ns.data, 128, "B", "fit")
    check_rows(data.images.rows)
    require(len(data) == 93434, "incorrect direction count")
    lengths = [0, 0]
    for i in range(len(data)):
        item = data.tokens(i)
        image_index, recipient, _ = data.indices[i]
        source = data.images.rows[image_index]
        answer = Frame(*source["size"]).encode(source["expressions"][recipient]["box"])
        target = item["labels"][item["labels"].ne(-100)]
        supervised = target.numel()
        check_suffix(item, target, answer, tokenizer)
        require(
            1 <= supervised <= 24 and not (item["question_mask"] & item["labels"].ne(-100)).any(),
            "bad answer mask",
        )
        lengths[0] = max(lengths[0], item["input_ids"].numel())
        lengths[1] = max(lengths[1], supervised)
    return dict(
        policy=sha(policy(ns.seed)),
        fit=FIT,
        images=len(data.images.rows),
        directions=len(data),
        max_input=lengths[0],
        max_supervised=lengths[1],
        suffix_checks=len(data),
        selector_updates=0,
    )


def cpu_copy(value):
    if torch.is_tensor(value):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {k: cpu_copy(v) for k, v in value.items()}
    if isinstance(value, list):
        return [cpu_copy(v) for v in value]
    if isinstance(value, tuple):
        return tuple(cpu_copy(v) for v in value)
    return value


def state_for(named, optimizer, scheduler, seed, head_hash, update, journal):
    trainable = {k: v.detach().cpu() for k, v in named.items()}
    state = dict(
        recipe=policy(seed),
        step=update * ACC,
        head_hash=head_hash,
        trainable_precision=dict(version=1, master="fp32", origin="fresh", names=list(named)),
        optimizer=cpu_copy(optimizer.state_dict()),
        lr_scheduler=scheduler.state_dict(),
        journal=journal,
        xattn_blocks={},
        resampler={},
    )
    for name, tensor in trainable.items():
        part, _, key = name.partition(".")
        if key:
            state[part][key] = tensor
        else:
            state[part] = tensor
    return state


def validate(state, named, seed, head_hash):
    require(
        set(state)
        == {
            "recipe",
            "step",
            "head_hash",
            "trainable_precision",
            "optimizer",
            "lr_scheduler",
            "journal",
            "resampler",
            "xattn_blocks",
            "media_marker_delta",
        }
        and d3.canonical(state["recipe"]) == d3.canonical(policy(seed))
        and state["head_hash"] == head_hash,
        "foreign checkpoint",
    )
    names = ["resampler." + k for k in state["resampler"]]
    names.extend("xattn_blocks." + k for k in state["xattn_blocks"])
    names.append("media_marker_delta")
    require(
        names == list(named) == state["trainable_precision"]["names"]
        and all(k.startswith("project.") for k in state["resampler"]),
        "trainable name drift",
    )
    d3.validate_restart(state, alignment=True)
    for key, tensor in named.items():
        require(d3._saved(state, key).shape == tensor.shape, "trainable shape drift")
    rows = state["journal"]
    for i, row in enumerate(rows, 1):
        warm = int(STEPS * 0.03)
        target = (
            1e-8 + (1e-4 - 1e-8) * i / warm
            if i < warm
            else 1e-6 + 9.9e-5 * 0.5 * (1 + math.cos(math.pi * (i - warm) / (STEPS - warm)))
        )
        require(
            set(row) == {"update", "loss", "grad_norm", "lr", "seconds", "projector_grad_after_clip"}
            and type(row["update"]) is int
            and row["grad_norm"] > 0
            and row["seconds"] > 0
            and row["loss"] >= 0
            and row["projector_grad_after_clip"] >= 0
            and (i not in CHECKS[1:] or row["projector_grad_after_clip"] > 0)
            and math.isclose(row["lr"], target, rel_tol=1e-8, abs_tol=1e-14),
            "journal schedule drift",
        )
    require(
        len(rows) * ACC == state["step"]
        and all(
            row["update"] == i
            and all(type(x) in (float, int) and math.isfinite(x) for x in row.values())
            for i, row in enumerate(rows, 1)
        ),
        "inconsistent recovery journal",
    )


def save(folder, state):
    from textaware.pilot import atomic_save

    seq = state["step"] // ACC
    path = folder / f"reader-{seq}.pt"
    require(not path.exists() and not path.is_symlink(), "checkpoint collision")
    atomic_save(state, path)
    pointer = dict(
        version=VERSION,
        seed=state["recipe"]["seed"],
        update=seq,
        sha256=digest(path),
        journal=sha(state["journal"]),
    )
    log_json(folder / "journal.json", state["journal"])
    tmp = folder / "next.json"
    tmp.write_text(d3.canonical(pointer))
    tmp.replace(folder / "latest.json")
    return pointer


def read_checkpoint(folder, named, seed, head_hash, pinned):
    receipt(folder / "latest.json", pinned["pointer"])
    pointer = d3.audit.read(folder / "latest.json")
    n = pointer["update"]
    require(
        pointer["version"] == VERSION and pointer["seed"] == seed and type(n) is int and n in CHECKS,
        "wrong recovery boundary",
    )
    require(
        n == pinned["start"] and pointer["sha256"] == pinned["checkpoint"], "stale or altered checkpoint"
    )
    actual = {p.name for p in folder.glob("reader-*.pt")}
    require(
        actual == {f"reader-{i}.pt" for i in CHECKS if i <= n} and not list(folder.glob("*.tmp")),
        "orphan or missing boundary",
    )
    path = folder / f"reader-{n}.pt"
    receipt(path, pointer["sha256"])
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    require(state["step"] == n * ACC, "mismatched update")
    validate(state, named, seed, head_hash)
    require(
        pointer["journal"] == sha(state["journal"]) == sha(d3.audit.read(folder / "journal.json")),
        "journal receipt mismatch",
    )
    with torch.no_grad():
        for name, p in named.items():
            p.copy_(d3._saved(state, name))
            require(torch.equal(p.detach().cpu(), d3._saved(state, name)), "parameter restore drift")
    receipt(path, pointer["sha256"])
    return state, pointer


def source_digest():
    root = Path(__file__).resolve().parents[1]
    otl = root / "Open-TokenLearner"
    require(
        Path(os.environ.get("OTL_PATH", str(otl))).resolve() == otl.resolve(),
        "unapproved TokenLearner path",
    )
    files = [
        *sorted((otl / "tokenlearner").glob("*.py")),
        *sorted((root / "textaware").glob("*.py")),
        *sorted((root / "lookwhere").glob("*.py")),
        root / "uv.lock",
        root / "softwhere_config.py",
    ]
    files.extend(
        root / "tools" / name
        for name in (
            "frozen_b.py",
            "reader_fit_only.py",
            "d3_reader.py",
            "audit_d3_candidates.py",
            "diagnose_qwen4b.py",
        )
    )
    return sha([(p.relative_to(root).as_posix(), digest(p)) for p in files])


def pin_reader(ns):
    """Verify the independent launch record before any device setup or fit.

    The separate controller records source, project revision and admissions
    outside the mutable run directory. Recipe hashes alone are never receipts.
    """
    require(
        ns.mode in ("smoke", "fit", "cold") and ns.clearance and ns.clearance_sha256,
        "independent launch record required",
    )
    root = ns.output / f"seed-{ns.seed}"
    require(
        ns.clearance.is_absolute() and not ns.clearance.resolve().is_relative_to(ns.output.resolve()),
        "approval must be separate from mutable output",
    )
    receipt(ns.clearance, ns.clearance_sha256)
    record = d3.audit.read(ns.clearance)
    expected = dict(
        registration="8275132746",
        recipe=sha(policy(ns.seed)),
        mode=ns.mode,
        seed=ns.seed,
        until=ns.until,
        root=str(root),
        code=source_digest(),
        selector_updates=0,
    )
    require(
        all(d3.canonical(record[k]) == d3.canonical(v) for k, v in expected.items())
        and ns.expected_recipe == expected["recipe"]
        and len(record["revision"]) == 40
        and set(record["revision"]) <= set("0123456789abcdef"),
        "unbound approval",
    )
    receipt(root / "tokens.json", record["tokens"])
    if ns.mode == "fit":
        receipt(root / "smoke.json", record["smoke"])
        proof = d3.audit.read(root / "smoke.json")
        require(
            proof["code"] == expected["code"]
            and proof["reader_update"] == 0
            and proof["policy"] == expected["recipe"]
            and proof["gradients_ok"]
            and proof["selector_updates"] == 0
            and proof.get("parity") is True
            and proof.get("scalar_checks") == 6
            and proof.get("trainables") == 120,
            "smoke receipt drift",
        )
    start = record["start"]
    require(type(start) is int and start in (0, *CHECKS), "invalid start")
    require(
        (ns.mode == "smoke" and start == 0 and ns.until == 1)
        or (ns.mode == "cold" and start == ns.until and start > 0)
        or (
            ns.mode == "fit"
            and ((start == 0 and ns.until == 1) or (start > 0 and start < ns.until <= STEPS))
        ),
        "invalid launch boundary",
    )
    if start:
        receipt(root / "latest.json", record["pointer"])
        pointer = d3.audit.read(root / "latest.json")
        require(
            pointer["update"] == start and pointer["sha256"] == record["checkpoint"],
            "uncommitted checkpoint identity",
        )
        if ns.mode == "fit":
            check = root / f"cold-{start}.json"
            receipt(check, record["cold"])
            report = d3.audit.read(check)
            require(
                report["reader_update"] == start
                and report["checkpoint"] == record["checkpoint"]
                and report["code"] == expected["code"]
                and report["policy"] == expected["recipe"]
                and report["frozen_ok"]
                and report["selector_updates"] == 0
                and report["scalar_checks"] == 6
                and report["parity"],
                "early cold readback required",
            )
    else:
        require(
            not (root / "latest.json").exists()
            and not list(root.glob("reader-*.pt"))
            and not (root / "journal.json").exists(),
            "unexpected prior fit",
        )
    return record


def parameter_digest(named, *, gradients=False):
    digests = []
    for name, p in named.items():
        t = p.grad if gradients else p
        require(t is not None and t.dtype == torch.float32, "expected FP32 leaf")
        cpu = t.detach().contiguous().cpu()
        require(torch.isfinite(cpu).all(), "invalid FP32 content")
        digests.append((name, list(t.shape), sha256(memoryview(cpu.numpy()).cast("B")).hexdigest()))
    return sha(digests)


def verify_moments(named, optimizer, schedule, state, ctx):
    expected = coordinated(
        ctx, "restored moment drift", lambda: moment_digest(named, optimizer, schedule, state)
    )
    d3.consensus(ctx, dict(adam=expected, step=schedule.last_epoch))


def moment_digest(named, optimizer, schedule, state):
    """Read back positional AdamW slots against the independently pinned CPU data."""
    boundary_lr = state["lr_scheduler"]["_last_lr"]
    require(
        schedule.state_dict() == state["lr_scheduler"]
        and schedule.last_epoch == state["step"] // ACC
        and [g["lr"] for g in optimizer.param_groups] == boundary_lr,
        "restored LR drift",
    )
    require(list(named) == state["trainable_precision"]["names"], "restored order drift")
    digest_rows = []
    for i, (name, p) in enumerate(named.items()):
        row = optimizer.state[p]
        expected = state["optimizer"]["state"][i]
        require(
            set(row) == set(expected)
            and row["step"].item() == expected["step"].item() == schedule.last_epoch,
            "restored step drift",
        )
        for k in ("exp_avg", "exp_avg_sq"):
            cpu = row[k].detach().contiguous().cpu()
            require(
                cpu.dtype == torch.float32 and torch.equal(cpu, expected[k]), "restored moment drift"
            )
            digest_rows.append((name, k, sha256(memoryview(cpu.numpy()).cast("B")).hexdigest()))
    return sha(digest_rows)


def coordinated(ctx, label, function):
    """Finish the local check on each worker before any worker enters the next collective."""
    result, error = None, None
    try:
        result = function()
    except Exception as exc:
        error = type(exc).__name__
    if ctx is not None:
        passed = train.all_reduce_sum(
            torch.tensor(int(error is None), device=ctx.device, dtype=torch.int32)
        )
        if passed.item() != ctx.world_size:
            raise ValueError(f"{label} failed ({error or 'other worker'})")
    require(error is None, f"{label} failed ({error})")
    return result


def check_install(named, optimizer, ctx, *, moments=False):
    masters = coordinated(
        ctx, "installed tensors", lambda: installed_hash(named, optimizer, ctx, moments)
    )
    d3.consensus(ctx, dict(masters=masters))


def installed_hash(named, optimizer, ctx, moments):
    actual = torch.empty((), device=ctx.device).device
    require(
        all(v.device == actual and v.dtype == torch.float32 for v in named.values()), "placement drift"
    )
    if moments:
        require(
            set(map(id, optimizer.state)) == set(map(id, named.values())), "missing optimizer leaves"
        )
        for parameter in named.values():
            for k in ("exp_avg", "exp_avg_sq"):
                m = optimizer.state[parameter][k]
                require(
                    m.device == actual and m.dtype == torch.float32 and m.shape == parameter.shape,
                    "optimizer installation drift",
                )
    return parameter_digest(named)


def wrap(raw, ctx):
    from torch.nn.parallel import DistributedDataParallel

    raw.language_model.activation_checkpointing_enable(
        activation_checkpointing_kwargs={"use_reentrant": False}
    )
    return DistributedDataParallel(raw, broadcast_buffers=False, gradient_as_bucket_view=True)


def checked_window(loader, count, raw, ctx):
    """Check all local examples first, then join one admission collective."""
    batch = []
    ready = False
    try:
        for _ in range(count):
            item = next(loader)
            require(
                (item["input_ids"] == raw.image_token_id).sum().item() == 1
                and item["labels"].ne(-100).any().item()
                and item["question_mask"].any().item(),
                "missing query, marker or answer",
            )
            batch.append(item)
        ready = True
    except Exception:
        batch.clear()
    vote(ctx, ready)
    return batch


def setup(ns, ctx):
    from device_utils import seed_all

    from textaware.data import FlamingoProcessor
    from textaware.model import TextAwareForConditionalGeneration

    d3.topology(ctx)
    d3.consensus(
        ctx,
        dict(
            mode=ns.mode,
            recipe=policy(ns.seed),
            root=str(ns.output),
            code=digest(Path(__file__)),
            until=ns.until,
        ),
    )
    result = coordinated(
        ctx,
        "model setup",
        lambda: local_setup(ns, ctx, seed_all, TextAwareForConditionalGeneration, FlamingoProcessor),
    )
    raw, processor, named, expected = result
    d3.consensus(ctx, dict(frozen=expected, shapes=[(k, list(p.shape)) for k, p in named.items()]))
    initial = coordinated(ctx, "initial masters", lambda: parameter_digest(named))
    d3.consensus(ctx, dict(initial=initial))
    return raw, processor, named, expected, initial


def local_setup(ns, ctx, seed_all, TextAwareForConditionalGeneration, FlamingoProcessor):
    seed_all(ns.seed, ctx.device)
    head = inputs(ns)
    cfg = model_inputs(ns, head)
    raw = TextAwareForConditionalGeneration(cfg)
    processor = FlamingoProcessor(cfg)
    raw.setup_tokenizer(processor.tokenizer)
    frozen = torch.load(head, map_location="cpu", weights_only=True)
    live = raw.resampler.head.state_dict()
    require(
        list(live) == list(frozen)
        and len(live) == 9
        and all(torch.equal(x, frozen[k]) and x.dtype == torch.float32 for k, x in live.items()),
        "selector differs from prealignment head",
    )
    expected = fingerprint(raw.resampler.head)
    raw.to(ctx.device)
    raw.language_model.to(dtype=torch.bfloat16)
    raw.train(ns.mode in ("fit", "smoke"))
    named = bind(raw)
    require(
        len(raw.xattn_blocks) == 9 and len(named) == 120 and fingerprint(raw.resampler.head) == expected,
        "unexpected reader layout or cast",
    )
    return raw, processor, named, expected


def ensure_ready(ns):
    root = ns.output / f"seed-{ns.seed}"
    expected = sha(policy(ns.seed))
    require(ns.expected_recipe == expected, "recipe not pinned")
    token = d3.audit.read(root / "tokens.json")
    require(
        token["policy"] == expected
        and token["fit"] == FIT
        and token["images"] == 15262
        and token["directions"] == token["suffix_checks"] == 93434
        and 0 < token["max_input"] <= 128
        and 0 < token["max_supervised"] <= 24,
        "invalid fit receipt",
    )
    return root


def log_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(d3.canonical(data) + "\n")
    temp.replace(path)


def vote(ctx, valid):
    value = torch.tensor(int(valid), device=ctx.device, dtype=torch.int32)
    require(train.all_reduce_sum(value).item() == WORLD, "distributed check failed")


def train_reader(ns, ctx):
    from device_utils import amp_autocast, synchronize

    require(ctx is not None, "independent launch record required")
    launch = coordinated(ctx, "approval", lambda: pin_reader(ns))
    require(ns.mode == "fit", "wrong invocation")
    d3.consensus(ctx, launch)
    root = coordinated(ctx, "readiness", lambda: ensure_ready(ns))
    smoke = d3.audit.read(root / "smoke.json")
    require(
        smoke["policy"] == ns.expected_recipe
        and smoke["selector_updates"] == 0
        and smoke["workers"] == WORLD
        and smoke["frozen_ok"]
        and smoke["gradients_ok"],
        "missing four-chip smoke receipt",
    )
    d3.consensus(ctx, smoke)
    raw, processor, named, head_hash, initial = setup(ns, ctx)
    require(
        head_hash == smoke["frozen_hash"]
        and initial == smoke["initial"]
        and smoke["parity"]
        and smoke["scalar_checks"] == 6,
        "changed selector or initialization",
    )

    def fixture_sites():
        sample, _ = fixture_inputs(ns, ctx)
        with torch.no_grad(), amp_autocast(ctx.device):
            selected = raw.get_image_features(sample)
        return sha(validate_sites(selected["patch_indices"]))

    vote(ctx, coordinated(ctx, "fixture", fixture_sites) == smoke["site_commitment"])
    model = wrap(raw, ctx)
    optimizer = torch.optim.AdamW(list(named.values()), lr=1e-4, weight_decay=0.0)
    schedule = train.build_lr_scheduler(optimizer, STEPS, 0.03, 1e-4)
    rows = []
    if launch["start"]:
        state, pointer = coordinated(
            ctx, "checkpoint", lambda: read_checkpoint(root, named, ns.seed, head_hash, launch)
        )
        d3.consensus(ctx, pointer)
        optimizer.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["lr_scheduler"])
        verify_moments(named, optimizer, schedule, state, ctx)
        rows = state["journal"]
        del state
    else:
        require(not list(root.glob("reader-*.pt")), "unindexed checkpoint")
    boundary(raw, named, optimizer)
    check_install(named, optimizer, ctx, moments=bool(rows))
    start = len(rows)
    require(start < ns.until and ns.until in CHECKS, "invalid update window")
    data = Alignment(processor, ns.data, 128, "B", "fit")
    check_rows(data.images.rows)
    collate = partial(train._fixed_collate, pad_token_id=processor.tokenizer.pad_token_id, length=128)
    indices = train.epoch_indices(len(data), 0, ctx.rank, WORLD, ns.seed)
    portion = indices[start * ACC : ns.until * ACC]
    require(len(portion) == len(set(portion)) == ACC * (ns.until - start), "unexpected sample count")
    loader = DataLoader(data, batch_size=1, sampler=portion, collate_fn=collate, num_workers=0)
    iterator = iter(loader)
    for step in range(start + 1, ns.until + 1):
        synchronize(ctx.device)
        t0 = time.monotonic()
        optimizer.zero_grad(set_to_none=True)
        acc = torch.zeros((), device=ctx.device)
        window = checked_window(iterator, ACC, raw, ctx)
        for micro, item in enumerate(window):
            data_in = {k: v.to(ctx.device) for k, v in item.items() if v is not None}
            with model.no_sync() if micro + 1 < ACC else nullcontext():
                with amp_autocast(ctx.device):
                    result = model(**data_in, use_cache=False)
                loss = result.loss.float() / ACC
                acc += loss.detach()
                loss.backward()
                del loss, result
        boundary(raw, named, optimizer)
        mean = train.all_reduce_sum(acc) / WORLD
        norm = torch.nn.utils.clip_grad_norm_(list(named.values()), 1.0, error_if_nonfinite=True)
        require(torch.isfinite(mean).item() and norm.item() > 0, "nonfinite loss or inactive reader")
        projector = torch.stack(
            [v.grad.float().norm() for k, v in named.items() if k.startswith("resampler.project.")]
        ).norm()
        if step in CHECKS and step > 1:
            vote(ctx, torch.isfinite(projector).item() and projector.item() > 0)
        marker = named["media_marker_delta"]
        previous = marker.detach().clone() if step in CHECKS else None
        optimizer.step()
        schedule.step()
        if previous is not None:
            shift = (marker.detach() - previous).float().norm()
            vote(ctx, torch.isfinite(shift).item() and shift.item() > 0)
        synchronize(ctx.device)
        rows.append(
            dict(
                update=step,
                loss=mean.item(),
                grad_norm=norm.item(),
                lr=schedule.get_last_lr()[0],
                projector_grad_after_clip=projector.item(),
                seconds=time.monotonic() - t0,
            )
        )
        if ctx.is_main:
            print(d3.canonical(rows[-1]), flush=True)
        if step in CHECKS:
            vote(ctx, fingerprint(raw.resampler.head) == head_hash)
            check_install(named, optimizer, ctx, moments=True)
            boundary(raw, named, optimizer)
            passed = True
            if ctx.is_main:
                try:
                    state = state_for(named, optimizer, schedule, ns.seed, head_hash, step, rows)
                    validate(state, named, ns.seed, head_hash)
                    save(root, state)
                    del state
                except Exception:
                    passed = False
            vote(ctx, passed)
            d3.consensus(ctx, d3.audit.read(root / "latest.json"))


def validate_sites(ids):
    sites = ids.detach().cpu().flatten().tolist()
    require(
        ids.shape == (1, 72)
        and len(set(sites)) == 72
        and all(type(v) is int and 0 <= v < 1369 for v in sites),
        "bad ordered sites",
    )
    return sites


def compare_sequence(native, replay, prefix, special, stops):
    n = prefix.size(1)
    first = native.sequences[0, n:].tolist()
    require(
        torch.equal(native.sequences, replay.sequences)
        and torch.equal(native.sequences[:, :n], prefix)
        and len(first) == len(native.logits) == len(replay.logits)
        and 0 < len(first) <= 24,
        "native/replay token drift",
    )
    require(
        (len(first) == 24 or first[-1] in stops)
        and stops.isdisjoint(first[:-1])
        and (special - stops).isdisjoint(first),
        "generation boundary",
    )
    for anchor, other in zip(native.logits, replay.logits, strict=True):
        require(
            anchor.dtype == other.dtype
            and torch.isfinite(anchor).all().item()
            and torch.equal(anchor, other),
            "native/replay logit drift",
        )
    return first


def parity(model, tok, inputs, image, media, frame):
    def decode(**kwargs):
        return model.generate(
            **inputs,
            **kwargs,
            max_new_tokens=24,
            do_sample=False,
            use_cache=False,
            return_dict_in_generate=True,
            output_logits=True,
        )

    native = decode(pixel_values=image)
    replay = decode(visual_tokens=media)
    args = (inputs["input_ids"], set(tok.all_special_ids), set(model.generation_config.eos_token_id))
    first = compare_sequence(native, replay, *args)
    compare_sequence(replay, decode(visual_tokens=media), *args)
    parsed, _ = frame.parse(tok.decode(first, skip_special_tokens=True))
    return dict(valid=parsed is not None, identity=sha(first), tokens=len(first))


def fixture_inputs(ns, ctx):
    from tools.diagnose_qwen4b import AUDIT, MANIFEST

    receipt(ns.engineering / "audit.json", AUDIT)
    receipt(ns.engineering / "engineering.jsonl", MANIFEST)
    row = load_manifest(ns.engineering, "engineering")[0]
    require(len(row["pairs"]) == 3, "wrong engineering fixture")
    return pixels(ns.engineering, row)[None].to(ctx.device), row


def engineering(ns, ctx):
    """Engineering only. No evaluation panel or selector update."""
    from device_utils import amp_autocast

    launch = coordinated(ctx, "approval", lambda: pin_reader(ns))
    require(ns.mode in ("smoke", "cold"), "wrong verification mode")
    d3.consensus(ctx, launch)
    root = coordinated(ctx, "readiness", lambda: ensure_ready(ns))
    raw, proc, named, frozen, initial = setup(ns, ctx)
    step = 0
    if ns.mode == "cold":
        step = launch["start"]
        require(step == ns.until, "wrong requested update")
    image, row = coordinated(ctx, "fixture", lambda: fixture_inputs(ns, ctx))
    refs = [row["expressions"][i] for pair in row["pairs"] for i in pair]
    require(len(refs) == 6, "wrong engineering fixture")
    tok = proc.tokenizer
    frame = Frame(*row["size"])
    optimizer = torch.optim.AdamW(list(named.values()), lr=1e-4, weight_decay=0.0)
    boundary(raw, named, optimizer)
    if ns.mode == "cold":
        probe, _ = coordinated(
            ctx, "cold verification", lambda: read_checkpoint(root, named, ns.seed, frozen, launch)
        )
        sched = train.build_lr_scheduler(optimizer, STEPS, 0.03, 1e-4)
        optimizer.load_state_dict(probe["optimizer"])
        sched.load_state_dict(probe["lr_scheduler"])
        check_install(named, optimizer, ctx, moments=True)
        verify_moments(named, optimizer, sched, probe, ctx)
        del probe, sched, optimizer
    check_install(named, None, ctx)
    if ns.mode == "smoke":
        # Exercise the same wrapped training forward and accumulated backward.
        # No optimizer update. Projection gradients can be zero until gates open.
        model = wrap(raw, ctx)
        for j in range(2):

            def smoke_batch():
                ref = refs[(ctx.rank + j) % len(refs)]
                sample = prompt(proc, ref["text"], answer=frame.encode(ref["box"]))
                sample["pixel_values"] = image[0].cpu()
                return train._fixed_collate([sample], pad_token_id=tok.pad_token_id, length=128)

            batch = coordinated(ctx, "smoke collation", smoke_batch)
            with model.no_sync() if j == 0 else nullcontext():
                with amp_autocast(ctx.device):
                    res = model(
                        **{k: v.to(ctx.device) for k, v in batch.items() if v is not None},
                        use_cache=False,
                    )
                (res.loss.float() / 2).backward()
                vote(ctx, torch.isfinite(res.loss).item())
                del res
        boundary(raw, named, optimizer)
        gradients = coordinated(
            ctx, "gradient fingerprint", lambda: parameter_digest(named, gradients=True)
        )
        gates = [p.grad.detach().float().norm() for k, p in named.items() if k.endswith(".attn_gate")]
        vote(ctx, len(gates) == 9 and torch.stack(gates).max().item() > 0)
        d3.consensus(ctx, dict(gradients=gradients))
        optimizer.zero_grad(set_to_none=True)
    raw.eval()
    evidence = []
    with torch.no_grad(), amp_autocast(ctx.device):
        ids0 = None
        for ref in refs:
            features = raw.get_image_features(image)
            sites = validate_sites(features["patch_indices"])
            require(ids0 is None or ids0 == sites, "image-only sites drifted")
            ids0 = sites
            if ns.mode in ("smoke", "cold"):
                prefix = {k: v[None].to(ctx.device) for k, v in prompt(proc, ref["text"]).items()}
                native = raw(**prefix, pixel_values=image, use_cache=False)
                replay = raw(**prefix, visual_tokens=features["media_tokens"], use_cache=False)
                vote(
                    ctx,
                    torch.equal(native.patch_indices, features["patch_indices"])
                    and torch.equal(native.image_hidden_states, features["media_tokens"])
                    and torch.equal(native.logits[:, -1], replay.logits[:, -1]),
                )
                del native, replay
                evidence.append(
                    coordinated(
                        ctx,
                        "greedy parity",
                        lambda: parity(raw, tok, prefix, image, features["media_tokens"], frame),
                    )
                )
    vote(ctx, fingerprint(raw.resampler.head) == frozen)
    result = dict(
        recipe=VERSION,
        policy=ns.expected_recipe,
        workers=WORLD,
        selector_updates=0,
        code=source_digest(),
        checkpoint=launch.get("checkpoint"),
        parity=len(evidence) == 6,
        initial=initial,
        frozen_ok=True,
        frozen_hash=frozen,
        site_commitment=sha(ids0),
        reader_update=step,
        gradients_ok=ns.mode == "smoke",
        trainables=len(named),
        scalar_checks=len(evidence),
        valid=sum(v["valid"] for v in evidence),
        outputs=sha(evidence),
        scientific_release=False,
    )
    d3.consensus(ctx, result)
    if ctx.is_main:
        log_json(root / ("smoke.json" if ns.mode == "smoke" else f"cold-{step}.json"), result)
        print(d3.canonical(result))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("mode", choices=("plan", "tokens", "smoke", "fit", "cold"), nargs="?", default="plan")
    p.add_argument("--seed", required=True, type=int, choices=tuple(SOURCES))
    p.add_argument("--expected-recipe")
    p.add_argument("--clearance", type=Path)
    p.add_argument("--clearance-sha256")
    p.add_argument("--until", type=int, choices=CHECKS, default=1)
    for name in ("cache", "heads", "teacher", "data", "engineering", "output"):
        p.add_argument("--" + name, type=Path)
    ns = p.parse_args(argv)
    plan = policy(ns.seed)
    if ns.mode == "plan":
        print(d3.canonical(dict(recipe=plan, commitment=sha(plan))))
        return
    require(
        all((ns.cache, ns.heads, ns.teacher, ns.data, ns.output)) and ns.expected_recipe == sha(plan),
        "explicit pinned receipt and inputs required",
    )
    root = ns.output / f"seed-{ns.seed}"
    require(ns.output.is_absolute() and root == root.resolve(), "unsafe output location")
    if ns.mode == "tokens":
        result = token_audit(ns)
        root.mkdir(parents=True, exist_ok=True)
        log_json(root / "tokens.json", result)
        print(d3.canonical(result))
        return
    if ns.mode in ("cold", "smoke", "fit"):
        require(ns.engineering is not None, "missing engineering data")
    pin_reader(ns)
    require(
        os.getenv("WORLD_SIZE") == "4" and os.getenv("LOCAL_WORLD_SIZE") == "4", "four local ranks only"
    )
    ctx = train.init_distributed("tpu")
    try:
        if ns.mode == "fit":
            train_reader(ns, ctx)
        else:
            engineering(ns, ctx)
    finally:
        train.cleanup_distributed()


if __name__ == "__main__":
    main()
