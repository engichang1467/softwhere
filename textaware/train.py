"""RefCOCO grounding, shared spatial KL distillation and controlled TextAware tuning.

  python -m textaware.train --data-dir DATA --lookwhere-checkpoint lookwhere/lookwhere_dinov2.pt --arms A C
  torchrun --nproc_per_node=4 -m textaware.train --data-dir ... (multi-chip)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import uuid
from contextlib import nullcontext
from functools import partial
from pathlib import Path

import torch
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

import textaware  # noqa: F401  (puts lookwhere/ on sys.path)
from textaware.precision import checkpoint_metadata, prepare_stack
from device_utils import (
    all_reduce_sum,
    amp_autocast,
    cleanup_distributed,
    get_amp_dtype,
    init_distributed,
    load_state_dict_cpu,
    make_grad_scaler,
    save_checkpoint_cpu,
    seed_all,
)
from wandb_xprof import StepPerfTracker, init_wandb_run, private_wandb_session


def _argument_parser():
    from textaware.config import DEFAULT_LLM, LLM_NAMES, reject_retired

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", choices=("refcoco", "llava-pretrain"), default="refcoco")
    p.add_argument("--data-dir", required=True, help="Prepared dataset root")
    p.add_argument("--engineering", action="store_true", help="Fit only the RefCOCO smoke partition")
    p.add_argument("--output-dir", default="personal/textaware")
    p.add_argument("--resume", default=None, help="run id under --output-dir to resume")
    p.add_argument("--trainable-precision", choices=("fp32",), default=argparse.SUPPRESS,
                   help="Initialize the alignment stack directly in FP32 and version its master checkpoints")
    p.add_argument("--device", default=None, help="tpu | cuda | cpu (default: softwhere_config)")

    def supported_llm(value):
        try:
            reject_retired(value)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(str(exc)) from exc
        return value

    p.add_argument("--llm", type=supported_llm, choices=tuple(LLM_NAMES), default=DEFAULT_LLM)
    p.add_argument("--cache-dir", help="Hugging Face cache for pretrained models and tokenizers")
    p.add_argument("--lookwhere-checkpoint", help="Use sparse DINOv2 from lookwhere_dinov2.pt")
    p.add_argument("--selector-head", help="Optional pretrained TokenLearner SR head state dict")
    pilot = p.add_mutually_exclusive_group()
    pilot.add_argument("--arms", nargs="+", choices=list("ABCDX"),
                       help="RefCOCO A/C/X/B/D or legacy A/C/B/D, reversed for seed 43")
    pilot.add_argument("--distill-only", action="store_true", help="Prepare the shared selector and stop")
    p.add_argument("--distill-steps", type=int, default=600)
    p.add_argument("--distill-stop-after-updates", type=int,
                   help="Pause at this absolute distillation update without shortening --distill-steps")
    p.add_argument("--stop-after-updates", type=int,
                   help="Pause each alignment arm at this absolute update without shortening --max-steps")
    p.add_argument("--fixed-padding", action="store_true",
                   help="Right-pad alignment text to --max-seq-len and reject overlength examples")
    p.add_argument("--check-answer-every", type=int,
                   help="Check the answer-only gradient after update 1 and each Nth pilot alignment update")
    # Resampler
    p.add_argument("--selection-mode", choices=("image_only", "question_aware"), default="image_only")
    p.add_argument("--resampler", choices=("softwhere", "perceiver"), default="softwhere")
    p.add_argument("--num-foveal-tokens", type=int)
    p.add_argument("--softwhere-variant", choices=("v10", "v11"), default="v10")
    p.add_argument("--softwhere-agg", choices=("max", "mean", "logsumexp"), default="max")
    p.add_argument("--topk-patches", type=int, help="Default 72 for LookWhere, 32 for SigLIP2")
    p.add_argument("--nms-min-dist", type=int, default=2)
    p.add_argument("--num-latent-tokens", type=int, default=64)
    p.add_argument("--perceiver-depth", type=int, default=2)
    # Cross-attention
    p.add_argument("--cross-attn-every-n-layers", type=int, default=4)
    p.add_argument("--xattn-heads", type=int, default=8)
    p.add_argument("--xattn-head-dim", type=int, default=64)
    # Optimisation
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch-size", type=int, help="Global microbatch. RefCOCO defaults to one per rank")
    p.add_argument("--grad-acc-steps", type=int, help="RefCOCO defaults to effective batch 256")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--warmup-ratio", type=float, default=0.03)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--diversity-loss-weight", type=float)
    p.add_argument("--max-seq-len", type=int)
    p.add_argument("--max-steps", type=int, default=0, help="Updates per arm (default 2000 in a pilot, one epoch otherwise)")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--save-steps", type=int, default=500)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--wandb-project", default="softwhere-textaware")
    p.add_argument("--wandb-mode", default=None)
    return p


def _bounded_smoke(args):
    """One recipe check for parsing and internal 4B entry points."""
    return (
        args.engineering is True and args.dataset == "refcoco" and not args.distill_only
        and sorted(args.arms or []) == list("ABCDX") and args.epochs == 1
        and (args.seed, args.batch_size, args.grad_acc_steps, args.max_seq_len) == (42, 1, 1, 128)
        and (args.distill_steps, args.max_steps) == (2, 2)
        and args.stop_after_updates in (None, 1) and not args.distill_stop_after_updates
        and int(os.environ.get("WORLD_SIZE", "1")) == 1 and args.fixed_padding is True
        and args.topk_patches in (None, 72) and args.num_foveal_tokens in (None, 4)
        and (args.softwhere_variant, args.softwhere_agg, args.nms_min_dist) == ("v10", "max", 2)
        and args.resampler == "softwhere" and bool(args.lookwhere_checkpoint)
        and args.diversity_loss_weight == 0
    )


def parse_args(argv=None):
    from textaware.config import NEMOTRON, QWEN4B, REFCOCO_LLMS

    p = _argument_parser()
    args = p.parse_args(argv)
    grounding = args.dataset == "refcoco"
    if args.batch_size is None:
        args.batch_size = int(os.environ.get("WORLD_SIZE", "1")) if grounding else 8
    if args.grad_acc_steps is None:
        if grounding and (args.batch_size < 1 or 256 % args.batch_size):
            p.error("Specify --grad-acc-steps when the global microbatch does not divide 256")
        args.grad_acc_steps = 256 // args.batch_size if grounding else 32
    if args.max_seq_len is None:
        args.max_seq_len = 128 if args.dataset == "refcoco" else 2048
    if min(args.epochs, args.batch_size, args.grad_acc_steps, args.save_steps) < 1 or args.max_steps < 0:
        p.error("Epochs, batch size, accumulation and save interval must be positive. The step cap cannot be negative.")
    if any(n is not None and n < 1 for n in (
        args.stop_after_updates, args.distill_stop_after_updates, args.check_answer_every
    )):
        p.error("Stop updates and answer check intervals must be positive")
    if args.fixed_padding and args.max_seq_len < 1:
        p.error("--fixed-padding requires a positive --max-seq-len")
    if args.distill_stop_after_updates and not (args.arms or args.distill_only):
        p.error("--distill-stop-after-updates requires --distill-only or --arms")
    if args.check_answer_every and not args.arms:
        p.error("--check-answer-every requires --arms")
    if args.stop_after_updates and args.distill_only:
        p.error("Use --distill-stop-after-updates with --distill-only")
    if args.diversity_loss_weight is None:
        args.diversity_loss_weight = 0.0 if args.lookwhere_checkpoint else 0.1
    args.arm = None
    if grounding:
        if not args.lookwhere_checkpoint or args.llm not in REFCOCO_LLMS or args.resampler != "softwhere":
            p.error("RefCOCO requires --lookwhere-checkpoint, Qwen3 or Nemotron and SoftWhere")
        args.fixed_padding = True
        if args.max_seq_len < 1:
            p.error("RefCOCO needs positive --max-seq-len")
        if args.output_dir == "personal/textaware":
            args.output_dir = "personal/textaware/refcoco"
    elif args.llm in (QWEN4B, NEMOTRON):
        p.error("The engineering decoders require RefCOCO")
    elif "X" in (args.arms or ()) or args.engineering:
        p.error("Arm X and --engineering require RefCOCO")
    args.connector_type = "mlp" if grounding else "gated"
    if args.arms or args.distill_only:
        if not args.lookwhere_checkpoint or args.llm not in REFCOCO_LLMS or args.resampler != "softwhere":
            p.error("The controlled pilot requires --lookwhere-checkpoint, Qwen3 or Nemotron and SoftWhere")
        if args.selector_head or args.resume or args.diversity_loss_weight or args.epochs != 1:
            p.error("Pilot runs manage their own shared head, resume, epoch count and CE + KL objective")
        args.arms = args.arms or []
        args.max_steps = args.max_steps or 2000
        if min(args.distill_steps, args.max_steps, args.batch_size, args.grad_acc_steps, args.save_steps) < 1:
            p.error("Pilot step counts and batch sizes must be positive")
        if args.seed not in (42, 43):
            p.error("Use development seed 42 or confirmation seed 43")
    if args.llm in (QWEN4B, NEMOTRON):
        if not _bounded_smoke(args):
            p.error(f"{args.llm} requires the bounded five-arm engineering smoke schedule in README")
        if args.llm == NEMOTRON:
            args.trainable_precision = "fp32"
    return args


def build_model_config(args):
    from textaware.config import LLM_NAMES, TextAwareConfig

    return TextAwareConfig(
        llm_model_name=LLM_NAMES[args.llm],
        **({"trainable_precision": args.trainable_precision} if hasattr(args, "trainable_precision") else {}),
        cache_dir=args.cache_dir,
        lookwhere_checkpoint=args.lookwhere_checkpoint,
        selector_head=args.selector_head,
        selection_mode=args.selection_mode,
        connector_type=args.connector_type,
        resampler_type=args.resampler,
        num_foveal_tokens=args.num_foveal_tokens,
        softwhere_variant=args.softwhere_variant,
        softwhere_agg=args.softwhere_agg,
        softwhere_topk_patches=args.topk_patches,
        softwhere_nms_min_dist=args.nms_min_dist,
        num_latent_tokens=args.num_latent_tokens,
        perceiver_depth=args.perceiver_depth,
        cross_attn_every_n_layers=args.cross_attn_every_n_layers,
        xattn_num_heads=args.xattn_heads,
        xattn_head_dim=args.xattn_head_dim,
    )


def _fixed_collate(items, *, pad_token_id, length):
    """Keep the usual image stack and right-pad only the collated text fields."""
    from textaware.data import collate_fn

    if pad_token_id is None:
        raise ValueError("A tokenizer pad token is required for --fixed-padding")
    batch = collate_fn(items, pad_token_id=pad_token_id)
    shape = batch["input_ids"].shape
    if shape[1] > length:
        raise ValueError("Text exceeds --max-seq-len with --fixed-padding")
    for name, fill in (("input_ids", pad_token_id), ("attention_mask", 0),
                       ("labels", -100), ("question_mask", False)):
        if name in batch:
            if batch[name].shape != shape:
                raise ValueError(f"Misaligned {name} in alignment batch")
            batch[name] = torch.nn.functional.pad(batch[name], (0, length - shape[1]), value=fill)
    attention = batch["attention_mask"]
    used = attention.eq(1)
    if (not (used | attention.eq(0)).all() or (used[:, 1:] & ~used[:, :-1]).any()
            or ((batch["input_ids"] != pad_token_id) & ~used).any()
            or (batch["labels"].ne(-100) & ~used).any()):
        raise ValueError("Expected valid, right-padded alignment text")
    if "question_mask" in batch:
        question = batch["question_mask"]
        if question.dtype != torch.bool or (question & (~used | batch["labels"].ne(-100))).any():
            raise ValueError("Question mask overlaps padding or answer supervision")
    if "selector_input_ids" in batch:
        for key, fill in (("selector_input_ids", pad_token_id), ("selector_attention_mask", 0),
                          ("selector_question_mask", False)):
            gap = length - batch[key].size(1)
            if gap < 0:
                raise ValueError("Donor prompt exceeds --max-seq-len")
            batch[key] = torch.nn.functional.pad(batch[key], (0, gap), value=fill)
    return batch


def check_pilot_update(optimizer, scheduler, update):
    """Validate the CPU checkpoint before AdamW can silently initialize a missing moment."""
    groups, states = optimizer["param_groups"], optimizer["state"]
    params = [index for group in groups for index in group["params"]]
    if (type(update) is not int or update < 1 or scheduler["last_epoch"] != update
            or [group["lr"] for group in groups] != scheduler["_last_lr"]
            or not params or len(states) != len(params) or set(states) != set(params)):
        raise ValueError("Inconsistent pilot optimizer or scheduler boundary")
    for state in states.values():
        if state.get("step") != update or "exp_avg" not in state or "exp_avg_sq" not in state:
            raise ValueError("Incomplete pilot AdamW state")


def _unique_fields(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("Duplicate JSON field in pilot evidence")
    return fields


def _check_answer_cadence(run_dir, args, *, resuming):
    """The prior arm config is the cadence pin. Execution stops can still change."""
    path = run_dir / "config.json"
    if not resuming and not path.exists():
        return
    try:
        previous = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_fields)["args"]
        cadence = previous["check_answer_every"]
        matches = (previous["fixed_padding"] is True and previous["arm"] == args.arm
                   and previous["seed"] == args.seed and type(cadence) is type(args.check_answer_every)
                   and cadence == args.check_answer_every)
    except (FileNotFoundError, ValueError, TypeError, KeyError):
        raise ValueError("Missing or invalid fixed-padding pilot config for --check-answer-every") from None
    if not matches:
        raise ValueError("Pilot arm or --check-answer-every changed on restart")


def trim_metrics(path, committed, *, arm=None, check_answer_every=None):
    """Require the complete checkpointed prefix before atomically dropping speculative rows."""
    if type(committed) is not int or committed < 0:
        raise ValueError("Invalid committed update count")
    if not path.exists():
        if committed:
            raise ValueError("Missing committed pilot history")
        return

    # A crash can tear a UTF-8 sequence after the final newline. Decode complete
    # records individually and retain their exact bytes, including line endings.
    original = path.read_bytes()
    lines = original.split(b"\n")
    if len(lines) - 1 < committed:
        raise ValueError("Missing or torn committed pilot history")
    for index, line in enumerate(lines, 1):
        if not committed or (index == len(lines) and not line):
            break
        try:
            row = json.loads(line.decode("utf-8"), object_pairs_hook=_unique_fields)
            step = row["train/step"]
        except (ValueError, KeyError, TypeError):
            if index == len(lines):  # Only an uncommitted final record may be torn.
                break
            raise ValueError(f"Malformed pilot history at record {index}") from None
        # Even after a speculative row, a second copy of a committed update
        # is ambiguous. Never silently choose which copy to preserve.
        if index > committed and type(step) is int and step > committed:
            continue
        if type(step) is not int or step != index:
            raise ValueError(f"Missing, duplicate or reordered committed update at record {index}")
        if any(type(v) is not int and (type(v) is not float or not math.isfinite(v)) for v in row.values()):
            raise ValueError(f"Invalid pilot metric at update {step}")
        if arm and check_answer_every:
            expected = set()
            if step == 1 or step % check_answer_every == 0:
                expected.add("probe/answer_head_grad")
                if arm in ("C", "D", "X"):
                    expected.add("probe/answer_question_grad")
                if arm in ("B", "D"):
                    expected.add("probe/attention_gate")
            if {k for k in row if k.startswith("probe/")} != expected:
                raise ValueError(f"Pilot probe history disagrees with --check-answer-every at update {step}")

    if len(lines) != committed + 1 or lines[-1]:
        temp = path.with_suffix(".jsonl.tmp")
        temp.write_bytes(b"\n".join(lines[:committed] + [b""]))
        temp.replace(path)


def _unwrap(model):
    return model.module if isinstance(model, DDP) else model


def save_trainable(path, model, optimizer, lr_scheduler, step: int, *,
                   scaler=None, grad_acc_steps=None, schedule=None) -> None:
    """Publish a complete optimizer boundary without exposing partial files."""
    if grad_acc_steps is not None and step % grad_acc_steps:
        raise ValueError("Save only at a complete optimizer boundary")
    raw = _unwrap(model)
    path = Path(path)
    temp = path.with_suffix(".tmp")
    save_checkpoint_cpu(
        {
            "step": step,
            "grad_acc_steps": grad_acc_steps,
            **checkpoint_metadata(raw, optimizer),
            **({"schedule": schedule} if schedule is not None else {}),
            "scaler": scaler.state_dict() if scaler is not None else None,
            "pilot": getattr(raw, "pilot", None),
            "llm_model_name": raw.config.llm_model_name,
            "llm_revision": raw.config.llm_revision,
            "resampler": raw.resampler.state_dict(),
            "xattn_blocks": raw.xattn_blocks.state_dict(),
            "media_marker_delta": raw.media_marker_delta,
            "optimizer": optimizer.state_dict(),
            "lr_scheduler": lr_scheduler.state_dict(),
        },
        temp,
    )
    temp.replace(path)


def load_trainable(model, ckpt: dict, *, precision="auto", optimizer=None) -> None:
    """Restore the trainable stack, retaining the wrapped decoder references.

    Cold loads may change parameter storage before wrapping or constructing
    an optimizer. Pass the optimizer and precision="fp32" for a restart.
    """
    from textaware.config import LLM_NAMES, NEMOTRON, reject_retired

    raw = _unwrap(model)
    reject_retired(ckpt.get("llm_model_name"))
    if raw.config.llm_model_name == LLM_NAMES[NEMOTRON] and "trainable_precision" not in ckpt:
        raise ValueError("Missing Nemotron FP32 master precision record")
    if getattr(raw, "pilot", None) is not None and ckpt.get("pilot") != raw.pilot:
        raise ValueError("Checkpoint arm or shared selector differs")
    if "llm_model_name" not in ckpt and raw.language_model.config.model_type in ("qwen3", "nemotron_h"):
        raise ValueError("Legacy checkpoints predate Qwen3. Specify the original Tiny Aya --llm base or global.")
    if "llm_model_name" in ckpt and (ckpt["llm_model_name"], ckpt.get("llm_revision")) != (
        raw.config.llm_model_name, raw.config.llm_revision
    ):
        raise ValueError("Checkpoint language model or revision differs from the requested backbone")
    raw.restored_precision = prepare_stack(
        raw, ckpt, precision, optimizer=optimizer, wrapped=isinstance(model, DDP),
    )
    raw.resampler.load_state_dict(ckpt["resampler"])
    raw.xattn_blocks.load_state_dict(ckpt["xattn_blocks"])
    delta = ckpt.get("media_marker_delta")
    if delta is not None and raw.media_marker_delta is not None:
        with torch.no_grad():
            raw.media_marker_delta.copy_(delta)


def latest_checkpoint(run_dir: Path) -> Path | None:
    ckpts = sorted(run_dir.glob("checkpoint_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
    return ckpts[-1] if ckpts else None


def build_lr_scheduler(optimizer, total_steps: int, warmup_ratio: float, lr: float):
    """Linear warmup then cosine decay to 1% of the peak learning rate."""
    warmup = int(total_steps * warmup_ratio)
    if warmup == 0:
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, total_steps), eta_min=lr * 0.01
        )
    return torch.optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[
            torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=1e-8 / lr, total_iters=warmup),
            torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(1, total_steps - warmup), eta_min=lr * 0.01
            ),
        ],
        milestones=[warmup],
    )


def epoch_indices(n: int, epoch: int, rank: int, world_size: int, seed: int) -> list[int]:
    """This rank's shuffled sample order for ``epoch``, reproducible on resume."""
    sampler = DistributedSampler(range(n), num_replicas=world_size, rank=rank, shuffle=True, seed=seed)
    sampler.set_epoch(epoch)
    return list(sampler)


def main(argv=None):
    args = parse_args(argv)
    ctx = init_distributed(args.device)
    try:
        if args.arms or args.distill_only:
            from textaware.pilot import run_pilot
            run_pilot(args, ctx)
        else:
            run_alignment(args, ctx)
    finally:
        cleanup_distributed()


def _check_frozen(raw, optimizer):
    frozen = {}
    expected = set()
    for name, param in raw.named_parameters():
        if name.startswith(("resampler.", "xattn_blocks.")) or name == "media_marker_delta":
            expected.add(id(param))
        else:
            if param.requires_grad or param.grad is not None:
                raise RuntimeError(f"Unfrozen pretrained parameter {name}")
            frozen[name] = (id(param), param._version)
    leaves = [id(p) for group in optimizer.param_groups for p in group["params"] if p.requires_grad]
    if set(leaves) != expected or sum(len(group["params"]) for group in optimizer.param_groups) != len(expected):
        raise RuntimeError("Optimizer must contain exactly the trainable alignment parameters")
    return frozen


def _d3(args, ctx):
    from textaware.config import QWEN4B
    if hasattr(args, "d3_approval"):
        return True
    if getattr(args, "llm", None) != QWEN4B:
        return False
    if not getattr(args, "engineering", False):
        return True
    if getattr(ctx, "world_size", None) != 1 or not _bounded_smoke(args):
        raise ValueError("Invalid internal 4B smoke schedule")
    return False


def run_alignment(args, dist_ctx, *, regions=None):
    if _d3(args, dist_ctx):
        from tools.d3_reader import guard
        guard(args,dist_ctx,alignment=True)
    from textaware.data import AlignmentDataset, FlamingoProcessor, collate_fn
    from textaware.model import TextAwareForConditionalGeneration

    if regions is not None:
        regions.validate_training(args)
    device = dist_ctx.device
    seed_all(args.seed, device)
    if args.batch_size % dist_ctx.world_size:
        raise ValueError(f"--batch-size {args.batch_size} must divide by world size {dist_ctx.world_size}")
    per_rank_bs = args.batch_size // dist_ctx.world_size

    run_id = args.resume or uuid.uuid4().hex
    run_dir = Path(args.output_dir) / run_id
    ckpt_path = latest_checkpoint(run_dir) if args.resume else None
    if args.arm and args.fixed_padding:
        _check_answer_cadence(run_dir, args, resuming=ckpt_path is not None)
    model_config = build_model_config(args)
    compute_dtype = get_amp_dtype(device)
    model_config.dtype = compute_dtype
    if dist_ctx.is_main:
        run_dir.mkdir(parents=True, exist_ok=True)
        # Snapshot the pretrained sources before model construction embeds their configs.
        run_config = {"args": vars(args), "model_config": model_config.to_dict()}
        print(f"run {run_id} on {device} x{dist_ctx.world_size}, per-rank batch {per_rank_bs}")

    if regions is not None or args.arm == "X":
        from textaware.region_model import RegionModel
        model = RegionModel(model_config)
    else:
        model = TextAwareForConditionalGeneration(model_config)
    if args.arm:
        model.pilot = {"arm": args.arm, "selector_sha256": args.head_digest, "seed": args.seed}
    processor = FlamingoProcessor(model_config)
    if args.arm:
        processor.question_aware = True  # Validate identical question spans in every arm.
    model.setup_tokenizer(processor.tokenizer)  # registers <image>, resizes embeddings
    if args.fixed_padding and processor.tokenizer.pad_token_id in (None, model.image_token_id):
        raise ValueError("Fixed padding requires a pad token distinct from the image marker")

    model.to(device)
    if not model_config.lookwhere_checkpoint:
        model.vision_encoder.to(dtype=compute_dtype)
    if model.language_model.config.model_type != "nemotron_h":
        model.language_model.to(dtype=compute_dtype)
    # A device transfer can replace Parameter objects. Track the final optimizer leaves.
    trainable = model.configure_trainable_parameters()
    model.language_model.activation_checkpointing_enable(
        activation_checkpointing_kwargs={"use_reentrant": False}
    )
    if dist_ctx.is_main:
        n_train = sum(p.numel() for p in trainable)
        print(
            f"{args.resampler}: {model.num_media_tokens} media tokens/image, "
            f"xattn at layers {model.xattn_layer_indices}, {n_train / 1e6:.1f}M trainable"
        )
    raw = model
    if dist_ctx.enabled:
        model = DDP(model, device_ids=[dist_ctx.local_rank] if device.type == "cuda" else None)

    # The dataset truncates at its limit. One extra token makes overflow observable.
    if args.dataset == "refcoco":
        from textaware.refcoco import Alignment, digest
        dataset = Alignment(processor, args.data_dir, args.max_seq_len, args.arm,
                            "engineering" if args.engineering else "fit")
        if args.arm and len(dataset) < args.batch_size:
            raise ValueError("Need a complete RefCOCO microbatch")
    else:
        dataset = AlignmentDataset(processor, args.data_dir, args.max_seq_len + int(args.fixed_padding))
    if regions is not None:
        dataset = regions.mix(dataset, dist_ctx)
        # Bind a localized restart to the exact initialization and order before taking a step.
        raw.pilot.update(regions.identity(raw, dist_ctx))
        if dist_ctx.is_main:
            run_config["pilot"] = raw.pilot
    steps_per_epoch = math.ceil(math.ceil(len(dataset) / dist_ctx.world_size) / per_rank_bs)
    total_opt_steps = args.epochs * steps_per_epoch // args.grad_acc_steps
    if args.arm:
        steps_per_epoch = len(dataset) // args.batch_size
        total_opt_steps = args.max_steps
        args.epochs = math.ceil(total_opt_steps * args.grad_acc_steps / steps_per_epoch)
    elif args.max_steps:
        total_opt_steps = min(total_opt_steps, args.max_steps)

    if total_opt_steps < 1:
        raise ValueError("Need at least one full optimizer update. Reduce the batch size or accumulation.")
    # The foreach implementation allocates another full stack of intermediates.
    nemotron = raw.language_model.config.model_type == "nemotron_h"
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay,
                                  foreach=False if nemotron else None)
    lr_scheduler = build_lr_scheduler(optimizer, total_opt_steps, args.warmup_ratio, args.lr)
    scaler = make_grad_scaler(device)

    # The pause is an execution boundary only. The scheduler retains its entire horizon.
    limit = min(total_opt_steps, args.stop_after_updates or total_opt_steps)
    schedule = {
        "updates": total_opt_steps, "max_seq_len": args.max_seq_len, "fixed_padding": args.fixed_padding,
        "dtype": str(compute_dtype), "seed": args.seed, "world_size": dist_ctx.world_size,
        "batch_size": args.batch_size, "grad_acc_steps": args.grad_acc_steps,
        "lr": args.lr, "weight_decay": args.weight_decay, "warmup_ratio": args.warmup_ratio,
        "max_grad_norm": args.max_grad_norm, "diversity_loss_weight": args.diversity_loss_weight,
    }
    if args.dataset == "refcoco":
        from textaware.config import decoder_identity
        schedule.update(**decoder_identity(model_config), dataset=args.dataset, engineering=args.engineering, arm=args.arm,
                        audit=digest(Path(args.data_dir) / "audit.json"),
                        teacher=digest(args.lookwhere_checkpoint), selection=args.selection_mode,
                        head=digest(args.selector_head) if args.selector_head else None,
                        sites=model_config.softwhere_topk_patches, maps=model_config.num_foveal_tokens,
                        distance=model_config.softwhere_nms_min_dist, aggregation=model_config.softwhere_agg,
                        variant=model_config.softwhere_variant)
    if nemotron:
        schedule.update(connector=args.connector_type, xattn_heads=args.xattn_heads,
                        xattn_head_dim=args.xattn_head_dim, cross_attn_every_n_layers=args.cross_attn_every_n_layers)
    if getattr(args, "d3_approval", None) is not None:
        schedule.update(d3_approval=args.d3_approval, fit_digest=args.fit_digest)
    pinned_schedule = schedule if args.fixed_padding or args.stop_after_updates else None
    step = 0  # micro-steps completed
    if ckpt_path is not None:
        ckpt = load_state_dict_cpu(ckpt_path)
        step = ckpt["step"]
        if (type(step) is not int or ckpt.get("grad_acc_steps") not in (None, args.grad_acc_steps)
                or step < 0 or step % args.grad_acc_steps or step > total_opt_steps * args.grad_acc_steps):
            raise ValueError("Checkpoint must be on an optimizer boundary in the requested schedule")
        if "schedule" in ckpt:
            if ckpt["schedule"] != schedule:
                raise ValueError("Alignment checkpoint schedule, precision or padding changed")
            pinned_schedule = schedule
        elif args.fixed_padding:
            raise ValueError("Cannot switch an existing dynamic checkpoint to fixed padding")
        if args.arm:
            if ckpt_path.name != f"checkpoint_{step}.pt":
                raise ValueError("Pilot checkpoint filename and microbatch count disagree")
            check_pilot_update(ckpt["optimizer"], ckpt["lr_scheduler"], step // args.grad_acc_steps)
        if _d3(args, dist_ctx):
            from tools.d3_reader import validate_restart
            validate_restart(ckpt,alignment=True)
        load_trainable(model, ckpt, precision="fp32", optimizer=optimizer)
        # AdamW promotes each previously validated moment to its FP32
        # parameter, without resetting the step or changing parameter order.
        optimizer.load_state_dict(ckpt["optimizer"])
        for p, state in optimizer.state.items():
            if any(state[k].dtype != p.dtype for k in ("exp_avg", "exp_avg_sq")):
                raise ValueError("AdamW failed to restore FP32 moments")
        lr_scheduler.load_state_dict(ckpt["lr_scheduler"])
        if pinned_schedule and lr_scheduler.last_epoch != step // args.grad_acc_steps:
            raise ValueError("Checkpoint scheduler and optimizer boundary disagree")
        if scaler.is_enabled() and ckpt.get("scaler"):
            scaler.load_state_dict(ckpt["scaler"])
        del ckpt
        if dist_ctx.is_main:
            print(f"resumed {ckpt_path} at micro-step {step}, master origin {raw._master_origin}")

    strict = args.engineering or getattr(args, "d3_approval", None) is not None
    frozen = _check_frozen(raw, optimizer) if strict else None
    metrics_path = run_dir / "metrics.jsonl"
    if args.arm and dist_ctx.is_main:
        trim_metrics(metrics_path, step // args.grad_acc_steps, arm=args.arm,
                     check_answer_every=args.check_answer_every if args.fixed_padding else None)
    if step >= limit * args.grad_acc_steps:
        return
    # Validate a resumed checkpoint before replacing the original run metadata.
    if dist_ctx.is_main:
        temp = run_dir / "config.json.tmp"
        temp.write_text(json.dumps(run_config, indent=2, default=str))
        temp.replace(run_dir / "config.json")
    collate = partial(collate_fn, pad_token_id=processor.tokenizer.pad_token_id)
    if args.fixed_padding:
        collate = partial(_fixed_collate, pad_token_id=processor.tokenizer.pad_token_id, length=args.max_seq_len)
    if regions is not None:
        from textaware.mixed_regions import collate_mixed
        collate = partial(collate_mixed, pad_token_id=processor.tokenizer.pad_token_id, length=args.max_seq_len)
    model.train()
    acc = {k: torch.zeros((), device=device) for k in (
        "loss", "ce_loss", "diversity_loss", "spatial_kl", "text_length", "decoder_length"
    )}

    if regions is not None:
        acc.update(regions.counters(device))
    # Keep local paths and CLI arguments out of pilot telemetry.
    telemetry = {**getattr(raw, "pilot", {}), **schedule} if args.arm or args.dataset == "refcoco" else {
        **vars(args), **model_config.to_dict()}
    with (private_wandb_session() if args.arm or args.dataset == "refcoco" else nullcontext()), init_wandb_run(
        name=run_id,
        job_type=f"textaware-{args.arm}" if args.arm else "textaware-align",
        device=device,
        config=telemetry,
        project=args.wandb_project,
        mode=args.wandb_mode,
        enabled=dist_ctx.is_main and args.wandb_mode != "disabled",
        run_id=getattr(args, "wandb_id", run_id),
        resume="allow",
    ) as run:
        done = False
        if args.arm and device.type == "cuda":
            torch.accelerator.reset_peak_memory_stats(device)
        perf = StepPerfTracker(device)
        perf.start_step()
        first_update = 1 if args.check_answer_every else step // args.grad_acc_steps + 1
        for epoch in range(step // steps_per_epoch, args.epochs):
            indices = (dataset.indices(epoch) if regions is not None else
                       epoch_indices(len(dataset), epoch, dist_ctx.rank, dist_ctx.world_size, args.seed))
            if args.arm:
                indices = indices[:steps_per_epoch * per_rank_bs]
            skip = step - epoch * steps_per_epoch
            loader = DataLoader(
                dataset,
                batch_size=per_rank_bs,
                sampler=indices[skip * per_rank_bs:],
                collate_fn=collate,
                num_workers=args.num_workers,
                pin_memory=(device.type == "cuda"),
                persistent_workers=args.num_workers > 0,
            )
            for batch in loader:
                if regions is not None:
                    regions.prepare(batch, indices[step])
                batch = {k: v.to(device, non_blocking=True) if v is not None else None for k, v in batch.items()}
                if args.arm:
                    valid = (batch["question_mask"].any(dim=1)
                             & (batch["input_ids"] == raw.image_token_id).sum(1).eq(1)
                             & batch["labels"].ne(-100).any(dim=1))
                    if all_reduce_sum(valid.sum(dtype=torch.int32)).item() != args.batch_size:
                        raise ValueError("Every pilot example needs one image, a question and a valid answer")
                with amp_autocast(device):
                    out = model(**batch, use_cache=False)
                    ce = out.loss.float() / args.grad_acc_steps
                    div = out.diversity_loss.float() / args.grad_acc_steps
                kl = out.spatial_kl / args.grad_acc_steps if out.spatial_kl is not None else ce.new_zeros(())
                loss = ce + kl + args.diversity_loss_weight * div
                if regions is not None:
                    regions.count(acc, batch, indices[step], ce.detach(), kl.detach())
                if strict and (
                    all_reduce_sum(torch.isfinite(loss.detach()).int()).item() != dist_ctx.world_size
                ):
                    raise RuntimeError("Nonfinite engineering loss")
                scaler.scale(loss).backward()
                for k, v in (("loss", loss), ("ce_loss", ce), ("diversity_loss", div), ("spatial_kl", kl)):
                    acc[k] += v.detach()
                acc["text_length"] += batch["attention_mask"].sum(-1).float().mean() / args.grad_acc_steps
                acc["decoder_length"] += out.logits.shape[1] / args.grad_acc_steps
                del out
                step += 1

                if step % args.grad_acc_steps:
                    continue
                scaler.unscale_(optimizer)
                # A scaled overflow would silently skip optimizer.step() while
                # advancing the schedule and saving a nonexistent update.
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    trainable, args.max_grad_norm, error_if_nonfinite=bool(args.arm) or scaler.is_enabled()
                )
                verify_delta = args.dataset == "refcoco" and step // args.grad_acc_steps in (1, limit)
                # Keep only the audit snapshot on host. All live parameters,
                # activations and optimizer state stay on the selected device.
                before = [p.detach().to("cpu", copy=True) if nemotron else p.detach().clone()
                          for p in trainable] if verify_delta else []
                scaler.step(optimizer)
                scaler.update()
                lr_scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step = step // args.grad_acc_steps

                diagnostics = perf.end_step(opt_step - 1, args.batch_size * args.grad_acc_steps)
                if frozen is not None:
                    if frozen != _check_frozen(raw, optimizer):
                        raise RuntimeError("Frozen weights changed during alignment")
                    diagnostics["train/frozen_parameters_checked"] = len(frozen)
                if verify_delta:
                    change = torch.stack([(p.detach()-old.to(p.device)).float().norm()
                                          for p, old in zip(trainable, before, strict=True)]).norm()
                    del before
                    if all_reduce_sum((torch.isfinite(change) & (change > 0)).int()).item() != dist_ctx.world_size:
                        raise RuntimeError("RefCOCO optimizer produced no finite parameter change")
                    diagnostics["train/parameter_delta_l2"] = change.item()
                if args.arm:
                    periodic = args.check_answer_every and opt_step % args.check_answer_every == 0
                    if opt_step == first_update or periodic:
                        from textaware.pilot import check_answer_path
                        diagnostics.update(check_answer_path(raw, batch, dist_ctx))
                    reduced = all_reduce_sum(torch.stack(list(acc.values()))) / dist_ctx.world_size
                    for value, mean in zip(acc.values(), reduced.unbind()):
                        value.copy_(mean)
                if dist_ctx.is_main:
                    log = {f"train/{k}": v.item() for k, v in acc.items()}
                    log.update({
                        **diagnostics,
                        "train/step": opt_step,
                        "train/trainable_parameters": n_train,
                        "train/visual_length": raw.num_media_tokens,
                        "train/grad_norm": grad_norm.item(),
                        "train/lr": lr_scheduler.get_last_lr()[0],
                        **{f"train/{k}": v for k, v in raw.gate_values().items()},
                    })
                    if args.arm:
                        if device.type == "cuda":
                            log["train/peak_allocated_bytes"] = torch.accelerator.max_memory_allocated(device)
                        with metrics_path.open("a") as stream:
                            stream.write(json.dumps(log) + "\n")
                    if run is not None:
                        run.log(log)
                    print(f"epoch {epoch} step {opt_step} loss {log['train/loss']:.4f}", flush=True)
                    if opt_step % args.save_steps == 0 and opt_step != limit:
                        save_trainable(run_dir / f"checkpoint_{step}.pt", model, optimizer, lr_scheduler, step,
                                       scaler=scaler, grad_acc_steps=args.grad_acc_steps, schedule=pinned_schedule)
                for v in acc.values():
                    v.zero_()
                perf.start_step()
                # The schedule counts complete updates, even when accumulation
                # spans epochs. Do not consume an unsaved partial final window.
                if opt_step >= limit:
                    done = True
                    break
            if done:
                break

        perf.stop()
        def final_save():
            save_trainable(run_dir / f"checkpoint_{step}.pt", model, optimizer, lr_scheduler, step,
                           scaler=scaler, grad_acc_steps=args.grad_acc_steps, schedule=pinned_schedule)
            print(f"saved {run_dir / f'checkpoint_{step}.pt'}")

        if regions is not None:
            from textaware.region_protocol import coordinate_save
            coordinate_save(final_save, dist_ctx)
        elif dist_ctx.is_main:
            final_save()


if __name__ == "__main__":
    main()
