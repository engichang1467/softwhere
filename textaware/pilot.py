"""Shared image-only spatial distillation and paired sparse TextAware training."""

import gc
import hashlib
import json
import uuid
from argparse import Namespace
from pathlib import Path

import torch
from datasets import Dataset as HFDataset
from PIL import Image
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset

from textaware.train import (
    build_lr_scheduler, build_model_config, check_pilot_update, epoch_indices, run_alignment, trim_metrics,
)
from textaware.vision import spatial_scores, student_head
from device_utils import all_reduce_sum, load_state_dict_cpu, save_checkpoint_cpu, seed_all
from modeling import Selector
from softwhere_experiment_utils import DEFAULT_HIGH_RES, image_transform
from wandb_xprof import StepPerfTracker, init_wandb_run, private_wandb_session


ARMS = {
    "A": ("image_only", "mlp"),
    "C": ("question_aware", "mlp"),
    "X": ("question_aware", "mlp"),
    "B": ("image_only", "gated"),
    "D": ("question_aware", "gated"),
}


class Images(Dataset):
    def __init__(self, manifest):
        self.root = manifest.parent
        self.rows = HFDataset.from_json(str(manifest)).select_columns(["image"])
        self.transform = image_transform()

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        with Image.open(self.root / self.rows[index]["image"]) as image:
            return self.transform(image.convert("RGB"))


class SpatialDistiller(nn.Module):
    def __init__(self, config):
        super().__init__()
        params = load_state_dict_cpu(config.lookwhere_checkpoint)["selector"]
        self.teacher = Selector(params, "dinov2", DEFAULT_HIGH_RES, torch.device("cpu"))
        self.teacher.requires_grad_(False).eval()
        self.head = student_head(config, self.teacher)

    def forward(self, images):
        with torch.autocast(images.device.type, enabled=False):
            with torch.no_grad():
                target = self.teacher(images.float(), fp32_resize=True)
            return spatial_scores(self.head, target["patch_tokens"], target["selector_map"],
                                  self.teacher.target_grid_size)[2]


def digest(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def barrier(ctx):
    if ctx.enabled:
        torch.distributed.barrier()


def atomic_save(value, path):
    temp = path.with_suffix(".tmp")
    save_checkpoint_cpu(value, temp)
    temp.replace(path)


def distill(args, ctx, dataset, folder, protocol, study_id):
    """Resume only at optimizer boundaries. Publish a plain head after the final update."""
    from textaware.train import _d3
    if _d3(args, ctx):
        from tools.d3_reader import guard
        guard(args,ctx)
    seed_all(args.seed, ctx.device)
    raw = SpatialDistiller(build_model_config(args)).to(ctx.device)
    model = DDP(raw, device_ids=[ctx.local_rank] if ctx.device.type == "cuda" else None) if ctx.enabled else raw
    optimizer = torch.optim.AdamW(raw.head.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = build_lr_scheduler(optimizer, args.distill_steps, args.warmup_ratio, args.lr)
    checkpoint = folder / "distill.pt"
    step = 0
    if checkpoint.exists():
        state = load_state_dict_cpu(checkpoint)
        if state["protocol"] != protocol:
            raise ValueError("Incompatible distillation checkpoint")
        check_pilot_update(state["optimizer"], state["scheduler"], state["step"])
        if _d3(args, ctx):
            from tools.d3_reader import validate_restart
            validate_restart(state, alignment=False, live_head=raw.head)
        raw.head.load_state_dict(state["head"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        step = state["step"]
        if step > args.distill_steps:
            raise ValueError("Invalid distillation optimizer boundary")

    limit = min(args.distill_steps, args.distill_stop_after_updates or args.distill_steps)
    metrics = folder / "distill.jsonl"
    if ctx.is_main:
        trim_metrics(metrics, step)

    per_rank = args.batch_size // ctx.world_size
    batches = len(dataset) // args.batch_size
    running = torch.zeros((), device=ctx.device)
    micro = step * args.grad_acc_steps
    with private_wandb_session(), init_wandb_run(
        name=folder.name + "-distill", device=ctx.device, job_type="textaware-distill",
        project=args.wandb_project, mode=args.wandb_mode, enabled=ctx.is_main and args.wandb_mode != "disabled",
        config=protocol, run_id=f"{study_id}-distill", resume="allow",
    ) as run:
        perf = StepPerfTracker(ctx.device)
        perf.start_step()
        while step < limit:
            epoch, skip = divmod(micro, batches)
            order = epoch_indices(len(dataset), epoch, ctx.rank, ctx.world_size, args.seed)
            loader = DataLoader(dataset, sampler=order[skip * per_rank:batches * per_rank],
                                batch_size=per_rank, num_workers=args.num_workers,
                                pin_memory=ctx.device.type == "cuda")
            for images in loader:
                loss = model(images.to(ctx.device)) / args.grad_acc_steps
                loss.backward()
                running += loss.detach()
                micro += 1
                if micro % args.grad_acc_steps:
                    continue
                torch.nn.utils.clip_grad_norm_(raw.head.parameters(), args.max_grad_norm, error_if_nonfinite=True)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                metric = all_reduce_sum(running) / ctx.world_size
                timing = perf.end_step(step - 1, args.batch_size * args.grad_acc_steps)
                if ctx.is_main:
                    log = {"train/step": step, "train/spatial_kl": metric.item(), **timing}
                    with metrics.open("a") as stream:
                        stream.write(json.dumps(log) + "\n")
                    print(f"distill step {step} spatial KL {log['train/spatial_kl']:.6f}", flush=True)
                    if run is not None:
                        run.log(log)
                    if step % args.save_steps == 0 or step == limit:
                        saved = {"protocol": protocol, "step": step, "head": raw.head.state_dict(),
                                 "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict()}
                        if _d3(args, ctx):
                            saved["head_order"] = [name for name, _ in raw.head.named_parameters()]
                        atomic_save(saved, checkpoint)
                running.zero_()
                perf.start_step()
                if step == limit:
                    break
        perf.stop()
    complete = step == args.distill_steps
    if ctx.is_main and complete:
        atomic_save(raw.head.state_dict(), folder / "selector.pt")
    barrier(ctx)
    return complete


def run_pilot(args, ctx):
    """One immutable protocol per output directory and training seed."""
    from textaware.train import _d3
    d3 = _d3(args, ctx)
    if d3:
        from tools.d3_reader import guard, preflight, validate_preparation
        validate_preparation(args, ctx)
        guard(args,ctx)
        preflight(args, ctx)
    if args.dataset == "refcoco":
        from textaware.refcoco import Images as RefImages
        manifest = Path(args.data_dir) / "audit.json"
        dataset = RefImages(args.data_dir, "engineering" if args.engineering else "fit")
    else:
        manifest = Path(args.data_dir) / "blip_laion_cc_sbu_558k.json"
        dataset = Images(manifest)
    if len(dataset) < args.batch_size or args.batch_size % ctx.world_size:
        raise ValueError("Need a full global microbatch divisible by the world size")
    folder = Path(args.output_dir) / f"seed-{args.seed}"
    config = build_model_config(args)
    from textaware.config import NEMOTRON, NEMOTRON_DTYPE, QWEN4B, decoder_identity
    if args.llm == NEMOTRON:
        from device_utils import get_amp_dtype
        if (ctx.world_size != 1 or get_amp_dtype(ctx.device) != NEMOTRON_DTYPE
                or NEMOTRON_DTYPE == torch.bfloat16 and ctx.device.type != "cuda"):
            raise ValueError("Nemotron smoke requires one BF16 CUDA process")
    if args.llm in (QWEN4B, NEMOTRON) and not d3:
        if args.stop_after_updates is None and not (
                (folder / "selector.pt").is_file() and (folder / "distill.pt").is_file()
                and all((folder / f"seed-{args.seed}-{arm}" / "checkpoint_1.pt").is_file() for arm in ARMS)):
            raise ValueError("Run all engineering arms with --stop-after-updates 1 before resuming")
    protocol = {
        **decoder_identity(config),
        "manifest": digest(manifest), "teacher": digest(Path(args.lookwhere_checkpoint)),
        "examples": len(dataset), "world_size": ctx.world_size,
        "effective_batch": args.batch_size * args.grad_acc_steps,
        "device_type": ctx.device.type, "llm_revision": config.llm_revision,
        **{name: getattr(args, name) for name in (
            "seed", "batch_size", "grad_acc_steps", "distill_steps", "max_steps",
            "lr", "warmup_ratio", "max_grad_norm", "weight_decay", "max_seq_len",
            "cross_attn_every_n_layers", "xattn_heads", "xattn_head_dim",
        )},
        "sites": config.softwhere_topk_patches, "maps": config.num_foveal_tokens,
        "variant": config.softwhere_variant, "aggregation": config.softwhere_agg,
        "distance": config.softwhere_nms_min_dist,
    }
    if args.dataset == "refcoco":
        protocol.update(dataset=args.dataset, engineering=args.engineering)
    if d3:
        protocol.update(d3_approval=args.d3_approval, fit_digest=args.fit_digest)
    record = folder / "protocol.json"
    head = folder / "selector.pt"
    if ctx.is_main:
        folder.mkdir(parents=True, exist_ok=True)
        if not record.exists():
            temp = record.with_suffix(".json.tmp")
            temp.write_text(json.dumps({"study_id": uuid.uuid4().hex, **protocol}, indent=2))
            temp.replace(record)
    barrier(ctx)
    stored = json.loads(record.read_text())
    study_id = stored.pop("study_id")
    if stored != protocol:
        raise ValueError("Pilot protocol changed. Use a separate output directory.")
    if not head.exists():
        if not distill(args, ctx, dataset, folder, protocol, study_id):
            return
    if not (folder / "distill.pt").exists():
        raise ValueError("Missing shared distillation checkpoint")
    saved = load_state_dict_cpu(folder / "distill.pt")
    if d3:
        from tools.d3_reader import validate_restart
        validate_restart(saved,alignment=False)
    weights = load_state_dict_cpu(head)
    check_pilot_update(saved["optimizer"], saved["scheduler"], saved["step"])
    if (saved["protocol"] != protocol or saved["step"] != args.distill_steps
            or saved["head"].keys() != weights.keys()
            or any(t.dtype != weights[k].dtype or not torch.equal(t, weights[k])
                   for k, t in saved["head"].items())):
        raise ValueError("Selector does not match completed distillation")
    head_digest = digest(head)
    # Canonical execution order for the requested subset, counterbalanced by seed.
    for arm in (ARMS if args.seed == 42 else reversed(ARMS)):
        if arm not in args.arms:
            continue
        mode, connector = ARMS[arm]
        settings = vars(args).copy()
        settings.update(arm=arm, selection_mode=mode, connector_type=connector, selector_head=str(head),
                        head_digest=head_digest, output_dir=str(folder), resume=f"{folder.name}-{arm}",
                        wandb_id=f"{study_id}-{arm}")
        run_alignment(Namespace(**settings), ctx)
        barrier(ctx)
        gc.collect()


def check_answer_path(model, batch, ctx):
    """After an optimizer update, isolate answer gradients from spatial supervision."""
    from device_utils import amp_autocast

    model.eval()
    try:
        with amp_autocast(ctx.device):
            result = model(**batch, use_cache=False)
        targets = list(model.resampler.head.parameters())
        n_head = len(targets)
        question = model.resampler.question_projection
        if question is not None:
            targets.extend(question.parameters())
        grads = torch.autograd.grad(result.loss, targets)
        norms = torch.stack([grad.float().norm() for grad in grads])
        head_norm = norms[:n_head].norm()
        passed = torch.isfinite(norms).all() & (head_norm > 0)
        metrics = {"probe/answer_head_grad": head_norm.item()}
        if model.xattn_blocks:
            gate = torch.stack([block.attn_gate.detach().abs().max() for block in model.xattn_blocks]).max()
            passed &= gate > 0
            metrics["probe/attention_gate"] = gate.item()
        if question is not None:
            passed &= norms[-1] > 0
            metrics["probe/answer_question_grad"] = norms[-1].item()
        else:
            with torch.no_grad(), amp_autocast(ctx.device):
                ids = batch["input_ids"]
                vocab = model.get_input_embeddings().num_embeddings
                replacement = (ids + 1) % vocab
                replacement = torch.where(replacement == model.image_token_id, (ids + 2) % vocab, replacement)
                changed = torch.where(batch["question_mask"], replacement, ids)
                passed &= (changed != ids).any(dim=1).all()
                # Release the answer logits before the second full-vocabulary forward.
                sites = result.patch_indices
                del result
                other = model(**{**batch, "input_ids": changed}, use_cache=False)
                passed &= (sites == other.patch_indices).all()
        if all_reduce_sum(passed.int()).item() != ctx.world_size:
            raise RuntimeError("Controlled answer gradient, gate or image-only invariance check failed")
        return metrics
    finally:
        model.train()
