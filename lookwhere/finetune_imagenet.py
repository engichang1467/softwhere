import argparse
import math
from pathlib import Path

import timm
import torch
import wandb
from datasets import load_dataset
from torch.nn import CrossEntropyLoss
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

from data.data_loading import ImageNetDataset
from device_utils import (
    all_reduce_sum,
    amp_autocast,
    cleanup_distributed,
    cpu_state_dict,
    init_distributed,
    make_grad_scaler,
    maybe_compile,
    save_checkpoint_cpu,
    seed_all,
)
from modeling import LookWhereDownstream
from utils import adjust_learning_rate, get_learning_rates
from wandb_xprof import (
    StepPerfTracker,
    XProfCapture,
    init_wandb_run,
    is_wandb_active,
    log_checkpoint_artifact,
)


class DINOv2(torch.nn.Module):
    def __init__(self, num_classes: int, img_size: int):
        super().__init__()
        self.backbone = timm.create_model(
            "vit_base_patch14_reg4_dinov2.lvd142m",
            num_classes=0,
            patch_size=14,
            pretrained=True,
            img_size=img_size,
        )
        self.linear = torch.nn.Linear(self.backbone.embed_dim, num_classes)

    def forward(self, x):
        x = self.backbone.forward_features(x)
        return self.linear(x[:, 0, :])


def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune LookWhere or DINOv2 on ImageNet-1k (TorchTPU / CUDA / CPU)")
    parser.add_argument("--checkpoint", default="lookwhere_dinov2.pt")
    parser.add_argument("--baseline-dinov2", action="store_true",
                        help="train plain DINOv2 instead of LookWhereDownstream")
    parser.add_argument("--lr", type=float, default=1.0e-5)
    parser.add_argument("--k", type=int, default=128)
    parser.add_argument("--num-classes", type=int, default=1_000)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None,
                        help="optional backend/device override (default: softwhere_config.py)")
    parser.add_argument("--compile", action="store_true",
                        help="compile model with torch.compile (backend='tpu' on TPU)")
    parser.add_argument("--log-file", default=None)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--xprof", dest="xprof", action="store_true", default=None)
    parser.add_argument("--no-xprof", dest="xprof", action="store_false")
    parser.add_argument("--wandb-name", default=None)
    return parser.parse_args()


def train(dist_ctx, model, args, log_file):
    device = dist_ctx.device
    pin_memory = device.type == "cuda"

    train_dataset = ImageNetDataset(
        dataset=load_dataset("imagenet-1k", split="train"),
        do_augment="3aug",
        img_size=args.img_size,
    )
    train_sampler = (
        DistributedSampler(train_dataset, num_replicas=dist_ctx.world_size, rank=dist_ctx.rank, shuffle=True)
        if dist_ctx.enabled
        else None
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=train_sampler is None,
        sampler=train_sampler,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        drop_last=dist_ctx.enabled,
    )

    val_dataset = ImageNetDataset(
        dataset=load_dataset("imagenet-1k", split="validation"),
        do_augment=False,
        img_size=args.img_size,
    )
    val_sampler = (
        DistributedSampler(val_dataset, num_replicas=dist_ctx.world_size, rank=dist_ctx.rank, shuffle=False)
        if dist_ctx.enabled
        else None
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        sampler=val_sampler,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )

    total_steps = int(args.epochs * len(train_loader))
    warmup_steps = math.ceil(total_steps * 0.1)
    sched_config = {
        "max_lr": args.lr,
        "min_lr": 5.0e-6,
        "total_steps": total_steps,
        "warmup_steps": warmup_steps,
    }
    optimizer = torch.optim.AdamW(model.parameters(), weight_decay=0.01)
    scaler = make_grad_scaler(device)
    ce_loss = CrossEntropyLoss()
    step_counter = 0

    run_name = args.wandb_name or Path(log_file).stem
    cfg = {
        **vars(args),
        "checkpoint": Path(args.checkpoint).name if args.checkpoint else None,
        "world_size": dist_ctx.world_size,
        "distributed_backend": dist_ctx.backend,
        "total_steps": total_steps,
    }

    with init_wandb_run(
        name=run_name,
        job_type="imagenet-finetune",
        device=device,
        config=cfg,
        tags=["baseline-dinov2" if args.baseline_dinov2 else "lookwhere", f"k:{args.k}"],
        enabled=dist_ctx.is_main,
    ) as run:
        tracker = StepPerfTracker(device=device, warmup_steps=3, sync_every=max(1, args.log_every))
        xprof_enabled = False if not dist_ctx.is_main else args.xprof
        xprof_logged = False
        best_acc = 0.0

        with XProfCapture(
            device=device,
            run_name=run_name,
            total_steps=max(1, len(train_loader)),
            enabled=xprof_enabled,
            start_step=min(20, max(2, len(train_loader) // 10)),
            active_steps=10,
        ) as xprof:
            for epoch in range(args.epochs):
                if train_sampler is not None:
                    train_sampler.set_epoch(epoch)
                model.train()
                losses = []
                current_lr = args.lr
                iterator = tqdm(train_loader, disable=not dist_ctx.is_main)
                for batch_images, batch_labels in iterator:
                    tracker.start_step()
                    with xprof.step_context(step_counter if epoch == 0 else -1, label="finetune_step"):
                        batch_images = batch_images.to(device, non_blocking=pin_memory)
                        batch_labels = batch_labels.to(device, non_blocking=pin_memory)

                        with amp_autocast(device):
                            logits = model(batch_images)
                            loss = ce_loss(logits, batch_labels)

                        scaler.scale(loss).backward()

                        new_lr = adjust_learning_rate(step_counter, sched_config)
                        for param_group in optimizer.param_groups:
                            param_group["lr"] = new_lr

                        current_lr = list(get_learning_rates(optimizer=optimizer).values())[0]
                        scaler.unscale_(optimizer)
                        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        scaler.step(optimizer)
                        scaler.update()
                        optimizer.zero_grad(set_to_none=True)

                    is_log_step = args.log_every > 0 and step_counter % args.log_every == 0
                    step_perf = tracker.end_step(
                        step_counter, args.batch_size * dist_ctx.world_size, force_sync=is_log_step
                    )
                    loss_val = loss.detach().float().cpu().item()
                    losses.append(loss_val)

                    if dist_ctx.is_main and is_wandb_active(run) and is_log_step:
                        wandb.log({
                            "train/step": step_counter,
                            "train/loss": loss_val,
                            "train/lr": current_lr,
                            "train/grad_norm": float(grad_norm.detach().float().item()),
                            "train/epoch": epoch,
                            **step_perf,
                        })
                    step_counter += 1

                if epoch == 0 and dist_ctx.is_main and not xprof_logged:
                    xprof.log_to_wandb(run, perf_tracker=tracker, title=f"{run_name} (epoch 0)")
                    xprof_logged = True

                model.eval()
                correct = 0
                total = 0
                with torch.no_grad():
                    for batch_images, batch_labels in val_loader:
                        batch_images = batch_images.to(device, non_blocking=pin_memory)
                        batch_labels = batch_labels.to(device, non_blocking=pin_memory)

                        with amp_autocast(device):
                            logits = model(batch_images)

                        correct += int((logits.argmax(dim=-1) == batch_labels).sum().item())
                        total += int(batch_labels.size(0))

                # SPMD-safe reduction across all ranks when running distributed.
                stats = torch.tensor([correct, total], dtype=torch.float64, device=device)
                all_reduce_sum(stats)
                accuracy = float(stats[0].item() / max(1.0, stats[1].item()))
                mean_loss = float(torch.tensor(losses, dtype=torch.float64).mean().item()) if losses else 0.0

                if dist_ctx.is_main:
                    print(epoch, accuracy, mean_loss, current_lr)
                    with open(log_file, "a") as f:
                        print(
                            f"epoch={epoch}, val_acc={accuracy}, train_loss={mean_loss}, current_lr={current_lr}",
                            file=f,
                        )
                    if is_wandb_active(run):
                        best_acc = max(best_acc, accuracy)
                        wandb.log({
                            "train/step": step_counter,
                            "eval/epoch": epoch,
                            "eval/val_top1": accuracy,
                            "eval/train_epoch_loss": mean_loss,
                            "eval/lr": current_lr,
                        })
                        run.summary["eval/best_val_top1"] = best_acc
                        run.summary["eval/last_val_top1"] = accuracy

        if dist_ctx.is_main:
            ckpt_out = log_file.replace(".txt", ".pt")
            save_checkpoint_cpu(cpu_state_dict(model), ckpt_out)
            log_checkpoint_artifact(
                run,
                ckpt_out,
                artifact_prefix="imagenet-finetune",
                metadata={"epochs": args.epochs, "best_val_top1": best_acc, "k": args.k},
            )


def main():
    args = parse_args()
    dist_ctx = init_distributed(args.device)
    try:
        seed_all(args.seed + dist_ctx.rank, dist_ctx.device)
        is_lookwhere = not args.baseline_dinov2
        if is_lookwhere:
            model = LookWhereDownstream(
                pretrained_params_path=args.checkpoint,
                high_res_size=args.img_size,
                num_classes=args.num_classes,
                k=args.k,
                is_cls=True,
                device=dist_ctx.device,
            )
            default_log = f"is_LW={is_lookwhere}_K={args.k}_LR={args.lr}_E={args.epochs}.txt"
        else:
            model = DINOv2(args.num_classes, args.img_size).to(dist_ctx.device)
            default_log = f"is_LW={is_lookwhere}_LR={args.lr}_E={args.epochs}.txt"

        if dist_ctx.enabled:
            if dist_ctx.device.type == "cuda":
                model = DDP(model, device_ids=[dist_ctx.local_rank])
            else:
                model = DDP(model)

        model = maybe_compile(model, dist_ctx.device, enable=args.compile)
        log_file = args.log_file or default_log
        train(dist_ctx, model, args, log_file)
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
