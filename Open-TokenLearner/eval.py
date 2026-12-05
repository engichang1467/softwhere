"""Evaluation entry point: top-1 accuracy on the val split.

Usage:
    python eval.py --config configs/vit_b16_imagenet.yaml --checkpoint runs/b16/last.pt
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch
import wandb

from tokenlearner.device import resolve_device
from tokenlearner.xprof_wandb import make_wandb_settings, resolve_wandb_mode
from train import build_loaders, build_model, evaluate, load_config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--run-name", default=None, help="wandb run name (defaults to checkpoint stem)")
    parser.add_argument("--device", default=None, help="optional backend/device override (default: softwhere_config.py)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = resolve_device(args.device)

    model = build_model(cfg).to(device)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])

    _, val_loader = build_loaders(cfg, device=device)

    w = cfg.get("wandb", {}) or {}
    run_name = args.run_name or f"eval-{Path(args.checkpoint).stem}"
    mode = resolve_wandb_mode(os.environ.get("WANDB_MODE") or w.get("mode"))
    with wandb.init(
        project=os.environ.get("WANDB_PROJECT") or w.get("project", "opentokenlearner"),
        entity=os.environ.get("WANDB_ENTITY") or w.get("entity"),
        group=os.environ.get("WANDB_GROUP") or w.get("group"),
        name=run_name,
        tags=(w.get("tags") or []) + ["eval"],
        mode=mode,
        config={**cfg, "eval_checkpoint": args.checkpoint, "train_run_id": ckpt.get("wandb_run_id")},
        job_type="eval",
        settings=make_wandb_settings() if mode != "disabled" else None,
    ) as run:
        acc = evaluate(
            model,
            val_loader,
            device,
            mixed_precision=bool(cfg.get("train", {}).get("mixed_precision", False)),
        )
        print(f"val_top1 {acc:.4f}")
        wandb.log({"val/top1": acc})
        run.summary["val/top1"] = acc


if __name__ == "__main__":
    main()
