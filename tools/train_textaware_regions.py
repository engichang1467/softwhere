"""Run only the localized-arm pilot, with a distinct checkpoint namespace."""
import argparse
import os
from pathlib import Path

import textaware  # noqa: F401
from device_utils import cleanup_distributed, init_distributed
from textaware.region_protocol import RegionPlan, configuration, BOUNDARIES, TRIALS, require
from textaware.train import run_alignment
from tools.replay_textaware import _consensus


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("pilot", "panels", "root", "captions", "cache-dir", "output", "lookwhere-checkpoint"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--seed", type=int, required=True, choices=(42, 43))
    p.add_argument("--trial", choices=tuple(TRIALS), required=True)
    p.add_argument("--stop", type=int, choices=BOUNDARIES, required=True)
    return p


def main():
    opts = parser().parse_args()
    os.environ.update(HF_HUB_OFFLINE="1", WANDB_MODE="disabled")
    args = configuration(opts)
    plan = RegionPlan(opts.trial, opts.seed, opts.panels, opts.root)
    ctx = init_distributed("tpu")
    try:
        require(ctx.enabled and ctx.world_size == 4 and ctx.device.type == "tpu", "Expected four TPU chips")
        _consensus(vars(args), ctx)
        run_alignment(args, ctx, regions=plan)
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
