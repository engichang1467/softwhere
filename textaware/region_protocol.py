"""A/B test local QA supervision on the *development* caption recipe.

No fitted selector or optimizer from Stage 2 is reused. The global schedule
still has 2,000 steps. This experiment stops at 128. Both questions on each
localized image are presented together. Only LX uses donor selector text.
"""
from argparse import Namespace
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import torch

from device_utils import all_reduce_sum
from .mixed_regions import MixedRegions, _FIT
from .pilot import ARMS, digest
from .pilot_restore import pilot_spec
from .train import parse_args


TRIALS = {"LA": "A", "LC": "C", "LX": "C"}
BOUNDARIES = (1, 32, 64, 96, 128)
FIT = ("fit-color", "fit-relation")
MICROSTEPS = 128 * 64


def require(ok, error):
    if not ok:
        raise ValueError(error)


def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def initial_state(model):
    """Hash just the leaves that the optimizer is allowed to change."""
    h = hashlib.sha256()
    count = 0
    for name, p in sorted(model.named_parameters()):
        if p.requires_grad:
            count += p.numel()
            x = p.detach().cpu().contiguous()
            require(torch.isfinite(x).all(), "Nonfinite initial state")
            h.update(json.dumps([name, str(x.dtype), list(x.shape)]).encode())
            h.update(x.reshape(-1).view(torch.uint8).numpy().tobytes())
    require(count > 0, "Empty trainable state")
    return h.hexdigest()


def fit_rows(panels):
    rows = []
    for name, (n, pin) in zip(FIT, _FIT, strict=True):
        path = panels / (name + ".jsonl")
        require(path.is_file() and not path.is_symlink() and digest(path) == pin, "Fit source changed")
        part = [json.loads(l) for l in path.read_text().splitlines()]
        require(len(part) == n, "Fit pair count")
        rows.extend(part)
    return rows


def bind_orders(keys, ctx):
    keep = keys[:MICROSTEPS]
    require(len(keep) == MICROSTEPS and all(isinstance(k, tuple) == (i % 4 == 3)
            for i, k in enumerate(keep)), "Expected one localized batch per four")
    signature = bytes.fromhex(fingerprint(keep))
    shard = torch.zeros((4, 32), dtype=torch.int32)
    shard[ctx.rank] = torch.tensor(list(signature), dtype=torch.int32)
    hashes = all_reduce_sum(shard.to(ctx.device)).cpu()
    require(len({tuple(r) for r in hashes.tolist()}) == 4, "Repeated rank schedule")
    return hashlib.sha256(hashes.to(torch.uint8).numpy().tobytes()).hexdigest()


@dataclass
class RegionPlan:
    trial: str
    seed: int
    panels: Path
    root: Path

    def __post_init__(self):
        require(self.trial in TRIALS and self.seed in (42, 43), "Bad localized intervention")

    def validate_training(self, args):
        # LC and LX share arm C but differ in the source of the selector prompt.
        require(args.dataset == "llava-pretrain" and not args.engineering
                and args.trial == self.trial and args.arm == TRIALS[self.trial] and args.seed == self.seed,
                "Mismatched localized training protocol")
        # Source counters and the per-step lookup require one item per rank.
        require(args.batch_size == 4 and args.grad_acc_steps == 64 and args.fixed_padding,
                "Mismatched localized batch schedule")

    def mix(self, captions, ctx):
        require(ctx.world_size == 4, "Require one four-chip worker group")
        data = MixedRegions(captions, fit_rows(self.panels), self.root, seed=self.seed,
                            rank=ctx.rank, world_size=ctx.world_size, swap=self.trial == "LX")
        self.order = bind_orders(data.indices(0), ctx)
        return data

    def identity(self, model, ctx):
        values = dict(trial=self.trial, recipe="region-1in4-v1", order_sha256=self.order,
                      fit_sha256=fingerprint(_FIT), init_sha256=initial_state(model))
        check = torch.tensor(list(bytes.fromhex(fingerprint(values))), dtype=torch.int32, device=ctx.device)
        require(torch.equal(all_reduce_sum(check.clone()).cpu(), ctx.world_size * check.cpu()),
                "Rank initialization mismatch")
        return values

    def prepare(self, batch, key):
        if self.trial == "LA":
            for k in ("input_ids", "question_mask", "attention_mask"):
                del batch["selector_" + k]
        elif not isinstance(key, tuple) or self.trial == "LC":
            # The direct prompt and the prompt-only prefix must select
            # the exact same token sequence. No response is exposed.
            q = batch["question_mask"]
            sq = batch["selector_question_mask"]
            require(torch.equal(batch["input_ids"][q], batch["selector_input_ids"][sq]),
                    "Recipient selector changed")

    @staticmethod
    def counters(device):
        return {k: torch.zeros((), dtype=torch.float32, device=device)
                for k in ("caption_answer_tokens", "region_answer_tokens",
                          "caption_ce", "region_ce", "caption_kl", "region_kl")}

    @staticmethod
    def count(acc, batch, key, ce, kl):
        # 64 one-example microbatches on each rank. The outer loop averages
        # across ranks, so we compensate here for additive token counts.
        local = isinstance(key, tuple)
        prefix = "region_" if local else "caption_"
        acc[prefix + "answer_tokens"] += batch["labels"].ne(-100).sum() * 4
        weight = 4. if local else 4. / 3.
        acc[prefix + "ce"] += ce * weight
        acc[prefix + "kl"] += kl * weight


def configuration(opts, device="tpu"):
    """Construct the controlled pilot without modifying the shared caption directory."""
    require(opts.seed in (42, 43) and opts.trial in TRIALS and opts.stop in BOUNDARIES,
            "Outside preregistered development pilot")
    pilot = opts.pilot.resolve(strict=True)
    dest = opts.output.resolve()
    for src in (pilot, opts.captions, opts.panels, opts.root):
        root = Path(src).resolve()
        require(not dest.is_relative_to(root) and not root.is_relative_to(dest),
                "Runs and sources must be disjoint")
    teacher = digest(opts.lookwhere_checkpoint)
    arm = TRIALS[opts.trial]
    # Audit the historical control and the shared Stage 1 selector. Do not
    # load Stage 2 control weights or optimizer moments into the student.
    _, _, original, _, _ = pilot_spec(opts, opts.seed, arm, teacher)
    head = pilot / f"seed-{opts.seed}" / "selector.pt"
    require(digest(head) == original["selector_sha256"], "Wrong shared selector")
    base = parse_args([
        "--dataset", "llava-pretrain",
        "--device", device, "--llm", "qwen3", "--data-dir", str(opts.captions),
        "--cache-dir", str(opts.cache_dir), "--lookwhere-checkpoint", str(opts.lookwhere_checkpoint),
        "--output-dir", str(dest), "--batch-size", "4", "--grad-acc-steps", "64",
        "--distill-steps", "600", "--max-steps", "2000", "--fixed-padding", "--max-seq-len", "128",
        "--num-foveal-tokens", "4", "--topk-patches", "72", "--nms-min-dist", "2",
        "--lr", "0.0001", "--warmup-ratio", "0.03", "--weight-decay", "0", "--max-grad-norm", "1",
        "--diversity-loss-weight", "0", "--num-workers", "0", "--save-steps", "32",
        "--wandb-mode", "disabled", "--seed", str(opts.seed), "--arms", arm,
        "--check-answer-every", "32", "--stop-after-updates", str(opts.stop)])
    tag = opts.trial + str(opts.seed)
    values = dict(vars(base), arm=arm, selection_mode=ARMS[arm][0], connector_type="mlp",
                  selector_head=str(head), head_digest=original["selector_sha256"],
                  resume=tag, trial=opts.trial, wandb_id="offline-" + tag)
    return Namespace(**values)


def coordinate_save(save, ctx):
    """Keep all ranks alive through rank zero's final checkpoint publication."""
    failed = True
    try:
        if ctx.is_main:
            save()
        failed = False
    finally:
        status = torch.tensor([int(failed)], device=ctx.device, dtype=torch.int32)
        if all_reduce_sum(status).item() and not failed:
            raise RuntimeError("Rank zero failed to save its localized checkpoint")
