"""Single-host four-chip ImageNet training, recovery and disposable diagnostics."""

import argparse
from contextlib import contextmanager
import gc
import hashlib
import json
import math
import shutil
from pathlib import Path
import sys
import time

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from lookwhere.device_utils import (all_reduce_sum, cleanup_distributed, get_amp_dtype,
                                    init_distributed, seed_all, synchronize)
from lookwhere.imagenet_data import ImageNetDataset, validation_overlap
from lookwhere.imagenet_eval import evaluate
from lookwhere.imagenet_objective import DINO_SHA256, build_model, make_optimizers, schedule, update
from lookwhere.imagenet_recovery import restore, save
from lookwhere.imagenet_telemetry import Tracker
from tools.imagenet_schedule import workload
from tools.stage_imagenet import REVISION

PLAN = workload()
STEPS = PLAN["per_epoch"]["updates"]
WARM = PLAN["warm"]["updates"]
END = PLAN["total"]["updates"]
STARTS = [0] + [WARM + stage["start_update"] for stage in PLAN["rl"]["stages"]]
H5 = "h5-b128"
GATE = 1920
SEED = 42
SOURCE = "eb8ea48b8106fbf3c853af4ae18f85c0b936f21d4caf717b207b684d3d61029c"


class Padded(Dataset):
    def __init__(self, source, bf16=False):
        self.source = source
        self.bf16 = bf16

    def __getitem__(self, row):
        # The copied row is never scored. Every rank still sends a full tensor.
        image, label, number = self.source[max(0, row)]
        return (image.bfloat16() if self.bf16 else image), label, number, row >= 0

    def __len__(self):
        return len(self.source)


class Batches:
    """Slice the global order only after padding. Restart directly at the next update."""

    def __init__(self, source, ctx, batch, shuffle):
        self.source, self.ctx, self.batch, self.shuffle = source, ctx, batch, shuffle
        self.width = ctx.world_size * batch
        self.start = 0

    def __len__(self):
        return math.ceil(len(self.source) / self.width) - self.start

    def __iter__(self):
        n = len(self.source)
        if not 0 <= self.start < math.ceil(n / self.width):
            raise ValueError("Invalid first update")
        order = torch.full((math.ceil(n / self.width) * self.width,), -1, dtype=torch.long)
        if self.shuffle:
            rng = torch.Generator(device="cpu").manual_seed(SEED + self.source.epoch)
            torch.randperm(n, generator=rng, out=order[:n])
        else:
            torch.arange(n, out=order[:n])
        rows = order.view(-1, self.ctx.world_size, self.batch)[self.start:, self.ctx.rank]
        for batch in rows:
            yield batch.tolist()


def make_loader(root, split, ctx, workers, *, h5=False):
    source = ImageNetDataset(root, split, seed=SEED)
    train = split == "train"
    sampler = Batches(source, ctx, (32 if h5 else 16) if train else 8, train)
    kwargs = dict(multiprocessing_context="spawn", persistent_workers=True, prefetch_factor=2) if workers else {}
    return DataLoader(Padded(source, bf16=train and h5), batch_sampler=sampler, num_workers=workers,
                      generator=torch.Generator().manual_seed(SEED), **kwargs)


def config(root, mode, *, h5=False):
    manifest = json.loads((root / "manifest.json").read_bytes())
    if (manifest["revision"] != REVISION or manifest["source_sha256"] != SOURCE
            or manifest["splits"]["train"]["sha256"] !=
            "fed3dbff016200c4d6a9a1f76469dfc90ea44322b8bb12136f9902a61738a245"
            or manifest["splits"]["val"]["sha256"] !=
            "d17756897a44bca8034bd6ddac3e03243698cfd5a187841683206a979bb3582e"):
        raise ValueError("Expected the verified ILSVRC snapshot")
    files = [ROOT / "lookwhere" / name for name in (
        "imagenet_train.py", "imagenet_data.py", "imagenet_objective.py", "imagenet_eval.py",
        "imagenet_recovery.py", "lookthere_model.py", "lookthere_grpo.py", "data/augment.py",
        "device_utils.py")]
    files.extend(ROOT / name for name in ("uv.lock", "tools/imagenet_schedule.py", "tools/pack_imagenet.py"))
    if h5:
        files.extend(ROOT / "lookwhere" / name for name in (
            "imagenet_perf.py", "imagenet_perf_log.py", "imagenet_probe42.py",
            "imagenet_partitions.py", "imagenet_telemetry.py"))
    code = hashlib.sha256(b"".join(hashlib.sha256(f.read_bytes()).digest() for f in files)).hexdigest()
    cfg = dict(mode=mode, device="tpu", world_size=4, seed=SEED, batch_per_rank=16, eval_per_rank=8,
                optimizer="AdamW", warmup_epochs=15, grpo_epochs=20, group_size=8,
                train_images=PLAN["train_images"], val_images=PLAN["val_images"],
                resolution=518, input_dtype="fp32", autocast="bf16", grids=[6, 18, 37],
                lambda_sparse=0.2, target_keep=0.1, lr_selector=2e-5, lr_extractor=5e-5,
                source_sha256=SOURCE, weights_sha256=DINO_SHA256, code_sha256=code,
                train_digest=manifest["splits"]["train"]["sha256"],
                val_digest=manifest["splits"]["val"]["sha256"])
    if h5:
        cfg.update(recipe=H5, batch_per_rank=32, global_batch=128, input_dtype="bf16",
                   lr_extractor=1e-4, dense_weight_decay=.01, grpo_weight_decay=.02,
                   checkpoint_interval=1000, early_probe_update=GATE, metric_flush=32,
                   device_pack=True)
    return cfg


def _batch_stats(model, opts, batch, ctx, step, h5):
    images, labels, _, valid = batch
    return update(model, opts, images.to(ctx.device).float(), labels.to(ctx.device),
                  valid.to(ctx.device), ctx, step, SEED, h5=h5)


class Window:
    """Delay the metric readback only. No step, phase or save can lose a row."""

    def __init__(self, every):
        self.every = every
        self.names = None
        self.pending = []
        self.sums = {}

    def add(self, stats):
        names = sorted(stats)
        if self.names and names != self.names:
            raise ValueError("Metrics changed within a training window")
        self.names = names
        self.pending.append(torch.stack([stats[k].float().reshape(()) for k in names]))
        if len(self.pending) == self.every:
            self.flush()

    def flush(self):
        if self.pending:
            totals = all_reduce_sum(torch.stack(self.pending)).cpu()
            if not torch.isfinite(totals).all():
                raise FloatingPointError("Nonfinite training statistics")
            for row in totals.tolist():
                for k, v in zip(self.names, row, strict=True):
                    self.sums[k] = self.sums.get(k, 0.0) + v
            self.pending.clear()
        return self.sums


def run_batch(model, opts, batch, ctx, step, *, h5=False):
    window = Window(1)
    window.add(_batch_stats(model, opts, batch, ctx, step, h5))
    return window.flush()


def phase(step, *, h5=False):
    grid = schedule(step, h5=h5)["grid"]
    return f"grpo{grid}" if grid else "dense"


def _starts(plan):
    return [0] + [plan["warm"]["updates"] + stage["start_update"] for stage in plan["rl"]["stages"]]


def print_main(ctx, message):
    if ctx.is_main:
        print(message, flush=True)


def diagnostics(mode, model, opts, train, val, ctx, tracker, out, cfg):
    """Start diagnostics with scratch optimizer state and never reuse it in the fit."""
    h5 = cfg.get("recipe") == H5
    plan = workload(cfg["batch_per_rank"])
    starts, steps = _starts(plan), plan["per_epoch"]["updates"]
    if mode == "smoke":
        # One full dense batch, four actual epoch tails and both evaluation paths.
        todo = [0, steps - 1, *[(step // steps + 1) * steps - 1 for step in starts[1:]]]
        for step in todo:
            train.batch_sampler.source.set_epoch(step // steps)
            train.batch_sampler.start = step % steps
            batch = collectively(ctx, lambda: _next_batch(iter(train), ctx, plan, step))
            stats = run_batch(model, opts, batch, ctx, step, h5=h5)
            peaks = _headroom(ctx) if h5 else {}
            print_main(ctx, dict(smoke=phase(step, h5=h5), step=step, **stats, **peaks))
            if h5 and peaks["memory/headroom_pct"] < 10:
                raise RuntimeError("Smoke HBM safety margin below 10 percent")
            if step in (0, todo[-1]):
                val.batch_sampler.start = 0 if step == 0 else math.ceil(len(val.dataset) / 32) - 1
                print_main(ctx, evaluate(model, val, ctx, dense=(step == 0), smoke=True))
        save(out, model, opts, step + 1, cfg, ctx)
        if restore(out, model, opts, cfg, ctx) != step + 1:
            raise RuntimeError("Smoke checkpoint did not restore")
    else:
        for start in starts:
            label = phase(start, h5=h5)
            print_main(ctx, f"Disposable XProf {label}")
            iterator = iter(train)
            tracker.profile(label, lambda i: run_batch(model, opts, next(iterator), ctx, start + i, h5=h5))
            dist.barrier()


def validation(model, val, ctx, completed, tracker, overlap, warm=WARM):
    metric = evaluate(model, val, ctx, dense=completed <= warm, seed=SEED, overlap=overlap)
    print_main(ctx, dict(validation_at=completed, **metric))
    _log(tracker, ctx, completed, {"val/" + k: v for k, v in metric.items()})


def collectively(ctx, fn):
    """Surface host read or setup errors to all peers before accelerator work."""
    try:
        result = fn()
    except Exception as exc:
        failure = exc
    else:
        failure = None
    status = torch.tensor([int(failure is not None)], dtype=torch.float32, device=ctx.device)
    if all_reduce_sum(status).cpu().item():
        raise RuntimeError("ImageNet host operation failed on at least one rank") from failure
    return result


def _log(tracker, ctx, step, metrics):
    # An upload or journal error on the owner must stop every rank.
    collectively(ctx, lambda: tracker.log(step, metrics))


def _next_batch(iterator, ctx, plan, step):
    batch = next(iterator)
    _, labels, _, mask = batch
    width = plan["batch_per_rank"]
    tail = (step + 1) % plan["per_epoch"]["updates"] == 0
    valid = plan["per_epoch"]["last_batch_valid"] if tail else plan["global_batch"]
    expected = torch.arange(width, device="cpu") + ctx.rank * width < valid
    if (mask.dtype != torch.bool or not torch.equal(mask, expected)
            or ((labels[mask] < 0) | (labels[mask] >= 1000)).any()):
        raise ValueError(f"Invalid scheduled mask or labels at {step}")
    return batch


def _checkpoint_due(completed, plan, h5):
    return (completed % plan["per_epoch"]["updates"] == 0 or completed in _starts(plan)
            or (completed in (50, GATE) or completed % 1000 == 0 if h5
                else completed == 100 or completed % 2000 == 0))


def _headroom(ctx, elapsed=None):
    from lookwhere.imagenet_perf_log import _ranks
    readings = _ranks(ctx, elapsed or 0.0)
    peaks, limits = readings["peak_gib"], readings["capacity_gib"]
    if (len(peaks) != 4 or len(limits) != 4
            or not all(x and math.isfinite(x) and x > 0 for x in peaks + limits)):
        raise RuntimeError("Missing HBM evidence on at least one rank")
    free = min(100 * (1 - p / cap) for p, cap in zip(peaks, limits, strict=True))
    metrics = {"memory/headroom_pct": free,
            **{f"memory/peak_gib_{rank}": peak for rank, peak in enumerate(peaks)}}
    if elapsed is not None:
        times = readings["rank_step_seconds"]
        if len(times) != 4 or not all(math.isfinite(t) and t > 0 for t in times):
            raise RuntimeError("Invalid time on at least one rank")
        metrics["timing/window_seconds"] = max(times)
    return metrics


def _safety(metrics):
    if not (all(math.isfinite(v) for v in metrics.values()) and metrics["images"] == 5000
            and metrics["fp32_top1_pct"] > 1 and metrics["fp32_ce"] < 6.80
            and metrics["top1_low_pp"] >= -.50):
        raise RuntimeError("H5 training-only stability check failed")


def _gate(model, root, tracker, ctx):
    from lookwhere.imagenet_probe42 import probe
    stats = probe(model, root, ctx)
    _log(tracker, ctx, GATE, {"probe/" + k: v for k, v in stats.items()})
    print_main(ctx, dict(probe_at=GATE, **stats))
    _safety(stats)


def _capacity(path):
    if shutil.disk_usage(path).free < 10 * 2**30:
        raise RuntimeError("Less than 10 GiB free on the study volume")


def _verify_history(out, completed, ctx):
    if not ctx.is_main:
        return
    from lookwhere.imagenet_telemetry import _read_history
    path, journal = out / "telemetry.json", out / "history.ndjson"
    if any(p.is_symlink() or not p.is_file() for p in (path, journal)):
        raise RuntimeError("Missing private training telemetry for recovery")
    record = json.loads(path.read_bytes())
    if (record.get("recipe") != H5 or not record.get("run_id")
            or record.get("wandb_mode") != "online" or not record.get("wandb_url")):
        raise RuntimeError("Missing online H5 run identity")
    history = _read_history(journal, workload(32))
    if "train/window_images" not in history.get(completed, {}):
        raise RuntimeError("Training history does not cover the restored checkpoint")
    # restore() has already verified the slot, optimizer and protocol on all ranks.
    return "checkpoint/seconds" not in history[completed]


def train_fit(model, opts, train, val, ctx, tracker, out, cfg):
    h5 = cfg.get("recipe") == H5
    plan = workload(cfg["batch_per_rank"])
    steps, warm, end = (plan[k]["updates"] for k in ("per_epoch", "warm", "total"))
    overlap = collectively(ctx, lambda: validation_overlap(val.batch_sampler.source.root))
    if int(overlap.sum()) != 799:
        raise ValueError("Expected the verified 799 overlapping validation images")
    completed = restore(out, model, opts, cfg, ctx)
    starting = {"train/starting_update": completed}
    if h5 and completed and collectively(ctx, lambda: _verify_history(out, completed, ctx)):
        # A committed pointer can outlive the timing append. Never invent a duration.
        starting["checkpoint/restored_without_timing"] = 1
    print_main(ctx, f"Starting at {completed}/{end} updates")
    _log(tracker, ctx, completed, starting)
    if completed == 0:
        validation(model, val, ctx, 0, tracker, overlap, warm)
    if h5 and completed == GATE:
        _gate(model, train.batch_sampler.source.root, tracker, ctx)
    if completed in (warm, end):
        _log(tracker, ctx, completed, {"checkpoint/milestone": True})
    while completed < end:
        epoch, start = divmod(completed, steps)
        train.batch_sampler.source.set_epoch(epoch)
        train.batch_sampler.start = start
        dist.barrier()
        epoch_start = window = time.monotonic()
        count, sums = 0, Window(32 if h5 else 1)
        iterator = collectively(ctx, lambda: iter(train))
        for _ in range(start, steps):
            batch = collectively(ctx, lambda: _next_batch(iterator, ctx, plan, completed))
            sums.add(_batch_stats(model, opts, batch, ctx, completed, h5))
            completed += 1
            epoch_end = completed % steps == 0
            count += plan["per_epoch"]["last_batch_valid"] if epoch_end else plan["global_batch"]
            checkpoint = _checkpoint_due(completed, plan, h5)
            if checkpoint or completed % 100 == 0 or completed in (1, 10):
                totals = sums.flush()
                elapsed = time.monotonic() - window
                settings = schedule(completed - 1, h5=h5)
                metrics = dict(settings, **{k: v / count for k, v in totals.items()},
                               phase=phase(completed - 1, h5=h5), epoch=epoch + 1,
                               images_per_second=count / elapsed, window_images=count)
                readings = _headroom(ctx, elapsed) if h5 else {}
                if h5:
                    metrics["images_per_second"] = count / readings["timing/window_seconds"]
                _log(tracker, ctx, completed, {**{"train/" + k: v for k, v in metrics.items()}, **readings})
                print_main(ctx, dict(completed=completed, **metrics, **readings))
                if h5 and readings["memory/headroom_pct"] < 10:
                    raise RuntimeError("H5 peak HBM safety margin below 10 percent")
                if epoch_end:
                    key = "partial_epoch_seconds" if start else "epoch_seconds"
                    _log(tracker, ctx, completed, {"timing/" + key: time.monotonic() - epoch_start})
                    validation(model, val, ctx, completed, tracker, overlap, warm)
                if checkpoint:
                    if h5:
                        collectively(ctx, lambda: _capacity(out))
                    t = time.monotonic()
                    save(out, model, opts, completed, cfg, ctx)
                    receipt = {"checkpoint/seconds": time.monotonic() - t}
                    if completed in (warm, end):
                        receipt["checkpoint/milestone"] = True
                    _log(tracker, ctx, completed, receipt)
                    print_main(ctx, f"Committed checkpoint {completed}")
                    if h5 and completed == GATE:
                        if restore(out, model, opts, cfg, ctx) != GATE:
                            raise RuntimeError("Early H5 checkpoint did not restore")
                        _gate(model, train.batch_sampler.source.root, tracker, ctx)
                count, sums = 0, Window(32 if h5 else 1)
                window = time.monotonic()
        if completed != (epoch + 1) * steps:
            raise RuntimeError("Incomplete training epoch")


@contextmanager
def _finish_training(tracker, ctx):
    try:
        yield
    except BaseException as error:
        try:
            tracker.finish(False)
        except Exception as cleanup_error:
            error.add_note(f"Telemetry cleanup also failed ({type(cleanup_error).__name__})")
        raise
    # Tear down the owner's SDK inside the error collective. A rank-local barrier
    # before this check would strand peers on a final upload failure.
    collectively(ctx, lambda: tracker.finish(True, synchronize=False))


def execute(args, ctx):
    if (ctx.backend != "tpu_dist" or ctx.world_size != 4 or ctx.device.type != "tpu"
            or get_amp_dtype(ctx.device) != torch.bfloat16):
        raise RuntimeError("Expected a four-rank TPU job with BF16 autocast")
    seed_all(SEED, ctx.device)
    out = args.output
    h5 = args.recipe == H5
    cfg = collectively(ctx, lambda: config(args.data, args.mode, h5=h5))

    def prepare():
        if not ctx.is_main:
            return
        out.mkdir(parents=True, exist_ok=True)
        stamp = out / "config.json"
        if stamp.exists():
            if json.loads(stamp.read_bytes()) != cfg or args.mode != "train":
                raise ValueError("Output belongs to another study")
        else:
            stamp.write_text(json.dumps(cfg, sort_keys=True) + "\n")

    collectively(ctx, prepare)
    model = build_model(args.weights).to(ctx.device)
    opts = make_optimizers(model)
    train = make_loader(args.data, "train", ctx, 6 if args.mode == "train" else 0, h5=h5)
    val = make_loader(args.data, "val", ctx, 3 if args.mode == "train" else 0)
    tracker = Tracker(out, cfg, ctx, enabled=args.mode != "smoke")
    with _finish_training(tracker, ctx):
        if args.mode == "train":
            train_fit(model, opts, train, val, ctx, tracker, out, cfg)
        else:
            diagnostics(args.mode, model, opts, train, val, ctx, tracker, out, cfg)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("smoke", "profile", "train"), required=True)
    parser.add_argument("--recipe", choices=("reference", H5), default="reference")
    args = parser.parse_args()
    ctx = init_distributed()
    try:
        execute(args, ctx)
        torch.compiler.reset()
        gc.collect()
        synchronize(ctx.device)
        dist.barrier()
        synchronize(ctx.device)
        print(f"Completed ImageNet {args.mode} rank={ctx.rank}", flush=True)
    except BaseException:
        cleanup_distributed()
        raise


if __name__ == "__main__":
    main()
