"""Disposable TextAware C update. Nothing here writes a model or an example."""

from dataclasses import dataclass
from hashlib import sha256
import json
import math
from time import perf_counter, time

import torch
import torch.distributed as dist

from device_utils import all_reduce_sum, synchronize
from textaware.fixed_media import validate_single_image
from textaware.ray_stream import iter_batches
from textaware.step_input import group_batches, input_sha256, native_batches
from textaware.step_memory import begin_memory, end_memory
from textaware.step_parity import capture_step, compare_steps
from textaware.step_predictions import _check_sites, compare_predictions, prediction_summary
from textaware.update_control import accumulation
from tools.profile_textaware import _check_boundary


# One change at a time. No estimated throughput from the input ceilings.
STREAMS = ("ray", "deferred", "fixed", "b2", "b4", "b8")
CEILINGS = ("host", "resident")
PATHS = ("native", *STREAMS, *CEILINGS)


def require(ok, why):
    if not ok:
        raise ValueError(why)


def width(path):
    require(path in PATHS, "Unknown treatment")
    return int(path[1]) if path in ("b2", "b4", "b8") else 1


def rank_windows(seed, n=558115):
    """Check disjointness in the full design, including across ranks."""
    from textaware.train import epoch_indices
    require(type(seed) is int and seed in (42, 43) and n == 558115, "Wrong caption protocol")
    windows = []
    for r in range(4):
        epoch = epoch_indices(n, 0, r, 4, seed)
        windows.append([tuple(epoch[8192+64*i:8256+64*i]) for i in range(7)])
    flat = [x for rank in windows for window in rank for x in window]
    require(len(flat) == len(set(flat)) == 1792 and min(flat) >= 0 and max(flat) < n,
            "Wrong training shard or padded permutation")
    return windows


def schedule(seed, mode, candidate=None):
    """Yield (phase, window, ordered paths). Window zero is never a confirmation."""
    require(type(seed) is int and seed in (42, 43), "Unknown seed")
    if mode == "screen" and candidate is None:
        options = ("host", "resident", "ray", "deferred", "fixed")
        # A starting native control and a repeated measurement bracket the screen.
        options = options if seed == 42 else options[::-1]
        return [("warm", 0, ("native",)), ("screen", 0, ("native",)),
                *(trial for path in options for trial in (("warm", 0, (path,)), ("screen", 0, (path,)))),
                ("repeat", 0, ("native",))]
    if mode == "screen" and candidate in ("b2", "b4", "b8"):
        return [("warm", 0, ("native",)), ("screen", 0, ("native",)),
                ("warm", 0, (candidate,)), ("screen", 0, (candidate,))]
    if mode == "pairs" and candidate in (*STREAMS, "resident"):
        paths = ("native", candidate)
        return [("warm", 0, paths if seed == 42 else paths[::-1])] + [
            ("pair", i, paths if (i + seed) % 2 else paths[::-1]) for i in range(1, 7)]
    raise ValueError("Expected a registered screen or a fixed paired candidate")


def state_hash(snap):
    """Authenticate the installed AdamW boundary across all four ranks."""
    h = sha256()
    h.update(json.dumps([snap["step"], snap["step_dtype"], snap["metadata"]]).encode())
    for k in ("params", "grads", "exp_avg", "exp_avg_sq"):
        h.update(k.encode())
        for name, tensor in sorted((snap[k] or {}).items()):
            h.update(json.dumps([name, str(tensor.dtype), list(tensor.shape)]).encode())
            h.update(tensor.view(torch.int32).numpy().tobytes())
    return h.hexdigest()


def to_device(batch, device):
    return {key: t.to(device, non_blocking=True) for key, t in batch.items()}


def valid_count(batch, step, size):
    valid = (batch["question_mask"].any(dim=1)
             & batch["input_ids"].eq(step.raw.image_token_id).sum(1).eq(1)
             & batch["labels"].ne(-100).any(dim=1))
    require(all_reduce_sum(valid.sum(dtype=torch.int32)).item() == 4 * size,
            "Bad global marker, question or answer count")


def keys(step):
    return dict(pad_token_id=step.tokenizer.pad_token_id, image_token_id=step.raw.image_token_id)


def source(step, ctx, sock, indices, path):
    if path == "ray":
        singles = iter_batches(sock, ctx.rank, list(indices), prefetch=4)
    else:
        singles = native_batches(step.dataset, indices, step.tokenizer.pad_token_id)
    return group_batches(singles, width(path))


def predictions(step, host, fixed):
    # Run outside timing, with the updated weights. Keep IDs only in host memory.
    step.ddp.eval()
    pieces = []
    try:
        for batch in host:
            if fixed:
                validate_single_image(batch, **keys(step))
            piece = prediction_summary(step.raw, to_device(batch, step.device),
                                       image_token_id=step.raw.image_token_id, fixed_media=fixed)
            pieces.append({k: v.cpu() for k, v in piece.items()})
    finally:
        step.raw._media_state = None
        step.ddp.train()
    return {k: torch.cat([p[k] for p in pieces]) for k in pieces[0]}


@dataclass
class Result:
    # Only record may be serialized, and only into the private study directory.
    record: dict
    after: dict
    sites: torch.Tensor
    predicted: dict | None


def compare(native, other):
    a, b = native.record, other.record
    require(a["path"] == "native" and all(a[k] == b[k] for k in (
        "seed", "rank", "window", "input_sha256", "start_sha256", "rows", "answer_tokens", "lr", "next_lr"
    )), "Mismatched comparison, order or inputs")
    require(a["rows"] == 64 and a["answer_tokens"] > 0, "Incomplete training exposure")
    for result in (native, other):
        rec = result.record
        size = width(rec["path"])
        require(type(rec["width"]) is int and rec["width"] == size
                and type(rec["accumulation"]) is int and rec["accumulation"] * size == 64,
                "Mislabeled treatment")
        require(result.after["before"] is not None and result.after["before"]["step"] == 128
                and result.after["step"] == 129 and result.after["grads"] is not None
                and rec["start_sha256"] == state_hash(result.after["before"])
                and rec["end_sha256"] == state_hash(result.after), "Wrong optimizer or snapshot digest")
        _check_sites(result.sites, 64)
        require(result.predicted is not None, "Missing teacher-forced audit")
    z = compare_steps(native.after, other.after)
    p = compare_predictions(native.predicted, other.predicted)
    require(p["rows"] == 64 and p["tokens"] == a["answer_tokens"], "Incomplete predictions")
    train_changes = native.sites.ne(other.sites)
    exact = (z["exact"] and a["end_sha256"] == b["end_sha256"] and not train_changes.any()
             and not any(p[k] for k in ("site_changes", "greedy_changes", "logp_changes")))
    return dict(exact=bool(exact), state=z, predictions=p, train_site_changes=int(train_changes.sum()),
                train_rows_changed=int(train_changes.any(1).sum()),
                delta_ce=b["ce"] - a["ce"], delta_kl=b["kl"] - a["kl"],
                delta_preclip=b["preclip_l2"] - a["preclip_l2"],
                loss_exact=all(a[k] == b[k] for k in ("ce", "kl", "loss", "preclip_l2")))

def measure(step, ctx, sock, indices, path, window, *, audit):
    """Perform one disposable optimizer step on a matched shard."""
    require(type(window) is int and 0 <= window < 7 and len(indices) == len(set(indices)) == 64,
            "Expected one valid window")
    size = width(path)
    count = 64 // size
    fixed = path == "fixed"
    t0 = perf_counter()
    step.restore()
    before = capture_step(step.raw, step.optimizer)
    require(before["step"] == 128 and before["grads"] is None, "Bad starting optimizer")
    start_hash = state_hash(before)
    lr = step.optimizer.param_groups[0]["lr"]
    synchronize(step.device)
    restore_s = perf_counter() - t0

    host, resident = [], []
    stage = perf_counter()
    if path in CEILINGS:
        host = list(source(step, ctx, sock, indices, path))
        if path == "resident":
            resident = [to_device(batch, step.device) for batch in host]
    acc = {k: torch.zeros((), device=step.device) for k in
           ("ce", "kl", "loss", "diversity", "length", "decoder_length")}
    sites = []
    synchronize(step.device)
    stage_s = perf_counter() - stage
    wait = 0.
    memory = begin_memory(step.device)
    dist.barrier()
    synchronize(step.device)
    start_epoch = time()
    start = perf_counter()
    with accumulation(step.ddp, batch_per_rank=size, grad_acc_steps=count, scaler=step.scaler,
                      no_sync=path == "deferred", fixed_media=fixed) as backward:
        mark = perf_counter()
        stream = iter(host) if path in CEILINGS else source(step, ctx, sock, indices, path)
        for i, batch in enumerate(stream):
            wait += perf_counter() - mark
            if path not in CEILINGS:
                host.append(batch)
            if fixed:
                validate_single_image(batch, **keys(step))
            on_chip = resident[i] if path == "resident" else to_device(batch, step.device)
            valid_count(on_chip, step, size)
            ce, kl, div, chosen = backward(on_chip)
            # Match the native on-device running summaries. Read nothing back here.
            acc["ce"] += ce / count
            acc["kl"] += kl / count
            acc["loss"] += ce / count + kl / count + 0.0 * (div / count)
            acc["diversity"] += div / count
            acc["length"] += on_chip["attention_mask"].sum(-1).float().mean() / count
            acc["decoder_length"] += 199 / count
            sites.append(chosen)
            mark = perf_counter()
    clip_start = perf_counter()
    step.scaler.unscale_(step.optimizer)
    grad = torch.nn.utils.clip_grad_norm_(step.trainable, 1., error_if_nonfinite=True)
    step.scaler.step(step.optimizer)
    step.scaler.update()
    step.scheduler.step()
    synchronize(step.device)
    finish = perf_counter()
    end_epoch = time()
    allocator = end_memory(step.device, memory)
    elapsed = finish - start
    # A fast rank must not begin audit transfers during a slower rank's update.
    dist.barrier()

    # Deliberately keep gradients until the private comparison has copied them.
    # The optimizer, loss logging and prediction audit have separate boundaries.
    require(len(host) == count and 0 <= wait <= elapsed and end_epoch > start_epoch,
            "Incomplete step or invalid clock")
    post = capture_step(step.raw, step.optimizer, before=before)
    require(post["grads"] is not None and post["step"] == 129, "Missing clipped gradients")
    _check_boundary(step.optimizer.state_dict(), step.scheduler.state_dict(), 129, 2000)
    after_hash = state_hash(post)
    step.optimizer.zero_grad(set_to_none=True)
    del resident
    training_sites = torch.cat([part.cpu() for part in sites])
    _check_sites(training_sites, 64)
    record = dict(seed=step.info["seed"], rank=ctx.rank, path=path, window=window, width=size,
                  accumulation=count, rows=64, answer_tokens=sum(int(b["labels"].ne(-100).sum()) for b in host),
                  input_sha256=input_sha256(host, **keys(step)), start_sha256=start_hash,
                  end_sha256=after_hash, preclip_l2=float(grad.detach().cpu()),
                  lr=lr, next_lr=step.optimizer.param_groups[0]["lr"],
                  elapsed_s=elapsed, restore_s=restore_s, staging_s=stage_s,
                  wait_s=wait, optimizer_tail_s=finish-clip_start, begin=start_epoch, end=end_epoch,
                  allocator=allocator, **{k: float(v.cpu()) for k, v in acc.items()})
    require(all(math.isfinite(v) for v in record.values() if isinstance(v, float))
            and record["preclip_l2"] > 0 and record["ce"] > 0 and record["answer_tokens"] > 0,
            "Invalid loss or norms")
    predicted = predictions(step, host, fixed) if audit else None
    if audit:
        require(int(predicted["mask"].sum()) == record["answer_tokens"], "Dropped prediction targets")
    return Result(record, post, training_sites, predicted)
