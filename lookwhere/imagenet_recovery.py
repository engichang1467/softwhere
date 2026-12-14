"""Replicated ImageNet training recovery on a shared POSIX filesystem.

The single rank-zero writer alternates two slots under output/recovery. Only
latest.json commits a slot. Run save on every rank at both milestone updates
as well as periodic checkpoints. Randomness is derived from update/image IDs.
"""

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import stat

import torch

if __package__:
    from .device_utils import all_reduce_sum, cpu_state_dict, load_state_dict_cpu, save_checkpoint_cpu
else:
    from device_utils import all_reduce_sum, cpu_state_dict, load_state_dict_cpu, save_checkpoint_cpu

from tools.imagenet_schedule import workload
from tpu.rank_checkpoint import state_digest


_SCHEDULE = workload()
_MILESTONES = {"warm": "warmup", "total": "final"}
_SAMPLING = ("temperature", "logit_offset")


def _schedule(config):
    if not isinstance(config, dict):
        raise ValueError("Expected immutable recovery config")
    schedule = workload(32) if config.get("recipe") == "h5-b128" else _SCHEDULE
    # Legacy callers may omit batch_per_rank. H5 must declare its larger batch.
    batch = config.get("batch_per_rank", _SCHEDULE["batch_per_rank"])
    total = config.get("global_batch", schedule["global_batch"])
    if (type(batch) is not int or batch != schedule["batch_per_rank"]
            or type(total) is not int or total != schedule["global_batch"]):
        raise ValueError("ImageNet recovery batch does not match recipe")
    return schedule


def _step(completed, schedule=_SCHEDULE):
    if type(completed) is not int or not 1 <= completed <= schedule["total"]["updates"]:
        raise ValueError("Invalid completed ImageNet update count")


def _protocol(model, opts, config, ctx, schedule=None):
    """Optimizer.load_state_dict matches by position, so bind positions to parameter names."""
    if schedule is None:
        schedule = _schedule(config)
    if len(opts) != 2:
        raise ValueError("Expected selector/extractor optimizers")
    names = {id(p): name for name, p in model.named_parameters()}
    layout = [(type(opt).__module__, type(opt).__qualname__,
               [[names[id(p)] for p in group["params"]] for group in opt.param_groups]) for opt in opts]
    tensors = {k: (tuple(t.shape), str(t.dtype)) for k, t in model.state_dict().items()}
    return state_digest(dict(version=1, schedule=schedule, world_size=ctx.world_size, config=config,
                             tensors=tensors, optimizers=layout))


def _snapshot(model, opts, completed, protocol):
    # Restoring at an epoch boundary can lead straight to validation, before
    # the next scheduled update would set these non-tensor attributes.
    sampling = {k: getattr(model, k) for k in _SAMPLING if hasattr(model, k)}
    return cpu_state_dict(dict(completed=completed, protocol_sha256=protocol, model=model.state_dict(),
                               sampling=sampling, optimizers=tuple(opt.state_dict() for opt in opts)))


def _collective(ctx, action):
    """All ranks reach the same reduction even on a local read or rank-zero write failure."""
    if ctx.world_size == 1:
        return action()
    rows = torch.zeros((ctx.world_size, 33), dtype=torch.float32)
    try:
        result, digest = action()
        rows[ctx.rank] = torch.tensor([1, *bytes.fromhex(digest)])
    finally:
        rows = all_reduce_sum(rows.to(ctx.device)).cpu()
    if not torch.equal(rows, rows[:1].expand_as(rows)) or not (rows[:, 0] == 1).all():
        raise ValueError("Checkpoint failed or differed across ranks")
    return result, digest


@contextmanager
def _file(path, *, write=False):
    # Never truncate a link target. Only the inactive slot and staging files
    # are opened for writing, so a crash cannot damage the committed slot.
    flags = os.O_RDWR | os.O_CREAT if write else os.O_RDONLY
    fd = os.open(path, flags | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    with os.fdopen(fd, "r+b" if write else "rb") as stream:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError("Expected a private regular recovery file")
        if write:
            stream.truncate(0)
        yield stream
        if write:
            stream.flush()
            os.fsync(fd)


def _sync_dir(root):
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _index(root, protocol, schedule=_SCHEDULE):
    if root.is_symlink() or root.parent.is_symlink():
        raise ValueError("Recovery directory must not be a symlink")
    try:
        with _file(root / "latest.json") as stream:
            index = json.load(stream)
    except FileNotFoundError:
        return None
    if not isinstance(index, dict) or index.pop("index_sha256", None) != state_digest(index):
        raise ValueError("Invalid recovery index SHA-256")
    if index.get("protocol_sha256") != protocol:
        raise ValueError("Changed ImageNet recovery protocol or config")
    _step(index.get("completed"), schedule)
    if type(index.get("slot")) is not int or index["slot"] not in (0, 1):
        raise ValueError("Invalid recovery slot")
    return index


def _write(path, state):
    with _file(path, write=True) as stream:
        save_checkpoint_cpu(state, stream)
        stream.flush()
        stream.seek(0)
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _commit(root, state, digest, schedule=_SCHEDULE):
    previous = _index(root, state["protocol_sha256"], schedule)
    completed = state["completed"]
    if previous and completed <= previous["completed"]:
        if completed == previous["completed"] and digest == previous["state_sha256"]:
            _check_files(root, previous, load=False)
            return
        raise ValueError("Refusing to overwrite equal or later ImageNet progress")
    root.mkdir(parents=True, exist_ok=True)
    _sync_dir(root.parent)
    slot = 1 - previous["slot"] if previous else 0
    checksum = _write(root / f"checkpoint-{slot}.pt", state)
    milestones = previous["milestones"] if previous else {}
    for phase, name in _MILESTONES.items():
        if completed != schedule[phase]["updates"]:
            continue
        pending = root / ".weights.tmp"
        milestones[name] = dict(sha256=_write(pending, state["model"]), **state["sampling"])
        os.replace(pending, root / f"{name}.pt")
    index = dict(slot=slot, completed=completed, protocol_sha256=state["protocol_sha256"],
                 sha256=checksum, state_sha256=digest, milestones=milestones)
    index["index_sha256"] = state_digest(index)
    pending = root / ".latest.tmp"
    with _file(pending, write=True) as stream:
        stream.write(json.dumps(index, sort_keys=True).encode() + b"\n")
    _sync_dir(root)
    os.replace(pending, root / "latest.json")
    _sync_dir(root)


def save(output: Path, model, opts, completed: int, config: dict, ctx) -> None:
    """Commit one completed optimizer boundary after comparing all replicas."""
    def prepare():
        schedule = _schedule(config)
        _step(completed, schedule)
        state = _snapshot(model, opts, completed, _protocol(model, opts, config, ctx, schedule))
        digest = state_digest(state)
        return (state, schedule), digest

    (state, schedule), digest = _collective(ctx, prepare)

    def publish():
        if ctx.is_main:
            _commit(Path(output) / "recovery", state, digest, schedule)
        return None, digest

    _collective(ctx, publish)


def _verified(path, expected, *, load=False):
    with _file(path) as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Recovery SHA-256 mismatch for {path.name}")
        if load:
            stream.seek(0)
            return load_state_dict_cpu(stream, weights_only=True)


def _check_files(root, index, *, load):
    for name in _MILESTONES.values():
        if name in index["milestones"]:
            _verified(root / f"{name}.pt", index["milestones"][name]["sha256"])
    return _verified(root / f"checkpoint-{index['slot']}.pt", index["sha256"], load=load)


def restore(output: Path, model, opts, config: dict, ctx) -> int:
    """Load the committed generation on every rank. Only an absent pointer means step zero."""
    def resume():
        root = Path(output) / "recovery"
        schedule = _schedule(config)
        protocol = _protocol(model, opts, config, ctx, schedule)
        index = _index(root, protocol, schedule)
        if index is None:
            return 0, protocol
        state = _check_files(root, index, load=True)
        step = index["completed"]
        if (state["protocol_sha256"] != protocol or state["completed"] != step
                or state_digest(state) != index["state_sha256"]):
            raise ValueError("Recovery payload differs from committed state")
        model.load_state_dict(state["model"], strict=True)
        for key in _SAMPLING:
            if hasattr(model, key):
                setattr(model, key, state["sampling"][key])
        if hasattr(model, "refresh_betas"):
            model.refresh_betas()
        for opt, saved in zip(opts, state["optimizers"], strict=True):
            opt.load_state_dict(saved)
        digest = state_digest(_snapshot(model, opts, step, protocol))
        if digest != index["state_sha256"]:
            raise ValueError("Restored model or optimizer changed values or dtype")
        return step, digest

    return _collective(ctx, resume)[0]
