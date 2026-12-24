"""Four-rank RefCOCO engineering restart diagnostic. Never use for pilot fits.

Pass --reducer original or --reducer no-rebuild plus normal textaware.train
arguments. Use separate scratch roots for each reducer and each uninterrupted
vs restarted trial. Resume only within the same trial. The checkpoint format
and registered schedule deliberately contain no diagnostic-only fields.

Preclone protocol.json, selector.pt, distill.pt and distill.jsonl into the
trial's seed directory. Native selector checks precede the directory-bound, write-once
ddp-diagnostic.json binding. Distillation is never run here. Launch via
tpu/run_tpu_dist.sh with PY and TORCHRUN from the same frozen environment.
In this Torch version reducer.hpp checks (static_graph || !find_unused_parameters)
before rebuilding. This switch also changes initial bucket assignment and the
unused-parameter traversal. A difference does not isolate rebuilding alone.
"""

import argparse
from contextlib import ExitStack, contextmanager
import hashlib
from importlib.metadata import version
import json
import math
import os
import sys
from pathlib import Path
from unittest.mock import patch

import torch
from torch.optim.optimizer import register_optimizer_step_pre_hook

from textaware import train


def _arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--reducer", choices=("original", "no-rebuild"), required=True, action="append")
    options, rest = parser.parse_known_args(argv)
    if len(options.reducer) != 1:
        parser.error("Choose exactly one reducer")
    args = train.parse_args(rest)
    if ("--engineering" not in rest or not args.engineering or args.dataset != "refcoco"
            or len(args.arms or ()) != 1 or args.distill_stop_after_updates is not None):
        parser.error("Require --engineering and one RefCOCO alignment arm")
    if (args.wandb_mode != "disabled" or not args.output_dir
            or Path(args.output_dir).resolve() == Path("personal/textaware/refcoco").resolve()):
        parser.error("Use --wandb-mode disabled and a separate diagnostic --output-dir")
    limit = args.stop_after_updates or args.max_steps
    if (not 1 <= limit <= min(8, args.max_steps) or args.batch_size % 4
            or args.batch_size * args.grad_acc_steps > 256):
        parser.error("Use at most eight updates, a four-way microbatch and effective batch <=256")
    if args.device not in (None, "tpu"):
        parser.error("This diagnostic requires the TPU runtime")
    if (os.environ.get("WORLD_SIZE") != "4" or os.environ.get("LOCAL_WORLD_SIZE") != "4"
            or os.environ.get("RANK") not in ("0", "1", "2", "3")
            or os.environ["RANK"] != os.environ.get("LOCAL_RANK")):
        parser.error("Expected one local torchrun group of four ranks")
    return options.reducer[0], args, rest


_INPUTS = ("protocol.json", "selector.pt", "distill.pt", "distill.jsonl")
_SIDECAR = "ddp-diagnostic.json"


def _canonical(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


@contextmanager
def _together(ctx):
    """All ranks leave each host-only validation phase together, including on error."""
    failed = True
    try:
        yield
        failed = False
    finally:
        flag = torch.tensor(int(failed), dtype=torch.int32, device=ctx.device)
        if train.all_reduce_sum(flag).item() and not failed:
            raise RuntimeError("A peer rejected the diagnostic launch")


def _runtime(ctx):
    dist = torch.distributed
    if (not ctx.enabled or ctx.device.type != "tpu" or ctx.backend != "tpu_dist"
            or not dist.is_initialized() or dist.get_backend() != ctx.backend
            or ctx.world_size != 4 or dist.get_world_size() != 4
            or not ctx.rank == ctx.local_rank == dist.get_rank() == int(os.environ["LOCAL_RANK"])
            or ctx.is_main != (ctx.rank == 0)):
        raise ValueError("Expected one local four-rank TPU process group")
    # The topology probe and worker launcher can otherwise resolve to different
    # environments. Resolve the bin directory, not a Python symlink into /usr.
    bindir = Path(sys.executable).parent.resolve()
    for name in ("PY", "TORCHRUN"):
        if name in os.environ and Path(os.environ[name]).parent.resolve() != bindir:
            raise ValueError("Use PY and TORCHRUN from the worker environment")
    torch_version = str(torch.__version__)
    tpu_version = version("torch-tpu")
    if torch_version.split("+")[0] != "2.15.0" or tpu_version != "0.3.0":
        raise ValueError("Recheck reducer.hpp before using a different Torch or TorchTPU version")
    return dict(torch=torch_version, torch_tpu=tpu_version, backend=ctx.backend,
                world_size=ctx.world_size, amp=str(train.get_amp_dtype(ctx.device)))


def _inputs(folder, args):
    """Never trim logs or regenerate a selector. Native run_pilot verifies both tensors."""
    hashes = {}
    for name in _INPUTS:
        path = folder / name
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f"Missing or empty precloned {name}")
        with path.open("rb") as stream:
            hashes[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    protocol = json.loads((folder / "protocol.json").read_bytes(), object_pairs_hook=train._unique_fields)
    expected = dict(dataset="refcoco", engineering=True, seed=args.seed, device_type="tpu",
                    world_size=4, batch_size=args.batch_size, grad_acc_steps=args.grad_acc_steps,
                    effective_batch=args.batch_size * args.grad_acc_steps,
                    distill_steps=args.distill_steps, max_steps=args.max_steps)
    if (not isinstance(protocol, dict) or not protocol.get("study_id")
            or _canonical({k: protocol.get(k) for k in expected}) != _canonical(expected)):
        raise ValueError("Incompatible engineering protocol")
    count = 0
    with (folder / "distill.jsonl").open("rb") as stream:
        for count, line in enumerate(stream, 1):
            row = json.loads(line, object_pairs_hook=train._unique_fields)
            if (not isinstance(row, dict) or not line.endswith(b"\n") or "train/spatial_kl" not in row
                    or type(row.get("train/step")) is not int or row["train/step"] != count
                    or any(type(v) not in (int, float) or not math.isfinite(v) for v in row.values())):
                raise ValueError("Invalid distillation history")
    if count != args.distill_steps:
        raise ValueError("Incomplete distillation history")
    return hashes


def _preflight(args, ctx, reducer):
    with _together(ctx):
        runtime = _runtime(ctx)
        folder = Path(args.output_dir) / f"seed-{args.seed}"
        path = folder / _SIDECAR
        arm, = args.arms
        if folder.is_symlink() or path.is_symlink():
            raise ValueError("Require a dedicated diagnostic directory and local sidecar")
        record = dict(version=1, reducer=reducer, seed=args.seed, arm=arm,
                      trainable_precision=getattr(args, "trainable_precision", "legacy"),
                      batch_size=args.batch_size, grad_acc_steps=args.grad_acc_steps,
                      trial_sha256=hashlib.sha256(os.fsencode(folder.resolve())).hexdigest(),
                      inputs=_inputs(folder, args), **runtime)
        content = _canonical(record) + b"\n"
        fresh = not path.exists()
        if not fresh and (not path.is_file() or path.read_bytes() != content):
            raise ValueError("Reducer sidecar mismatch on restart")
        run = folder / f"{folder.name}-{arm}"
        for child in folder.iterdir():
            if child.name.startswith("seed-"):
                if (child.is_symlink() or not child.is_dir()
                        or ((fresh or child != run) and any(child.iterdir()))):
                    raise ValueError("Unbound or foreign alignment files")
            elif child.name.startswith(("checkpoint_", "config.json", "metrics.jsonl")):
                raise ValueError("Unbound alignment files")
        # The absolute stop can advance on restart. All four ranks must still
        # agree on it, all other launch arguments and the fresh/resume branch.
        launch = _canonical([record, vars(args), str(folder.resolve()), sys.prefix, fresh])
    key = torch.tensor(list(hashlib.sha256(launch).digest()), dtype=torch.int32, device=ctx.device)
    total = train.all_reduce_sum(key.clone())
    with _together(ctx):
        if not torch.equal(total.cpu(), key.cpu() * ctx.world_size):
            raise ValueError("Inconsistent diagnostic launch across ranks")
    return path, content, fresh


def _seal(ctx, path, content, fresh):
    with _together(ctx):
        if fresh and ctx.is_main:
            # A partial write or collision must abort. Never overwrite a prior binding.
            with path.open("xb") as stream:
                stream.write(content)
    with _together(ctx):
        if path.is_symlink() or path.read_bytes() != content:
            raise ValueError("Reducer sidecar verification failed")


class _Coverage:
    """Observe local autograd edges, including every backward in accumulation."""

    def __init__(self, ddp, reducer, accumulation, hooks):
        self.ddp = ddp
        self.reducer = reducer
        self.accumulation = accumulation
        self.leaves = tuple(p for p in ddp.module.parameters() if p.requires_grad)
        if not self.leaves:
            raise RuntimeError("No trainable leaves")
        self.expected = {id(p) for p in self.leaves}
        self.seen = set()
        self.micro = self.updates = 0
        self.missing = False
        hooks.callback(ddp.register_forward_pre_hook(self.begin).remove)
        for p in self.leaves:
            hooks.callback(p.register_hook(self._observe(id(p))).remove)
        hooks.callback(register_optimizer_step_pre_hook(self.before_step).remove)

    def _observe(self, key):
        def observe(grad):
            # Ignore the pilot's out-of-band answer-only autograd.grad probe.
            if self.micro and grad is not None:
                self.seen.add(key)
        return observe

    def begin(self, _ddp, _inputs):
        if self.micro and self.seen != self.expected:
            self.missing = True
        self.micro += 1
        self.seen.clear()

    def before_step(self, optimizer, _args, _kwargs):
        # Check after DDP completes and before AdamW can change any leaf or
        # moment. Presence alone could be stale from an earlier microbatch.
        params = [p for g in optimizer.param_groups for p in g["params"]]
        rebuilt = self.ddp._has_rebuilt_buckets
        failed = (self.missing or self.micro != self.accumulation or self.seen != self.expected
                  or len(params) != len(self.leaves) or {id(p) for p in params} != self.expected
                  or any(p.grad is None for p in self.leaves)
                  or (self.reducer == "no-rebuild" and rebuilt))
        flag = torch.tensor(int(failed), dtype=torch.int32, device=self.leaves[0].device)
        if train.all_reduce_sum(flag).item():
            raise RuntimeError("Invalid alignment gradient coverage, optimizer leaves or reducer rebuild")
        self.updates += 1
        if torch.distributed.get_rank() == 0:
            print(f"Engineering reducer={self.reducer} local_update={self.updates} "
                  f"microbatches={self.micro} covered_leaves={len(self.expected)} rebuilt={rebuilt}", flush=True)
        self.micro = 0
        self.missing = False
        self.seen.clear()


def main(argv=None):
    reducer, args, rest = _arguments(argv)
    from textaware import pilot

    native_pilot = pilot.run_pilot
    native_alignment = pilot.run_alignment

    def guarded_pilot(parsed, ctx):
        binding = _preflight(parsed, ctx, reducer)

        def align(settings, context):
            _seal(context, *binding)
            return native_alignment(settings, context)

        with patch.object(pilot, "run_alignment", align), patch.object(
            pilot, "distill", side_effect=RuntimeError("Diagnostic cannot regenerate shared selector")
        ):
            return native_pilot(parsed, ctx)

    with ExitStack() as hooks:
        audits = []

        # Keep a class here: train._unwrap and precision-aware checkpoint
        # restore both use isinstance(model, train.DDP).
        class DiagnosticDDP(train.DDP):
            def __init__(self, module, **kwargs):
                if audits or torch.distributed.get_world_size() != 4:
                    raise RuntimeError("Expected one four-rank alignment wrapper")
                if reducer == "no-rebuild":
                    kwargs.update(find_unused_parameters=True, static_graph=False)
                if (getattr(args, "trainable_precision", None) != getattr(module.config, "trainable_precision", None)
                        or any(p.dtype != torch.float32 for p in module.parameters() if p.requires_grad)):
                    raise RuntimeError("Unexpected trainable precision before DDP")
                super().__init__(module, **kwargs)
                if self.static_graph or self.find_unused_parameters != (reducer == "no-rebuild"):
                    raise RuntimeError("Unexpected reducer configuration")
                audits.append(_Coverage(self, reducer, args.grad_acc_steps, hooks))

        with patch.object(train, "DDP", DiagnosticDDP), patch.object(pilot, "run_pilot", guarded_pilot):
            train.main(rest)
        if len(audits) != 1 or not audits[0].updates or audits[0].micro:
            raise RuntimeError("No complete new alignment update or incomplete accumulation")


if __name__ == "__main__":
    main()
