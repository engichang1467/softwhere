"""Offline TextAware input parity, no model construction or parameter loading.

Run in a CPU-only environment with the ray and textaware extras. The checkpoint
selects the LookWhere processor. Its bytes are never deserialized. Match the
pilot's --fixed-padding path, including rejection of overlength examples.
Each global microstep yields four ordered single-example rank batches.
256 examples give 64 microsteps. The receipt counts rank batches in batches.
The second view reproduces Selector.forward's resize on CPU, not an accelerator
equivalence test. Native runs first in each block, so timings include different
cache effects and are not training throughput or evidence of a speedup.
"""

from __future__ import annotations

import argparse
import hashlib
from importlib.util import find_spec
import ipaddress
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter


_MANIFEST = "blip_laion_cc_sbu_558k.json"
_FIELDS = ("input_ids", "labels", "attention_mask", "question_mask", "pixel_values")
_WORLD, _LOCAL = 4, 1


def _require(ok):
    if not ok:
        raise ValueError("Invalid or mismatched TextAware input")


def _environment(root):
    """Only pass explicit, non-secret settings to a new local Ray runtime."""
    repo = Path(__file__).resolve().parents[1]
    return dict(
        HOME=str(root), TMPDIR=str(root), HF_HOME=str(root / "hf"),
        PATH=str(Path(sys.executable).parent) + os.pathsep + os.defpath,
        PYTHONPATH=os.pathsep.join(map(str, (repo, repo / "lookwhere"))),
        PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1",
        OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
        SOFTWHERE_BACKEND="cpu", TORCH_DEVICE_BACKEND_AUTOLOAD="0",
        CUDA_VISIBLE_DEVICES="", TPU_VISIBLE_CHIPS="", WANDB_MODE="disabled",
        TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1", HF_DATASETS_DISABLE_PROGRESS_BARS="1",
        RAY_USAGE_STATS_ENABLED="0", RAY_ENABLE_UV_RUN_RUNTIME_ENV="0",
        RAY_ENABLE_WINDOWS_OR_OSX_CLUSTER="0", RAY_enable_metrics_collection="0",
    )


def _plan(size, examples, seed):
    from textaware.train import epoch_indices

    batch = _LOCAL * _WORLD
    _require(0 < examples <= size and examples % batch == 0)
    shards = [epoch_indices(size, 0, r, _WORLD, seed)[:examples // _WORLD]
              for r in range(_WORLD)]
    plan = [(index,) for step in zip(*shards, strict=True) for index in step]
    _require(len(set(plan)) == examples)
    return plan


def _dataset(data_dir, cache_dir, checkpoint, length):
    from textaware.config import TextAwareConfig
    from textaware.data import AlignmentDataset, FlamingoProcessor

    cfg = TextAwareConfig(cache_dir=str(cache_dir), lookwhere_checkpoint=str(checkpoint),
                          selection_mode="question_aware")
    processor = FlamingoProcessor(cfg)
    tok = processor.tokenizer
    # Mirror setup_tokenizer without loading the language model.
    tok.add_special_tokens({"additional_special_tokens": [cfg.image_token]})
    marker = tok.convert_tokens_to_ids(cfg.image_token)
    _require(tok.is_fast and marker != tok.unk_token_id and tok.pad_token_id is not None)
    # Match train.run_alignment: expose the first excess token to _fixed_collate.
    return AlignmentDataset(processor, data_dir, length + 1), tok.pad_token_id, marker


def _check_rows(dataset, plan):
    root = dataset.data_dir.resolve(strict=True)
    for (index,) in plan:
        row = dataset.dataset[index]
        # Use the manifest verbatim, including original 00000/000000000.jpg
        # names and archives rooted at images/. Never guess a missing prefix.
        image = Path(row["image"])
        _require(not image.is_absolute() and ".." not in image.parts)
        path = (root / image).resolve(strict=True)
        _require(path.is_relative_to(root) and path.is_file())
        turns = row["conversations"]
        _require(len(turns) == 2 and all(isinstance(t["value"], str) and
                                        t["value"].strip() for t in turns))
        _require(turns[0]["value"].count("<image>") == 1 and "<image>" not in turns[1]["value"])


def _collator(pad, marker, length):
    import torch
    from textaware.train import _fixed_collate

    def collate(items):
        indices, records = zip(*items)
        _require(len(indices) == _LOCAL)
        batch = _fixed_collate(records, pad_token_id=pad, length=length)
        _require(set(batch) == set(_FIELDS))
        pixels = batch["pixel_values"]
        _require(pixels.dtype == torch.float32 and pixels.shape == (_LOCAL, 3, 518, 518))
        ids, labels = batch["input_ids"], batch["labels"]
        question, attention = batch["question_mask"], batch["attention_mask"]
        _require(question is not None and question.dtype == torch.bool and
                 ids.shape == labels.shape == attention.shape == question.shape == (_LOCAL, length))
        used = records[0]["input_ids"].numel()
        _require(used <= length and attention[:, :used].eq(1).all() and attention[:, used:].eq(0).all()
                 and ids[:, used:].eq(pad).all() and labels[:, used:].eq(-100).all()
                 and not question[:, used:].any())
        _require((ids == marker).sum(1).eq(1).all() and question.any(1).all()
                 and labels.ne(-100).any(1).all() and not (question & labels.ne(-100)).any())
        batch["selector_view"] = torch.nn.functional.interpolate(
            pixels, size=(154, 154), mode="bilinear", align_corners=False)
        return indices, {k: t.contiguous().numpy() for k, t in batch.items()}

    return collate


class _Indexed:
    def __init__(self, dataset):
        self.dataset = dataset

    def __getitem__(self, index):
        return index, self.dataset[index]


class _Actor:
    def __init__(self, data_dir, cache_dir, checkpoint, length):
        import ray

        _require(ipaddress.ip_address(ray.util.get_node_ip_address()).is_loopback)
        _require(os.environ.get("TORCH_DEVICE_BACKEND_AUTOLOAD") == "0"
                 and os.environ.get("TPU_VISIBLE_CHIPS") == ""
                 and not os.environ.get("CUDA_VISIBLE_DEVICES")
                 and find_spec("torch_tpu") is None)
        self.data, self.pad, self.marker = _dataset(data_dir, cache_dir, checkpoint, length)
        self.collate = _collator(self.pad, self.marker, length)

    def ready(self):
        return len(self.data), self.pad, self.marker

    def fetch(self, indices):
        return self.collate([(i, self.data[i]) for i in indices])


def _compare(indices, lhs, rhs):
    expected, actual = lhs[1], rhs[1]
    _require(indices == lhs[0] == rhs[0] and set(expected) == set(actual) == {*_FIELDS, "selector_view"})
    for name in expected:
        a, b = expected[name], actual[name]
        _require(a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes())


def _sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _measure(args, scratch):
    start = perf_counter()
    _require(find_spec("torch_tpu") is None)
    from torch.utils.data import DataLoader
    from textaware.config import QWEN3_REVISION

    manifest = args.data_dir / _MANIFEST
    _require(manifest.is_file() and not manifest.is_symlink() and args.cache_dir.is_dir()
             and args.lookwhere_checkpoint.is_file() and args.length > 0 and args.actors > 0)
    digest = _sha(manifest)
    spec = (args.data_dir, args.cache_dir, args.lookwhere_checkpoint, args.length)
    data, pad, marker = _dataset(*spec)
    plan = _plan(len(data), args.examples, args.seed)
    _require(args.actors <= len(plan))
    _check_rows(data, plan)
    loader = DataLoader(_Indexed(data), batch_sampler=plan, num_workers=0,
                        collate_fn=_collator(pad, marker, args.length))
    native = iter(loader)
    setup_s = perf_counter() - start
    start = perf_counter()
    import ray
    from ray._private.services import resolve_ip_for_localhost

    _require(not ray.is_initialized() and ipaddress.ip_address(
        resolve_ip_for_localhost("127.0.0.1")).is_loopback)
    # A short, process-private alias avoids the Unix socket path limit on Linux.
    alias = Path("/proc") / str(os.getpid()) / "cwd"
    temp = alias if alias.exists() and alias.samefile(scratch) else scratch
    with ray.init(address="local", num_cpus=args.actors, num_gpus=0, resources={"TPU": 0},
                  include_dashboard=False, log_to_driver=False, configure_logging=False,
                  object_store_memory=256 * 1024**2, _node_ip_address="127.0.0.1",
                  _temp_dir=str(temp / "ray")) as context:
        _require(ipaddress.ip_address(context.address_info["node_ip_address"]).is_loopback)
        _require(not any(ray.cluster_resources().get(k) for k in ("GPU", "TPU")))
        actor = ray.remote(num_cpus=1, num_gpus=0, max_restarts=0, max_task_retries=0)(_Actor)
        workers = [actor.remote(*spec) for _ in range(args.actors)]
        ready = ray.get([w.ready.remote() for w in workers], timeout=180)
        _require(all(x == (len(data), pad, marker) for x in ready))
        startup_s = perf_counter() - start
        native_s = ray_s = compare_s = 0.
        for i in range(0, len(plan), len(workers)):
            chunk = plan[i:i+len(workers)]
            start = perf_counter()
            expected = [next(native) for _ in chunk]
            native_s += perf_counter() - start
            start = perf_counter()
            actual = ray.get([w.fetch.remote(indices) for w, indices in zip(workers, chunk)], timeout=120)
            ray_s += perf_counter() - start
            start = perf_counter()
            for indices, a, b in zip(chunk, expected, actual, strict=True):
                _compare(indices, a, b)
            compare_s += perf_counter() - start
            del expected, actual, a, b
        _require(next(native, None) is None)
        start = perf_counter()
    shutdown_s = perf_counter() - start
    _require(_sha(manifest) == digest)
    order = hashlib.sha256(json.dumps(plan, separators=(",", ":")).encode()).hexdigest()
    return dict(parity=True, fields=[*_FIELDS, "selector_view"], examples=args.examples,
                ranks=_WORLD, per_rank_batch=_LOCAL, batches=len(plan), actors=args.actors,
                global_microsteps=len(plan) // _WORLD, fixed_padding=True,
                seed=args.seed, epoch=0, max_length=args.length, manifest_sha256=digest,
                order_sha256=order, tokenizer_revision=QWEN3_REVISION,
                setup_s=setup_s, ray_startup_s=startup_s, native_s=native_s,
                ray_s=ray_s, compare_s=compare_s, ray_shutdown_s=shutdown_s)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for flag in ("data-dir", "cache-dir", "lookwhere-checkpoint", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    for flag, default in (("examples", 256), ("seed", 42), ("actors", 4), ("length", 2048)):
        parser.add_argument("--" + flag, type=int, default=default)
    args = parser.parse_args(argv)
    output = args.output.absolute()
    try:
        _require(not output.exists() and not output.is_symlink())
        for key in ("data_dir", "cache_dir", "lookwhere_checkpoint"):
            setattr(args, key, getattr(args, key).absolute())
        os.umask(0o077)
        output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent) as folder:
            scratch = Path(folder)
            # CLI process only. Sanitize before importing Ray, Torch or HF.
            os.environ.clear()
            os.environ.update(_environment(scratch))
            cwd = Path.cwd()
            try:
                os.chdir(scratch)
                result = _measure(args, scratch)
            finally:
                os.chdir(cwd)
            staged = scratch / "summary.json"
            staged.write_text(json.dumps(result, sort_keys=True, allow_nan=False) + "\n")
            os.link(staged, output)
    except Exception:
        raise SystemExit("TextAware CPU parity failed. No receipt accepted.") from None


if __name__ == "__main__":
    main()
