"""Compare real training inputs through native, Ray Core, cached Ray and Ray Data loaders.

Use a local, CPU-only Ray instance. No model, GPU or TPU is needed.
"""

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from .dense_audit import write_json
from .dense_batches import replay_loader, train_order
from .dense_data import IGNORE_INDEX, discover_pairs
from .dense_overlap import load_overlap
from .dense_ray import ray_cached_loader, ray_core_loader, ray_data_loader


def fingerprint(loader):
    stream = hashlib.sha256()
    ordered, masked = [], 0
    for images, target, ids, donors, real in loader:
        if (target[~real] != IGNORE_INDEX).any():
            raise ValueError("Unmasked padding")
        low = F.interpolate(images, size=154, mode="bilinear", align_corners=False)
        stream.update(json.dumps(list(ids), separators=(",", ":")).encode())
        for x in (images, low, donors, target, real):
            stream.update(str((tuple(x.shape), x.dtype)).encode())
            stream.update(x.numpy().tobytes())
        ordered.extend(key for key, ok in zip(ids, real, strict=True) if ok)
        masked += int((~real).sum())
    return stream.hexdigest(), ordered, masked


def compare(records, hashes, *, seed=42, world=4, batch=8, workers=2):
    """Simulate rank assignments serially. Equal hashes span both views, donors and all tail slots."""
    loaders = (replay_loader, ray_core_loader, ray_cached_loader, ray_data_loader)
    output = {}
    for loader in loaders:
        ids, digests, masked = [], [], 0
        for rank in range(world):
            ctx = SimpleNamespace(device=torch.device("cpu"), rank=rank, world_size=world)
            stream = loader(records, hashes, seed, ctx, batch, workers if loader != replay_loader else 0)
            sha, actual, padding = fingerprint(stream)
            digests.append(sha)
            ids.extend(actual)
            masked += padding
        if sorted(ids) != sorted(row.id for row in records) or masked != -len(records) % batch:
            raise ValueError("Unexpected missing, repeated or padded training rows")
        if output and digests != output["replay_loader"]:
            raise ValueError(f"{loader.__name__} differs from the reference")
        output[loader.__name__] = digests
    return dict(images=len(records), padding=masked, logical_ranks=world, batch=batch, seed=seed,
                rank_sha256=output, scope="training input parity only")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("personal/dense-data"))
    parser.add_argument("--audit", type=Path, default=Path("personal/ade-audit"))
    parser.add_argument("--groups", type=Path, default=Path("personal/ade-neighbors"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    groups = load_overlap(args.groups, audit=args.audit)
    hashes = {r["id"]: r["image_sha256"] for r in groups["train"] if r["partition"] == "fit"}
    train = discover_pairs(args.root, "ade", "train")
    records = train_order([r for r in train if r.id in hashes], 42)[:17]
    if len(records) != 17:
        raise ValueError("Insufficient fitting examples")
    # Every global batch has eight slots. The final batch leaves three ranks empty.
    import ray

    with ray.init(address="local", num_cpus=2, num_gpus=0, include_dashboard=False):
        result = compare(records, hashes)
    result.update(ray=ray.__version__, torch=str(torch.__version__))
    write_json(args.output, result)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
