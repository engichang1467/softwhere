"""Bind ordered outputs to independent full batch-one references, without publishing rows."""

import hashlib
import time

import numpy as np
import torch

from .dense_audit import digest, write_json
from .dense_data import DenseDataset
from .dense_engine import _checksum, _fp32_matmuls
from .dense_hybrid_latency import _rgb
from .dense_mask_request import LABELS, VARIANTS, expected_shapes
from .dense_ownership_run import bindings
from .dense_parity import _read
from .dense_physical import BUDGETS, METHODS, feature_hash
from .dense_physical_audit import valid_interval
from .dense_physical_reference import archived_controls
from .dense_physical_run import load_reference
from .dense_stats import image_counts


COMMIT = "62f5fa9f869f77a504ebf3bd41beaf594d32bf92"
PINS = {42: "b033068a6def666d8c8cdfc3e805585ed4a007b19d780fb32d9697234c125c9d",
        43: "8b10ea1a1fd79582f4e20e9f58546a87ab83a6f73090581d05db3f4534bacd27"}


def reference(archives, source, seed):
    root = archives / f"pr51-b1-r{seed}" / f"physical-{seed}"
    if _checksum(root / "complete.json") != PINS[seed]:
        raise ValueError("Unrecognized physical reference")
    previous = archived_controls(archives, source, seed)
    return load_reference(root, source, previous, seed, COMMIT)


def hardware(root):
    expected = expected_shapes()
    if any(_read(root / f"shape-{rank}.json") != expected for rank in range(4)):
        raise ValueError("Unexpected observations")
    return dict(shapes=expected, chips=bindings(root))


def row_stamp(sites, mask_hash, counts, features=None):
    def array_hash(array):
        return hashlib.sha256(np.ascontiguousarray(array, dtype="<i8")).hexdigest()

    return digest([array_hash(sites), str(mask_hash), array_hash(counts),
                   str(features) if features is not None else None])


def actual(row, target, *, features):
    """Hash the full uint8 image, including void sites. Count non-void predictions."""
    chosen, outputs, stamps = zip(*row, strict=True)
    for ids, y in zip(chosen, outputs, strict=True):
        if (ids.dtype.kind not in "iu" or ids.ndim != 1 or y.dtype != torch.uint8
                or y.device.type != "cpu" or y.shape != (1, 518, 518) or int(y.max()) >= 150):
            raise ValueError("Invalid live output")
    counts = image_counts(torch.cat(outputs), target.expand(len(row), -1, -1), 150)
    return [row_stamp(ids, hashlib.sha256(y.numpy()).hexdigest(), count, stamp if features else None)
            for ids, y, count, stamp in zip(chosen, outputs, counts, stamps, strict=True)]


def expected(truth, i, *, features, budgets=BUDGETS):
    return [row_stamp(truth["sites"][i, j, :width], truth["masks"][i, j], truth["counts"][i, j],
                      truth["features"][i, j] if features else None)
            for j, width in enumerate(budgets.values())]


def pixels(request, dataset, i, rgb):
    ref, target, _ = dataset[i]
    if not torch.equal(ref, request.prepare(rgb)[0]):
        raise ValueError("Different standalone preprocessing")
    return target


def check_graph(request, graphs):
    from .dense_mask_screen import graph_count
    if request.endpoint.replays or graph_count() != graphs:
        raise ValueError("Unexpected reference fallback or warm recompilation")


@torch.no_grad()
@_fp32_matmuls()
def score(request, evaluation, indices, root, info, rank, graphs):
    dataset = DenseDataset(evaluation, "ade")
    local = indices[rank::4]
    rows = []
    start = time.monotonic_ns()
    for j, i in enumerate(local):
        rec = evaluation[i]
        rgb, predictions = _rgb(rec), []
        for label in LABELS:
            ids, mask, features = request.predict(rgb, rec.id, label)
            predictions.append((ids, mask, feature_hash(features)))
        stamps = actual(predictions, pixels(request, dataset, i, rgb), features=True)
        for n, label in enumerate(LABELS):
            if stamps[n] != stamps[n % len(METHODS)]:
                raise ValueError(f"Parity failure at row {i}, arm {label}")
        rows.append((rec.id, stamps))
        if not j or (j+1) % 50 == 0 or j+1 == len(local):
            print(f"Checked parity rank {rank} {j+1}/{len(local)}", flush=True)
    check_graph(request, graphs)
    write_json(root / f"rows-{rank}.json", dict(identity=digest(info), rank=rank,
               count=len(rows), observed=digest(rows), interval=[start, time.monotonic_ns()]))


def score_receipts(root, info, keys, indices, truth):
    if len(set(indices)) != len(indices) or not indices or min(indices) < 0 or max(indices) >= len(keys):
        raise ValueError("Invalid scored indices")
    checks = []
    for rank in range(4):
        proof = _read(root / f"rows-{rank}.json")
        rows = [(keys[i], expected(truth, i, features=True) * len(VARIANTS))
                for i in indices[rank::4]]
        window = proof.get("interval")
        if (not valid_interval(window) or proof != dict(identity=digest(info), rank=rank,
                count=len(rows), observed=digest(rows), interval=window)):
            raise ValueError("Incorrect or incomplete authenticated parity pass")
        checks.append(digest(proof))
    return dict(receipts=checks, metrics={"audit/verified": len(indices) * len(LABELS),
                                        "audit/exact": 1, "audit/unique_images": len(indices)})
