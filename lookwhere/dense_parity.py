"""Compare completed training-only calibrations without publishing individual images."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from .dense_audit import digest
from .dense_engine import merge_ranks
from .dense_recovery import readout_identity


def _read(path):
    return json.loads(path.read_bytes())


def _inputs(root):
    config, outcome, report = [_read(root / f"{key}.json") for key in ("run", "complete", "scoring")]
    with (root / "readout.pt").open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    if (config["mode"] != "pilot" or outcome["mode"] != "pilot" or outcome["identity"] != digest(config)
            or sha != outcome["readout_sha256"] or digest(report) != outcome["scoring_sha256"]
            or set(report) != set(map(str, config["eval_k"]))):
        raise ValueError("Incomplete or corrupt calibration")
    model = torch.load(root / "readout.pt", map_location="cpu", weights_only=True)
    identity = readout_identity(root, config, sha)
    if model["identity"] != identity or model["cursor"] != math.ceil(config["train_count"] / config["batch"]):
        raise ValueError("Unexpected probe identity or cursor")
    return config, report, model["probe"], digest([config, sha])


def _shards(root, k, identity, config, result):
    paths = [root / f"k{k}-rank{i}.npz" for i in range(config["world_size"])]
    shards = []
    for path in paths:
        with np.load(path, allow_pickle=False) as shard:
            shards.append(shard["ids"].tolist())
    width = config["batch"] // config["world_size"]
    ids = [key for i in range(0, max(map(len, shards)), width) for part in shards for key in part[i:i+width]]
    if len(ids) != config["eval_count"] or digest(ids) != config["evaluation_order_sha256"]:
        raise ValueError("Unexpected image count")
    merged = merge_ranks(paths, ids, identity=identity, k=k)
    if (merged["shard_sha256"] != result["shard_sha256"]
            or merged["selection_sha256"] != result["selection_sha256"]
            or digest([rank["predictions_sha256"] for rank in result["timing"]]) != result["predictions_sha256"]):
        raise ValueError("Rank digest mismatch")
    return merged


def compare(reference, candidate):
    a, left, first, first_id = _inputs(reference)
    b, right, last, last_id = _inputs(candidate)
    exclude = {"loader", "workers", "score_chunk", "policy_batch", "metric_workers", "profile_policy",
               "profile_fit", "retain_pixels", "transfer_window"}
    if any(a[key] != b[key] for key in (a.keys() | b.keys()) - exclude):
        raise ValueError("Mismatched calibration inputs")
    if first.keys() != last.keys() or not all(torch.equal(first[k], last[k]) for k in first):
        raise ValueError("Mismatched probe weights")
    report = {}
    for k in a["eval_k"]:
        old, new = left[str(k)], right[str(k)]
        x = _shards(reference, k, first_id, a, old)
        y = _shards(candidate, k, last_id, b, new)
        if not all(np.array_equal(x[key], y[key]) for key in ("methods", "ids", "sites")):
            raise ValueError(f"K={k} sites or policies differ")
        changes = int(np.count_nonzero(x["counts"] != y["counts"]))
        if old["predictions_sha256"] != new["predictions_sha256"] or changes:
            raise ValueError(f"K={k} mask parity failed ({changes} changed count entries)")
        report[k] = dict(images=len(x["ids"]), policies=len(x["methods"]),
                         prediction_hash=old["predictions_sha256"], site_hash=old["selection_sha256"],
                         reference_s=old["multi_policy_seconds"], candidate_s=new["multi_policy_seconds"])
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.reference, args.candidate), indent=2))
