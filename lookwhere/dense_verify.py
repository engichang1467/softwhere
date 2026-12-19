"""Check the training-only dense replay against an interrupted or complete reference.

Run on the experiment host. The JSON output contains only aggregate counts, timings
and digests. Do not publish the input directories or individual site assignments.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .dense_analysis import _validate
from .dense_audit import digest
from .dense_burst import _equal
from .dense_parity import _inputs, _read, _shards
from .dense_operating_point import BUDGETS
from .dense_protocol import ADE_GROUPS_SHA256, ADE_SHA256
from .dense_recovery import readout_identity


def _check_config(config):
    required = dict(mode="pilot", evaluation_split="train_calibration", world_size=4,
                    common_allocation=True, registration_sha256=None, batch=32,
                    train_count=18176, eval_count=2019, train_k=72, eval_k=list(BUDGETS),
                    ade_sha256=ADE_SHA256, groups_sha256=ADE_GROUPS_SHA256, epochs=1)
    if config["seed"] not in (42, 43) or any(config[k] != v for k, v in required.items()):
        raise ValueError("Expected a complete five-budget training-only pilot")


def _receipt(root):
    """A torchrun exit of zero alone can hide a late Ray traceback."""
    receipt = root.parent / "confirmed.sha256"
    sha = hashlib.sha256((root / "complete.json").read_bytes()).hexdigest()
    if (not receipt.is_file() or receipt.read_text().split()[:1] != [sha]
            or root.with_suffix(".status").read_text().strip() != "0"):
        raise ValueError("Missing or invalid study launcher receipt")


def _fit_cursor(root, resumed, *, score_only=False):
    for rank in range(4):
        row = _read(root / f"fit-time-{rank}.json")
        if score_only and (row.get("phase") != "restore" or row.get("updates") != 0 or resumed != 568):
            raise ValueError("Missing zero-update restoration receipt")
        if (row["rank"] != rank or row["resumed_step"] != resumed
                or len(row["input_wait_s"]) != 568 - resumed):
            raise ValueError(f"Unexpected fit history for rank {rank}")


def _compare_state(first, second):
    for name in ("probe", "optimizer", "cursor"):
        if not _equal(first[name], second[name]):
            raise ValueError(f"Different {name} state")
    states = first["optimizer"]["state"]
    if (first["cursor"] != 568 or len(states) != 2
            or any(float(row["step"]) != 568 for row in states.values())):
        raise ValueError("Incomplete readout or AdamW history")


def _check_cell(root, config, identity, k, report):
    merged = _shards(root, k, identity, config, report)
    candidate = f"t2{config['seed']}_d2"
    ids, methods, counts, sites, _ = _validate(merged, candidate)
    analysis = report["analysis"]
    panel = analysis["splits"]["calibration"]
    expected = 37 if k == 72 else 13
    if (len(ids) != 2019 or len(methods) != expected or sites.shape[-1] != k
            or counts.shape[-1] != 150 or report["policies"] != expected
            or report["images"] != len(ids) or analysis["study"] != "train_calibration"
            or analysis["candidate"] != candidate or analysis["k"] != k
            or set(panel["methods"]) != set(methods)
            or set(report["coverage"]["methods"]) != set(methods)
            or panel["images"] != len(ids) or panel["scene_sensitivity"]["units"] != 2010):
        raise ValueError(f"Incomplete calibration panel at K={k}")
    if len(report["timing"]) != 4:
        raise ValueError("Missing scoring rank")
    for rank, t in enumerate(report["timing"]):
        if (t["rank"] != rank or len(t["batch_s"]) != 64
                or t != _read(root / f"k{k}-time-{rank}.json")):
            raise ValueError(f"Incomplete timing for rank {rank} at K={k}")
    return merged


def _reference(root, checkpoint_sha256):
    if checkpoint_sha256 is None:
        return _inputs(root)
    config = _read(root / "run.json")
    with (root / "readout.pt").open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != checkpoint_sha256:
        raise ValueError("Wrong interrupted checkpoint digest")
    # Only the first four budgets completed before the PR 44 interruption.
    # Never manufacture a completion marker or include the partial fifth budget.
    partial = {str(k): _read(root / f"k{k}-report.json") for k in BUDGETS[:-1]}
    return config, partial, None, digest([config, actual])


def verify(reference, trial, *, checkpoint_sha256=None):
    """Check recovery with a trusted digest, or two complete compatible fits."""
    recovery = checkpoint_sha256 is not None
    _receipt(trial)
    if not recovery:
        _receipt(reference)
    a, left, _, aid = _reference(reference, checkpoint_sha256)
    b, right, _, bid = _inputs(trial)
    for config in (a, b):
        _check_config(config)
    if recovery:
        if "score_source" in b:
            # _inputs has validated the current config against this copy and
            # bound the trial's actual readout bytes to the pinned SHA.
            same = (a == _read(trial / "source.json")
                    and b["score_source"]["readout_sha256"] == checkpoint_sha256)
        else:
            same = a == b and aid == bid
        if not same or a["seed"] != 42:
            raise ValueError("Recovery changed the checkpoint or its configuration")
        _fit_cursor(reference, 0)
        _fit_cursor(trial, 568, score_only="score_source" in b)
    else:
        # Compare a fresh fit with either an original fit or a score-only replay.
        timing = _read(reference / "fit-time-0.json")
        if timing["resumed_step"] not in (0, 568):
            raise ValueError("Partially resumed reference")
        _fit_cursor(reference, timing["resumed_step"], score_only="score_source" in a)
        _fit_cursor(trial, 0, score_only="score_source" in b)
        execution = {"commit", "loader", "workers", "retain_pixels", "transfer_window", "profile_fit", "score_source"}
        differences = [k for k in (a.keys() | b.keys()) - execution if k not in a or k not in b or a[k] != b[k]]
        if differences:
            raise ValueError(f"Unmatched inputs: {sorted(differences)}")
    models = []
    for root, config in ((reference, a), (trial, b)):
        model = torch.load(root / "readout.pt", weights_only=True, map_location="cpu")
        checksum = hashlib.sha256((root / "readout.pt").read_bytes()).hexdigest()
        if model["identity"] != readout_identity(root, config, checksum):
            raise ValueError("Wrong model identity")
        models.append(model)
    _compare_state(*models)

    checks = {}
    for k in BUDGETS:
        current = right[str(k)]
        y = _check_cell(trial, b, bid, k, current)
        old = left.get(str(k))
        if old is not None:
            x = _check_cell(reference, a, aid, k, old)
            if (any(not np.array_equal(x[f], y[f]) for f in ("ids", "methods", "sites", "counts"))
                    or any(old[f] != current[f] for f in ("predictions_sha256", "analysis", "coverage"))):
                raise ValueError(f"Calibration parity failed at K={k}")
        checks[k] = dict(images=len(y["ids"]), policies=len(y["methods"]),
                         matched_reference=old is not None,
                         ordered_sites=current["selection_sha256"], masks=current["predictions_sha256"])
    return dict(seed=b["seed"], mode="recovery" if recovery else "pair", cursor=568,
                reference_commit=a["commit"], trial_commit=b["commit"], budgets=checks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("trial", type=Path)
    parser.add_argument("--checkpoint-sha256", help="Trusted SHA256 for the interrupted seed-42 run")
    print(json.dumps(verify(**vars(parser.parse_args())), indent=2))
