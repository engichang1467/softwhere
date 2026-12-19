"""Check the training-only dense replay against an interrupted or complete reference.

Run on the experiment host. The JSON output contains only aggregate counts, timings
and digests. Do not publish the input directories or individual site assignments.
"""

import argparse
import hashlib
import io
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


def _check_reports(reports, budgets):
    if (not isinstance(reports, dict) or set(reports) != set(map(str, budgets))
            or any(not isinstance(row, dict) for row in reports.values())):
        raise ValueError("Missing or invalid calibration report")


def _distinct_runs(reference, trial):
    if reference.samefile(trial):
        raise ValueError("Use two distinct run directories")
    ids = set()
    for root in (reference, trial):
        metrics = _read(root / "metrics.json")
        if (metrics.get("config") != _read(root / "run.json")
                or metrics.get("result") != _read(root / "complete.json")):
            raise ValueError("Run metrics do not describe this calibration")
        run_id = metrics.get("wandb_id")
        if isinstance(run_id, str) and run_id.strip():
            ids.add(run_id.strip())
    if len(ids) != 2:
        raise ValueError("Expected distinct W&B run identities")


def _restart_cursor(reference, trial, step):
    if (type(step) is not int or not 0 < step < 568 or step % 100 or reference != trial
            or "score_source" in reference):
        raise ValueError("Expected a scheduled fit restart under the same manifest")


def _snapshot(path, sha256, config, step):
    """Authenticate the retained input, independent of the two final fits."""
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha256:
        raise ValueError("Wrong restart snapshot digest")
    saved = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    states = saved["optimizer"]["state"]
    if (saved["identity"] != digest(config) or saved["cursor"] != step
            or len(states) != 2 or any(float(row["step"]) != step for row in states.values())):
        raise ValueError("Restart snapshot does not match manifest or optimizer step")


def verify(reference, trial, *, checkpoint_sha256=None, restart_step=None, restart_snapshot=None):
    """Check recovery with a trusted digest, or two complete compatible fits."""
    recovery = checkpoint_sha256 is not None and restart_step is None
    if ((restart_step is None) != (restart_snapshot is None)
            or (restart_step is not None and not checkpoint_sha256)):
        raise ValueError("Supply the restart step, snapshot and trusted SHA-256 together")
    _receipt(trial)
    if not recovery:
        _receipt(reference)
        _distinct_runs(reference, trial)
    a, left, _, aid = _reference(reference, checkpoint_sha256 if recovery else None)
    b, right, _, bid = _inputs(trial)
    _check_reports(left, BUDGETS[:-1] if recovery else BUDGETS)
    _check_reports(right, BUDGETS)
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
        if restart_step is not None:
            _restart_cursor(a, b, restart_step)
            _snapshot(restart_snapshot, checkpoint_sha256, a, restart_step)
            if timing["resumed_step"] != 0:
                raise ValueError("Expected a fresh reference for a fit restart")
        _fit_cursor(trial, restart_step or 0, score_only="score_source" in b)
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
    mode = "recovery" if recovery else "pair"
    return dict(seed=b["seed"], mode="restart" if restart_step is not None else mode,
                restart_step=restart_step, checkpoint_sha256=checkpoint_sha256, cursor=568,
                reference_commit=a["commit"], trial_commit=b["commit"], budgets=checks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("trial", type=Path)
    parser.add_argument("--checkpoint-sha256", help="Trusted SHA256 of the interrupted or intermediate checkpoint")
    parser.add_argument("--restart-step", type=int, help="Scheduled cursor for a same-manifest fit restart")
    parser.add_argument("--restart-snapshot", type=Path, help="Retained readout.pt from the interrupted fit")
    print(json.dumps(verify(**vars(parser.parse_args())), indent=2))
