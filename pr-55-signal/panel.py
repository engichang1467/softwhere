"""Authenticate the sealed PR55 panels without starting a model or network client."""

import gzip
import json
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np

from lookwhere import dense_credit_report as report
from lookwhere.dense_credit_cache import cached, rank_order
from lookwhere.dense_credit_reference import _components
from lookwhere.dense_live_report import diagnostics


STUDY_SHA256 = "2199d6319bef178ceddaa42077f5df7fea8788d11fc337bde295b27c2461337a"
REPORTER = "1cab1f00cfb1ea75f88a5928be8f99aabc306014"
FIT_COMMIT = "c583ad3669ad604064f18c21d9131d4600e02cee"
STEPS, LOCAL = 568, 8
ARMS = ("control", "exchange", "replay", "live_exchange", "live_replay")


def require(check, message):
    if not check:
        raise ValueError(message)


def receipt(path):
    compressed = Path(path).read_bytes()
    require(sha256(compressed).hexdigest() == STUDY_SHA256, "Unrecognized PR55 public study")
    record = json.loads(gzip.decompress(compressed))
    require(record["commit"] == FIT_COMMIT == report.LIVE_MEASURED, "Incorrect training commit")
    require((record["draws"], record["bootstrap_seed"]) == (20000, 42), "Changed design")
    return record


@dataclass
class Panel:
    # In memory only. Never serialize these private arrays.
    seed: int
    arms: dict
    labels: np.ndarray
    keys: list[str]
    scenes: list[str]
    history: dict
    frozen_active: list[int]
    targets_s: float
    cache: dict
    published: dict


def decisions(root, train, record):
    """Restore the original step-major global batches from four rank-local shards."""
    blocks = [cached(root, rank, rank_order(train, rank, STEPS), record["common"])[0]
              for rank in range(4)]
    data = {name: np.stack([b[name].reshape(STEPS, LOCAL) for b in blocks], axis=1).reshape(-1)
            for name in blocks[0]}
    schedule = np.arange(STEPS * 4 * LOCAL) // (4 * LOCAL) % 8 == 0
    for part, mask in (("primary", schedule), ("full", np.ones_like(schedule))):
        check = report.summarize({k: v[mask] for k, v in data.items()})
        require(check == record[part], "Target reduction changed")
    return data


def load(seed, original, receipts, *, exposures=False):
    """Check signed-off aggregate, W&B readback hashes and ordered private inputs."""
    require(seed in (42, 43), "Unexpected training seed")
    study = original["study"][str(seed)]
    order = ARMS if seed == 42 else ARMS[::-1]
    require(study["order"] == list(order), "Mismatched execution order")
    base = Path("personal")
    groups = report.load_overlap(base / "ade-neighbors", audit=base / "ade-audit")
    train, keys, scenes, source = report._common(base, groups, seed)
    arms = report.references(base, keys, scenes, seed)
    score_dir = base / f"pr53-score{seed}"
    folder = base / "pr50"
    if not folder.exists() and score_dir.is_symlink():
        folder = score_dir.resolve(strict=True).parent / "pr50"
    labels = _components(folder / f"input-{seed}.npz", keys, scenes, seed)
    require(np.array_equal(labels.max(axis=1) + 1, arms["frozen"]["targets"]),
            "Wrong component IDs")
    checked, history = {}, {}

    def verify(arm):
        root, checked[arm] = report.job(seed, arm, receipts, live=True)
        # The released report is pinned above. Match the full job, including
        # event hashes, W&B versioned receipts and independent rank evidence.
        require(json.loads(json.dumps(checked[arm], allow_nan=False)) == study["jobs"][arm],
                f"Receipt mismatch for {arm}")
        return root, checked[arm]["done"]

    verify("smoke")
    root, done = verify("targets")
    cfg = done["config"]
    require(cfg["train_order"] == report.digest([r.id for r in train])
            and cfg["calibration_order"] == report.digest(keys)
            and cfg["inputs_sha256"] == report.digest(dict(source["config"], commit=FIT_COMMIT))
            and cfg["readout_sha256"] == source["provenance"]["shared"]["receipt"]["readout_sha256"],
            "Population, readout or input receipt mismatch")
    record, active, flips = report.label_evidence(root, done, train, cfg)
    require(study["active"] == active and study["flips"] == flips
            and study["labels"] == {k: record[k] for k in ("primary", "full")},
            "Changed decision cache")
    data = decisions(root, train, record)
    for arm in order:
        job_root, result = verify(arm)
        arms[arm], history[arm] = report.verify_fit(
            job_root, result, record, keys, scenes, active)
        if exposures:
            # Keep the score fields only after all evaluation shard digests,
            # head/readout IDs and ordered sites for this cell were checked.
            arms[arm]["scores"] = scores(job_root, keys, result)
        print("Verified", seed, arm, flush=True)
    report._check_history(history, checked, live=True)
    require({k: report._scores(v) for k, v in arms.items()} == study["score"],
            "Score reproduction failed")
    _, extra = diagnostics(history, active["primary"])
    require(extra["live"] == study["live"], "Live outcome mismatch")
    return Panel(seed, arms, labels, keys, scenes, history, active["primary"],
                 done["metrics"]["prep/wall_s"], data, study)


def scores(root, keys, done):
    from io import BytesIO
    fields = np.empty((len(keys), 4, 1369), dtype=np.float32)
    evidence = json.loads((root / "evaluation.json").read_bytes())
    require(report.digest(evidence) == done["evaluation_sha256"], "Evaluation receipt changed")
    for rank, pin in enumerate(evidence["shards"]):
        raw = (root / f"evaluation-{rank}.npz").read_bytes()
        require(sha256(raw).hexdigest() == pin, "Unverified field shard")
        with np.load(BytesIO(raw), allow_pickle=False) as z:
            part = z["scores"]
            require(z["ids"].tolist() == keys[rank::4] and part.shape == fields[rank::4].shape
                    and part.dtype == fields.dtype and np.isfinite(part).all(), "Invalid score field")
            fields[rank::4] = part
    return fields


def align(a, b):
    """Cross-seed matching must preserve IDs, scene membership and component maps."""
    require((a.seed, b.seed) == (42, 43), "Unexpected seed pair")
    require(len(set(a.keys)) == len(set(b.keys)) == len(a.keys) == len(b.keys)
            and set(a.keys) == set(b.keys), "Unpaired images")
    index = {k: i for i, k in enumerate(b.keys)}
    perm = np.array([index[k] for k in a.keys])
    require([b.scenes[i] for i in perm] == a.scenes
            and np.array_equal(a.labels, b.labels[perm])
            and np.array_equal(a.arms["frozen"]["pixels"], b.arms["frozen"]["pixels"][perm]),
            "Scene identity, component identity or pixel support changed")
    return perm
