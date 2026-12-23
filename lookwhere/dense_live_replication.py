"""Optional offline reset audit of the three repeated K72 fits in PR #55.

Authenticate both sets of private receipts. Publish aggregate differences
only. Timing, profiling, shadow diagnostics and run identities are excluded
from numerical parity. All differences are PR #55 minus PR #54.
"""

from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np
import torch

from .dense_audit import digest
from .dense_credit import BATCH, LOCAL, STEPS, cadence, fingerprint
from .dense_credit_cache import _load, rank_order, subset
from .dense_credit_check import check_labels
from .dense_credit_eval import _read_shards
from .dense_credit_labels import _DTYPES, summarize
from .dense_credit_public import LIVE_MEASURED, _COMMIT
from .dense_credit_stats import _METRICS, _group, _percent, paired
from .dense_engine import _checksum
from .dense_overlap import load_overlap
from .dense_ownership_run import bindings
from .dense_parity import _read
from .device_utils import load_state_dict_cpu


# PR #54 release study.json.gz (SHA-256 e41cee8d0c3cd1eb4204196fbe2eeaa90e0d8124cc1acd23b33d47dde7f4c6c3).
# study[seed].jobs[arm].wandb.complete_sha256, including both teacher jobs.
_PUBLISHED = {
    42: {
        "targets": "027d2ec7f6cc808654c4594a50aabe3dd7f024e37f26c170085a403cbd0eb7f3",
        "control": "5bd1026ba87a30bf143822bcca44bdde1aabaeca9d3d8183dc28e7ec4f045280",
        "exchange": "f32ea7b4741e9de352749d14ac474eba12b13cf57f6ec7be3f558eae788ff8d6",
        "replay": "9a1fc25869d70d3acde78347cc2a64e0f4bfe909737fc92f42b51b366b467c7b",
    },
    43: {
        "targets": "4bd98be808b0aa4db8b3fe520bec6160822632d8667f987b1a6ce9b7aa932614",
        "control": "3c4dc3cb2b5720048799c3e3efa3b83b4554e5e82559acf01f3902458866f562",
        "exchange": "260ebea08613b3a12463e0294a495765bcda7a2b13070c78421d368ddd7b4722",
        "replay": "675389c2a9dc2d27856dfd8940fdc3d4ed66cc70702fefe58824ce137ff3ca81",
    },
}
_ARMS = ("control", "exchange", "replay")
_COUNTS = ("intersection", "union", "correct", "pixels", "hits", "targets")
_HISTORY = ("task_ce", "pair_loss", "grad_norm", "step_matches", "pixels", "active")
_ROOT = Path(__file__).resolve().parents[1]


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


@dataclass
class _Job:
    root: Path
    sha: str
    done: dict
    history: list

    @property
    def cfg(self):
        return self.done["config"]


def _seal(root: Path, expected: str | None) -> str:
    # Launcher paths are relative to each study's original checkout, not cwd.
    seal = root.parent / "confirmed.sha256"
    _require(seal.is_file() and root.with_suffix(".status").read_text().strip() == "0",
             "Incomplete credit job")
    sha, filename = seal.read_text().strip().split(maxsplit=1)
    path = root / "complete.json"
    name = Path(filename)
    relative = Path("personal") / root.parent.name / root.name / path.name
    bound = name.resolve() == path.resolve() if name.is_absolute() else name == relative
    _require(bound and _checksum(path) == sha, "Invalid completion seal")
    _require(expected is None or sha == expected, "Unrecognized PR #54 completion")
    return sha


def _job(base: Path, series: str, seed: int, arm: str) -> _Job:
    old = series == "pr54"
    root = base / f"{series}-{arm}{seed}" / f"credit-{seed}"
    sha = _seal(root, _PUBLISHED[seed][arm] if old else None)
    done = _read(root / "complete.json")
    cfg = done["config"]
    role = "targets" if arm == "targets" else "train"
    commit = _COMMIT if old else LIVE_MEASURED
    protocol = "replay-credit" if old else "live-replay"
    _require(cfg["commit"] == commit == (root.parent / "commit").read_text().strip()
             and cfg["registration_sha256"] == _checksum(_ROOT / "docs" / f"{protocol}.md")
             and cfg["lock_sha256"] == _checksum(_ROOT / "uv.lock")
             and cfg["seed"] == seed and cfg["arm"] == arm and cfg["role"] == role
             and cfg.get("study", "pr54") == series and cfg["steps"] == STEPS
             and cfg["cadence"] == (0 if role == "targets" else cadence(arm))
             and cfg == _read(root / "config.json") == _read(root / "run.json"),
             "Different study, schedule or configuration")
    for field in ("history", "metrics", "profiles"):
        _require(_checksum(root / f"{field}.json") == done[field + "_sha256"], "Changed job evidence")
    _require(_read(root / "metrics.json") == dict(config=cfg, metrics=done["metrics"])
             and done["bindings_sha256"] == digest(bindings(root)), "Changed metrics or bindings")
    history = _read(root / "history.json")
    _require(set(history) == {role} and [row["index"] for row in history[role]] == list(range(STEPS)),
             "Incomplete or reordered history")
    return _Job(root, sha, done, history[role])


def _labels(job, train):
    record = _read(job.root / "labels.json")
    common = record["common"]
    _require(digest(record) == job.done["labels_sha256"] and len(record["shards"]) == 4
             and all(job.cfg[k] == v for k, v in common.items()), "Wrong teacher cache")
    blocks = []
    for rank, pin in enumerate(record["shards"]):
        path = job.root / f"decisions-{rank}.npz"
        _require(_checksum(path) == pin, "Changed teacher shard")
        block = _load(path, rank, rank_order(train, rank, STEPS), common)
        _require(block.keys() == _DTYPES.keys(), "Unknown label columns")
        blocks.append(block)
    _require(check_labels(train, blocks, job.history) == job.cfg["seed"], "Changed decision schedule")
    # Interleave rank-local batches before selecting the scheduled exposures.
    full = {k: np.stack([b[k].reshape(STEPS, LOCAL) for b in blocks], axis=1).reshape(-1)
            for k in _DTYPES}
    primary = subset(full, np.arange(STEPS * BATCH) // BATCH % 8 == 0)
    for name, rows in (("full", full), ("primary", primary)):
        summary = summarize(rows)
        _require(summary == record[name] and all(job.done["metrics"][f"{name}/{k}"] == v
                                                 for k, v in summary.items()), "Wrong target summary")
    return dict(full=full, primary=primary)


def _cache(a, b):
    """Compare aligned decisions, including rejected rows and FP32 signed zeros."""
    changed = {}
    for name, dtype in _DTYPES.items():
        x, y = a[name], b[name]
        _require(x.shape == y.shape and x.dtype == y.dtype == dtype, "Incompatible cache columns")
        if dtype == np.float32:
            x, y = x.view(np.int32), y.view(np.int32)
        changed[name] = int(np.count_nonzero(x != y))
    old, new = (d["exchange"] != 0 for d in (a, b))
    maxima = {k: float(np.abs(a[k].astype(float) - b[k]).max()) for k in ("delta_ex", "delta_rp")}
    return dict(exact=not any(changed.values()), attempts=len(old), accepted54=int(old.sum()),
                accepted55=int(new.sum()), acceptance_changed=int(np.count_nonzero(old != new)),
                changed=changed, max_abs=maxima)


def _checkpoint(job):
    path = job.root / "selector.pt"
    _require(_checksum(path) == job.done["selector_sha256"], "Changed selector checkpoint")
    saved = load_state_dict_cpu(path)
    head, opt = saved["probe"], saved["optimizer"]
    params = opt["state"]
    group, = opt["param_groups"]
    _require(saved["identity"] == digest(job.cfg) and saved["cursor"] == STEPS
             and fingerprint(head) == job.done["final_sha256"] != job.cfg["initial_sha256"]
             and len(params) == len(head) and set(group["params"]) == set(params)
             and all(group[k] == v for k, v in dict(lr=3e-5, weight_decay=.01, betas=(.9, .999),
                                                   eps=1e-8, amsgrad=False, maximize=False).items())
             and all(p["step"].item() == STEPS and all(torch.isfinite(p[k]).all()
                     for k in ("exp_avg", "exp_avg_sq")) for p in params.values()),
             "Wrong selector identity or optimizer boundary")
    return head


def _head(a, b):
    _require(a and a.keys() == b.keys(), "Different head parameters")
    count = changed = changed_tensors = 0
    peak = squares = 0.
    for k in a:
        x, y = a[k], b[k]
        _require(x.shape == y.shape and x.dtype == y.dtype == torch.float32
                 and torch.isfinite(x).all() and torch.isfinite(y).all(), "Incompatible head tensors")
        diff = y.double() - x.double()
        bits = int((x.contiguous().view(torch.int32) != y.contiguous().view(torch.int32)).sum())
        count += x.numel()
        changed += bits
        changed_tensors += int(bits > 0)
        peak = max(peak, float(diff.abs().max()))
        squares += float(diff.square().sum())
    return dict(exact=changed == 0, tensors=len(a), changed_tensors=changed_tensors,
                scalars=count, changed_scalars=changed, max_abs=peak, rms=math.sqrt(squares / count),
                l2=math.sqrt(squares))


def _verify_training(job, teacher, full):
    arm = job.cfg["arm"]
    expected = dict(teacher.cfg, arm=arm, role="train", cadence=cadence(arm),
                    labels_sha256=teacher.done["labels_sha256"])
    _require(job.cfg == expected and job.done["labels_sha256"] == expected["labels_sha256"],
             "Changed teacher, initialization or fit configuration")
    h = job.history
    probes = [i for i, row in enumerate(h) if any(k.startswith("shadow_") for k in row)]
    observed = arm == "control" and job.cfg.get("study") == "pr55"
    _require(probes == ([0, 136, 280, 424, 560] if observed else [])
             and all(h[i].get("shadow_update") == i and h[i].get("shadow_state_unchanged") == 1
                     for i in probes), "Missing or displaced shadow reset")
    take = (full["exchange"] != 0).reshape(STEPS, BATCH).sum(axis=1)
    take[(np.arange(STEPS) % 8 != 0) | (arm == "control")] = 0
    _require([r["active"] for r in h] == take.tolist() and h[0]["step_matches"] == BATCH
             and all(0 < r["pixels"] <= BATCH * 518**2 and 0 <= r["step_matches"] <= BATCH
                     and (r["active"] or r["pair_loss"] == 0)
                     and all(0 <= r[k] < math.inf for k in _HISTORY) for r in h),
             "Invalid training trace or exposure")
    pixels, active = sum(r["pixels"] for r in h), int(take.sum())
    values = dict(updates=STEPS, exposures=BATCH * STEPS, pixels=pixels, active=active,
                  task_ce=sum(r["task_ce"] * r["pixels"] for r in h) / pixels,
                  pair_loss=sum(r["pair_loss"] * r["active"] for r in h) / max(1, active),
                  matched_slots=sum(r["step_matches"] for r in h) / (STEPS * BATCH),
                  grad_mean=float(np.mean([r["grad_norm"] for r in h])),
                  grad_max=max(r["grad_norm"] for r in h))
    _require(all(math.isclose(v, job.done["metrics"]["train/" + k], rel_tol=1e-12)
                 for k, v in values.items()), "History differs from training summary")


def _history(a, b):
    """Compare the actual training updates excluding clocks and PR #55 shadow fields."""
    _require([r["pixels"] for r in a] == [r["pixels"] for r in b], "Different supervised exposures")
    changed = {k: sum(x[k] != y[k] for x, y in zip(a, b, strict=True)) for k in _HISTORY}
    first = next((i for i, (x, y) in enumerate(zip(a, b, strict=True))
                  if any(x[k] != y[k] for k in _HISTORY)), None)
    return dict(exact=first is None, first_changed_step=first, changed_steps=changed,
                updates=len(a), exposures=len(a) * BATCH, pixels=sum(r["pixels"] for r in a),
                active54=sum(r["active"] for r in a), active55=sum(r["active"] for r in b),
                shadow_resets=sum(r.get("shadow_state_unchanged", 0) for r in b),
                initial_task_ce_equal=a[0]["task_ce"] == b[0]["task_ce"],
                initial_pair_loss_equal=a[0]["pair_loss"] == b[0]["pair_loss"])


def _evaluation(job, keys, scenes, readout):
    proof = _read(job.root / "evaluation.json")
    _require(digest(proof) == job.done["evaluation_sha256"]
             and proof["calibration_order"] == digest(keys) == job.cfg["calibration_order"]
             and proof["scene_order"] == digest(scenes) and proof["readout_sha256"] == readout
             and proof["head_sha256"] == job.done["final_sha256"]
             and all(job.done["metrics"][k] == v for k, v in proof["metrics"].items()),
             "Evaluation identity or metrics mismatch")
    data, pins = _read_shards(job.root, keys, job.cfg["seed"], False)
    _require(all(proof[k] == v for k, v in pins.items())
             and all(data[k].sum() == proof[k] for k in ("pixels", "correct"))
             and np.isfinite(data["scores"]).all(), "Wrong evaluation shards or counts")
    # The shared loader verifies the hashes' format then discards them.
    for name in ("features", "masks"):
        data[name] = np.empty(len(keys), dtype="U64")
    for rank in range(4):
        with np.load(job.root / f"evaluation-{rank}.npz", allow_pickle=False) as z:
            for name in ("features", "masks"):
                data[name][rank::4] = z[name]
    return data, proof


def _identity(a, b):
    def changes(x, y):
        return int((x != y).reshape(len(x), -1).any(axis=1).sum())

    counts = {k: changes(a[k], b[k]) for k in (*_COUNTS, "sites", "features", "masks")}
    same_counts = (a["intersection"] == b["intersection"]).all(axis=1) & (a["union"] == b["union"]).all(axis=1)
    _require(np.all(same_counts | (a["masks"] != b["masks"])),
             "Identical mask hashes with inconsistent class counts")
    counts["mask_counts"] = int((~same_counts).sum())
    counts["masks_with_same_counts"] = int(((a["masks"] != b["masks"]) & same_counts).sum())
    counts["scores"] = changes(a["scores"].view(np.int32), b["scores"].view(np.int32))
    different = (np.sort(a["sites"], axis=1) != np.sort(b["sites"], axis=1)).any(axis=1)
    _require(np.all(different | (a["hits"] == b["hits"])), "Identical sets with inconsistent coverage")
    counts["sets"] = int(different.sum())
    return dict(exact=not any(counts.values()), images=len(a["pixels"]), changed_images=counts)


def _quality(a, b, scenes):
    """Nominal scene intervals for PR #55 minus PR #54. Identical inputs cancel in every draw."""
    if all(np.array_equal(a[k], b[k]) for k in _COUNTS):
        scores = _percent(_group(b, a, scenes).sum(axis=0))[0]
        return {k: dict(pr54=float(v), pr55=float(v), delta=0., low=0., high=0.)
                for k, v in zip(_METRICS, scores, strict=True)}
    return {k: dict(pr54=r["b"], pr55=r["a"], delta=r["delta"], low=r["low"], high=r["high"])
            for k, r in paired(b, a, scenes, draws=20_000, seed=42).items()}


def _receipts(a, b):
    return dict(pr54_sha256=a.sha, pr55_sha256=b.sha)


def _reset(a, b, train, keys, source, path):
    """Bind each input digest to its own measured commit before comparing designs."""
    expected = dict(a.cfg, study="pr55", commit=LIVE_MEASURED,
                    registration_sha256=b.cfg["registration_sha256"],
                    inputs_sha256=digest(dict(source["config"], commit=LIVE_MEASURED)))
    _require(a.cfg["inputs_sha256"] == digest(dict(source["config"], commit=_COMMIT))
             and a.cfg["train_order"] == digest([row.id for row in train])
             and a.cfg["calibration_order"] == digest(keys)
             and a.cfg["readout_sha256"] == _checksum(path)
             and digest(b.cfg) == digest(expected), "Unmatched initialization, inputs or teacher")
    reader = load_state_dict_cpu(path)
    _require(reader["cursor"] == STEPS and reader["identity"] == source["provenance"]["shared"]["receipt"]["identity"],
             "Different initial teacher readout")
    return dict(initial_equal=True, train_order_equal=True, calibration_order_equal=True,
                fit_images=len(train), calibration_images=len(keys),
                readout_equal=True, inputs_equal=True, receipts=_receipts(a, b),
                readout_tensor_sha256=fingerprint(reader["probe"]))


def _compare_fit(jobs, teachers, caches, keys, scenes, readout):
    for job, teacher, cache in zip(jobs, teachers, caches, strict=True):
        _verify_training(job, teacher, cache["full"])
    a, b = jobs
    history = _history(a.history, b.history)
    head = _head(_checkpoint(a), _checkpoint(b))
    x, old = _evaluation(a, keys, scenes, readout)
    y, new = _evaluation(b, keys, scenes, readout)
    _require(all(old[k] == new[k] for k in ("pr53_score_sha256", "pr53_probe_sha256", "frozen")),
             "Different PR #53 frozen reference")
    evaluation = _identity(x, y)
    quality = _quality(x, y, scenes)
    for job, series in zip(jobs, ("pr54", "pr55"), strict=True):
        _require(all(math.isclose(row[series], job.done["metrics"][f"eval/{k}_pct"], rel_tol=1e-12)
                     for k, row in quality.items()), "Quality disagrees with receipt")
    # These fields compare the fitted policy to its original frozen selector.
    reference = {k: dict(pr54=a.done["metrics"][k], pr55=b.done["metrics"][k])
                 for k in ("train/matched_slots", "eval/changed_sets", "eval/changed_orders",
                           "eval/mean_changed_sites")}
    _require(all(type(v) in (int, float) and math.isfinite(v) for row in reference.values() for v in row.values()),
             "Invalid frozen reference metrics")
    return dict(exact=history["exact"] and head["exact"] and evaluation["exact"],
                receipts=_receipts(a, b), history=history, head=head, evaluation=evaluation,
                quality=quality, frozen=reference)


def replication(base: Path, prior: Path) -> dict:
    """Audit sealed PR #55 repeats against the published PR #54 completions.

    Supply the two personal/ directories. Skip this optional call entirely
    when the prior archive is unavailable. Reject incomplete or unpaired
    evidence. A valid numerical difference is reported and never changes
    the PR #55 decision. Quality deltas are new minus prior in pp with
    descriptive 95% intervals conditional on the two fitted heads.
    """
    from .dense_credit_report import _common

    groups = load_overlap(base / "ade-neighbors", audit=base / "ade-audit")
    by_seed, seen = {}, set()
    for seed in (42, 43):
        def jobs(arm):
            pair = (_job(prior, "pr54", seed, arm), _job(base, "pr55", seed, arm))
            for job in pair:
                run = job.done["run_id"]
                _require(run and run not in seen, "Duplicate replication job")
                seen.add(run)
            return pair

        teachers = jobs("targets")
        train, keys, scenes, source = _common(base, groups, seed)
        path = base / f"pr44-rfast{seed}" / f"pilot-{seed}" / "readout.pt"
        reset = _reset(*teachers, train, keys, source, path)
        caches = [_labels(t, train) for t in teachers]
        cache = {k: _cache(caches[0][k], caches[1][k]) for k in ("full", "primary")}
        arms = {arm: _compare_fit(jobs(arm), teachers, caches, keys, scenes, reset["readout_tensor_sha256"])
                for arm in _ARMS}
        exact = all(r["exact"] for r in (*cache.values(), *arms.values()))
        by_seed[str(seed)] = dict(reset=reset, cache=cache, arms=arms, exact=exact)
    return dict(pr54_commit=_COMMIT, pr55_commit=LIVE_MEASURED, by_seed=by_seed,
                exact=all(row["exact"] for row in by_seed.values()))
