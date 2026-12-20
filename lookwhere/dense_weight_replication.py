"""Offline full-cadence PR #56 versus #54 replication. Aggregate outputs only."""

import math
from pathlib import Path
import re

import numpy as np

from . import dense_live_replication as audit
from .dense_audit import digest
from .dense_credit import BATCH, STEPS, fingerprint
from .dense_credit_protocol import FROZEN, RETENTION, WEIGHT
from .dense_credit_readback import _weight_scope
from .dense_engine import _checksum
from .dense_live_replication import _Job, _require
from .dense_overlap import load_overlap
from .dense_ownership_run import bindings
from .dense_parity import _read
from .dense_weight_audit import _check
from .device_utils import load_state_dict_cpu


_ARMS = ("control", "exchange1", "replay1")
# PR #54 study.json.gz SHA-256 e41cee8d0c3cd1eb4204196fbe2eeaa90e0d8124cc1acd23b33d47dde7f4c6c3
# study[seed].jobs[arm].wandb.complete_sha256. Teacher and control share the PR #55 pins.
_PUBLISHED = {
    42: dict(targets=audit._PUBLISHED[42]["targets"], control=audit._PUBLISHED[42]["control"],
             exchange1="7529db9e74d222de00ee08b878343cd5fd7db877a52532db9c2d9683afd883ef",
             replay1="51060bf3ad866ebcdbb533a15ace761388063e77afc0f071414fa822c24881c0"),
    43: dict(targets=audit._PUBLISHED[43]["targets"], control=audit._PUBLISHED[43]["control"],
             exchange1="99660fdbf3049168c3ee9192defe1b2007a9f26e5105fcfe91f15b383d77339c",
             replay1="fe559a1451cdc15fae30cdf1ef42d6f49778ccfd69dee30fa0afe1b8448a7e66"),
}


def _job(base, study, seed, arm, commit):
    root = base / f"{study.series}-{arm}{seed}" / f"credit-{seed}"
    pin = _PUBLISHED[seed][arm] if study == FROZEN else None
    sha = audit._seal(root, pin)
    done = _read(root / "complete.json")
    cfg = done["config"]
    role = "targets" if arm == "targets" else "train"
    _require(cfg["commit"] == commit == (root.parent / "commit").read_text().strip()
             and cfg["registration_sha256"] == _checksum(audit._ROOT / "docs" / f"{study.document}.md")
             and cfg["lock_sha256"] == _checksum(audit._ROOT / "uv.lock")
             and cfg.get("study", "pr54") == study.series and cfg["seed"] == seed
             and cfg["arm"] == arm and cfg["role"] == role and cfg["steps"] == STEPS
             and cfg["cadence"] == study.period(arm)
             and cfg == _read(root / "config.json") == _read(root / "run.json"),
             "Wrong study, revision or schedule")
    for name in ("history", "metrics", "profiles"):
        _require(_checksum(root / f"{name}.json") == done[name + "_sha256"], "Changed job evidence")
    _require(_read(root / "metrics.json") == dict(config=cfg, metrics=done["metrics"])
             and done["bindings_sha256"] == digest(bindings(root)), "Changed metrics or bindings")
    history = _read(root / "history.json")
    if study == WEIGHT:
        _weight_scope(cfg, done["metrics"], history)
    if study == RETENTION:
        from .dense_retention_audit import verify_scope

        verify_scope(cfg, done["metrics"], history)
    _require(set(history) == {role} and [r["index"] for r in history[role]] == list(range(STEPS)),
             "Incomplete or reordered history")
    return _Job(root, sha, done, history[role])


def _receipts(a, b):
    return {"pr54_sha256": a.sha, b.cfg["study"] + "_sha256": b.sha}


def _reset(a, b, train, keys, source, path, study=WEIGHT):
    # Normalize only the prospective study, registration and measured revision.
    commit = b.cfg["commit"]
    expected = dict(a.cfg, study=study.series, commit=commit, registration_sha256=b.cfg["registration_sha256"],
                    inputs_sha256=digest(dict(source["config"], commit=commit)))
    if study == RETENTION:
        from .dense_retention_audit import CONFIG

        expected.update(CONFIG)
    _require(a.cfg["inputs_sha256"] == digest(dict(source["config"], commit=audit._COMMIT))
             and a.cfg["train_order"] == digest([r.id for r in train])
             and a.cfg["calibration_order"] == digest(keys) and a.cfg["readout_sha256"] == _checksum(path)
             and digest(b.cfg) == digest(expected), "Unmatched inputs, order or initial teacher")
    reader = load_state_dict_cpu(path)
    _require(reader["cursor"] == STEPS and reader["identity"] == source["provenance"]["shared"]["receipt"]["identity"],
             "Wrong frozen readout")
    return dict(initial_equal=True, train_order_equal=True, calibration_order_equal=True,
                fit_images=len(train), calibration_images=len(keys), readout_equal=True, inputs_equal=True,
                receipts=_receipts(a, b), readout_tensor_sha256=fingerprint(reader["probe"]))


def _cache(a, b, study=WEIGHT):
    result = audit._cache(a, b)
    suffix = study.series[2:]
    result["accepted" + suffix] = result.pop("accepted55")
    x, y = (data["exchange"] * data["replay"] == -1 for data in (a, b))
    result["flips" + suffix] = int(y.sum())
    result.update(flips54=int(x.sum()),
                  flip_membership_changed=int(np.count_nonzero(x != y)))
    return result


def _verify_fit(job, teacher, full):
    arm = job.cfg["arm"]
    expected = dict(teacher.cfg, role="train", arm=arm, cadence=int(arm != "control"),
                    labels_sha256=teacher.done["labels_sha256"])
    _require(digest(job.cfg) == digest(expected) and job.done["labels_sha256"] == expected["labels_sha256"],
             "Unpaired teacher or training configuration")
    ex, rp = (full[k].reshape(STEPS, BATCH) for k in ("exchange", "replay"))
    rows = job.history
    for i, row in enumerate(rows):
        n, d = int(np.count_nonzero(ex[i])), int((ex[i] * rp[i] == -1).sum())
        if job.cfg.get("study") == "pr56":
            _check(row, i, arm, n, d)
        _require(row["active"] == (0 if arm == "control" else n)
                 and (row["active"] or row["pair_loss"] == 0)
                 and 0 < row["pixels"] <= BATCH * 518**2 and 0 <= row["step_matches"] <= BATCH
                 and all(0 <= row[k] < math.inf for k in audit._HISTORY), "Invalid every-step exposure")
    _require(rows[0]["step_matches"] == BATCH, "Different starting layout")
    pixels, active = (sum(r[k] for r in rows) for k in ("pixels", "active"))
    totals = dict(updates=STEPS, exposures=BATCH * STEPS, pixels=pixels, active=active,
                  task_ce=sum(r["task_ce"] * r["pixels"] for r in rows) / pixels,
                  pair_loss=sum(r["pair_loss"] * r["active"] for r in rows) / max(1, active),
                  matched_slots=sum(r["step_matches"] for r in rows) / (STEPS * BATCH),
                  grad_mean=float(np.mean([r["grad_norm"] for r in rows])),
                  grad_max=max(r["grad_norm"] for r in rows))
    _require(all(math.isclose(v, job.done["metrics"]["train/" + k], rel_tol=1e-12)
                 for k, v in totals.items()), "Wrong training summary")


def _compare_fit(jobs, teachers, caches, keys, scenes, readout):
    for job, teacher, full in zip(jobs, teachers, caches, strict=True):
        _verify_fit(job, teacher, full)
    a, b = jobs
    history = audit._history(a.history, b.history)
    name = b.cfg["study"]
    history["active" + name[2:]] = history.pop("active55")
    del history["shadow_resets"]
    head = audit._head(audit._checkpoint(a), audit._checkpoint(b))
    x, old = audit._evaluation(a, keys, scenes, readout)
    y, new = audit._evaluation(b, keys, scenes, readout)
    _require(all(old[k] == new[k] for k in ("pr53_score_sha256", "pr53_probe_sha256", "frozen")),
             "Different PR #53 frozen reference")
    evaluation = audit._identity(x, y)
    quality = audit._quality(x, y, scenes)
    for k, row in quality.items():
        row[name] = row.pop("pr55")
        _require(all(math.isclose(row[key], job.done["metrics"][f"eval/{k}_pct"], rel_tol=1e-12)
                     for key, job in (("pr54", a), (name, b))), "Wrong evaluation summary")
    frozen = {k: {"pr54": a.done["metrics"][k], name: b.done["metrics"][k]}
              for k in ("train/matched_slots", "eval/changed_sets", "eval/changed_orders", "eval/mean_changed_sites")}
    _require(all(type(v) in (int, float) and math.isfinite(v) for r in frozen.values() for v in r.values()),
             "Invalid frozen reference summary")
    if not evaluation["changed_images"]["sites"]:
        _require(all(r["pr54"] == r[name] for k, r in frozen.items() if k.startswith("eval/")),
                 "Identical layouts with inconsistent frozen comparisons")
    exact = history["exact"] and head["exact"] and evaluation["exact"]
    return dict(exact=exact, receipts=_receipts(a, b), history=history, head=head,
                evaluation=evaluation, quality=quality, frozen=frozen)


def replication(base: Path, prior: Path, measured: str, *, retention=False) -> dict:
    """Compare common PR #56 or #57 controls with #54 from their respective private personal/ roots.

    A wrong identity or incomplete receipt fails closed. Numerical drift is
    descriptive, with new minus #54 scene-paired 95% intervals in pp.
    This check is separate from the primary decision.
    """
    from .dense_credit_report import _common

    study = RETENTION if retention else WEIGHT
    shared = ("control",) if retention else _ARMS
    if retention:
        from .dense_credit_public import PINS

        _require(measured == PINS[study.series], "Unregistered retention revision")
    _require(isinstance(measured, str) and re.fullmatch("[0-9a-f]{40}", measured)
             and measured not in (audit._COMMIT, audit.LIVE_MEASURED), "Expected measured study SHA")
    groups = load_overlap(base / "ade-neighbors", audit=base / "ade-audit")
    by_seed, seen = {}, set()
    for seed in (42, 43):
        def jobs(arm):
            pair = (_job(prior, FROZEN, seed, arm, audit._COMMIT), _job(base, study, seed, arm, measured))
            for job in pair:
                run = job.done["run_id"]
                _require(isinstance(run, str) and run and run not in seen, "Duplicate replication job")
                seen.add(run)
            return pair

        teachers = jobs("targets")
        train, keys, scenes, source = _common(base, groups, seed)
        path = base / f"pr44-rfast{seed}" / f"pilot-{seed}" / "readout.pt"
        reset = _reset(*teachers, train, keys, source, path, study)
        if retention:
            from .dense_retention_cache import finalize

            record = _read(teachers[1].root / "labels.json")
            _require(finalize(teachers[1].root, train, record["common"]) == record["anchors"],
                     "Inconsistent initial anchor receipts")
        caches = [audit._labels(t, train)["full"] for t in teachers]
        full = _cache(*caches, study)
        arms = {arm: _compare_fit(jobs(arm), teachers, caches, keys, scenes, reset["readout_tensor_sha256"])
                for arm in shared}
        exact = full["exact"] and all(r["exact"] for r in arms.values())
        by_seed[str(seed)] = dict(reset=reset, cache=dict(full=full), arms=arms, exact=exact)
    return {"pr54_commit": audit._COMMIT, study.series + "_commit": measured,
            "by_seed": by_seed, "exact": all(r["exact"] for r in by_seed.values())}
