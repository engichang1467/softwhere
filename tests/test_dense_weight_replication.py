"""Synthetic, offline PR #56 checks. No private roots or accelerator required."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from lookwhere import dense_weight_replication as w


_SHA = "a" * 40


def _labels():
    data = {k: np.zeros(w.STEPS * w.BATCH, dtype=t) for k, t in w.audit._DTYPES.items()}
    # The only accepted pairs are off the old every-eighth-step schedule.
    data["exchange"][32:34] = [1, -1]
    data["replay"][32:34] = [-1, -1]
    return data


def _fixture(study, seed, arm):
    cfg = dict(seed=seed, role="targets", arm="targets", cadence=0,
               commit=_SHA if study == w.WEIGHT else w.audit._COMMIT)
    if study == w.WEIGHT:
        cfg["study"] = "pr56"
    done = dict(config=cfg, run_id=f"private-{study.series}-{arm}-{seed}", labels_sha256=study.series)
    rows = []
    if arm != "targets":
        active = 0 if arm == "control" else 2
        cfg.update(arm=arm, role="train", cadence=int(arm != "control"), labels_sha256=study.series)
        for i in range(w.STEPS):
            n, d = (2, 1) if i == 1 else (0, 0)
            take = active if i == 1 else 0
            row = dict(index=i, task_ce=.5, pair_loss=take / 8, grad_norm=.25, step_matches=32,
                       pixels=100, active=take, seconds=2 if study == w.WEIGHT else 1)
            if study == w.WEIGHT:
                row.update(weight_mass=take, weight_accepted=n, weight_flips=d, weight_raw=take / 8,
                           weight_displacement=.01)
            rows.append(row)
        train = dict(pixels=56800, active=active, updates=568, exposures=18176, grad_mean=.25,
                     grad_max=.25, task_ce=.5, matched_slots=1., pair_loss=active / 8)
        done["metrics"] = {"train/" + k: v for k, v in train.items()}
        done["metrics"].update({"eval/" + k + "_pct": 100. for k in w.audit._METRICS})
        done["metrics"].update({"eval/" + k: 0 for k in ("changed_orders", "changed_sets", "mean_changed_sites")})
    return w._Job(Path(), "b" * 64, done, rows)


def test_support_is_paired_even_with_identical_totals():
    a, b = _labels(), _labels()
    b["exchange"][32:35] = [-1, 0, 1]
    b["replay"][32:35] = [-1, 0, -1]
    b["delta_ex"][10] = -.125
    b["delta_rp"][11] = -0.
    result = w._cache(a, b)
    assert not result["exact"] and result["attempts"] == 18176
    assert result["accepted54"] == result["accepted56"] == result["acceptance_changed"] == 2
    assert result["flips54"] == result["flips56"] == 1 and result["flip_membership_changed"] == 2
    assert result["changed"]["delta_ex"] == result["changed"]["delta_rp"] == 1


@pytest.mark.parametrize("arm", w._ARMS)
def test_no_removed_steps_or_moved_denominator(arm):
    teacher = _fixture(w.WEIGHT, 42, "targets")
    job = _fixture(w.WEIGHT, 42, arm)
    w._verify_fit(job, teacher, _labels())
    a, b = job.history[1:3]
    a["weight_flips"], b["weight_flips"] = 0, 1
    with pytest.raises(ValueError, match="frozen counts"):
        w._verify_fit(job, teacher, _labels())
    a["weight_flips"], b["weight_flips"] = 1, 0
    a["active"] = 2 if arm == "control" else 0
    with pytest.raises(ValueError, match="frozen counts"):
        w._verify_fit(job, teacher, _labels())
    job.cfg["labels_sha256"] = "wrong"
    with pytest.raises(ValueError, match="teacher"):
        w._verify_fit(job, teacher, _labels())


def test_study_revision_and_initial_tensors(monkeypatch):
    a = _fixture(w.FROZEN, 42, "targets")
    b = _fixture(w.WEIGHT, 42, "targets")
    source = dict(config=dict(seed=42), provenance={"shared": {"receipt": {"identity": "reader"}}})
    for job in (a, b):
        job.cfg.update(initial_sha256="initial", readout_sha256="file", registration_sha256=job.sha,
                       train_order=w.digest(["fit"]), calibration_order=w.digest(["calibration"]),
                       inputs_sha256=w.digest(dict(source["config"], commit=job.cfg["commit"])))
    monkeypatch.setattr(w, "_checksum", lambda p: "file")
    monkeypatch.setattr(w, "load_state_dict_cpu", lambda p: dict(
        identity="reader", cursor=568, probe={"private": torch.ones(1)}))
    args = (a, b, [SimpleNamespace(id="fit")], ["calibration"], source, Path())
    assert w._reset(*args)["initial_equal"]
    b.cfg["initial_sha256"] = "another"
    with pytest.raises(ValueError, match="initial"):
        w._reset(*args)
    for revision in ("", "g" * 40, _SHA[:8], w.audit._COMMIT, w.audit.LIVE_MEASURED):
        with pytest.raises(ValueError, match="measured"):
            w.replication(Path(), Path(), revision)


def test_published_pins_and_measured_revision(monkeypatch):
    # Digest of the eight named completions extracted from the PR #54 public release.
    assert w.digest(w._PUBLISHED) == "a4adbbe10ac4bc4969ab9f037a867f32ff3c64414bb288bc3d50b6790b3ee7ce"
    job = _fixture(w.WEIGHT, 43, "exchange1")
    cfg = job.cfg
    cfg.update(world_size=4, steps=568, batch=32, backend="tpu", loader="ray-cached", patch_budget=72,
               maps=4, distance=2, grid=37, resolution=518, inference_batch=1,
               registration_sha256="ok", lock_sha256="ok")
    for row in job.history:
        row.update(unix=1, wait=0.)
    job.done["metrics"].update({"eval/images": 2019, "eval/scenes": 2010, "eval/crowded_images": 810,
                                "eval/crowded_targets": 8489, "eval/small_images": 1356, "eval/small_targets": 10615})
    job.done.update(history_sha256="ok", metrics_sha256="ok", profiles_sha256="ok", bindings_sha256=w.digest({}))
    files = {"complete.json": job.done, "history.json": {"train": job.history}, "config.json": cfg,
             "run.json": cfg, "metrics.json": dict(config=cfg, metrics=job.done["metrics"])}
    monkeypatch.setattr(w, "_read", lambda p: files[p.name])
    monkeypatch.setattr(w, "_checksum", lambda p: "ok")
    monkeypatch.setattr(w, "bindings", lambda root: {})
    monkeypatch.setattr(Path, "read_text", lambda path: _SHA)
    monkeypatch.setattr(w.audit, "_seal", lambda root, pin: job.sha)
    args = (Path("personal"), w.WEIGHT, 43, "exchange1")
    assert w._job(*args, _SHA).cfg == cfg
    with pytest.raises(ValueError, match="revision"):
        w._job(*args, "c" * 40)
    job.done["history_sha256"] = "changed"
    with pytest.raises(ValueError, match="evidence"):
        w._job(*args, _SHA)


def test_aggregate_drift_both_seeds_and_no_private_rows(monkeypatch):
    from lookwhere import dense_credit_report

    scenes = [f"private-{i % 2010}" for i in range(2019)]
    monkeypatch.setattr(w, "load_overlap", lambda *a, **kw: {})
    monkeypatch.setattr(dense_credit_report, "_common", lambda *a: ([], [], scenes, {}))
    monkeypatch.setattr(w, "_reset", lambda *a: dict(readout_tensor_sha256="reader"))
    monkeypatch.setattr(w.audit, "_labels", lambda *a: {"full": _labels()})
    visits = []

    def job(base, study, seed, arm, commit):
        assert (base, commit) == ((Path("old"), w.audit._COMMIT) if study == w.FROZEN else (Path("new"), _SHA))
        visits.append((seed, study.series, arm))
        return _fixture(study, seed, arm)

    def drift(j):
        return j.cfg["commit"] == _SHA and j.cfg["seed"] == 43 and j.cfg["arm"] == "replay1"

    def evaluation(j, keys, ids, reader):
        assert ids is scenes and reader == "reader"
        n = len(ids)
        masks = np.full(n, "private-mask")
        if drift(j):
            masks[0] = "changed"
        counts = np.zeros((n, 150), dtype=np.int64)
        counts[:, 0] = 100
        rows = dict(intersection=counts, union=counts, pixels=np.full(n, 100), correct=np.full(n, 100),
                    hits=np.full(n, 6), targets=np.full(n, 6), sites=np.tile(np.arange(72), (n, 1)),
                    scores=np.zeros((n, 4, 1), dtype=np.float32), features=np.full(n, "private"), masks=masks)
        return rows, dict(pr53_score_sha256="score", pr53_probe_sha256="probe", frozen={})

    monkeypatch.setattr(w, "_job", job)
    monkeypatch.setattr(w.audit, "_checkpoint", lambda j: {"private": torch.tensor([float(drift(j))])})
    monkeypatch.setattr(w.audit, "_evaluation", evaluation)
    result = w.replication(Path("new"), Path("old"), _SHA)
    assert len(set(visits)) == 16
    assert not result["exact"] and result["by_seed"]["42"]["exact"]
    row = result["by_seed"]["43"]["arms"]["replay1"]
    assert not row["exact"] and row["head"]["changed_scalars"] == 1
    assert row["history"]["exact"] and row["history"]["active56"] == 2
    assert row["evaluation"]["changed_images"]["masks_with_same_counts"] == 1
    assert row["quality"]["miou"]["pr56"] == 100 and row["quality"]["miou"]["delta"] == 0
    public = json.dumps(result, allow_nan=False)
    assert all(name not in public for name in ("private", "pr55", "active55", "accepted55", "shadow"))
    monkeypatch.setattr(w, "_job", lambda *a: _fixture(w.FROZEN, 42, "targets"))
    with pytest.raises(ValueError, match="Duplicate"):
        w.replication(Path("new"), Path("old"), _SHA)
