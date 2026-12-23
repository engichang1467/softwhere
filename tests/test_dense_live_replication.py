"""Offline replication fixtures. Only fabricated metadata, counts and tensors."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from lookwhere import dense_live_replication as audit


def test_prior_seal_uses_its_own_checkout_and_published_pin(monkeypatch):
    root = Path("../../pr54/work/personal/pr54-replay42/credit-42")
    name = "personal/pr54-replay42/credit-42/complete.json"
    sha = audit._PUBLISHED[42]["replay"]
    files = {root.parent / "confirmed.sha256": f"{sha}  {name}\n", root.with_suffix(".status"): "0\n"}
    monkeypatch.setattr(Path, "is_file", lambda path: path in files)
    monkeypatch.setattr(Path, "read_text", lambda path: files[path])
    monkeypatch.setattr(audit, "_checksum", lambda path: sha)
    assert audit._seal(root, sha) == sha
    with pytest.raises(ValueError, match="PR #54"):
        audit._seal(root, audit._PUBLISHED[43]["replay"])
    files[root.parent / "confirmed.sha256"] = f"{sha}  {name.replace('replay', 'control')}"
    with pytest.raises(ValueError, match="seal"):
        audit._seal(root, sha)
    files[root.with_suffix(".status")] = "1"
    with pytest.raises(ValueError, match="Incomplete"):
        audit._seal(root, sha)


def test_reset_normalizes_only_study_metadata(monkeypatch):
    source = dict(config=dict(commit="old", seed=42),
                  provenance={"shared": {"receipt": {"identity": "reader"}}})
    old = dict(commit=audit._COMMIT, readout_sha256="file", initial_sha256="head",
               train_order=audit.digest(["train"]), calibration_order=audit.digest(["calib"]),
               inputs_sha256=audit.digest(dict(source["config"], commit=audit._COMMIT)))
    new = dict(old, commit=audit.LIVE_MEASURED, study="pr55", registration_sha256="protocol",
               inputs_sha256=audit.digest(dict(source["config"], commit=audit.LIVE_MEASURED)))
    a = audit._Job(Path(), "old", dict(config=old), [])
    b = audit._Job(Path(), "new", dict(config=new), [])
    monkeypatch.setattr(audit, "_checksum", lambda path: "file")
    monkeypatch.setattr(audit, "load_state_dict_cpu", lambda path: dict(
        cursor=568, identity="reader", probe={"w": torch.tensor([1.])}))
    args = (a, b, [SimpleNamespace(id="train")], ["calib"], source, Path())
    assert audit._reset(*args)["initial_equal"] is True
    for key in ("inputs_sha256", "train_order", "calibration_order", "initial_sha256", "readout_sha256"):
        b.done["config"] = dict(new, **{key: "drift"})
        with pytest.raises(ValueError, match="Unmatched"):
            audit._reset(*args)


def test_compare_decisions_by_row_including_float_bits():
    old = {k: np.zeros(4, dtype=t) for k, t in audit._DTYPES.items()}
    old["exchange"][:] = old["replay"][:] = [1, 0, -1, 0]
    new = {k: col.copy() for k, col in old.items()}
    assert audit._cache(old, new)["exact"]
    new["exchange"][:2] = new["replay"][:2] = [0, 1]
    new["delta_ex"][0] = -.125
    new["delta_rp"][1] = -0.
    result = audit._cache(old, new)
    assert result["exact"] is False and result["accepted54"] == result["accepted55"] == 2
    assert result["acceptance_changed"] == 2
    assert result["changed"]["delta_ex"] == result["changed"]["delta_rp"] == 1
    assert result["max_abs"] == dict(delta_ex=.125, delta_rp=0.)


def test_drift_is_reported_without_exposing_tensor_names():
    old = {"private": torch.tensor([0., 3.]), "bias": torch.tensor([4.])}
    assert audit._head(old, old)["exact"]
    new = {"private": torch.tensor([-0., 0.]), "bias": torch.tensor([0.])}
    result = audit._head(old, new)
    assert not result["exact"] and result["changed_scalars"] == 3
    assert result["l2"] == 5 and result["max_abs"] == 4
    assert result["rms"] == pytest.approx((25/3)**.5)
    assert "private" not in json.dumps(result, allow_nan=False)
    for v in (torch.ones(1), torch.tensor([0., float("nan")]), torch.ones(2).double()):
        with pytest.raises(ValueError, match="head"):
            audit._head(old, dict(new, private=v))


def test_history_checks_exposure_and_excludes_clocks_and_shadows():
    row = dict(pixels=100, active=0, task_ce=.5, pair_loss=0., grad_norm=.25, step_matches=32)
    old = [dict(row, seconds=4., unix=i) for i in range(3)]
    new = [dict(row, seconds=7., unix=i+10, shadow_loss=.01) for i in range(3)]
    assert audit._history(old, new)["exact"]
    new[1]["grad_norm"] += 1e-9
    result = audit._history(old, new)
    assert result["first_changed_step"] == 1 and result["changed_steps"]["grad_norm"] == 1
    new[1]["pixels"] -= 1
    new[2]["pixels"] += 1
    with pytest.raises(ValueError, match="exposures"):
        audit._history(old, new)


def test_training_cadence_cannot_move_a_label_between_steps():
    old = audit._Job(Path(), "", dict(config={"arm": "targets"}, labels_sha256="cache"), [])
    cfg = dict(arm="replay", labels_sha256="cache", cadence=8, role="train")
    history = [dict(task_ce=.5, pair_loss=0., pixels=100, active=0,
                    grad_norm=.25, step_matches=32) for _ in range(568)]
    history[8].update(active=1, pair_loss=.125)
    totals = dict(updates=568, exposures=18176, pixels=56800, active=1, task_ce=.5,
                  pair_loss=.125, matched_slots=1., grad_mean=.25, grad_max=.25)
    metrics = {"train/" + k: v for k, v in totals.items()}
    job = audit._Job(Path(), "", dict(config=cfg, labels_sha256="cache", metrics=metrics), history)
    data = dict(exchange=np.zeros(18176, dtype=np.int8))
    data["exchange"][[8*32, 9*32]] = 1
    audit._verify_training(job, old, data)
    history[8], history[9] = history[9], history[8]
    with pytest.raises(ValueError, match="exposure"):
        audit._verify_training(job, old, data)


def _rows(errors):
    n = 2019
    hits = np.full(n, 3)
    pixels = np.full(n, 100)
    inter = np.zeros((n, 150), dtype=np.int64)
    union = np.zeros_like(inter)
    inter[:, 0] = pixels - errors
    union[:, 0], union[:, 1] = pixels, errors
    return dict(intersection=inter, union=union, correct=pixels-errors, pixels=pixels, hits=hits,
                targets=np.full(n, 6), masks=np.full(n, "x"), features=np.full(n, "y"),
                sites=np.tile(np.arange(72), (n, 1)), scores=np.zeros((n, 4, 3), dtype=np.float32))


def test_changed_masks_can_leave_counts_identical_and_sites_can_reorder():
    a, b = _rows(1), _rows(1)
    assert audit._identity(a, b)["exact"]
    b["sites"][4, :2] = [1, 0]
    b["masks"][0] = "z"
    b["scores"][2, 1, 0] = -0.
    report = audit._identity(a, b)
    assert report["exact"] is False
    counts = report["changed_images"]
    assert counts["scores"] == counts["sites"] == counts["masks"] == 1
    assert counts["sets"] == counts["intersection"] == counts["union"] == 0
    assert counts["masks_with_same_counts"] == 1 and counts["mask_counts"] == 0
    quality = audit._quality(a, b, [str(i % 2010) for i in range(2019)])
    assert all(row["delta"] == row["low"] == row["high"] == 0 for row in quality.values())


def test_identical_outputs_cannot_have_inconsistent_counts():
    a, b = _rows(1), _rows(2)
    with pytest.raises(ValueError, match="mask hashes"):
        audit._identity(a, b)
    b["masks"][:] = "z"
    assert audit._identity(a, b)["changed_images"]["mask_counts"] == 2019
    b["hits"][12] -= 1
    with pytest.raises(ValueError, match="coverage"):
        audit._identity(a, b)


def test_paired_reporting_uses_new_minus_prior_and_preserves_scene_order(monkeypatch):
    a, b = _rows(8), _rows(6)
    scenes = [str(i % 2010) for i in range(2019)]
    original = audit.paired

    def checked(first, second, ids, *, draws, seed):
        assert first is b and second is a and ids is scenes and draws == 20_000 and seed == 42
        return original(first, second, ids, draws=7, seed=seed)

    monkeypatch.setattr(audit, "paired", checked)
    result = audit._quality(a, b, scenes)
    assert result["miou"] == pytest.approx(dict(pr54=46., pr55=47., delta=1., low=1., high=1.))
    assert result["pixel_accuracy"]["delta"] == pytest.approx(2.)
    assert result["crowded_recall"]["delta"] == 0
    b["targets"][3] += 1
    with pytest.raises(ValueError, match="Unpaired"):
        audit._quality(a, b, scenes)


def test_replication_includes_both_seeds_reports_drift_and_rejects_reuse(monkeypatch):
    from lookwhere import dense_credit_report

    scenes = [str(i % 2010) for i in range(2019)]
    monkeypatch.setattr(audit, "load_overlap", lambda *args, **kw: {})
    monkeypatch.setattr(dense_credit_report, "_common", lambda *args: ([], [], scenes, {}))
    monkeypatch.setattr(audit, "_reset", lambda *args: dict(readout_tensor_sha256="reader"))
    data = _rows(1)
    proof = dict(pr53_score_sha256="score", pr53_probe_sha256="probe", frozen={})
    monkeypatch.setattr(audit, "_evaluation", lambda *args: (data, proof))
    labels = {k: np.zeros(18176, dtype=t) for k, t in audit._DTYPES.items()}
    monkeypatch.setattr(audit, "_labels", lambda *args: dict(
        full=labels, primary={k: v[::8] for k, v in labels.items()}))

    def head(job):
        changed = job.cfg.get("study") and job.cfg["arm"] == "exchange" and job.cfg["seed"] == 43
        return {"private": torch.tensor([1. if changed else 0.])}

    monkeypatch.setattr(audit, "_checkpoint", head)
    metrics = {"eval/" + k + "_pct": r["pr54"] for k, r in audit._quality(data, data, scenes).items()}
    metrics.update({"train/" + k: v for k, v in dict(
        updates=568, exposures=18176, pixels=56800, active=0, task_ce=.5, pair_loss=0.,
        matched_slots=1., grad_mean=.25, grad_max=.25).items()})
    metrics.update({"eval/changed_sets": 0, "eval/changed_orders": 0, "eval/mean_changed_sites": 0.})
    reuse = missing = False

    def job(base, series, seed, arm):
        cfg = dict(seed=seed, arm=arm)
        if series == "pr55":
            cfg["study"] = series
        h = []
        if arm != "targets":
            cfg.update(role="train", cadence=audit.cadence(arm), labels_sha256="cache")
            h = [dict(pixels=100, active=0, task_ce=.5, pair_loss=0., grad_norm=.25, step_matches=32)
                 for _ in range(568)]
            if series == "pr55" and arm == "control":
                for i in (0, 136, 280, 424, 560):
                    h[i].update(shadow_update=i, shadow_state_unchanged=int(not missing))
        run = "secret" if reuse else f"secret-{series}-{arm}-{seed}"
        done = dict(config=cfg, run_id=run, metrics=metrics, labels_sha256="cache")
        return audit._Job(base, "receipt", done, h)

    monkeypatch.setattr(audit, "_job", job)
    roots = (Path("current"), Path("prior"))
    result = audit.replication(*roots)
    assert "secret" not in json.dumps(result, allow_nan=False)
    assert not result["exact"] and result["by_seed"]["42"]["exact"]
    arms = result["by_seed"]["43"]["arms"]
    assert set(arms) == {"control", "exchange", "replay"}
    assert arms["control"]["history"]["shadow_resets"] == 5
    assert arms["exchange"]["head"]["changed_scalars"] == 1
    assert arms["exchange"]["evaluation"]["exact"]
    missing = True
    with pytest.raises(ValueError, match="shadow reset"):
        audit.replication(*roots)
    reuse = True
    with pytest.raises(ValueError, match="Duplicate"):
        audit.replication(*roots)
