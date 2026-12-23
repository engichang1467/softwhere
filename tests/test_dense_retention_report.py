"""Isolate the anchored study from previous schedules and reject stale readback."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from lookwhere import dense_credit_report as report
from lookwhere import dense_credit_public as public
from lookwhere import dense_weight_replication as rep
from lookwhere.dense_credit_protocol import RETENTION
from lookwhere.dense_retention_audit import CONFIG, FIELDS, PROTECT


def panel():
    h, jobs = {}, {}
    for arm in RETENTION.arms:
        n = 3 if arm in PROTECT else 0
        soft = .25 if arm in ("metric", "combined", "shuffled") else 0.
        h[arm] = [dict(index=0, active=n, step_matches=32, pixels=100, seconds=1., wait=.1, unix=10.,
                       task_ce=.75, pair_loss=0., grad_norm=1., anchor_cost=0., protected=3,
                       soft_loss=soft, task_total=.75 + soft)]
        jobs[arm] = dict(done=dict(metrics={"train/" + k: v for k, v in
                         dict(pixels=100, updates=1, active=n, task_ce=.75, pair_loss=0., matched_slots=1.).items()}))
    return h, jobs


def test_initialization_pin_and_private_columns(monkeypatch):
    monkeypatch.setattr(report, "STEPS", 1)
    rows, jobs = panel()
    report._check_history(rows, jobs, retention=True)
    cleaned = report._curves(rows, retention=True)
    for arm in RETENTION.arms:
        assert FIELDS.issubset(cleaned[arm][0])
        assert "unix" not in cleaned[arm][0]
    for column in ("private", "sites", "anchor_mass"):
        bad = dict(rows, control=[dict(rows["control"][0], **{column: 1})])
        with pytest.raises(ValueError, match="history field"):
            report._curves(bad, retention=True)
    with pytest.raises(ValueError, match="history field"):
        report._curves(rows)


@pytest.mark.parametrize("arm,column", [("protect", "anchor_cost"), ("shuffled", "soft_loss"),
                                        ("metric", "step_matches"), ("combined", "pixels")])
def test_different_start_or_order_fails(monkeypatch, arm, column):
    monkeypatch.setattr(report, "STEPS", 1)
    rows, jobs = panel()
    rows[arm][0][column] += .001
    with pytest.raises(ValueError):
        report._check_history(rows, jobs, retention=True)


def test_checker_recomputes_anchor_counts_before_summarizing(monkeypatch):
    import lookwhere.dense_retention_cache as store
    monkeypatch.setattr(report, "STEPS", 1)
    monkeypatch.setattr(report, "rank_order", lambda *_: [])
    common = dict(study="pr57", seed=42)
    record = dict(common=common, full={}, primary={}, anchors=dict(counts=[7]))
    done = dict(labels_sha256=report.digest(record))
    monkeypatch.setattr(report, "_read", lambda path: record if path.name == "labels.json" else {"targets": []})
    monkeypatch.setattr(store, "finalize", lambda *_: dict(counts=[8]))
    def cache(*_):
        block = {k: np.zeros((8, 72)) for k in ("anchor_mass", "anchor_sites", "anchor_logp", "shuffled_mass")}
        return dict(block, anchor_count=np.ones(8), exchange=np.ones(8), replay=-np.ones(8)), record
    monkeypatch.setattr(report, "cached", cache)
    with pytest.raises(ValueError, match="anchor support"):
        report.label_evidence(Path(), done, [], common)
    monkeypatch.setattr(store, "finalize", lambda *_: dict(counts=[7]))
    def check(train, blocks, history):
        assert all(set(block) == {"exchange", "replay"} for block in blocks)
        return 42
    monkeypatch.setattr(report, "check_labels", check)
    monkeypatch.setattr(report, "summarize", lambda *_: {})
    _, n, d = report.label_evidence(Path(), done, [], common)
    assert n["full"] == d["full"] == [32]


def test_control_requires_same_inputs_and_only_registered_config(monkeypatch):
    with pytest.raises(ValueError, match="revision"):
        rep.replication(Path(), Path(), public.PINS["pr56"], retention=True)
    old = rep.audit._COMMIT
    current = public.PINS["pr57"]
    source = dict(config=dict(seed=42), provenance={"shared": {"receipt": {"identity": "R"}}})
    def make(commit, **kw):
        cfg = dict(commit=commit, train_order=rep.digest(["A"]), calibration_order=rep.digest(["B"]),
                   readout_sha256="file", registration_sha256=commit,
                   inputs_sha256=rep.digest(dict(source["config"], commit=commit)), **kw)
        return SimpleNamespace(cfg=cfg, sha=commit)
    a, b = make(old), make(current, study="pr57", **CONFIG)
    monkeypatch.setattr(rep, "_checksum", lambda _: "file")
    monkeypatch.setattr(rep, "load_state_dict_cpu", lambda p: dict(
        identity="R", cursor=rep.STEPS, probe={"param": torch.zeros(2)}))
    args = a, b, [SimpleNamespace(id="A")], ["B"], source, Path(), RETENTION
    assert rep._reset(*args)["receipts"] == {"pr54_sha256": old, "pr57_sha256": current}
    b.cfg["retention_temperature"] = .5
    with pytest.raises(ValueError, match="initial"):
        rep._reset(*args)
