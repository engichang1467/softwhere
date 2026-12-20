"""Reject cohorts that could make incorrect runs look comparable."""

import csv
from hashlib import blake2b

import numpy as np
import pytest
import torch

from lookwhere import dense_budget_report as report
from lookwhere.dense_budget import METHODS
from lookwhere.dense_budget_latency import PAIRS, targets
from lookwhere.dense_budget_probes import PROBES, decision
from lookwhere.dense_budget_tables import check_scene_binding, performance, save


def jobs():
    result = []
    for i, (seed, role) in enumerate(report.STUDY):
        chips = [dict(rank=r, pci=[str(15+r)], vfio_groups=[r]) for r in range(4)]
        cfg = dict(seed=seed, role=role, commit="b"*40, probe_sha256=str(seed))
        proof = dict(host="c"*64, span=[10*i+1, 10*i+9], device=dict(chips=chips))
        job = dict(wall=1, receipt=f"proof{i}", url=f"url{i}", run=f"run{i}",
                   config=cfg, report=proof, lock="lock", packages="dependencies")
        if role.startswith("P"):
            job["profiles"] = [dict(method=name) for name in targets(seed, role)]
        result.append(job)
    return result


def test_complete_cohort_requires_full_per_seed_capture_order(monkeypatch):
    seen = []
    monkeypatch.setattr(report, "rotations", lambda x: seen.append(len(x)))
    cohort = jobs()
    for n in report.STOPS.values():
        report.cohort(cohort[:n])
    assert seen == [6]*4
    assert len(cohort) == 18 and len(METHODS) == 16
    cohort[-1]["profiles"][0] = cohort[-1]["profiles"][1]
    with pytest.raises(ValueError, match="profile"):
        report.cohort(cohort)


@pytest.mark.parametrize("key", ["lock", "packages", "receipt", "run", "url", "boot", "device", "order",
                                 "head", "partial", "commit", "overlap", "zero"])
def test_reject_job_or_environment_drift(key):
    first, second = jobs()[:2]
    if key in ("lock", "packages"):
        second[key] += "changed"
    if key in ("receipt", "run", "url"):
        second[key] = first[key]
    if key == "boot":
        second["report"]["host"] = "a"*64
    if key == "device":
        second["report"]["device"]["chips"][0]["pci"][0] = "250"
    if key == "order":
        second["config"]["seed"] = 42
    if key == "head":
        second["config"]["probe_sha256"] = first["config"]["probe_sha256"]
    if key == "commit":
        second["config"]["commit"] = "e"*40
    if key == "overlap":
        second["report"]["span"][0] = first["report"]["span"][1]
    if key == "zero":
        first["wall"] = 0
    with pytest.raises(ValueError):
        report.cohort([first, second] if key != "partial" else [first])


@pytest.mark.parametrize("seed", (42, 43))
def test_check_registered_slot_on_all_physical_and_sensitivity_widths(seed):
    key = "synthetic"
    value = blake2b(f"{seed}:0:{key!r}".encode(), digest_size=16).digest()
    draw = int.from_bytes(value, "big")
    row = {m: decision(torch.zeros((1 if m == "matched72" else 4, 37**2)), m, seed, key)[1] for m in PROBES}
    report.decision_slots([key], seed, [row])
    with pytest.raises(ValueError, match="draw"):
        report.decision_slots(["changed recipient"], seed, [row])
    axis = list(range(1, 37, 3)) + [36]
    sites = [37*y+x for y in axis for x in axis]
    tail = sorted(set(range(37**2))-set(sites))
    t = draw % len(sites)
    row["soft219"] = dict(step=t, skip="original: fallback",
                          original=sites+tail[:219-len(sites)])
    row["soft219"]["eligible"] = len(report._choices(row["soft219"]["original"], 219, t)[1])
    report.decision_slots([key], seed, [row])
    row["soft219"]["original"][-1] = sites[0]
    with pytest.raises(ValueError, match="Illegal"):
        report.decision_slots([key], seed, [row])


def test_group_and_export_guards(tmp_path):
    with pytest.raises(ValueError, match="revision"):
        report.verify(tmp_path, ["a", "b"], "short")
    for tags in (["../escape", "b"], ["a", "a"], ["a", "b", "extra"]):
        with pytest.raises(ValueError, match="Invalid study"):
            report.verify(tmp_path, tags, "e"*40)
    with pytest.raises(ValueError, match="partial"):
        report.export(tmp_path, tmp_path / "incomplete", jobs()[:10], {})
    with pytest.raises(FileExistsError):
        report.export(tmp_path, tmp_path, jobs(), {})


def test_csv_retains_optional_columns_and_refuses_unchecked_values(tmp_path):
    rows = [dict(seed=42, estimate=.1), dict(seed=43, estimate=.2, lower=.05)]
    save(tmp_path, "estimates", rows, 2)
    with (tmp_path / "estimates.csv").open() as f:
        exported = list(csv.DictReader(f))
    assert exported[0]["lower"] == "" and exported[1]["lower"] == "0.05"
    with pytest.raises(ValueError, match="Incomplete"):
        save(tmp_path, "short", rows, 3)
    with pytest.raises(ValueError, match="Nested"):
        save(tmp_path, "nested", [dict(invalid={"ids": [17]})], 1)
    with pytest.raises(ValueError, match="Invalid"):
        save(tmp_path, "infinite", [dict(value=np.inf)], 1)


def test_exclusions_must_match_geometry():
    x = dict(step=0, original=[0, 2], eligible=1369, skip="exchange: illegal", exchange=[1, 2],
             replay=[1, 3], original_score=1., alternative_score=1.)
    assert report.audit_choice(x, 2) == 2
    with pytest.raises(ValueError, match="suffix"):
        report.audit_choice(dict(x, skip=None), 2)
    with pytest.raises(ValueError, match="neighbor"):
        report.audit_choice(dict(skip="no eligible neighbor", original=[0, 2], eligible=1369, step=0), 2)
    with pytest.raises(ValueError, match="score order"):
        report.audit_choice(dict(x, alternative_score=2.), 2)
    empty = dict(step=2, original=[2, 74, 0], eligible=1369-11, skip="no eligible neighbor")
    assert report.audit_choice(empty, 3) == 3
    with pytest.raises(ValueError, match="original exclusion"):
        report.audit_choice(dict(empty, skip="exchange: illegal"), 3)


def test_all_soft_prefixes_and_scene_membership_align():
    sites = np.tile(np.arange(72), (3, len(METHODS), 1))
    report.check_prefixes(sites)
    sites[1, METHODS.index("soft32"), 7] = 12
    with pytest.raises(ValueError, match="prefixes"):
        report.check_prefixes(sites)
    keys = {42: ["a", "b", "c"], 43: ["b", "c", "a"]}
    labels = {42: (None, np.array([0, 0, 1])), 43: (None, np.array([0, 1, 0]))}
    check_scene_binding(labels, keys)
    labels[43] = labels[42]
    with pytest.raises(ValueError, match="image-to-scene"):
        check_scene_binding(labels, keys)


def test_export_does_not_change_timing_digest(tmp_path):
    from lookwhere.dense_audit import digest

    interval = dict(block_ci=[.96, 1.], difference_ci_ms=[-.1, .2])
    evidence = dict(summary={m: {} for m in METHODS},
                    comparisons={f"{a}_vs_{b}": dict(**interval, sensitivity=interval) for a, b in PAIRS})
    before = digest(evidence)
    jobs = [dict(config=dict(seed=s, role=r), report=evidence,
                 plan=dict(blocks=[dict(rank=n % 4) for n in range(32)]), ns=np.ones((32, 32, 16)))
            for s, r in report.STUDY[2:6]]
    performance(tmp_path, jobs)
    assert digest(evidence) == before


def test_reject_substitution_of_published_scores(tmp_path):
    for seed, group in zip(report.SEEDS, report.PUBLISHED, strict=True):
        root = tmp_path / group / f"budget-{seed}"
        root.mkdir(parents=True)
        (root/"complete.json").write_text("{}")
    with pytest.raises(ValueError, match="Replaced published"):
        report.verify(tmp_path, list(report.PUBLISHED), "e"*40)
