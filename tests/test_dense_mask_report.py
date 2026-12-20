"""Fail closed on partial replays, cross-run drift and unpaired timing claims."""

from copy import deepcopy
import json

import numpy as np
import pytest
import torch

from lookwhere.dense_audit import digest
from lookwhere.dense_mask_latency import schedule
from lookwhere.dense_mask_ops import MaskEndpoint
from lookwhere.dense_mask_parity import PINS, expected, score_receipts
from lookwhere.dense_mask_report import STUDY, check_job, cohort, rotations, turns, verify
from lookwhere.dense_mask_tables import carryover_rows, robustness, timing_tables, trace_activity, write
from lookwhere.dense_mask_xprof import targets
from lookwhere.dense_mask_stats import timing
from lookwhere.dense_physical import BUDGETS
from lookwhere.dense_readout import _argmax_from_grid


def test_fp32_resize_safety_bound():
    scores = torch.zeros(1, 150, 37, 37)
    threshold = torch.tensor(torch.finfo(torch.float32).max / 4)
    endpoint = MaskEndpoint("cpu", "bounded")
    for count, x in enumerate([threshold, threshold.nextafter(torch.tensor(torch.inf))]):
        scores[0, 49, ::2, 1::2] = x
        scores[0, 50, 1::2, ::2] = -x
        ref = _argmax_from_grid(scores, (518, 518), 1).byte()
        assert torch.equal(endpoint(scores), ref)
        assert endpoint.replays == count


@pytest.fixture(scope="module")
def plans():
    keys = [str(k) for k in range(2019)]
    scenes = {k: str(int(k) % 2010) for k in keys}
    return {(s, r): schedule(keys, scenes, s, r) for s in (42, 43) for r in ("A", "B", "parity")}


def jobs(plans):
    rows = []
    for i, (s, r) in enumerate(STUDY):
        chips = [dict(rank=j, vfio_groups=[j], pci=[str(j)]) for j in range(4)]
        row = dict(config=dict(seed=s, role=r, commit="a", probe_sha256=str(s)),
                   run=i, receipt=i, url=i, lock="same", packages="fixed", wall=3,
                   report=dict(host="a"*64, span=[i*4+1, i*4+3], device={"chips": chips}))
        if r.startswith("P"):
            row["profiles"] = [dict(method=m) for m in targets(s, r)]
        else:
            row["plan"] = deepcopy(plans[s, r])
        rows.append(row)
    return rows


def test_verify_series_and_seed_specific_panels(plans):
    runs = jobs(plans)
    for end in (2, 6, 22):
        cohort(runs[:end])
        if end > 2:
            rotations(runs[:end])
    assert runs[2]["plan"]["blocks"][31]["keys"] == runs[3]["plan"]["blocks"][0]["keys"]
    assert runs[2]["plan"]["blocks"][0]["panels"] != runs[5]["plan"]["blocks"][0]["panels"]


@pytest.mark.parametrize("change", [
    "boot", "pci", "chronology", "partial", "profiles", "seed", "commit", "reused", "wrong_order",
    "rotate", "packages", "mixed_warm", "missing_cell",
])
def test_invalid_series(plans, change):
    runs = jobs(plans)
    if change == "boot":
        runs[1]["report"]["host"] = "b"*64
    if change == "pci":
        runs[3]["report"]["device"]["chips"][0]["pci"] = ["5"]
    if change == "chronology":
        runs[3]["report"]["span"][0] = runs[2]["report"]["span"][1]
    if change == "partial":
        runs.pop()
    if change == "profiles":
        runs[6]["profiles"].pop()
    if change == "seed":
        runs[1]["config"]["probe_sha256"] = "42"
    if change == "commit":
        runs[4]["config"]["commit"] = "b"
    if change == "reused":
        runs[-1]["run"] = 1
    if change == "wrong_order":
        runs[4], runs[5] = runs[5], runs[4]
    if change == "rotate":
        runs[3]["plan"]["blocks"][0]["rank"] = 3
    if change == "packages":
        runs[-1]["packages"] = "alternate"
    if change == "mixed_warm":
        for j in runs[4:6]:
            j["plan"]["warm"].reverse()
    if change == "missing_cell":
        runs[4]["plan"]["blocks"][1]["orders"].pop()
    with pytest.raises(ValueError):
        cohort(runs)
        rotations(runs)


@pytest.mark.parametrize("tags", [["xx", "xx"], ["xx", "y/"], ["..", "xy"], ["xy"]])
def test_reject_groups_before_loading_data(tags, tmp_path):
    with pytest.raises(ValueError):
        verify(tmp_path, tags, "a"*40)


def test_turns(tmp_path):
    def save(i, owner):
        (tmp_path / f"block-{i}.done").write_text(
            json.dumps(dict(plan="p", rank=owner, block=i, ok=True)))
    for i in range(4):
        save(i, i)
    turns(tmp_path, 4, "p")
    save(2, 3)
    with pytest.raises(ValueError, match="Wrong owner"):
        turns(tmp_path, 4, "p")
    save(2, 2)
    save(4, 0)
    with pytest.raises(ValueError, match="extra"):
        turns(tmp_path, 4, "p")


def test_shared_rank_windows_and_missing_proof(tmp_path):
    info = {"seed": 43}
    keys = ["a", "b", "c", "d", "e"]
    truth = dict(sites=np.tile(np.arange(72), (5, len(BUDGETS), 1)), masks=np.full((5, 8), "abc"),
                 features=np.full((5, 8), "def"), counts=np.zeros((5, 8, 150, 2), dtype=int))
    for rank in range(4):
        rows = [(keys[i], expected(truth, i, features=True) * 4) for i in range(rank, 5, 4)]
        (tmp_path / f"rows-{rank}.json").write_text(json.dumps(dict(
            identity=digest(info), rank=rank, count=len(rows), observed=digest(rows), interval=[1, 5])))
    assert score_receipts(tmp_path, info, keys, list(range(5)), truth)["metrics"]["audit/verified"] == 160
    (tmp_path / "rows-1.json").unlink()
    with pytest.raises((ValueError, FileNotFoundError)):
        score_receipts(tmp_path, info, keys, list(range(5)), truth)


def test_check_job_authenticates_exact_path_hashes_and_graphs(tmp_path, plans, monkeypatch):
    root = tmp_path / "group" / "mask-42"
    root.mkdir(parents=True)
    plan = plans[42, "A"]
    keys = [str(k) for k in range(2019)]
    scenes = {k: str(int(k) % 2010) for k in keys}
    source = dict(ids=keys, scenes=scenes, config={"checkpoints": {}},
                  provenance={"shared": {"receipt": {"readout_sha256": "ref"}}})
    parity = [dict(root=tmp_path / f"p{s}" / f"mask-{s}", receipt=str(s)) for s in (42, 43)]
    cfg = dict(mode="mask-projection", commit="a", seed=42, role="A", world_size=4, inference_batch=1,
               mask="eager_bounded", projection="WHC256", distance=2, calibrated=2019,
               reference_sha256=PINS[42], calibration_order=digest(keys), checkpoints={}, updates=0,
               probe_sha256="ref", plan_sha256=digest(plan), profile_by_rank=[], parity_sha256=["42", "43"])
    monkeypatch.setitem(check_job.__globals__, "confirmed", lambda _: (cfg, dict(graphs=[0]*4)))
    monkeypatch.setitem(check_job.__globals__, "_checksum", lambda _: "sha")
    cmd = ("./tpu/run_tpu_dist.sh -m lookwhere.dense_mask_run --seed 42 --role A --passes p42 p43 "
           "--output personal/group/mask-42")
    root.with_suffix(".command").write_text(cmd)
    (root / "schedule.json").write_text(json.dumps(plan))
    for r in range(4):
        (root / f"graphs-{r}.json").write_text('{"unique":0}')
    (root.parent / "lock.sha256").write_text("sha  uv.lock\n")
    (root / "complete.json").write_text('{"profile":false,"wandb_id":"id","wandb_url":"url"}')
    root.with_suffix(".wall").write_text("9")
    args = (root, source, 42, "A", "a", parity)
    assert check_job(*args)["wall"] == 9
    cfg["parity_sha256"].reverse()
    with pytest.raises(ValueError, match="inputs"):
        check_job(*args)
    cfg["parity_sha256"].reverse()
    root.with_suffix(".command").write_text(cmd.replace("personal/", "/forged/"))
    with pytest.raises(ValueError, match="launch"):
        check_job(*args)
    root.with_suffix(".command").write_text(cmd)
    (root / "graphs-3.json").write_text('{"unique":1}')
    with pytest.raises(ValueError, match="graph"):
        check_job(*args)


def test_profile_needs_ordered_steps_with_device_work():
    names = [dict(name="process_name", pid=3, args={"name": "/device:TPU:0"})]
    spans = [dict(name=f"method#{i}", ts=10*i, dur=9) for i in range(3, 8)]
    work = [dict(name="kernel", ph="X", ts=10*i+1, dur=6, pid=3) for i in range(3, 8)]
    assert trace_activity(names + spans + work, "method")[:3] == [11, 5, 1]
    for bad in (names + spans + work[:4], spans + work, names + spans + spans + work):
        with pytest.raises(ValueError):
            trace_activity(bad, "method")
    spans[3]["ts"] = 70
    with pytest.raises(ValueError):
        trace_activity(names + spans + work, "method")


def test_heterogeneity_is_separate_from_pooled_screen():
    # Qualifies with a pooled ratio of .95, but only two individual blocks reach 5%.
    b = np.repeat([80, 100, 120], [15, 2, 15])*1e6
    a = b - np.repeat([1, 5, 1], [15, 2, 15])*1e6
    assert np.median(a) / np.median(b) == .95
    draws = np.random.default_rng(42).integers(32, size=(256, 32))
    n, margin, _, hi, *omitted = robustness(a, b, draws)
    assert n == 2 and margin < 0 and hi < 0 and min(omitted) > .95


def test_aggregate_schema(plans, monkeypatch, tmp_path):
    monkeypatch.setitem(timing.__globals__, "DRAWS", 16)
    monkeypatch.setitem(timing_tables.__globals__, "DRAWS", 16)
    data = jobs(plans)[2:6]
    ns = np.full((3, 32, 32, 16), 10_000_000, dtype=np.int64)
    ns[0, ..., 8:] -= 500_000
    first = np.tile(np.repeat(np.arange(16), 2), (3, 32, 1))
    for i, job in enumerate(data):
        if i == 3:
            ns[0, ..., 8] += 1
        job.update(ns=ns.copy(), first=first, report=timing(ns, first))
    timing_tables(tmp_path, data)
    assert len((tmp_path / "paired.csv").read_text().splitlines()) == 289
    assert len((tmp_path / "carryover.csv").read_text().splitlines()) == 9217
    lines = (tmp_path / "screen.csv").read_text().splitlines()
    assert lines[1].endswith(",3,0") and lines[2].endswith(",4,1")
    with pytest.raises(ValueError, match="Invalid"):
        write(tmp_path, "bad", "value", [[np.nan]], 1)


@pytest.mark.parametrize("control, reference", [("soft_rank72", 0), ("matched64", 12)])
def test_carryover_excludes_both_slots(control, reference):
    first = np.tile(np.repeat(np.arange(16), 2), (32, 1))
    ns = np.full((32, 32, 16), 1000, dtype=np.int64)
    ns[..., 8] = np.arange(32)
    ns[..., reference] = np.arange(32) + 10
    rows = carryover_rows("42B", "project", "soft_rank72", control, ns, first)
    accepted = np.delete(np.arange(32), [16, 17, reference*2, reference*2+1])
    assert len(rows) == 32
    assert rows[19] == ["42B", "project", "soft_rank72", control, 19, 28,
                        np.median(accepted), np.median(accepted) + 10]
    first[1] = 8
    with pytest.raises(ValueError, match="carryover"):
        carryover_rows("42B", "project", "soft_rank72", control, ns, first)


@pytest.mark.parametrize("variant", ("base", "mask", "project", "both"))
def test_host_sections_ignore_nested_and_unrelated_operations(variant):
    from lookwhere.dense_mask_tables import host_profile
    sparse = variant in ("project", "both")
    tuned = variant in ("mask", "both")
    projection = ("reshape floor_divide add remainder index_select transpose pad flatten linear index add"
                  if sparse else "conv2d flatten transpose add arange index")
    mask = ("abs le all masked_fill upsample_bilinear2d argmax masked_fill to to"
            if tuned else "upsample_bilinear2d isfinite all masked_fill_ argmax stack all to to")
    steps = (projection + " cat layer_norm floor_divide remainder gather " + mask).split()
    events, tag = [], variant + "__grid64"
    for i in range(3, 8):
        def add(op, t, d, thread=0):
            events.append(dict(name=op, pid=3, tid=thread, ts=i*1000+t, dur=d, ph="X"))
        add(tag + "#" + str(i), 0, 300)
        for n, k in enumerate(steps):
            add("aten::" + k, n*10, 9)
            add("aten::conv2d", n*10+1, 2)
            add("aten::argmax", n*10, 4, 1)
    expected = [10*len(projection.split()), len(projection.split()), 80 if sparse else 0,
                72 if sparse else 0, int(sparse), int(sparse), 0]
    expected[-1] = 300 - expected[0] - 50
    assert host_profile(events[::-1], tag) == expected
    with pytest.raises(ValueError):
        host_profile([e for e in events if e["name"] != "aten::index"], tag)
    with pytest.raises(ValueError):
        host_profile(events[1:], tag)
    with pytest.raises(ValueError):
        host_profile(events + events[:1], tag)
    if sparse:
        with pytest.raises(ValueError):
            # Drop only the second, positional add.
            host_profile([e for e in events if e["name"] != "aten::add" or e["ts"] % 1000 < 40], tag)


def test_host_profile_rejects_ambiguous_concatenations():
    from lookwhere.dense_mask_tables import host_regions
    names = "reshape floor_divide remainder index_select pad flatten linear index add cat ".split()*2
    ops = [(2*i, 2*i+1, op) for i, op in enumerate(names)]
    with pytest.raises(ValueError, match="Ambiguous"):
        host_regions(ops, 1000, "both")


def test_trace_verification_binds_consumed_bytes(tmp_path):
    from hashlib import sha256
    from lookwhere.dense_mask_tables import capture_events

    trace = tmp_path / "sample.trace.json"
    events = [{"ts": 3.0, "dur": 2.5}]
    trace.write_text(json.dumps({"traceEvents": events}))
    expected_hash = sha256(trace.read_bytes()).hexdigest()
    assert capture_events(trace, expected_hash) == events
    trace.write_text(json.dumps({"traceEvents": []}))
    with pytest.raises(ValueError, match="Trace changed"):
        capture_events(trace, expected_hash)


def test_named_archive_is_authoritative(tmp_path, monkeypatch):
    from lookwhere import dense_gap_inputs as inputs, dense_mask_tables as tables

    paths = []

    def record(path):
        paths.append(path)
        return "unexpected"

    monkeypatch.setattr(inputs, "_checksum", record)
    named = tmp_path / "named-archive"
    suffix = "pr49-k72-s42/ranked-42/complete.json"
    with pytest.raises(ValueError, match="Wrong PR49"):
        inputs.load_inputs(tmp_path, 42)
    with pytest.raises(ValueError, match="Wrong PR49"):
        tables.mask_quality(named, tmp_path, {42: ({}, {})})
    assert paths == [tmp_path / "personal" / suffix, named / suffix]


def test_stage_worker_requires_historical_boot_chip_and_order(plans):
    from lookwhere.dense_mask_run import check_stage_worker

    job = jobs(plans)[1]["report"]
    host, chips, end = job["host"], job["device"]["chips"], job["span"][1]
    check_stage_worker(job, 1, chips[1], host, end + 1)
    for chip, boot, now in [(chips[0], host, end + 1), (chips[1], "f"*64, end + 1),
                            (chips[1], host, end)]:
        with pytest.raises(ValueError, match="rank binding"):
            check_stage_worker(job, 1, chip, boot, now)
