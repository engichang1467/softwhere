"""PR #54 offline capture checks. No accelerator, service or training data."""

import hashlib
import json
import math

import pytest

from lookwhere import dense_credit_profile as profile


def _write(path, value):
    path.write_text(json.dumps(value))


def _steps(label):
    events = [dict(name="process_name", pid=7, args={"name": "/device:TPU:0"})]
    for i in range(3, 8):
        events += [dict(name=f"{label}#{i}", ts=i*2000, dur=1000, ph="X", pid=2),
                   dict(name="private_op", ts=i*2000+1, dur=100, ph="X", pid=7)]
    return events


def _job(tmp_path, arm="exchange", seed=42, role="train"):
    root = tmp_path / f"private_scene_{seed}_{role}_{arm}"
    records = []
    for i in range(4):
        folder = root / "xprof" / f"rank-{i}" / "plugins" / "profile" / "private_host"
        folder.mkdir(parents=True)
        label = f"{arm}_r{i}"
        plane = folder / "private_host.xplane.pb"
        trace = folder / "private_host.pt.trace.json"
        plane.write_bytes(f"{seed} {arm} {role} {i}".encode())
        _write(trace, dict(traceEvents=_steps(label)[::-1], private_run_id=str(root)))
        records.append(dict(rank=i, method=label, active=5, xplane_sha256=hashlib.sha256(plane.read_bytes()).hexdigest(),
                            trace_sha256=hashlib.sha256(trace.read_bytes()).hexdigest()))
    _write(root / "profiles.json", records[::-1])
    identity = dict(arm=arm, role=role, seed=seed)
    _write(root / "config.json", dict(**identity, world_size=4, secret="private_request"))
    return dict(**identity, root=root)


def _snap(t, used):
    return dict(timeOffsetPs=str(t), aggregationStats=dict(heapAllocatedBytes=str(used), stackReservedBytes="32"),
                activityMetadata=dict(allocationBytes="150", address="private_address"))


def _payload(name, data):
    rank = int(data.split()[-1])
    overview = [dict(p=dict(device_duty_cycle_percent=f"{10+rank}%", hardware_utilization_unavailable="true",
                            mxu_utilization_percent="0.0%"))]
    total = dict(operation="Program", step="Total", include_infeed_outfeed=True, measured_flop_rate=2048,
                 total_time=100, hbm_bw=32, hbm_operational_intensity=60, operational_intensity=44,
                 roofline_efficiency=.375, compute_efficiency=.125, source_info="private_file")
    options = [dict(total, step="Average", total_time=0), total,
               dict(total, include_infeed_outfeed=False, hbm_bw=99)]
    roofline = [dict(p=dict(peak_flop_rate="16384", peak_hbm_bw="128", hbm_ridge_point="119.21"),
                     cols=[dict(id=k) for k in total], rows=[dict(c=[dict(v=r[k]) for k in total]) for r in options])]
    summary = dict(memoryCapacity=str(10*profile.GIB),
                   peakStats=dict(peakBytesInUse=str((5+rank)*profile.GIB)), peakBytesUsageLifetime="900")
    allocator = dict(profileSummary=summary, memoryProfileSnapshots=[_snap(1, 50)],
                     sampledTimelineSnapshots=[_snap(10**10, 300), _snap(10**9, 100), _snap(2*10**9, 200)])
    return overview, roofline, dict(memoryProfilePerAllocator={"0": allocator})


def _sample(t, v):
    return dict(unix=t, hbm_pct=[v+1]*4, tensorcore_pct=[v+i for i in range(4)], duty_pct=[v+2]*4)


def _monitor(root, data):
    path = root / "monitor.jsonl"
    path.write_text("".join(json.dumps(item) + "\n" for item in data))
    return path


def test_public_profile_figures_and_receipts(tmp_path, monkeypatch):
    monkeypatch.setattr(profile, "_decode", _payload)
    train = _job(tmp_path, "exchange1", 43)
    target = _job(tmp_path, "targets", 42, "targets")
    _monitor(train["root"], [_sample(10, 70), _sample(2, 10), _sample(3, 25)])
    out = tmp_path / "figures"
    rows = profile.profile_figures([train, target], out)
    assert "private" not in json.dumps(rows, allow_nan=False)
    assert [r["arm"] for r in rows] == ["exchange1", "targets"]
    a, b = rows
    assert a["max_peak_hbm_gib"] == 8 and a["median_duty_cycle_pct"] == 11.5
    assert a["median_roofline_efficiency_pct"] == 37.5
    assert [r["rank"] for r in a["ranks"]] == list(range(4))
    for rank in a["ranks"]:
        assert rank["active"] == 5 and rank["min_step_events"] == 1 and rank["profiled_p50_ms"] == 1
        assert rank["mxu_utilization_pct"] is None
        assert rank["hbm_bandwidth_pct"] == 25 and rank["hbm_intensity_flop_byte"] == 60
        assert rank["compute_efficiency_pct"] == 12.5
        assert rank["largest_snapshot_allocation_bytes"] == 150
    assert b["monitor"] is None and a["monitor"]["slots"][3]["median_tensorcore_pct"] == 28
    assert a["monitor"]["gaps_over_5s"] == 1
    assert len(a["figures"]) == 2 and len(b["figures"]) == 1
    assert {p.name for p in out.iterdir()} == set(a["figures"] + b["figures"])
    for path in out.iterdir():
        assert path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
        assert b"private" not in path.read_bytes()


@pytest.mark.parametrize("arm", profile.ARMS)
def test_all_registered_labels_and_mxu(tmp_path, monkeypatch, arm):
    row = _job(tmp_path, arm, role=arm if arm in ("targets", "smoke") else "train")

    def counters(name, data):
        overview, roof, mem = _payload(name, data)
        overview[0]["p"].update(hardware_utilization_unavailable=False, mxu_utilization_percent="37.1%")
        return overview, roof, mem

    monkeypatch.setattr(profile, "_decode", counters)
    report, timelines, _ = profile._job(row, set())
    assert [r["mxu_utilization_pct"] for r in report["ranks"]] == [37.1]*4
    assert timelines[0] == [(0, 132/profile.GIB), (1, 232/profile.GIB), (9, 332/profile.GIB)]


def test_monitor_sorts_whole_samples_and_rejects_conflicts(tmp_path):
    samples = [_sample(111, 90), _sample(104, 3), _sample(100, 16), _sample(104, 3)]
    summary, data = profile._monitor(_monitor(tmp_path, samples))
    assert summary["samples"] == 3 and summary["span_s"] == 11
    assert [(t, v["tensorcore_pct"][0]) for t, v in data] == [(0, 16), (4, 3), (11, 90)]
    for bad in [_sample(104, 17), _sample(math.nan, 2), _sample(128, 101), dict(_sample(8, 0), hbm_pct=[1])]:
        with pytest.raises(ValueError):
            profile._monitor(_monitor(tmp_path, samples + [bad]))


@pytest.mark.parametrize("issue", ["rank", "label", "active", "trace", "xplane", "duplicate", "arm", "seed"])
def test_bad_receipt_never_exports(tmp_path, monkeypatch, issue):
    monkeypatch.setattr(profile, "_decode", _payload)
    row = _job(tmp_path)
    path = row["root"] / "profiles.json"
    receipts = json.loads(path.read_bytes())
    proof = receipts[0]
    if issue == "rank":
        proof["rank"] = 0
    elif issue == "label":
        proof["method"] = "replay_r3"
    elif issue == "active":
        proof["active"] = 4
    elif issue in ("trace", "xplane"):
        proof[issue + "_sha256"] = "0"*64
    elif issue == "duplicate":
        proof["xplane_sha256"] = receipts[1]["xplane_sha256"]
    else:
        row[issue] = "replay" if issue == "arm" else 43
    _write(path, receipts)
    with pytest.raises(ValueError):
        profile.profile_figures([_job(tmp_path, "control"), row], tmp_path / "public")
    assert not (tmp_path / "public").exists()


@pytest.mark.parametrize("issue", ["overlap", "swapped", "missing", "idle", "other", "nan", "extra"])
def test_steps_must_be_ordered_and_active(issue):
    events = _steps("train")
    if issue == "overlap":
        events[3]["ts"] = events[1]["ts"] + 50
    elif issue == "swapped":
        events[3]["name"], events[1]["name"] = events[1]["name"], events[3]["name"]
    elif issue == "missing":
        events.pop(1)
    elif issue == "idle":
        events[2]["ts"] = events[1]["ts"] + events[1]["dur"]
    elif issue == "other":
        events[2]["pid"] = 10
    elif issue == "nan":
        events[3]["dur"] = math.nan
    else:
        events.append(dict(events[1], name="train#8"))
    with pytest.raises(ValueError):
        profile._activity(json.dumps(dict(traceEvents=events)), "train")


def test_no_peak_snapshot_substitution_or_ambiguous_roofline():
    _, tables, mem = _payload(None, b"0")
    allocator = mem["memoryProfilePerAllocator"]["0"]
    del allocator["sampledTimelineSnapshots"]
    metrics, timeline = profile._memory(mem)
    assert timeline == [] and metrics["peak_hbm_gib"] == 5
    allocator["profileSummary"]["memoryCapacity"] = "1"
    with pytest.raises(ValueError, match="HBM"):
        profile._memory(mem)
    table = tables[0]
    table["rows"].append(table["rows"][1])
    with pytest.raises(ValueError, match="program"):
        profile._roofline(table)


def test_cache_isolation_and_no_source_writes(tmp_path, monkeypatch):
    from pathlib import Path
    from xprof.convert import raw_to_tool_data

    plane = tmp_path / "private.xplane.pb"
    plane.write_bytes(b"stale")
    caches = []

    def convert(data, paths, tool, options):
        cache = Path(paths[0]).parent / "ALL_HOSTS.op_stats_v2.pb"
        assert Path(paths[0]).name == plane.name and cache.parent != tmp_path
        assert options["use_saved_result"] is False
        if tool == "overview_page":
            assert not cache.exists()
            cache.write_bytes(data[0])
            caches.append(cache)
        assert cache.read_bytes() == data[0]
        return json.dumps(tool), None

    monkeypatch.setattr(raw_to_tool_data, "xspace_to_tools_data_from_byte_string", convert)
    for payload in (b"capture_1", b"capture_2"):
        assert list(profile._decode(plane.name, payload)) == ["overview_page", "roofline_model", "memory_profile"]
    assert len(caches) == 2 and not any(c.exists() for c in caches)
    assert plane.read_bytes() == b"stale" and list(tmp_path.iterdir()) == [plane]


@pytest.mark.parametrize("canonical", [False, True])
def test_completion_binds_profile_digest(tmp_path, canonical):
    row = _job(tmp_path, "replay1")
    root = row.pop("root")
    cfg = json.loads((root / "config.json").read_bytes())
    data = (root / "profiles.json").read_bytes()
    content = json.loads(data)
    if canonical:
        data = json.dumps(content, sort_keys=True, separators=(",", ":")).encode()
    done = dict(config=cfg, profiles_sha256=hashlib.sha256(data).hexdigest())
    _write(root / "complete.json", done)
    assert profile._proofs(root, row) == content
    _write(root / "complete.json", dict(done, config=dict(cfg, seed=43)))
    with pytest.raises(ValueError, match="receipt"):
        profile._proofs(root, row)
    _write(root / "complete.json", done)
    content[0]["trace_sha256"] = "a" * 64
    _write(root / "profiles.json", content)
    with pytest.raises(ValueError, match="receipt"):
        profile._proofs(root, row)


def test_minimal_eval_capture_and_duplicate_job(tmp_path, monkeypatch):
    monkeypatch.setattr(profile, "_decode", _payload)
    job = _job(tmp_path, "replay", role="eval")
    (job["root"] / "config.json").unlink()
    report, _, _ = profile._job(job, set())
    assert report["figures"] == ["credit-42-eval-replay-xprof.png"]
    with pytest.raises(ValueError, match="Repeated"):
        profile.profile_figures([job, job], tmp_path / "public")
    with pytest.raises(ValueError, match="role"):
        profile.profile_figures([dict(job, role="../../private")], tmp_path / "public")
    assert not (tmp_path / "public").exists()


def test_smoke_monitor_and_isolated_role(tmp_path, monkeypatch):
    monkeypatch.setattr(profile, "_decode", _payload)
    row = _job(tmp_path, "smoke", seed=43, role="smoke")
    root = tmp_path / "personal" / "pr54-smoke43" / "credit-43"
    root.parent.mkdir(parents=True)
    row["root"] = row["root"].rename(root)
    _monitor(root, [_sample(18, 72), _sample(12, 22)])
    out = tmp_path / "out"
    result, = profile.profile_figures([row], out)
    assert result["role"] == result["arm"] == "smoke"
    assert result["figures"] == ["credit-43-smoke-smoke-xprof.png", "credit-43-smoke-smoke-monitor.png"]
    assert all((out / name).is_file() for name in result["figures"])
    assert result["monitor"]["slots"][0]["median_tensorcore_pct"] == 47
    assert [r["active"] for r in result["ranks"]] == [5]*4
    for change in (dict(role="train"), dict(arm="control"), dict(role="targets")):
        with pytest.raises(ValueError, match="role"):
            profile.profile_figures([{**row, **change}], out)
