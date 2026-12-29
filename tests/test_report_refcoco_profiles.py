"""Fabricated rank-local records only. The XPlane converter is stubbed."""

from decimal import Decimal
import hashlib
import json

import pytest
from PIL import Image

from tools import report_refcoco_profiles as p


def _sha(b):
    return hashlib.sha256(b).hexdigest()


def _trace(tag, i):
    events = [{"ph": "M", "name": "process_name", "pid": 3, "args": {"name": "/device:TPU:0"}}]
    for j in range(3, 8):
        t = j*100
        events.append(dict(ts=t, dur=50, pid=8, tid=1, ph="X", name=f"textaware_{tag[-1]}_r{i}#{j}",
                           cat="user_annotation"))
        for dt in (5, 15):
            events.append(dict(ts=t+dt, dur=20, pid=3, tid=2, ph="X", name="PRIVATE_OP"))
    return dict(host_name="PRIVATE_HOST", traceEvents=events[::-1],
                distributedInfo=dict(world_size=4, rank=i, backend="tpu_dist"))


def _dump(path, obj):
    path.write_text(json.dumps(obj, sort_keys=True))


def _capture(base, tag="42-C", phase="train", budget=72):
    root = base/tag
    root.mkdir(parents=True)
    receipts, timing = [], []
    for i in range(4):
        folder = root / f"rank-{i}"
        folder.mkdir()
        blob = json.dumps(_trace(tag, i)).encode()
        plane = f"PRIVATE_PLANE_{tag}_{i}".encode()
        (folder/f"PRIVATE_HOST_{i}.xplane.pb").write_bytes(plane)
        (folder/"PRIVATE.pt.trace.json").write_bytes(blob)
        receipts.append(dict(rank=i, xplane_sha256=_sha(plane), trace_sha256=_sha(blob)))
        timing.append(dict(rank=i, active_steps=5, marker_ms=[.05]*5, tpu_event_union_ms=[.03]*5))
    info = dict(seed=int(tag[:2]), arm=tag[-1], warmup=3, active=5, ranks=receipts)
    if phase == "train":
        info.update(dataset="refcoco", scope=p.TRAIN_SCOPE, engineering=False, batch_size=8,
                    grad_acc_steps=32, optimizer_update=128, micro_step=4096, audit_sha256="a"*64,
                    teacher_sha256="b"*64, head_sha256="c"*64, llm_revision="d"*40,
                    checkpoint_sha256=_sha(tag.encode()))
    else:
        size = 1 if phase == "prefill" else 4
        reg = dict(mode="profile", study="pathways" if tag[-1] in "BD" else "refcoco",
                   phase=phase, world_size=4, limit=None, images=20, pairs=25, tags=[tag], split="development",
                   budget=budget, audit="a"*64, teacher="b"*64, update=128, batch_size=size, prompt_width=128,
                   code="d"*64, decoder="PRIVATE_DECODER", panel="e"*64, checkpoints={tag: _sha(tag.encode())},
                   specs={tag: "f"*64}, record_geometry=False)
        _dump(root/"registration.json", reg)
        raw = json.dumps(reg, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        info.update(world_size=4, phase="prefill" if phase == "prefill" else "offline", budget=budget,
                    registration_sha256=_sha(raw), recipients_per_step=1 if size == 1 else 2*size,
                    timing=timing, active_markers=20)
    _dump(root/"capture.json", info)
    return root


def _decode(blob, name, scratch):
    assert name.startswith("PRIVATE_HOST") and not list(scratch.iterdir())
    (scratch / "private_cache").write_bytes(b"PRIVATE_CACHE")
    summary = dict(memoryCapacity="5000000000", peakStats=dict(peakBytesInUse="3000000000"),
                   peakBytesUsageLifetime="1")
    samples = [dict(timeOffsetPs=str(2**63 + t),
                    aggregationStats=dict(heapAllocatedBytes=str(n), stackReservedBytes="1"))
               for t, n in [(10**9, 1500000000), (1, 2750000000), (0, 1000000000)]]
    mem = dict(memoryProfilePerAllocator={"0": dict(profileSummary=summary, memoryProfileSnapshots=samples)})
    overview = [dict(p=dict(device_duty_cycle_percent="15.5%", hardware_utilization_unavailable="true",
                            mxu_utilization_percent=0))]
    fields = ("operation", "step", "include_infeed_outfeed", "measured_flop_rate", "hbm_bw",
              "total_time", "roofline_efficiency")
    roofline = dict(cols=[dict(id=k) for k in fields], p=dict(peak_flop_rate=50000, peak_hbm_bw=800),
                    rows=[dict(c=[dict(v=x) for x in row]) for row in [
                          ("Program", "Total", True, 5000, 200, 100, .27),
                          ("Program", "Total", False, 100, 30, 100, .08)]])
    return mem, overview, [roofline]


@pytest.fixture(autouse=True)
def mock_converter(monkeypatch):
    monkeypatch.setattr(p.figures, "_decode", _decode)


def test_exact_clock_union_and_rank_activity():
    trace = _trace("42-X", 1)
    blob = json.dumps(trace).encode()
    for i in range(3, 8):
        for dt in (0, 5, 15):
            t = str(i*100+dt)
            blob = blob.replace(b'"ts": '+t.encode(), b'"ts": 1798126581852'+t.encode()+b'.000001')
    blob = blob.replace(b'"dur": 50', b'"dur": 50.000001')
    result = p._timing(blob, "42-X", 1)
    assert result["marker_start_ps"] == [i*100000000 for i in range(5)]
    assert result["marker_duration_ps"] == [50000001]*5
    assert result["tpu_event_union_ps"] == [30000000]*5
    assert p._ps(Decimal("12345678901234.000001")) == 12345678901234000001


@pytest.mark.parametrize("fault", ["overlap", "missing", "label", "rank", "dropped", "metadata", "event",
                                  "sub_ps", "invalid_width", "truncated", "no_device"])
def test_trace_negative_controls(fault):
    t = _trace("42-B", 1)
    e = t["traceEvents"]
    markers = [r for r in e if r.get("cat")]
    if fault == "overlap":
        markers[0]["ts"] = markers[1]["ts"]+1
    elif fault == "missing":
        e.remove(markers[0])
    elif fault == "label":
        markers[0]["name"] = "textaware_D_r1#7"
    elif fault == "rank":
        t["distributedInfo"]["rank"] = 2
    elif fault == "dropped":
        t["summary"] = [{"droppedEvents": 2}]
    elif fault == "metadata":
        e[-1]["args"]["trace_truncated"] = True
    elif fault == "event":
        e[0]["args"] = dict(message="hit maximum event limit")
    elif fault == "sub_ps":
        markers[0]["dur"] = .0000001
    elif fault == "invalid_width":
        e[0]["dur"] = -2
    elif fault == "truncated":
        t["event_limit_reached"] = True
    else:
        e[:] = [r for r in e if r.get("ts", 0) not in (305, 315)]
    with pytest.raises(ValueError):
        p._timing(json.dumps(t).encode(), "42-B", 1)


def test_missing_counters_not_zero(tmp_path):
    _, _, tables = _decode(b"", "PRIVATE_HOST", tmp_path)
    rates, pct = p._program(tables)
    assert (rates["program_compute_pct"], rates["program_hbm_bw_pct"], pct) == (10, 25, 27)
    tables[0]["rows"][0]["c"][-1]["v"] = None
    assert p._program(tables)[1] is None
    tables[0]["rows"].append(tables[0]["rows"][0])
    assert p._program(tables) == (None, None)
    assert p._program(None) == (None, None)


@pytest.mark.parametrize("phase,arm", [("train", "D"), ("train", "X"), ("prefill", "X"), ("batch", "B")])
def test_sealed_variants_and_plots(tmp_path, phase, arm, capsys):
    tag = "42-" + arm
    root = _capture(tmp_path, tag, phase)
    dst = tmp_path/"public"
    sha = _sha((root/"capture.json").read_bytes())
    p.main(["--capture", f"{tag}={root}", "--capture-sha256", f"{tag}={sha}", "--output", str(dst)])
    assert json.loads(capsys.readouterr().out)["status"] == "verified_files"
    data = json.loads((dst/"profiles.json").read_bytes())
    assert data["scope"]["phase"] == phase
    ranks = data["profiles"][0]["ranks"]
    assert len(ranks) == 4 and ranks[0]["points_ps_bytes"][1] == [1, 2750000001]
    assert ranks[0]["duty_cycle_pct"] == 15.5 and ranks[0]["mxu_utilization_pct"] is None
    assert ranks[0]["peak_hbm_gib"] == 3000000000 / 2**30
    assert ranks[0]["resident_hbm_gib"] is ranks[0]["lifetime_peak_gib"] is None
    assert len(list(dst.glob("*.png"))) == 4
    for path in dst.iterdir():
        assert b"PRIVATE" not in path.read_bytes() and str(tmp_path).encode() not in path.read_bytes()
        if path.suffix == ".png":
            with Image.open(path) as im:
                im.verify()
    with pytest.raises(ValueError, match="unsafe"):
        p.render({tag: root}, dst)


@pytest.mark.parametrize("fault", ["phase", "budget", "mixed", "relabel", "seal", "timing", "hash",
                                  "pin", "excluded", "micro", "selector", "reuse", "link", "no_plane"])
def test_incomplete_group_must_not_publish_comparison(tmp_path, fault):
    phase = "train" if fault in ("mixed", "micro", "selector") else "prefill"
    a = _capture(tmp_path, "42-A", phase)
    c = _capture(tmp_path, "42-C", "prefill" if fault == "mixed" else phase, 32 if fault == "budget" else 72)
    path = c/"capture.json"
    info = json.loads(path.read_bytes())
    if fault == "phase":
        info["phase"] = "offline"
    elif fault == "relabel":
        info["arm"] = "D"
    elif fault == "seal":
        reg = c/"registration.json"
        _dump(reg, dict(json.loads(reg.read_bytes()), update=129))
    elif fault == "timing":
        info["timing"][0]["tpu_event_union_ms"][0] = .01
    elif fault == "hash":
        next(c.rglob("*.trace.json")).write_bytes(b"corrupt")
    elif fault == "micro":
        info["micro_step"] = 128
    elif fault == "selector":
        info["head_sha256"] = "d"*64
    elif fault == "reuse":
        info["ranks"][1]["trace_sha256"] = info["ranks"][0]["trace_sha256"]
    elif fault == "link":
        (c/"rank-0"/"link.xplane.pb").symlink_to(next(a.rglob("*.xplane.pb")))
    elif fault == "no_plane":
        next(c.rglob("*.xplane.pb")).unlink()
    _dump(path, info)
    dst = tmp_path/"out"
    pins = {"42-A": "0"*64, "42-C": "0"*64} if fault == "pin" else {}
    status = p.render({"42-A": a, "42-C": c}, dst, pins=pins, incomplete=["42-C"] if fault == "excluded" else [])
    assert status["status"] == "incomplete" and status["errors"]
    assert [f.name for f in dst.iterdir()] == ["status.json"]
    assert "PRIVATE" not in json.dumps(status)


def test_matched_arms_and_public_failure(tmp_path):
    captures = {tag: _capture(tmp_path, tag) for tag in ("42-A", "42-C")}
    result, data = p._audit(captures, {}, set(), tmp_path)
    assert result["accepted"] == 2 and len(data["profiles"]) == 2
    with pytest.raises(SystemExit) as exc:
        p.main(["--capture", f"42-A={captures['42-A']}", "--incomplete", "42-A",
                "--output", str(tmp_path/"out")])
    assert exc.value.code == 2
    with pytest.raises(ValueError):
        p._entries(["42-X=a", "42-X=b"])
