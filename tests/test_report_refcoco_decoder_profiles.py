"""Synthetic rank receipts and numeric-only XProf reports."""
import json

import pytest

from tools import report_refcoco_decoder_profiles as p


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))
    return p.previous._sha(path.read_bytes())


def receipt(root, decoder="scalar", annotations_only=False):
    fp = p.previous._fingerprint
    single = decoder == "scalar"
    n = 1 if single else 128
    folder = root/"capture"
    reg = dict(arm="C", seed=42, selector_sha256="c"*64, phase="decode", condition="matched",
               decoder=decoder, budget=72, world_size=4, warmup=3, active=5, max_new_tokens=24,
               recipients_per_step=n, prompt_width=None if single else 128)
    outer = dict(probe="profile", replay="a"*64, checkpoints={"42-C": "b"*64}, host_level=2,
                 fits=["42-C"], decoder=decoder, schema="decoder-probes-v1")
    if annotations_only:
        outer["annotations_only"] = reg["annotations_only"] = True
    write(root/"registration.json", outer)
    write(folder/"registration.json", reg)
    inputs, ranks, timings = [], [], []
    for rank in range(4):
        write(folder/"turn-000000"/f"block-{rank}.done",
              dict(plan=fp(reg), rank=rank, block=rank, ok=True))
        inputs.append(dict(rank=rank, sha256=fp(["media",rank])))
        dest = folder/f"rank-{rank}"
        write(dest/"input.json", inputs[-1])
        plane = write(dest/f"test_{rank}.xplane.pb", ["r",rank])
        trace = write(dest/f"test_{rank}.trace.json", ["t",rank])
        ranks.append(dict(rank=rank, xplane_sha256=plane, trace_sha256=trace))
        timings.append(dict(rank=rank))
    digest = write(folder/"capture.json", dict(**reg, registration_sha256=fp(reg),
                   input_sha256=fp(inputs), ranks=ranks, timing=timings, active_markers=20))
    write(root/"complete.json", dict(registration=fp(outer), capture_sha256=digest,
                                      checked_recipients_per_rank=n, input_sha256=fp(inputs)))
    return dict(verification=dict(seal_sha256=outer["replay"]), checkpoints=outer["checkpoints"])


@pytest.mark.parametrize("decoder", ["scalar", "fixed"])
@pytest.mark.parametrize("annotations_only", [False, True])
def test_identity(tmp_path, decoder, annotations_only):
    scores = receipt(tmp_path, decoder, annotations_only)
    _, info = p.identity(tmp_path, scores)
    assert info["annotations_only"] is annotations_only
    assert info["fit"] == "42-C" and info["decoder"] == decoder
    assert str(tmp_path) not in json.dumps(info)


@pytest.mark.parametrize("broken", ["turn", "inputs", "width", "rank", "replay", "weights"])
def test_mismatches(tmp_path, broken):
    scores = receipt(tmp_path)
    if broken == "replay":
        scores["verification"]["seal_sha256"] = "f"*64
    if broken == "weights":
        scores["checkpoints"]["42-C"] = "0"*64
    if broken == "turn":
        write(tmp_path/"capture"/"turn-000000"/"block-1.done", {"ok": False})
    if broken == "inputs":
        write(tmp_path/"capture"/"rank-2"/"input.json", dict(rank=2, sha256="8"*64))
    if broken == "width":
        d = tmp_path/"complete.json"
        write(d, dict(json.loads(d.read_text()), checked_recipients_per_rank=128))
    if broken == "rank":
        d = tmp_path/"capture"/"capture.json"
        write(d, dict(json.loads(d.read_text()), active_markers=15))
    with pytest.raises(ValueError):
        p.identity(tmp_path, scores)


@pytest.mark.parametrize("msg", ["Maximum number of events reached", "1000000 events",
                                 "Dropped 123 events", "Too many trace events", "Trace was truncated",
                                 "dropped 1,024 trace events"])
def test_event_limit_suppresses_timing(tmp_path, monkeypatch, msg):
    scores = receipt(tmp_path)
    log = tmp_path/"log"
    digest = p.previous._sha((tmp_path/"capture/capture.json").read_bytes())
    log.write_text(f"Verified 42-C profile scalar\nSealed decoder capture {digest}\n"+msg)
    monkeypatch.setattr(p, "_convert", lambda *a: (None, None, None))
    report = p.summarize(tmp_path, scores, log, 0)
    assert report["event_cap_lines"] == 1 and report["median_marker_ms"] is None
    assert all(not r["memory"] and r["timing_status"] == "host_event_cap" for r in report["ranks"])
    assert msg not in json.dumps(report)
    with pytest.raises(ValueError):
        p.summarize(tmp_path, scores, log, 1)


def test_time_and_changed_files(tmp_path, monkeypatch):
    s = receipt(tmp_path, "fixed")
    log = tmp_path/"log"
    prefix = "Verified 42-C profile fixed\nFailed to associate host event\nSealed decoder capture "
    log.write_text(prefix+"0"*64)
    with pytest.raises(ValueError, match="identify this capture"):
        p.summarize(tmp_path, s, log, 0)
    log.write_text(prefix+p.previous._sha((tmp_path/"capture/capture.json").read_bytes()))
    monkeypatch.setattr(p, "_convert", lambda *a: (None, None, None))
    monkeypatch.setattr(p.previous, "_timing", lambda b, t, r, s: dict(marker_p50_ms=10+r))
    report = p.summarize(tmp_path, s, log, 0)
    assert report["association_warning_lines"] == 1 and report["event_cap_lines"] == 0
    assert report["median_marker_ms"] == 11.5 and report["amortized_ms_per_recipient"] == 11.5/128
    assert report["marker_range_ms"] == [10, 13]
    (tmp_path/"capture"/"rank-3"/"test_3.xplane.pb").write_bytes(b"changed")
    with pytest.raises(ValueError):
        p.summarize(tmp_path, s, log, 0)


def test_pair_and_digests():
    def make(fit, decoder):
        width = 1 if decoder == "scalar" else 128
        ranks = [dict(rank=i, xplane_sha256=p.previous._sha(f"{fit}-{decoder}-{i}".encode()),
                      trace_sha256=p.previous._sha(f"{decoder}-{fit}-{i}".encode()), timing_status="verified",
                      timing=dict(marker_p50_ms=1., marker_duration_ps=[10**9]*5, tpu_event_union_ps=[10**8]*5,
                                  events=600, marker_start_ps=[j*10**9 for j in range(5)]))
                 for i in range(4)]
        return dict(fit=fit, decoder=decoder, checkpoint=fit, host_level=0, selector_sha256=fit,
                    annotations_only=False,
                    input_sha256=fit, replay_sha256="5"*64, ranks=ranks, event_cap_lines=0,
                    recipients_per_step=width, median_marker_ms=1., marker_range_ms=[1., 1.],
                    amortized_ms_per_recipient=1./width)
    items = [make(fit, dec) for fit in p.TAGS for dec in ("scalar", "fixed")]
    assert p.pair(items)["ranks"] == 32
    items[0]["annotations_only"] = True
    with pytest.raises(ValueError, match="Unmatched capture"):
        p.pair(items)
    items[1]["annotations_only"] = True
    with pytest.raises(ValueError, match="Mixed tracing settings"):
        p.pair(items)
    items[0]["annotations_only"] = items[1]["annotations_only"] = False
    for broken in ("event_cap_lines", "recipients_per_step", "timing_status", "timing",
                   "tpu_event_union_ps", "marker_duration_ps", "marker_start_ps",
                   "events", "amortized_ms_per_recipient"):
        attempt = json.loads(json.dumps(items))
        row = attempt[1]
        if broken in row:
            row[broken] = 6
        elif broken in row["ranks"][1]:
            row["ranks"][1][broken] = None
        elif broken == "events":
            row["ranks"][2]["timing"]["events"] = 1_000_000
        else:
            row["ranks"][2]["timing"][broken][3] = 0
        with pytest.raises(ValueError):
            p.pair(attempt)
    items[0]["ranks"].append(items[1]["ranks"].pop())
    with pytest.raises(ValueError, match="four-rank"):
        p.pair(items)
    items[1]["ranks"].append(items[0]["ranks"].pop())
    items[1]["replay_sha256"] = "b"*64
    with pytest.raises(ValueError, match="different primary"):
        p.pair(items)
    items[1]["replay_sha256"] = "5"*64
    with pytest.raises(ValueError):
        p.pair(items[:-1])
    items[-1]["input_sha256"] = "mismatch"
    with pytest.raises(ValueError):
        p.pair(items)
    items[-1]["input_sha256"] = items[-2]["input_sha256"]
    items[0]["ranks"] = items[1]["ranks"]
    with pytest.raises(ValueError):
        p.pair(items)


def test_memory_timeline_reordered_in_picoseconds():
    def sample(t, used):
        return dict(timeOffsetPs=str(t), aggregationStats=dict(heapAllocatedBytes=used, stackReservedBytes=1))
    alloc = dict(profileSummary=dict(memoryCapacity=1024,peakStats=dict(peakBytesInUse=100)),
                 memoryProfileSnapshots=[sample(10**17+1,20),sample(10**17,99)])
    counters = p._counters({"memoryProfilePerAllocator":{"0":alloc}}, None, None)
    assert counters["points_ps_bytes"] == [[0,100],[1,21]]
    assert counters["memory_status"] == "verified" and counters["roofline"] is None


def test_effective_kineto_filter():
    raw = {"traceEvents": [{"cat":"user_annotation"}]*5}
    assert p._check_filter(json.dumps(raw)) == 5
    raw["traceEvents"].append({"cat":"cpu_op"})
    with pytest.raises(ValueError, match="CPU operators"):
        p._check_filter(json.dumps(raw))


def test_monitor_is_scoped_to_launch(tmp_path):
    from datetime import datetime, timezone
    import os

    def stamp(i):
        return datetime.fromtimestamp(i, timezone.utc).isoformat()

    for name in ("registration.json", "complete.json"):
        obj = tmp_path/name
        write(obj, {})
        os.utime(obj, (101, 101))
    wall = tmp_path/"wall"
    receipt = dict(started=stamp(100), ended=stamp(105), seconds=5, exit=0, source="a"*40)
    write(wall, receipt)
    polls = tmp_path/"meter"
    polls.write_text("".join(json.dumps(dict(time_utc=stamp(i), hbm_mxu_duty_pct={
        str(j): [j, 0, i-90] for j in range(4)}))+"\n" for i in range(98,107)))
    data = p._monitor(tmp_path, wall, polls)
    assert data["polls"] == 6 and data["hbm_pct"][-1] == [5., 0, 1, 2, 3]
    write(wall, dict(receipt, started=stamp(102), seconds=3))
    with pytest.raises(ValueError, match="profile wall clock"):
        p._monitor(tmp_path, wall, polls)
