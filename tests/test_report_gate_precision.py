"""CPU-only synthetic files. No profiles or numerical rows from a real run."""

import hashlib
import json
import math
import re

import numpy as np
import pytest
from PIL import Image

from tools import report_gate_precision as g


def _round(x):
    """Independent round-to-nearest-even via the value's binary exponent."""
    if x == 0:
        return 0.
    gap = 2. ** (math.frexp(x)[1] - 8)
    return round(x / gap) * gap


def _trajectory(start, history, lr, cast, store):
    f = np.float32
    w, m, v = start, f(0), f(0)
    gs = [.125, .125, -.125, .03125, -.125, -.125, -.125, .125]
    output = []
    for step, value in enumerate(gs, 1):
        grad = f(history * value)
        m = m * f(.9) + grad * f(.1)
        v = v * f(.999) + (grad * grad) * f(.001)
        prop = -f(lr) * (m / f(1 - .9**step)) / (np.sqrt(v / f(1 - .999**step)) + f(1e-8))
        prev, w = w, float(cast(f(w) + prop))
        output.append((float(grad), float(prop), prev, w))
        m, v = f(store(m)), f(store(v))
    return output


@pytest.fixture
def rows():
    items = []
    fmt = {g.FP: np.float32, g.BF: _round}
    for lr in (1e-4, 1e-5):
        for dt, cast in fmt.items():
            seq = {(w, h, md): _trajectory(w, h, lr, cast, store)
                   for w in g.GATES for h in (1, -1, 0) for md, store in fmt.items()}
            for s in range(8):
                for w in g.GATES:
                    for h in (1, -1, 0):
                        grad, _, x, y = seq[w, h, dt][s]
                        p = _round(x)
                        gap = 2. ** (math.frexp(p)[1] - 8)
                        r = dict(lr=lr, dtype=dt, initial=w, step=s + 1, grad=grad, before=x, after=y,
                                 delta=y-x, tanh_delta=float(cast(math.tanh(y)) - cast(math.tanh(x))),
                                 bf16_up=p+gap, bf16_down=p-(gap/2 if math.frexp(p)[0] == .5 else gap))
                        for md in fmt:
                            _, prop, a, b = seq[w, h, md][s]
                            r[md + "_proposal"] = prop
                            r[md + "_delta"] = b-a
                        items.append(r)
    return items


def test_signed_histories_and_storage(rows):
    data = g.summarize(g.validate_changes(rows))
    assert data["zero_controls"] == 128
    assert [r["changed"] for r in data["groups"]] == [16]*4 + [10, 2, 0, 0] + [16]*4 + [0]*4
    assert [r["reference_changed"] for r in data["controls"]] == [64, 64, 12, 12, 64, 64, 0, 0]
    assert all(r["nonzero_proposals"] == 64 for r in data["controls"])
    down, up = data["signed"][10:12]
    assert down["initial"] == up["initial"] == 1/32
    assert down["first_delta"] == -1/8192 and up["first_delta"] == 0
    assert down["bf16_gap_up"] == 2 * down["bf16_gap_down"]
    assert (down["changed"], up["changed"]) == (2, 0)
    assert g._bf(1 + 1/256) == 1 and g._bf(1 + 3/256) == 1 + 2/128


@pytest.mark.parametrize("field,value", [
    ("step", True), ("dtype", "BF16"), ("grad", -.125), ("before", 0), ("after", math.inf),
    ("delta", 0), ("tanh_delta", .1), ("bf16_up", 1), ("extra", "private"),
    (g.FP + "_proposal", 0), (g.BF + "_delta", 0), ("initial", math.nan)])
def test_broken_numeric_evidence(rows, field, value):
    rows[0][field] = value
    with pytest.raises(ValueError):
        g.validate_changes(rows)


def test_missing_duplicate_order_and_negative_control(rows):
    with pytest.raises(ValueError, match="384"):
        g.validate_changes(rows[:-1])
    with pytest.raises(ValueError, match="history"):
        g.validate_changes(rows[:1] + rows[:-1])
    rows[2].update(after=rows[0]["after"], delta=rows[0]["delta"], tanh_delta=rows[0]["tanh_delta"])
    with pytest.raises(ValueError, match="Zero-gradient"):
        g.validate_changes(rows)
    with pytest.raises(ValueError, match="Duplicate"):
        json.loads('{"step":1,"step":2}', object_pairs_hook=g._pairs)


def _trace(rank):
    events = [dict(ph="M", name="process_name", args={"name": "/device:TPU:0"}, pid=4, tid=0)]
    for tid, name in [(1, "XLA Ops"), (2, "XLA Modules")]:
        events += [dict(ph="M", name="thread_name", args={"name": name}, pid=4, tid=tid)] * 2
    for j in range(5):
        t = (j + 1) * 100
        for name, offset, width in [(f"gate_probe_r{rank}#{j+3}", 0, 40),
                                    ("Optimizer.step#AdamW.step", 1, 15)]:
            events.append(dict(ph="X", name=name, pid=33, tid=7, ts=t+offset,
                               dur=width, cat="user_annotation"))
        for tid in (1, 2):
            for offset in (-1, 2):
                events.append(dict(ph="X", name="PRIVATE_EVENT", pid=4, tid=tid, ts=t+offset, dur=4,
                                   cat="kernel", args={"device_duration_ps": "4000000"}))
    return dict(traceEvents=events, displayTimeUnit="ms", host_name="PRIVATE_HOST",
                distributedInfo=dict(rank=rank, world_size=4, backend="tpu_dist"))


def test_lane_unions_do_not_double_count():
    trace = _trace(2)
    trace["traceEvents"].reverse()
    t = g.trace_summary(trace, 2)
    assert t["host_p50_us"] == 40 and t["host_sum_us"] == 200
    for lane in ("ops", "modules"):
        assert t[lane+"_events"] == 10 and t[lane+"_outside_starts"] == 5
        assert t[lane+"_union_us"] == 35 and t[lane+"_inside_us"] == 30
    assert "PRIVATE" not in json.dumps(t)


@pytest.mark.parametrize("target,mod", [
    (0, {"args": {"name": "host"}}), (2, {"args": {"name": "Async XLA Ops"}}),
    (5, {"name": "gate_probe_r1#3"}), (5, {"dur": 110}), (6, {"ts": 90}),
    (7, {"dur": 0}), (8, {"ts": float("nan")}), (9, {"args": {"device_duration_ps": "1"}})])
def test_bad_trace_rejected(target, mod):
    trace = _trace(0)
    events = trace["traceEvents"]
    events[target] = dict(events[target], **mod)
    with pytest.raises(ValueError):
        g.trace_summary(trace, 0)


def test_wrong_rank_missing_and_duplicate_trace():
    with pytest.raises(ValueError, match="identity"):
        g.trace_summary(_trace(2), 3)
    for index in (5, 7):
        trace = _trace(0)
        trace["traceEvents"].append(trace["traceEvents"][index])
        with pytest.raises(ValueError):
            g.trace_summary(trace, 0)
    trace = _trace(3)
    trace["traceEvents"].pop(6)
    with pytest.raises(ValueError):
        g.trace_summary(trace, 3)


@pytest.fixture
def inputs(tmp_path, rows, monkeypatch):
    blob = json.dumps(rows).encode()
    sha = lambda b: hashlib.sha256(b).hexdigest()
    monkeypatch.setattr(g, "CHANGES_SHA256", sha(blob))
    for attempt in ("FIRST", "RETRY"):
        traces, planes = [], []
        for rank in range(4):
            folder = tmp_path / attempt / f"rank-{rank}"
            p = folder / "profile"
            p.mkdir(parents=True)
            (folder / "changes.json").write_bytes(blob)
            trace = json.dumps(dict(_trace(rank), tag=attempt)).encode()
            plane = f"PRIVATE_{attempt}_{rank}".encode()
            (p / "PRIVATE_TRACE.pt.trace.json").write_bytes(trace)
            (p / f"PRIVATE_PLANE_{rank}.xplane.pb").write_bytes(plane)
            traces.append(sha(trace))
            planes.append(sha(plane))
        monkeypatch.setattr(g, attempt + "_TRACES", tuple(traces))
        monkeypatch.setattr(g, attempt + "_PLANES", tuple(planes))
    return tmp_path / "RETRY", tmp_path / "FIRST"


def test_rank_evidence_and_attempt_roles(inputs):
    retry, first = inputs
    d = g.evidence(*inputs)
    assert d["identical_numeric_files"] and len(d["receipts"]) == 4
    assert d["sensitivity"]["receipts"][0]["trace_sha256"] != d["receipts"][0]["trace_sha256"]
    assert g.wandb_summary(d)["probe/BF16_0.0001/changed"] == 12
    with pytest.raises(ValueError, match="Unrecognized"):
        g.evidence(first, retry)
    target = next((retry / "rank-1").rglob("*.trace.json"))
    target.write_bytes(next((first / "rank-1").rglob("*.trace.json")).read_bytes())
    with pytest.raises(ValueError, match="Unrecognized"):
        g.evidence(*inputs)


def test_tamper_and_linked_input(inputs):
    retry, first = inputs
    p = retry / "rank-3" / "changes.json"
    p.write_bytes(p.read_bytes() + b" ")
    with pytest.raises(ValueError, match="Rank disagreement"):
        g.audit(retry)
    plane = next((first / "rank-1").rglob("*.xplane.pb"))
    plane.write_bytes(plane.read_bytes() + b"x")
    with pytest.raises(ValueError, match="Unrecognized"):
        g._pinned(first, g.FIRST_TRACES, g.FIRST_PLANES)
    plane.parent.joinpath("alias").symlink_to(plane)
    with pytest.raises(ValueError, match="Linked"):
        g.audit(first)


def test_release_cli_rebuild_and_privacy(inputs, tmp_path, capsys):
    output = tmp_path / "bundle"
    opts = ["--probe", str(inputs[0]), "--sensitivity", str(inputs[1])]
    g.main([*opts, "--output", str(output)])
    result = json.loads(capsys.readouterr().out)
    assert result["pages"] == 5
    assert result["sha256sums_sha256"] == g.verify(*inputs, output)
    for f in output.iterdir():
        assert b"PRIVATE_" not in f.read_bytes() and str(tmp_path).encode() not in f.read_bytes()
    for name, _, _ in g.PAGES:
        with Image.open(output / (name + ".png")) as im:
            assert im.size == (2160, 1350)
    assert len(re.findall(rb"/Type /Page\b", (output / "gate-precision.pdf").read_bytes())) == 5
    with pytest.raises(FileExistsError):
        g.render(*inputs, output)
    with pytest.raises(ValueError, match="inside probe"):
        g.render(*inputs, inputs[0] / "bundle")
    (output / "captures.csv").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="mismatch"):
        g.verify(*inputs, output)
