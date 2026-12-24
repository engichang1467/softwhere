"""Offline file audit and figures for the standalone PR 69 AdamW gate probe.

python -m tools.report_gate_precision --probe RETRY --sensitivity FIRST --output personal/report69
python -m tools.report_gate_precision --probe RETRY --sensitivity FIRST --verify personal/report69

Each input is one untouched four-rank attempt. The first is excluded. Agreement of
files cannot certify launcher exit, source checkout, or a training effect.
No torch, XProf service, network, experiment tracker or model is needed.
"""

import argparse
import csv
import hashlib
import json
import math
import re
import statistics
import struct
from collections import defaultdict
from decimal import Decimal
from io import BytesIO, StringIO
from pathlib import Path

import matplotlib as mpl
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle


# Identifies the producer contract inspected for this reader, not an assertion
# that the files contain a signed run identity.
FIRST_SOURCE = "b542465a70f73d55f503b4959e87b5ea20afc9bfb96116026dc3b01af7df0b65"
RETRY_SOURCE = "65426e007ae47c8d8218fb0897bd8b12acf60a13ebe3a86631df06456c07ac73"
FP, BF = "torch.float32", "torch.bfloat16"
LABEL = {FP: "FP32", BF: "BF16"}
RATES = (1e-4, 1e-5)
GATES = (2**-7, 2**-5, 2**-4, 1.0)
GRADS = (.125, .125, -.125, .03125, -.125, -.125, -.125, .125)
SIGNS = (1, -1, 0)
FIELDS = {"lr", "step", "dtype", "initial", "grad", "before", "after", "delta",
          "tanh_delta", "bf16_down", "bf16_up"} | {
              d + suffix for d in (FP, BF) for suffix in ("_proposal", "_delta")}
STEPS = tuple(range(3, 8))


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _pairs(items):
    obj = dict(items)
    _check(len(items) == len(obj), "Duplicate JSON key")
    return obj


def _sha(blob):
    return hashlib.sha256(blob).hexdigest()


def _f(x):
    return struct.unpack(">f", struct.pack(">f", x))[0]


def _float(bits):
    return struct.unpack(">f", struct.pack(">I", bits))[0]


def _bf_bits(x):
    bits = struct.unpack(">I", struct.pack(">f", x))[0]
    return (bits + 32767 + ((bits >> 16) & 1)) & 0xffff0000


def _bf(x):
    return _float(_bf_bits(x))


def _advance(m, v, g, step, lr):
    """Independent scalar FP32 arithmetic, before the storage round."""
    m = _f(_f(m * _f(.9)) + _f(g * _f(.1)))
    v = _f(_f(v * _f(.999)) + _f(g * g * _f(.001)))
    num = _f(_f(-lr) * _f(m / _f(1 - .9**step)))
    den = _f(_f(math.sqrt(_f(v / _f(1 - .999**step)))) + _f(1e-8))
    return m, v, _f(num / den)


def validate_changes(rows):
    """Recover the two signed histories by the producer's step-major order."""
    _check(isinstance(rows, list) and len(rows) == 384, "Expected 384 signed observations")
    index = 0
    records = []
    for lr in RATES:
        for dtype, cast in ((FP, _f), (BF, _bf)):
            previous, refs = {}, {}
            for step, g in enumerate(GRADS, 1):
                for initial in GATES:
                    for sign in SIGNS:
                        r = rows[index]
                        index += 1
                        _check(type(r) is dict and set(r) == FIELDS, "Unexpected probe fields")
                        _check(all(type(r[k]) in (int, float) and math.isfinite(r[k])
                                   for k in FIELDS - {"dtype"}), "Invalid numeric field")
                        _check(type(r["step"]) is int and
                               (r["lr"], r["dtype"], r["step"], r["initial"], r["grad"]) ==
                               (lr, dtype, step, initial, g * sign), "Wrong order or signed history")
                        x, y, delta = r["before"], r["after"], r["delta"]
                        _check(x == previous.get((initial, sign), initial) and 0 < y < 2
                               and y == cast(y) and delta == y - x, "Broken parameter trajectory")
                        previous[initial, sign] = y
                        p = _bf_bits(x)
                        _check(r["bf16_down"] == _float(p - 65536) and r["bf16_up"] == _float(p + 65536),
                               "Wrong BF16 neighbors")
                        gate = r["tanh_delta"]
                        # Transcendental accuracy varies by backend. Structural zeros
                        # and the gate direction are checked separately from tolerance.
                        expected = cast(math.tanh(y)) - cast(math.tanh(x))
                        _check(gate == _f(gate) and abs(gate - expected) <= (0 if dtype == BF else 3e-7)
                               and (gate == 0 if delta == 0 else gate * delta >= 0), "Invalid tanh change")
                        if sign == 0:
                            _check(delta == gate == 0, "Zero-gradient history moved")
                        for md, store in ((FP, _f), (BF, _bf)):
                            key = initial, sign, md
                            m, v, w = refs.get(key, (0., 0., initial))
                            m, v, estimate = _advance(m, v, g * sign, step, lr)
                            prop = r[md + "_proposal"]
                            # CPU tensor division can round differently by a last bit.
                            _check(prop == _f(prop) and math.isclose(prop, estimate, rel_tol=3e-7),
                                   "Incorrect moment proposal")
                            new = cast(_f(w + prop))
                            _check(new - w == r[md + "_delta"], "Incorrect reference storage change")
                            refs[key] = store(m), store(v), new
                        # The stock optimizer may round inside kernels. Its response is
                        # measured, never forced equal to either crossed reference.
                        _check(delta == 0 or delta * r[dtype + "_proposal"] > 0, "Reversed update")
                        records.append(dict(r, history=sign))
    return records


def summarize(records):
    """Count each history once. Four replicas are agreement checks."""
    groups, controls, signed = [], [], []
    for lr in RATES:
        for dt in (FP, BF):
            active = [x for x in records if x["lr"] == lr and x["dtype"] == dt and x["history"]]
            for a in GATES:
                cells = [r for r in active if r["initial"] == a]
                groups.append(dict(lr=lr, weight=LABEL[dt], initial=a, n=len(cells),
                                   changed=sum(r["delta"] != 0 for r in cells),
                                   tanh_changed=sum(r["tanh_delta"] != 0 for r in cells),
                                   absolute_travel=sum(abs(r["delta"]) for r in cells)))
                for sign in SIGNS[:2]:
                    seq = [r for r in cells if r["history"] == sign]
                    r = seq[0]
                    signed.append(dict(lr=lr, weight=LABEL[dt], initial=a, first_gradient=r["grad"],
                                       first_delta=r["delta"], first_proposal_fp32=r[FP + "_proposal"],
                                       bf16_gap_down=a - r["bf16_down"], bf16_gap_up=r["bf16_up"] - a,
                                       changed=sum(x["delta"] != 0 for x in seq),
                                       final_minus_start=seq[-1]["after"] - a))
            for md in (FP, BF):
                key = md + "_delta"
                controls.append(dict(lr=lr, weight=LABEL[dt], moments=LABEL[md], n=len(active),
                                     stock_changed=sum(x["delta"] != 0 for x in active),
                                     reference_changed=sum(x[key] != 0 for x in active),
                                     mismatched_deltas=sum(x[key] != x["delta"] for x in active),
                                     max_abs_delta_gap=max(abs(x[key] - x["delta"]) for x in active),
                                     nonzero_proposals=sum(x[md + "_proposal"] != 0 for x in active)))
    return dict(groups=groups, signed=signed, controls=controls,
                zero_controls=sum(not r["history"] for r in records))


def _ns(value):
    _check(type(value) in (int, float, Decimal) and math.isfinite(value), "Invalid trace clock")
    return round(Decimal(str(value)) * 1000)


def _span(event):
    t, dur = _ns(event.get("ts")), _ns(event.get("dur"))
    _check(event.get("ph") == "X" and dur > 0, "Invalid complete event")
    return t, t + dur


def _union(spans):
    end, total = None, 0
    for a, b in sorted(spans):
        left = a if end is None else max(a, end)
        total += max(0, b - left)
        end = b if end is None else max(end, b)
    return total


def trace_summary(trace, rank):
    """Audit host annotations and two separate Kineto TPU lanes, in ns.

    Kineto JSON ts and dur are microseconds regardless of displayTimeUnit.
    Host alignment can move an event across a marker. Do not assign kernels
    to individual iterations or subtract device intervals from host duration.
    """
    info = trace.get("distributedInfo", {})
    _check(type(info.get("rank")) is int and info["rank"] == rank
           and info.get("world_size") == 4 and info.get("backend") == "tpu_dist",
           "Wrong distributed identity")
    events = trace.get("traceEvents")
    _check(isinstance(events, list) and 0 < len(events) < 1_000_000, "Invalid trace size")
    procs, threads = defaultdict(set), defaultdict(set)
    markers, optim = [], []
    for e in events:
        name = e.get("name", "")
        if name in ("process_name", "thread_name"):
            label = e.get("args", {}).get("name")
            _check(e.get("ph") == "M" and type(label) is str, "Malformed track metadata")
            if name == "process_name":
                procs[e["pid"]].add(label)
            else:
                threads[e["pid"], e["tid"]].add(label)
        elif name.startswith("gate_probe_r") and "#" in name:
            markers.append(e)
        elif name == "Optimizer.step#AdamW.step":
            optim.append(e)
    pids = [p for p, names in procs.items() if any(n.startswith("/device:TPU:") for n in names)]
    _check(len(pids) == 1 and len(procs[pids[0]]) == 1 and
           re.fullmatch(r"/device:TPU:[0-9]+", next(iter(procs[pids[0]]))), "Ambiguous TPU process")
    pid = pids[0]
    _check(all(len(names) == 1 and next(iter(names)) for (p, _), names in threads.items() if p == pid),
           "Conflicting TPU tracks")
    _check(len(markers) == len(optim) == 5, "Missing or duplicate host markers")
    markers.sort(key=_span)
    optim.sort(key=_span)
    windows = list(map(_span, markers))
    _check([e["name"] for e in markers] == [f"gate_probe_r{rank}#{i}" for i in STEPS]
           and all(left[1] <= right[0] for left, right in zip(windows, windows[1:])),
           "Wrong rank or overlapping marker sequence")
    host = markers[0]["pid"], markers[0]["tid"]
    _check(host[0] != pid and all((e["pid"], e["tid"]) == host and e.get("cat") == "user_annotation"
                                 for e in markers + optim), "Invalid host annotation track")
    _check(all(a <= x and y <= b for (a, b), (x, y) in zip(windows, map(_span, optim), strict=True)),
           "Missing optimizer step within marker")
    widths = [b - a for a, b in windows]
    summary = dict(rank=rank, events=len(events), markers=len(markers),
                   host_p50_us=statistics.median(widths) / 1000, host_sum_us=sum(widths) / 1000,
                   **{f"marker_{s}_us": d / 1000 for s, d in zip(STEPS, widths, strict=True)})
    for lane, label in (("ops", "XLA Ops"), ("modules", "XLA Modules")):
        tids = [t for (p, t), names in threads.items() if p == pid and label in names]
        _check(len(tids) == 1, "Missing or ambiguous XLA lane")
        spans = []
        for e in events:
            if e.get("pid") != pid or e.get("tid") != tids[0] or e.get("ph") == "M":
                continue
            span = _span(e)
            ps = e.get("args", {}).get("device_duration_ps", "")
            _check(e.get("cat") == "kernel" and re.fullmatch("[0-9]+", str(ps))
                   and int(ps) > 0 and abs(int(ps) - 1000 * (span[1] - span[0])) <= 1000,
                   "Inconsistent kernel duration")
            spans.append(span)
        _check(len(set(spans)) == len(spans) and spans, "Empty or duplicate XLA spans")
        clipped = [(max(a, x), min(b, y)) for a, b in spans for x, y in windows if a < y and b > x]
        _check(all(any(a < y and b > x for a, b in spans) for x, y in windows),
               "Missing device work in a marker")
        summary[lane + "_events"] = len(spans)
        summary[lane + "_outside_starts"] = sum(not any(x <= a < y for x, y in windows) for a, _ in spans)
        summary[lane + "_union_us"] = _union(spans) / 1000
        summary[lane + "_inside_us"] = _union(clipped) / 1000
    return summary


# Prevent a later clean retry from silently reusing a trace or XPlane from
# the first attempt whose launcher reported an error. Pins are in rank order.
FIRST_TRACES = (
    "6d627d9a63cbbf73e267711f792f0dcf078c1d0e6325755c8bc77368cfd0038b",
    "f51da2ed3340670f23dffa8617d95797a6daf3b40d33ffb1b14e0dce0ffe921c",
    "f134a2a6627d624fac4b51d6c73a356988c65184226adf07a3c0e53fba70a4e1",
    "64f7f2b9b51a2baae4499ca3cc53620d1ffd4b21dceb74326101faeac2f29f3e",
)
FIRST_PLANES = (
    "0053611ece9ab5fa0aaf1c2268c5f9841ce6cff4c36aad1e04a6a9fc7e56db9d",
    "f000899e4f2b7f6589acdccbc43573122336433aecb75d1a2aa1d502d43e5a35",
    "2dad4a172a65a7b076171a84707420428353eb03e19834fbe0fb7acbd91e5393",
    "8ed3e3de8cf4d480ac8748d8696694e936ddd517a55a7d09aa848d4cc1b3c015",
)
RETRY_TRACES = (
    "e2653e625e38dca35ff4eeded67f5eb8cc75f66dd0fdd5d246311fc78657c33e",
    "15a86f47e5291d30fd3c99c5d083e79487b986823929cd143a9dd6b8542f3525",
    "48b2eadb4b11c8fefae9a09ecbfe7141553508685b04e5290911269a17d8ebcf",
    "f4f47c7d2601b71608ebb770bbd6f8b417e9dee4ecf0003e6542a4f20cf000d7",
)
RETRY_PLANES = (
    "b86d82d7afc80aeb1f499013ca9ba5dfdc6c8d0178f110b4f6d19707161a6f5c",
    "d928af276624fc472589c086b45d298db9c004f8256695f6afc71c2e095d00e0",
    "b796f8fc8b0e83dba0f277296cdb106947f0092fddaeefefcfa77da1872f10dc",
    "964a4efebc5f926826ce6ccac31bf3a15444306e2d81a43124cc53ea7b7760f2",
)
CHANGES_SHA256 = "bdbcdcff46702bf01b2a3c9847ea457b4a7a553f2dd5460d58b76bc3223e33d5"


def _read(path, limit):
    _check(not path.is_symlink() and path.is_file() and 0 < path.stat().st_size <= limit,
           "Missing or invalid input")
    return path.read_bytes()


def _profile_files(folder, rank):
    _check(not folder.is_symlink() and folder.is_dir(), "Missing profile directory")
    files = list(folder.rglob("*"))
    _check(not any(p.is_symlink() for p in files), "Linked profile input")
    traces = [p for p in files if p.name.endswith(".trace.json")]
    planes = [p for p in files if p.name.endswith(".xplane.pb")]
    _check(len(traces) == len(planes) == 1 and planes[0].name.endswith(f"_{rank}.xplane.pb"),
           "Wrong XPlane rank or profile inventory")
    return _read(traces[0], 32 << 20), _read(planes[0], 64 << 20)


def audit(probe):
    """Return aggregate counts and digests only. No event strings or host paths."""
    root = Path(probe)
    _check(root.is_dir() and not root.is_symlink() and
           {x.name for x in root.glob("rank-*")} == {f"rank-{r}" for r in range(4)},
           "Expected exactly four rank directories")
    receipts, captures = [], []
    for rank in range(4):
        folder = root / f"rank-{rank}"
        _check(folder.is_dir() and not folder.is_symlink(), "Invalid rank directory")
        blob = _read(folder / "changes.json", 1 << 20)
        if not rank:
            result = summarize(validate_changes(json.loads(blob, object_pairs_hook=_pairs)))
        else:
            _check(_sha(blob) == receipts[0]["changes_sha256"], "Rank disagreement")
        trace, plane = _profile_files(folder / "profile", rank)
        capture = json.loads(trace, object_pairs_hook=_pairs, parse_float=Decimal)
        captures.append(trace_summary(capture, rank))
        receipts.append(dict(rank=rank, changes_sha256=_sha(blob), trace_sha256=_sha(trace),
                             xplane_sha256=_sha(plane), trace_bytes=len(trace), xplane_bytes=len(plane)))
    traces = tuple(x["trace_sha256"] for x in receipts)
    planes = tuple(x["xplane_sha256"] for x in receipts)
    _check(len(set(planes)) == len(set(traces)) == 4, "Repeated profile")
    _check(len({(x["ops_events"], x["modules_events"]) for x in captures}) == 1,
           "Inconsistent XLA event counts across ranks")
    result.update(captures=captures, receipts=receipts)
    return result


def _pinned(root, traces, planes):
    data = audit(root)
    receipts = data["receipts"]
    _check(tuple(x["trace_sha256"] for x in receipts) == traces and
           tuple(x["xplane_sha256"] for x in receipts) == planes and
           receipts[0]["changes_sha256"] == CHANGES_SHA256,
           "Unrecognized attempt, changed input or mixed retries")
    return data


def evidence(probe, sensitivity):
    """Bind roles by all source hashes. Treat exit status as operator-reported."""
    data = _pinned(probe, RETRY_TRACES, RETRY_PLANES)
    first = _pinned(sensitivity, FIRST_TRACES, FIRST_PLANES)
    _check(all(data[k] == first[k] for k in ("groups", "signed", "controls", "zero_controls")),
           "Sensitivity comparison failed")
    data.update(launcher="Canonical retry", schema_source_sha256=RETRY_SOURCE,
                identical_numeric_files=True,
                sensitivity=dict(launcher="Excluded first attempt", schema_source_sha256=FIRST_SOURCE,
                                 receipts=first["receipts"], captures=first["captures"]))
    return data


INK, MUTED, RULE = "#112c41", "#405565", "#d3e0e7"
TEAL, PLUM, RUST = "#006c66", "#704486", "#944500"
PALE = "#eef5f6"


def _text(ax, x, y, s, size=12, color=INK, bold=False, align="left"):
    ax.text(x, y, str(s), fontsize=size, color=color, fontweight="bold" if bold else "normal",
            ha=align, va="center", parse_math=False)


def _box(ax, x, y, w, h, color):
    ax.add_patch(Rectangle((x, y), w, h, fc=color, ec="none", zorder=0))


def _bar(ax, x, y, w, fraction, color):
    _check(0 <= fraction <= 1, "Invalid bar scale")
    _box(ax, x, y - 6, w, 12, RULE)
    _box(ax, x, y - 6, fraction * w, 12, color)


def _row(ax, xs, y, labels, *, header=False):
    for x, s in zip(xs, labels, strict=True):
        _text(ax, x, y, s, 10.8 if header else 12, MUTED if header else INK, header, "center")
    if header:
        _box(ax, 50, y + 21, 1340, 1, RULE)


def _page(data, num, topic, title, sub, notes):
    fig = Figure(figsize=(14.4, 9), dpi=100, facecolor="white")
    FigureCanvasAgg(fig)
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 1440), ylim=(900, 0))
    ax.set_axis_off()
    _box(ax, 50, 29, 7, 20, TEAL)
    _text(ax, 70, 39, "TEXTAWARE    /    ADAMW    /    " + topic, 11, TEAL, True)
    _text(ax, 1390, 39, "PR 69     /     " + data["launcher"].upper() + "    •    FILE AUDIT",
          10.5, RUST, True, "right")
    _text(ax, 50, 91, title, 22.5, INK, True)
    _text(ax, 50, 137, sub, 13, MUTED)
    _box(ax, 50, 748, 1340, 1, RULE)
    for i, note in enumerate(notes):
        _text(ax, 50, 774 + i * 28, note, 11.3, MUTED)
    _box(ax, 0, 847, 1440, 53, INK)
    _text(ax, 50, 873, "SOFTWHERE     /     TPU     •     Four ranks     /     Standalone scalar gates     /     Synthetic gradients",
          10.7, "white")
    _text(ax, 1390, 873, f"{num:02}   /   05", 11, "white", True, "right")
    return ax


def _gate(x):
    return f"1/{round(1/x)}" if x != 1 else "1"


def _groups(data):
    ax = _page(data, 1, "STOCK OPTIMIZER", "How often did the stored gate change?",
               "Each row has two opposite gradient histories of eight steps. Move counts compare consecutive stored values.",
               ["Each rank recorded 384 observations. The four identical files count once. Zero-gradient histories stayed fixed.",
                "Both parameter and moment storage follow the stock dtype. Weight decay was zero. No gradients came from a model.",
                "These counts describe deterministic steps. They cannot explain historical loss or grounding accuracy by themselves."])
    xs = [122, 285, 595, 843, 1100, 1294]
    _row(ax, xs, 201, ["Learning rate", "Initial gate", "FP32 changed", "BF16 changed",
                        "tanh changed", "tanh changed"], header=True)
    _text(ax, 1100, 176, "FP32", 10, TEAL, True, "center")
    _text(ax, 1294, 176, "BF16", 10, PLUM, True, "center")
    rows = {(r["lr"], r["initial"], r["weight"]): r for r in data["groups"]}
    for i, (lr, a) in enumerate((lr, a) for lr in RATES for a in GATES):
        y = 256 + 51 * i + 19 * (i >= 4)
        if i % 2 == 0:
            _box(ax, 50, y - 23, 1340, 46, PALE)
        f, b = [rows[lr, a, dt] for dt in LABEL.values()]
        _row(ax, xs, y, [f"{lr:g}", _gate(a), "", "", f"{f['tanh_changed']} / 16", f"{b['tanh_changed']} / 16"])
        for x, color, cell in [(456, TEAL, f), (730, PLUM, b)]:
            _bar(ax, x, y, 145, cell["changed"] / cell["n"], color)
            _text(ax, x + 164, y, f"{cell['changed']} / 16", 12, color, True)
    for x, color, dt in [(50, TEAL, "FP32"), (731, PLUM, "BF16")]:
        count = sum(r["changed"] for r in rows.values() if r["weight"] == dt)
        _text(ax, x, 698, f"{dt}    {count} / 128   nonzero-gradient steps moved", 15, color, True)
    return ax


def _signed(data):
    ax = _page(data, 2, "DIRECTION AND SPACING", "Which signed steps survived BF16 storage?",
               "The first positive gradient proposes a decrease. Its mirrored history proposes an increase. Values below use millionths of a gate unit.",
               ["Spacing is asymmetric at each power of two. The columns give the full distance to the next lower and higher BF16 values.",
                "The dashed line marks zero in the paired bars. The bar scale is shared. The final columns count moves across each eight-step history.",
                "The history label follows the initial gradient. Momentum can change the sign of a later update relative to its current gradient."])
    cells = {(r["lr"], r["initial"], r["first_gradient"]): r for r in data["signed"] if r["weight"] == "BF16"}
    xs = [108, 226, 365, 493, 659, 873, 1085, 1284]
    _row(ax, xs, 203, ["LR", "Start", "Gap ↓", "Gap ↑", "Proposal |Δ|", "First stored Δ",
                        "Down / up", "Moves (+g / −g)"], header=True)
    scale = max(abs(r["first_delta"]) for r in cells.values()) or 1
    for i, (lr, a) in enumerate((lr, a) for lr in RATES for a in GATES):
        y = 257 + 52 * i + 22 * (i >= 4)
        if i % 2 == 0:
            _box(ax, 50, y - 23, 1340, 46, PALE)
        d, u = cells[lr, a, .125], cells[lr, a, -.125]
        down, up = d["first_delta"], u["first_delta"]
        _row(ax, xs, y, [f"{lr:g}", _gate(a), f"{1e6*d['bf16_gap_down']:,.2f}",
                          f"{1e6*d['bf16_gap_up']:,.2f}", f"{1e6*abs(d['first_proposal_fp32']):.2f}", "",
                          f"{down*1e6:.2f} / {up*1e6:.2f}", f"{d['changed']} / {u['changed']}"])
        _box(ax, 873 + 94 * down / scale, y - 6, -94 * down / scale, 12, PLUM)
        _box(ax, 873, y - 6, 94 * up / scale, 12, TEAL)
    ax.plot([873, 873], [232, 670], color=MUTED, lw=1, ls="--")
    _text(ax, 50, 702, "Decrease   +0.125 initial gradient", 12, PLUM, True)
    _text(ax, 470, 702, "Increase   −0.125 initial gradient", 12, TEAL, True)
    _text(ax, 920, 702, "Proposal uses the FP32 moment reference.", 11.5, MUTED)
    return ax


def _crossed(data):
    ax = _page(data, 3, "STORAGE CONTROLS", "How much does moment storage affect the update?",
               "The reference computes in FP32, then rounds each stored weight and moment. Each row covers 64 signed steps at one learning rate.",
               ["Stock AdamW uses the listed weight dtype for both weights and moments. Crossed formats occur only in the numerical reference.",
                "Different Δ counts exact disagreements in signed step size versus stock at the same weight dtype. Max gap is the largest absolute discrepancy.",
                "Equal move counts can hide magnitude differences. This probe does not identify the effect of a precision change in a trained model."])
    xs = [116, 263, 419, 571, 730, 928, 1131, 1308]
    _row(ax, xs, 194, ["LR", "Weight", "Ref. moments", "Proposals ≠ 0", "Stock moves",
                       "Ref. moves", "Different Δ", "Max gap"], header=True)
    for i, r in enumerate(data["controls"]):
        y = 248 + i * 54 + 20 * (i >= 4)
        if i % 2 == 0:
            _box(ax, 50, y - 24, 1340, 48, PALE)
        _row(ax, xs, y, [f"{r['lr']:g}", r["weight"], r["moments"], r["nonzero_proposals"],
                          r["stock_changed"], r["reference_changed"], "", f"{r['max_abs_delta_gap']:.3g}"])
        n = r["mismatched_deltas"]
        _bar(ax, 1058, y, 96, n / r["n"], PLUM)
        _text(ax, 1170, y, n, 12, PLUM, True)
    _text(ax, 50, 701, "Moment precision can affect step size even if the parameter moves on every step.", 13, TEAL, True)
    return ax


def _profile(data, excluded=False):
    both = data["captures"] + data["sensitivity"]["captures"]
    host_limit = math.ceil(max(r["host_p50_us"] for r in both) / 500) * 500
    lane_limit = math.ceil(max(r[k + "_union_us"] for r in both for k in ("ops", "modules")) / 10) * 10
    if excluded:
        data = data["sensitivity"]
    title = ("First launch failed despite identical numerical files" if excluded else
             "Five synchronized markers per rank, both dtypes together")
    ax = _page(data, 5 if excluded else 4, "XPROF   /   KINETO", title,
               "Separate profiled pass at LR 0.0001. Each marker includes gradient copies, one AdamW call on both parameters, tanh and synchronization.",
               ["The launcher error excludes this attempt. It adds no observations to the retry. The four numerical files match the retry byte for byte."
                if excluded else
                "Marker indices 3–7 follow three warmup steps. Timings include profiler overhead and do not compare FP32 speed with BF16 speed.",
                "Each lane merges overlapping intervals independently. Never add the two lanes. Inside is the intersection with the five host windows.",
                "Clock alignment can move events across boundaries. Lane coverage cannot establish hardware utilization, FLOPs or an unprofiled speedup."])
    captures = data["captures"]
    _text(ax, 50, 192, "Host annotation duration   /   ms", 13, TEAL, True)
    xs = [100, 265, 415, 565, 715, 865, 1152]
    _row(ax, xs, 235, ["Rank", "#3", "#4", "#5", "#6", "#7", f"Median (0–{host_limit/1000:g} ms)"], header=True)
    for i, r in enumerate(captures):
        y = 283 + 39 * i
        if i % 2 == 0:
            _box(ax, 50, y - 18, 1340, 36, PALE)
        _row(ax, xs, y, [i] + [f"{r[f'marker_{j}_us']/1000:.3f}" for j in STEPS] + [""])
        _bar(ax, 1000, y, 230, r["host_p50_us"] / host_limit, TEAL)
        _text(ax, 1252, y, f"{r['host_p50_us']/1000:.3f}", 12, TEAL, True)
    _text(ax, 50, 462, f"TPU lane coverage   /   full-capture bars span 0–{lane_limit} µs", 13, PLUM, True)
    _text(ax, 1370, 462, "Outside = event starts beyond all host windows", 11, MUTED, False, "right")
    xs = [100, 250, 404, 548, 698, 858, 1019, 1169, 1320]
    _row(ax, xs, 509, ["Rank", "Ops count", "Ops µs", "Inside µs", "Outside",
                       "Modules count", "Modules µs", "Inside µs", "Outside"], header=True)
    for i, r in enumerate(captures):
        y = 560 + 45 * i
        if i % 2 == 0:
            _box(ax, 50, y - 20, 1340, 40, PALE)
        values = [i]
        for lane in ("ops", "modules"):
            values += [r[lane + "_events"], f"{r[lane + '_union_us']:.3f}",
                       f"{r[lane + '_inside_us']:.3f}", r[lane + "_outside_starts"]]
        _row(ax, xs, y, values)
        for x, lane in [(404, "ops"), (1019, "modules")]:
            _box(ax, x - 55, y + 12, 110, 4, RULE)
            _box(ax, x - 55, y + 12, 110 * r[lane + "_union_us"] / lane_limit, 4, PLUM)
    return ax


PAGES = (
    ("01-movement", _groups, "Stock parameter and tanh changes by initial value and learning rate"),
    ("02-direction", _signed, "BF16 spacing and oppositely signed changes at the first step"),
    ("03-storage", _crossed, "Reference weight and moment storage crossed against stock AdamW"),
    ("04-profile", _profile, "Canonical retry, profiled host markers and separate XLA lane coverage"),
    ("05-sensitivity", lambda d: _profile(d, True), "Excluded launch, separate profile and numerical agreement"),
)


def _figures(data):
    pages, pdf = {}, BytesIO()
    settings = {k: v for k, v in mpl.rcParamsDefault.items() if k != "backend"}
    settings.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "text.usetex": False})
    meta = {"Title": "Standalone TPU gate precision probe", "Creator": "SoftWhere TextAware",
            "CreationDate": None, "ModDate": None}
    with mpl.rc_context(settings), PdfPages(pdf, metadata=meta) as book:
        for name, draw, _ in PAGES:
            ax = draw(data)
            fig = ax.figure
            fig.canvas.draw()
            boxes = []
            for label in ax.texts:
                if not label.get_text():
                    continue
                box = label.get_window_extent(fig.canvas.get_renderer())
                _check(fig.bbox.contains(*box.min) and fig.bbox.contains(*box.max),
                       f"Clipped text in {name}")
                _check(not any(box.overlaps(b) for b in boxes), f"Overlapping labels in {name}")
                boxes.append(box)
            buf = BytesIO()
            fig.savefig(buf, format="png", dpi=150, metadata={"Software": "SoftWhere TextAware"})
            pages[name + ".png"] = buf.getvalue()
            book.savefig(fig)
            fig.clear()
    pages["gate-precision.pdf"] = pdf.getvalue()
    return pages


def _json(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def _csv(rows):
    buf = StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode()


def wandb_summary(data):
    """Numeric fields only for an offline summary of the canonical retry."""
    result = {"probe/replicas": len(data["receipts"]), "probe/zero_controls": data["zero_controls"],
              "probe/first_agrees": int(data["identical_numeric_files"])}
    for dt in LABEL.values():
        for lr in RATES:
            rows = [r for r in data["groups"] if r["weight"] == dt and r["lr"] == lr]
            for field in ("changed", "n", "tanh_changed"):
                result[f"probe/{dt}_{lr:g}/{field}"] = sum(r[field] for r in rows)
    for x in data["captures"]:
        for k in ("host_p50_us", "ops_events", "modules_events", "ops_union_us", "modules_union_us",
                  "ops_inside_us", "modules_inside_us", "ops_outside_starts", "modules_outside_starts"):
            result[f"profile/r{x['rank']}/{k}"] = x[k]
    return result


NOTES = """# PR 69 • Scalar gate precision

The operator reported a clean retry and a launcher error on the first attempt.
Only the retry contributes observations. Each of its four ranks wrote the same
384 synthetic scalar steps. The first attempt produced identical numerical files.
The audit verifies hashes and arithmetic. It cannot reconstruct process exit
status, actual source revisions, hardware placement or unreported warnings.

## Reading the controls

Each initial value has two opposite gradient histories plus a separate all-zero
history. Across both rates and dtypes there are 128 zero controls, excluded
from movement denominators. The positive-first history follows gradients
0.125, 0.125, −0.125, 0.03125, −0.125, −0.125, −0.125, 0.125.
A zero gradient with momentum would be a different experiment.
Missing-gradient behavior is checked in the producer before recording rows.
Stock AdamW has no weight decay and uses the parameter dtype for moments.
Reference arithmetic rounds to FP32, then rounds weights and moments separately
at storage boundaries. Proposal checks allow a relative tolerance of 3e−7 for
scalar versus tensor arithmetic. Stored reference changes must agree exactly.
The tanh check permits 3e−7 absolute error for FP32 and requires exact BF16
agreement. The files are also independently pinned at the byte level.

These trials show how rounding can suppress small steps in this fixed sequence.
They cannot establish why an earlier model did or did not learn, estimate a
precision benefit on downstream accuracy, or distinguish training duration
from a precision change.

## Reading the timing

The profile is a separate pass with two dtypes together at learning rate 0.0001.
Host annotations 3–7 are iterations 4–8. Kineto timestamps and durations use
microseconds independent of the display unit. Each XLA lane is merged separately
at nanosecond resolution. Inside measures overlap with the union of host windows.
Per-lane counts include starts outside those windows. Host and device clocks
can be misaligned. No dtype attribution, standalone timing, utilization, HBM or
roofline is inferred. XPlanes are identified by rank suffix and file SHA only.
The plotted events come exclusively from the paired Kineto trace JSON.
No raw trace, host metadata, model data or network operations are included.

## Reproducibility

Use the report module's two input directories and --verify with this folder.
The producer source fingerprints identify inspected contracts. They do not
certify the launched source. The audit binds each private input to its rank and
attempt. The public CSVs, JSON summaries and figure captions are aggregates.
SHA256SUMS covers all other files. The W&B summary is offline.
"""


def _bundle(probe, sensitivity):
    data = evidence(probe, sensitivity)
    files = _figures(data)
    for k in ("groups", "signed", "controls", "captures"):
        files[k + ".csv"] = _csv(data[k])
    files["sensitivity.csv"] = _csv(data["sensitivity"]["captures"])
    files["README.md"] = NOTES.encode()
    files["audit.json"] = _json(data)
    files["wandb_summary.json"] = _json(wandb_summary(data))
    files["manifest.json"] = _json(dict(
        renderer_sha256=_sha(Path(__file__).read_bytes()), matplotlib=mpl.__version__,
        pages={name + ".png": title for name, _, title in PAGES},
        digest={k: _sha(v) for k, v in files.items()}))
    files["SHA256SUMS"] = "".join(f"{_sha(files[k])}  {k}\n" for k in sorted(files)).encode()
    return files


def _target(path, probe, sensitivity):
    path = Path(path)
    _check(path.name and ".." not in path.parts and
           not any(x.is_symlink() for x in (path, *path.parents)), "Unsafe release directory")
    for root in (probe, sensitivity):
        _check(not path.resolve().is_relative_to(Path(root).resolve()), "Release inside probe")
    return path


def render(probe, sensitivity, output):
    """Write a fresh aggregate-only release after fully verifying both attempts."""
    folder = _target(output, probe, sensitivity)
    if folder.exists():
        raise FileExistsError("Require fresh release directory")
    files = _bundle(probe, sensitivity)
    folder.mkdir(parents=True, exist_ok=False)
    for name, content in files.items():
        with (folder / name).open("xb") as f:
            f.write(content)
    return _sha(files["SHA256SUMS"])


def verify(probe, sensitivity, output):
    """Rebuild every file before comparing the full inventory, including hashes."""
    folder = _target(output, probe, sensitivity)
    files = _bundle(probe, sensitivity)
    _check(folder.is_dir() and {x.name for x in folder.iterdir()} == files.keys(), "Wrong inventory")
    for name, expected in files.items():
        _check(_read(folder / name, len(expected)) == expected, "Output mismatch")
    return _sha(files["SHA256SUMS"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--probe", required=True, type=Path, help="Canonical clean retry")
    parser.add_argument("--sensitivity", required=True, type=Path, help="Excluded first attempt")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--output", type=Path)
    action.add_argument("--verify", type=Path)
    args = parser.parse_args(argv)
    if args.verify is not None:
        digest, status = verify(args.probe, args.sensitivity, args.verify), "verified"
    else:
        digest, status = render(args.probe, args.sensitivity, args.output), "created"
    print(json.dumps(dict(status=status, pages=len(PAGES), sha256sums_sha256=digest)))


if __name__ == "__main__":
    main()
