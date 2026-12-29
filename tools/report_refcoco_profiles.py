"""Check sealed RefCOCO profiles and compare one workload across arms.

python -m tools.report_refcoco_profiles --capture 42-A=DIR1 --capture 42-C=DIR2 --output NEW
Optionally pin every capture.json with --capture-sha256 42-A=HEX etc.
Pass --incomplete 42-A for any externally detected truncation or failed launch.
Incomplete sets produce status.json alone and a nonzero CLI exit.

Reuses textaware_profile_figures for XPlane conversion and the individual
rank charts. This adapter adds RefCOCO registration, exact relative timing,
X-arm support, workload separation and a cross-arm comparison. No model,
checkpoint, examples, XProf server or network access required.
"""

import argparse
import csv
from decimal import Decimal
import hashlib
from io import StringIO
import json
import math
from pathlib import Path
import re
from statistics import median
from tempfile import TemporaryDirectory

import matplotlib as mpl
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from tools import textaware_profile_figures as figures


TAG = re.compile(r"4[23]-[ACXBD]")
HEX = re.compile(r"[0-9a-f]{64}")
TRAIN_SCOPE = "train-mode forward, backward and DDP, staged inputs, no optimizer step"
LOSS = re.compile(r"truncat|event.?limit|dropped.?events|events.?dropped", re.I)
WARNING = re.compile(r"truncat(?:ed|ing) trace|trace (?:was )?truncated|hit (?:maximum )?event limit|"
                     r"dropped [1-9][0-9]* events|maximum number of events|too many trace events", re.I)


class Invalid(ValueError):
    """Fixed public reason codes only."""


def _check(ok, reason):
    if not ok:
        raise Invalid(reason)


def _sha(blob):
    return hashlib.sha256(blob).hexdigest()


def _fingerprint(obj):
    return _sha(json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())


def _pairs(items):
    value = dict(items)
    _check(len(items) == len(value), "duplicate_json_key")
    return value


def _read(path):
    _check(path.is_file() and not path.is_symlink(), "missing_or_linked_receipt")
    blob = path.read_bytes()
    return json.loads(blob, object_pairs_hook=_pairs), _sha(blob)


def _digest(value):
    _check(isinstance(value, str) and HEX.fullmatch(value), "invalid_digest")
    return value


def _positive(value):
    return type(value) is int and value > 0


def _metadata(root, tag, pin):
    """Return only closed identity fields. Training does not emit registration.json."""
    _check(root.is_dir() and not root.is_symlink(), "missing_capture")
    c, checksum = _read(root / "capture.json")
    _check(pin is None or pin == checksum, "capture_digest_mismatch")
    _check(c.get("arm") == tag[-1] and type(c.get("seed")) is int and c["seed"] == int(tag[:2])
           and type(c["warmup"]) is type(c["active"]) is int and (c["warmup"], c["active"]) == (3, 5),
           "wrong_identity_or_window")
    _check({p.name for p in root.glob("rank-*")} == {f"rank-{i}" for i in range(4)}
           and len(c["ranks"]) == 4, "wrong_rank_set")
    for i, row in enumerate(c["ranks"]):
        _check(type(row["rank"]) is int and row["rank"] == i, "wrong_rank_order")
        for k in ("trace_sha256", "xplane_sha256"):
            _digest(row[k])
    path = root / "registration.json"
    if "phase" not in c:
        _check(not path.exists() and not path.is_symlink() and c["dataset"] == "refcoco"
               and c["scope"] == TRAIN_SCOPE and tag[-1] in "ACXBD" and type(c["engineering"]) is bool,
               "wrong_training_scope")
        b, accum, step = c["batch_size"], c["grad_acc_steps"], c["optimizer_update"]
        _check(all(map(_positive, (b, accum, step, c["micro_step"]))) and b % 4 == 0
               and c["micro_step"] == step * accum and (c["engineering"] or b*accum == 256)
               and re.fullmatch("[a-f0-9]{40}", c["llm_revision"]), "wrong_training_schedule")
        scope = dict(phase="train", study="refcoco", split="engineering" if c["engineering"] else "fit",
                     update=step, global_microbatch=b, grad_acc_steps=accum, llm_revision=c["llm_revision"],
                     audit=_digest(c["audit_sha256"]), teacher=_digest(c["teacher_sha256"]))
        identity = dict(checkpoint_sha256=_digest(c["checkpoint_sha256"]),
                        head_sha256=_digest(c["head_sha256"]))
    else:
        reg, _ = _read(path)
        _check(_fingerprint(reg) == c["registration_sha256"] and reg["mode"] == "profile"
               and reg["tags"] == [tag] and reg["world_size"] == c["world_size"] == 4
               and reg["split"] in ("engineering", "development") and reg["study"] in ("refcoco", "pathways")
               and (reg["study"] == "refcoco" or tag[-1] in "BD")
               and reg["budget"] == c["budget"] and reg["budget"] in (16, 32, 72)
               and set(reg["checkpoints"]) == set(reg["specs"]) == {tag}, "wrong_registration")
        phase, batch = reg["phase"], reg["batch_size"]
        _check(all(_positive(reg[k]) for k in ("update", "batch_size", "prompt_width", "images", "pairs"))
               and reg["images"] >= 4 and reg["pairs"] >= reg["images"]
               and (reg["limit"] is None or reg["limit"] == reg["images"])
               and reg.get("record_geometry", False) is False
               and ((phase == "prefill" and c["phase"] == "prefill" and batch == c["recipients_per_step"] == 1)
                    or (phase == "batch" and c["phase"] == "offline" and c["recipients_per_step"] == 2*batch))
               and c["active_markers"] == 20 and len(c["timing"]) == 4, "wrong_inference_scope")
        scope = {k: reg[k] for k in ("phase", "study", "split", "update", "budget", "batch_size",
                                      "prompt_width", "images", "pairs", "limit")}
        scope.update({k: _digest(reg[k]) for k in ("code", "audit", "teacher", "panel")})
        scope.update(decoder_sha256=_fingerprint(reg["decoder"]), recipients_per_step=c["recipients_per_step"])
        identity = dict(checkpoint_sha256=_digest(reg["checkpoints"][tag]),
                        registration_sha256=c["registration_sha256"], spec_sha256=_digest(reg["specs"][tag]))
    return c, scope, dict(tag=tag, capture_sha256=checksum, **identity)


def _lost(obj):
    if isinstance(obj, dict):
        return any((bool(LOSS.search(k)) and bool(v)) or _lost(v) for k, v in obj.items() if k != "traceEvents")
    if isinstance(obj, list):
        return any(map(_lost, obj))
    return isinstance(obj, str) and bool(WARNING.search(obj))


def _ps(value):
    """Kineto JSON microseconds. Never subtract large binary floats for publication."""
    _check(type(value) in (int, Decimal) and math.isfinite(value), "invalid_clock")
    number = value * 1_000_000
    _check(number == int(number), "sub_picosecond_timestamp")
    return int(number)


def _coverage(spans, start, end):
    cursor, total = start, 0
    for a, b in spans:
        if a >= end:
            break
        if b > cursor:
            total += min(end, b) - max(a, cursor)
            cursor = min(end, b)
    return total


def _timing(blob, tag, rank, sealed=None):
    trace = json.loads(blob, parse_float=Decimal, object_pairs_hook=_pairs)
    events = trace["traceEvents"]
    _check(not _lost(trace) and 0 < len(events) < 1_000_000, "trace_loss_or_event_limit")
    d = trace["distributedInfo"]
    _check(type(d["rank"]) is int and d["rank"] == rank and d["world_size"] == 4
           and d["backend"] == "tpu_dist", "wrong_distributed_rank")
    procs = {}
    for e in events:
        if e.get("name") == "process_name":
            procs.setdefault(e["pid"], set()).add(e["args"]["name"])
    devices = {pid for pid, labels in procs.items() if any(k.startswith("/device:TPU:") for k in labels)}
    _check(devices and all(len(procs[p]) == 1 for p in devices), "ambiguous_device_metadata")
    markers, spans = [], []
    for e in events:
        name, args = e.get("name", ""), e.get("args", {})
        _check(not WARNING.search(name) and not (e.get("ph") == "M" and _lost(args))
               and not WARNING.search(str(args.get("message", ""))), "reported_trace_loss")
        marker = e.get("cat") == "user_annotation" and name.startswith("textaware_") and "#" in name
        device = e.get("pid") in devices and e.get("ph") == "X"
        if not marker and not device:
            continue
        a, width = _ps(e["ts"]), _ps(e["dur"])
        _check(width >= 0, "negative_duration")
        if marker:
            _check(not device and e["ph"] == "X" and width > 0, "bad_host_marker")
            markers.append((a, a + width, name, e["pid"], e["tid"]))
        elif width:
            spans.append((a, a + width))
    markers.sort()
    spans.sort()
    _check([m[2] for m in markers] == [f"textaware_{tag[-1]}_r{rank}#{i}" for i in range(3, 8)]
           and len({m[3:] for m in markers}) == 1
           and all(x[1] <= y[0] for x, y in zip(markers, markers[1:])), "wrong_or_overlapping_markers")
    windows = [(a, b) for a, b, *_ in markers]
    widths = [b-a for a, b in windows]
    covered = [_coverage(spans, a, b) for a, b in windows]
    _check(all(covered), "missing_tpu_activity")
    if sealed is not None:
        _check(sealed["rank"] == rank and sealed["active_steps"] == 5 and
               sealed["marker_ms"] == [float(Decimal(w)/1_000_000)/1000 for w in widths],
               "sealed_marker_mismatch")
        # Reproduce offline_profile._measure's legacy FP64 clock separately.
        # Neither the receipt nor its cancellation error supplies public times.
        def legacy(a, b):
            x = float(Decimal(a)/1_000_000)
            return x, x + float(Decimal(b-a)/1_000_000)
        floats = sorted(legacy(a, b) for a, b in spans)
        expected = [_coverage(floats, *legacy(a, b))/1000 for a, b in windows]
        _check(sealed["tpu_event_union_ms"] == expected, "sealed_union_mismatch")
    return dict(events=len(events), marker_start_ps=[a-windows[0][0] for a, _ in windows],
                marker_duration_ps=widths, tpu_event_union_ps=covered, marker_p50_ms=median(widths)/1e9)


def _program(payload):
    """Keep missing XProf metrics missing. Only the inclusive Program total is eligible."""
    if not payload:
        return None, None
    table = payload[0] if isinstance(payload, list) else payload
    try:
        cols = [c.get("id") or c.get("label") for c in table["cols"]]
        rows = [dict(zip(cols, (c.get("v") if isinstance(c, dict) else c for c in row["c"])))
                for row in table["rows"]]
        row, = [r for r in rows if r.get("operation") == "Program" and r.get("step") == "Total"
                and r.get("include_infeed_outfeed") is True]
        peak, limit = (float(table["p"][k]) for k in ("peak_flop_rate", "peak_hbm_bw"))
        rate, bw, duration = (float(row[k]) for k in ("measured_flop_rate", "hbm_bw", "total_time"))
        if not all(math.isfinite(x) and x > 0 for x in (peak, limit, rate, bw, duration)):
            return None, None
    except (TypeError, KeyError, ValueError, AttributeError):
        return None, None
    try:
        efficiency = float(row["roofline_efficiency"])
    except (TypeError, KeyError, ValueError):
        efficiency = None
    pct = efficiency*100 if efficiency is not None and 0 <= efficiency <= 1 else None
    return figures._program(peak, rate, limit, bw), pct


def _rank(folder, tag, rank, c, scratch):
    _check(folder.is_dir() and not folder.is_symlink(), "missing_rank")
    receipt = c["ranks"][rank]
    name, plane = figures._read(folder, "*.xplane.pb")
    _check(name.endswith(f"_{rank}.xplane.pb") and _sha(plane) == receipt["xplane_sha256"],
           "xplane_rank_or_hash")
    memory, overview, payload = figures._decode(plane, name, scratch)
    del plane
    stats, _ = figures._memory(memory)
    # Preserve the exact relative allocator clock and counts through thinning.
    raw = memory["memoryProfilePerAllocator"]["0"]["memoryProfileSnapshots"]
    samples = sorted(raw, key=lambda r: int(r["timeOffsetPs"]))
    origin = int(samples[0]["timeOffsetPs"])
    points = figures._points([int(r["timeOffsetPs"])-origin for r in samples],
                             [sum(int(r["aggregationStats"][k]) for k in ("heapAllocatedBytes", "stackReservedBytes"))
                              for r in samples])
    roof, efficiency = _program(payload)
    counters = figures._overview(overview)
    del samples, raw, memory, overview, payload
    _, trace = figures._read(folder, "*.trace.json")
    _check(_sha(trace) == receipt["trace_sha256"], "trace_hash")
    timing = _timing(trace, tag, rank, c["timing"][rank] if "phase" in c else None)
    return dict(rank=rank, xplane_sha256=receipt["xplane_sha256"], trace_sha256=receipt["trace_sha256"],
                **timing, **stats, **counters, points_ps_bytes=points, roofline=roof,
                roofline_efficiency_pct=efficiency, resident_hbm_gib=None)


def _audit(captures, pins, excluded, scratch):
    records, errors, heads, seen = [], {}, {}, set()
    common = None
    for tag in sorted(captures):
        root = Path(captures[tag])
        try:
            _check(tag not in excluded, "operator_excluded")
            c, scope, row = _metadata(root, tag, pins.get(tag))
            _check(common is None or common == scope, "incompatible_workload")
            if "head_sha256" in row:
                _check(heads.setdefault(tag[:2], row["head_sha256"]) == row["head_sha256"],
                       "inconsistent_selector")
            hashes = [r[k] for r in c["ranks"] for k in ("trace_sha256", "xplane_sha256")]
            _check(len(set(hashes)) == 8 and not seen.intersection(hashes), "duplicate_capture")
            ranks = []
            for i in range(4):
                # A unique empty scratch for each native converter call prevents
                # XProf's all-host operation cache from crossing rank boundaries.
                with TemporaryDirectory(dir=scratch) as private:
                    ranks.append(_rank(root / f"rank-{i}", tag, i, c, Path(private)))
            _check(_read(root / "capture.json")[1] == row["capture_sha256"], "receipt_changed")
            if "registration_sha256" in row:
                _check(_fingerprint(_read(root / "registration.json")[0]) == row["registration_sha256"],
                       "registration_changed")
            seen.update(hashes)
            records.append(dict(**row, ranks=ranks))
            common = scope
        except Invalid as exc:
            errors[tag] = str(exc)
        except (KeyError, IndexError, TypeError, ValueError, ArithmeticError, OSError, RuntimeError, AttributeError):
            # Never copy native conversion exceptions or private filenames into the report.
            errors[tag] = "incomplete_or_unreadable_input"
    status = dict(status="incomplete" if errors else "verified_files", errors=errors,
                  requested=len(captures), accepted=len(records), external_pins=bool(pins))
    return status, dict(scope=common, profiles=records, warmups_declared=3, active_per_rank=5)


def _caption(scope):
    if scope["phase"] == "train":
        return f"Training   /   {scope['global_microbatch']//4} per rank   /   DDP"
    if scope["phase"] == "prefill":
        return f"Prefill   /   K{scope['budget']}   /   one recipient"
    return f"Batch   /   K{scope['budget']}   /   {scope['recipients_per_step']} recipients"


def _rank_figures(output, capture, scope):
    tag, ranks = capture["tag"], capture["ranks"]
    summary = dict(arm=tag[-1], seed=int(tag[:2]), ranks=ranks, active_steps=5,
                   thinned=any(r["samples"] > len(r["points_ps_bytes"]) for r in ranks))
    series = [([p/1e9 for p, _ in r["points_ps_bytes"]],
               [b/figures.GIB for _, b in r["points_ps_bytes"]]) for r in ranks]
    markers = [[t/1e9 for t in r["marker_duration_ps"]] for r in ranks]
    charts = {"hbm": figures._allocator(summary, series), "markers": figures._latency(summary, markers)}
    if any(r["roofline"] for r in ranks):
        charts["roofline"] = figures._roof(summary)
    for name, fig in charts.items():
        fig.text(.94, .94, _caption(scope), ha="right", fontsize=10, weight="bold", color=figures.MUTED)
        fig.savefig(output / f"{tag}-{name}.png", dpi=150)
        fig.clear()


def _range(ranks, key):
    vals = [r[key] for r in ranks if r[key] is not None]
    if len(vals) < 4:
        return "—"
    return f"{min(vals):.2f}–{max(vals):.2f}"


def _comparison(output, data):
    scope = data["scope"]
    fig = Figure(figsize=(14.4, 8.6), facecolor="white")
    FigureCanvasAgg(fig)
    ink, muted, accent = figures.INK, figures.MUTED, figures.COLORS[0]

    def label(x, y, s, size=11, bold=False, color=ink, align="left"):
        fig.text(x, y, s, fontsize=size, ha=align, va="center", color=color,
                 weight="bold" if bold else "normal", parse_math=False)

    label(.045, .945, "TEXTAWARE    /    REFCOCO    /    XPROF", 11, True, accent)
    label(.955, .945, _caption(scope), 11, True, muted, "right")
    label(.045, .88, "Profiled marker duration and allocator peak by arm", 21, True)
    note = {"train": "Concurrent forward, backward and DDP on staged microbatches. No optimizer step.",
            "prefill": "One matched expression repeated on each rank. No generation. Ranks ran serially.",
            "batch": "The entire offline condition suite repeats a staged rank-local batch. Ranks ran serially."}
    label(.045, .825, f"Update {scope['update']}   /   {scope['split']}    •    {note[scope['phase']]}", 12, color=muted)
    cols = [.093, .215, .313, .411, .509, .637, .767, .901]
    for x, title in zip(cols, ("Seed / arm", "R0 ms", "R1 ms", "R2 ms", "R3 ms",
                               "Peak GiB", "Duty %", "Roofline eff. %"), strict=True):
        label(x, .749, title, 11, True, muted, "center")
    for i, item in enumerate(data["profiles"]):
        y, ranks = .69 - i*.051, item["ranks"]
        if i % 2 == 0:
            fig.add_artist(Rectangle((.045, y-.024), .91, .048, transform=fig.transFigure,
                                     color="#edf4f5", linewidth=0, zorder=-1))
        cells = [item["tag"], *(f"{r['marker_p50_ms']:,.3f}" for r in ranks),
                 f"{max(r['peak_hbm_gib'] for r in ranks):.3f}", _range(ranks, "duty_cycle_pct"),
                 _range(ranks, "roofline_efficiency_pct")]
        for j, (x, cell) in enumerate(zip(cols, cells, strict=True)):
            label(x, y, cell, 11, j == 0, accent if j == 0 else ink, "center")
    label(.045, .159, "Each rank reports the median of five synchronized host markers after three declared warmups. Profiles include overhead.", 11, color=muted)
    label(.045, .118, "Peak is the maximum allocator-0 capture peak over ranks. Resident HBM is unobserved. Duty and efficiency give four-rank ranges.", 11, color=muted)
    label(.045, .077, "Dashes indicate missing counters. Neither duty nor roofline efficiency establishes serving latency or hardware utilization.", 11, color=muted)
    fig.savefig(output / "comparison.png", dpi=150)
    fig.clear()


NOTES = """# RefCOCO profile audit

Each tag has one sealed four-rank capture. The three warmups are declared by
the producer. Only active markers 3 through 7 are timed. A complete receipt
does not prove launcher success or absence of warnings outside the trace.
Review launch logs separately. The replay is descriptive and includes profiler
overhead. It supplies no statistical test or end-to-end throughput estimate.

Training measures concurrent staged forward, backward and DDP microbatches
without optimizer writes. The training receipt does not seal the source tree
or the realized precision. Prefill and batch profiles run ranks in serial owner
turns on repeated inputs. Prefill uses one matched recipient. The offline batch
covers all conditions, including decoding and scoring. Recipient count does
not convert that span into a serving latency.

Kineto timestamps are in microseconds. JSON retains integer picoseconds relative
to the first host marker of each rank. TPU event coverage merges overlapping
device events clipped to each marker. Its union may include nested annotations.
Clock alignment and host waits prevent interpreting this union as busy time.
Allocator offsets use a separate clock relative to the first device sample.
At most 256 points preserve both endpoints and bin extrema. The full XPlane
summary peak may exceed the sampled peak. Allocator 0 reports heap plus stack
reservation. Resident device memory is not measured. A lifetime counter below
the capture peak is retained but cannot be used as a lifetime maximum.

Duty is the overview counter. Program compute and HBM bandwidth percentages
are measured rates divided by the respective peaks for the unique inclusive
Program total. Roofline efficiency uses XProf's separate reported fraction.
Unavailable counters remain null. Do not add nested timing or pool rank data.
"""


def _write(folder, name, data):
    (folder / name).write_text(json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n")


def _publish(folder, data):
    _write(folder, "profiles.json", data)
    (folder / "README.md").write_text(NOTES)
    records = []
    defaults = {k: v for k, v in mpl.rcParamsDefault.items() if k != "backend"}
    with mpl.rc_context(defaults):
        _comparison(folder, data)
        for item in data["profiles"]:
            _rank_figures(folder, item, data["scope"])
            for r in item["ranks"]:
                roof = r["roofline"] or {}
                row = dict(tag=item["tag"], **{k: r[k] for k in (
                    "rank", "events", "marker_p50_ms", "peak_hbm_gib", "sampled_peak_gib", "capacity_gib",
                    "resident_hbm_gib", "duty_cycle_pct", "mxu_utilization_pct", "roofline_efficiency_pct")})
                row.update({k: roof.get(k) for k in ("program_compute_pct", "program_hbm_bw_pct",
                                                      "measured_gflops", "hbm_gib_s")})
                records.append(row)
    stream = StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    (folder / "profiles.csv").write_text(stream.getvalue())
    names = sorted(folder.iterdir())
    (folder / "SHA256SUMS").write_text("".join(f"{_sha(p.read_bytes())}  {p.name}\n" for p in names))


def render(captures, output, *, pins=None, incomplete=()):
    """Export one compatible group. A failed group gets only a public status file."""
    pins, excluded = pins or {}, set(incomplete)
    _check(captures and all(TAG.fullmatch(k) for k in captures) and excluded <= captures.keys()
           and (not pins or set(pins) == set(captures) and all(HEX.fullmatch(v) for v in pins.values())),
           "invalid_tags_or_pins")
    folder = Path(output)
    _check(folder.name and not folder.exists() and ".." not in folder.parts
           and not any(x.is_symlink() for x in (folder, *folder.parents))
           and all(str(p).strip() and not folder.resolve().is_relative_to(Path(p).resolve())
                   for p in captures.values()), "unsafe_output")
    folder.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder.parent) as temp:
        status, data = _audit(captures, pins, excluded, Path(temp))
        public = Path(temp) / "public"
        public.mkdir()
        _write(public, "status.json", status)
        if not status["errors"]:
            _publish(public, data)
        public.rename(folder)
    return status


def _entries(items):
    result = {}
    for arg in items:
        tag, sep, value = arg.partition("=")
        _check(sep and tag not in result and value.strip(), "invalid_or_duplicate_entry")
        result[tag] = value
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--capture", action="append", required=True, metavar="42-C=DIR")
    parser.add_argument("--capture-sha256", action="append", default=[], metavar="42-C=HEX")
    parser.add_argument("--incomplete", action="append", default=[], metavar="42-C")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    status = render(_entries(args.capture), args.output, pins=_entries(args.capture_sha256),
                    incomplete=args.incomplete)
    print(json.dumps(status, sort_keys=True))
    if status["errors"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
