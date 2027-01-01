"""Offline, device-only XProf timelines for the two native reader captures.

Use a sealed reader_telemetry profile directory per seed. Times come from
native XPlane or Kineto TPU events. Kineto shares the marker clock.
Generate a new XSpace from an allowlist. Never serialize an input protobuf.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from decimal import Decimal
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from google.protobuf import descriptor_pb2, descriptor_pool, message_factory


class Invalid(ValueError):
    """Only fixed error strings are safe for CLI diagnostics."""


def require(ok, reason):
    if not ok:
        raise Invalid(reason)


def _schema():
    """Wire subset of OpenXLA third_party/tsl/tsl/profiler/protobuf/xplane.proto.

    This isolated descriptor has no stats, bytes, hostnames, warnings or
    arbitrary metadata fields. Offsets and durations are integer picoseconds.
    """
    proto = descriptor_pb2.FileDescriptorProto(name="device.proto", syntax="proto3")
    field = descriptor_pb2.FieldDescriptorProto

    def add(msg, name, number, kind, repeated=False):
        f = msg.field.add(name=name, number=number, label=3 if repeated else 1)
        if isinstance(kind, str):
            f.type, f.type_name = field.TYPE_MESSAGE, "." + kind
        else:
            f.type = kind
        return f

    event = proto.message_type.add(name="XEvent")
    add(event, "metadata_id", 1, field.TYPE_INT64)
    event.oneof_decl.add(name="data")
    add(event, "offset_ps", 2, field.TYPE_INT64).oneof_index = 0
    add(event, "duration_ps", 3, field.TYPE_INT64)
    meta = proto.message_type.add(name="XEventMetadata")
    add(meta, "id", 1, field.TYPE_INT64)
    add(meta, "name", 2, field.TYPE_STRING)
    line = proto.message_type.add(name="XLine")
    add(line, "id", 1, field.TYPE_INT64)
    add(line, "name", 2, field.TYPE_STRING)
    add(line, "events", 4, "XEvent", True)
    add(line, "duration_ps", 9, field.TYPE_INT64)
    plane = proto.message_type.add(name="XPlane")
    add(plane, "id", 1, field.TYPE_INT64)
    add(plane, "name", 2, field.TYPE_STRING)
    add(plane, "lines", 3, "XLine", True)
    entry = plane.nested_type.add(name="EventMetadataEntry")
    entry.options.map_entry = True
    add(entry, "key", 1, field.TYPE_INT64)
    add(entry, "value", 2, "XEventMetadata")
    add(plane, "event_metadata", 4, "XPlane.EventMetadataEntry", True)
    space = proto.message_type.add(name="XSpace")
    add(space, "planes", 1, "XPlane", True)
    pool = descriptor_pool.DescriptorPool()
    pool.Add(proto)
    return message_factory.GetMessageClass(pool.FindMessageTypeByName("XSpace"))


XSpace = _schema()

# Input fields have a separate descriptor. In particular, there is no way
# to set a unix timestamp or copy a source line by reference into the writer.
def _reader():
    f = descriptor_pb2.FileDescriptorProto.FromString(XSpace.DESCRIPTOR.file.serialized_pb)
    event, _, line, _, space = f.message_type
    event.field.add(name="num_occurrences", number=5, type=3, label=1, oneof_index=0)
    line.field.add(name="timestamp_ns", number=3, type=3, label=1)
    space.field.add(name="errors", number=2, type=9, label=3)
    space.field.add(name="warnings", number=3, type=9, label=3)
    pool = descriptor_pool.DescriptorPool()
    pool.Add(f)
    return message_factory.GetMessageClass(pool.FindMessageTypeByName("XSpace"))


Native = _reader()
PROFILE = dict(reader_family="B", intervention="A", phase="native_vision_decode",
               world_size=4, active=5, warmup=3, active_markers=20,
               host_level=0, annotations_only=True)
LOSS = re.compile(r"truncat|event.?limit|dropped.?events|events.?dropped", re.I)
WARNING = re.compile(r"truncat(?:ed|ing) trace|trace (?:was )?truncated|hit (?:maximum )?event limit|"
                     r"dropped [1-9]\d* events|maximum number of events|too many trace events", re.I)
HOUR_PS = 3_600 * 10**12
MIB = 1 << 20


def _pairs(items):
    data = dict(items)
    require(len(data) == len(items), "duplicate JSON key")
    return data


def _lost(value):
    if isinstance(value, dict):
        return any((LOSS.search(k) and v) or _lost(v) for k, v in value.items() if k != "traceEvents")
    if isinstance(value, list):
        return any(map(_lost, value))
    return isinstance(value, str) and WARNING.search(value)


def _ps(microseconds):
    require(type(microseconds) in (int, Decimal) and 0 <= microseconds < 10**17,
            "invalid timestamp or duration")
    number = microseconds * 1_000_000
    require(number == int(number) and Decimal(int(number)).scaleb(-6) == microseconds,
            "sub-picosecond time")
    return int(number)


def coverage(spans, start, end):
    """Union, never a sum of overlapping executions."""
    used = 0
    for a, b in spans:
        if a >= end:
            break
        if b > start:
            used += min(end, b) - max(start, a)
            start = min(b, end)
    return used


def _legacy(a, b):
    # Replay only the receipt comparison with the original floating-point clock.
    # All released times are computed directly from decimal inputs as integers.
    start = float(Decimal(a).scaleb(-6))
    return start, start + float(Decimal(b - a).scaleb(-6))


def kineto(blob, rank, timing):
    """Project complete TPU events and the five control intervals on one clock."""
    data = json.loads(blob, parse_float=Decimal, object_pairs_hook=_pairs)
    events = data["traceEvents"]
    info = data["distributedInfo"]
    require(info["backend"] == "tpu_dist" and type(info["rank"]) is int
            and info["rank"] == rank and info["world_size"] == 4, "wrong distributed capture")
    require(0 < len(events) < 1_000_000 and not _lost(data), "trace loss or event limit")
    names = defaultdict(set)
    for e in events:
        if e.get("name") == "process_name":
            names[e["pid"]].add(e["args"]["name"])
    devices = {k for k, v in names.items() if any(s.startswith("/device:TPU:") for s in v)}
    require(devices and all(len(names[k]) == 1 for k in devices), "ambiguous TPU process")
    lanes = defaultdict(list)
    markers = []
    for e in events:
        name, args = e.get("name", ""), e.get("args", {})
        require(e.get("cat") != "cpu_op" and not WARNING.search(name)
                and not (e.get("ph") == "M" and _lost(args))
                and not WARNING.search(str(args.get("message", ""))), "unexpected host ops or loss")
        marker = e.get("cat") == "user_annotation" and name.startswith("textaware_") and "#" in name
        device = e.get("pid") in devices and e.get("ph") == "X"
        if not (marker or device):
            continue
        a, d = _ps(e["ts"]), _ps(e["dur"])
        if marker:
            require(not device and e["ph"] == "X" and d > 0, "invalid marker")
            markers.append((a, a + d, name, e["pid"], e["tid"]))
        else:
            require(e.get("cat") != "user_annotation", "ambiguous annotation on TPU")
            lanes[e["pid"], e["tid"]].append((a, a + d))
    markers.sort(key=lambda m: m[0])
    require([m[2] for m in markers] == [f"textaware_A_r{rank}#{i}" for i in range(3, 8)]
            and len({m[3:] for m in markers}) == 1
            and all(m[1] <= n[0] for m, n in zip(markers, markers[1:])), "invalid marker sequence")
    windows = [(m[0], m[1]) for m in markers]
    spans = sorted((a, b) for line in lanes.values() for a, b in line if b > a)
    floats = sorted(_legacy(a, b) for a, b in spans)
    expected = [coverage(floats, *_legacy(a, b)) / 1000 for a, b in windows]
    require(timing["rank"] == rank and timing["active_steps"] == 5 and min(expected) > 0
            and timing["marker_ms"] == [float(Decimal(b-a).scaleb(-6))/1000 for a, b in windows]
            and timing["tpu_event_union_ms"] == expected, "sealed timing mismatch")
    require(windows[-1][1] - windows[0][0] < HOUR_PS, "unexpected marker span")
    return lanes, windows, data.get("baseTimeNanoseconds")


def native(blob):
    """Full-fidelity timed lanes. Never convert an occurrence count to an interval."""
    src = Native.FromString(blob)
    require(not src.errors and not any(WARNING.search(w) for w in src.warnings),
            "native profile reports errors or truncation")
    lanes = defaultdict(list)
    for ordinal, plane in enumerate(src.planes):
        if not plane.name.startswith("/device:TPU:"):
            continue
        for line in plane.lines:
            for e in line.events:
                require(e.WhichOneof("data") == "offset_ps" and e.duration_ps >= 0,
                        "untimed native event, use the Kineto view")
                a = line.timestamp_ns * 1000 + e.offset_ps
                lanes[ordinal, line.id].append((a, a + e.duration_ps))
    require(lanes, "no native TPU events")
    return lanes


def native_windows(lanes, kineto_lanes, windows, base_ns):
    """No clock fitting. Require the explicit Kineto epoch AND exact witnesses.

    Accept the declared mapping only if at least one identical positive-width
    device interval lies entirely within each of the five measured windows.
    Otherwise the native view has its own origin, without step labels.
    """
    if type(base_ns) is not int or base_ns < 0:
        return None
    base = base_ns * 1000
    spans = {(a - base, b - base) for line in lanes.values() for a, b in line if a < b}
    matches = [False] * 5
    for line in kineto_lanes.values():
        for a, b in line:
            if (a, b) in spans:
                for i, (left, right) in enumerate(windows):
                    if left <= a and b <= right:
                        matches[i] = True
    if all(matches):
        return [(a + base, b + base) for a, b in windows]
    return None


def _category(a, b, windows):
    if windows is None:
        return 1, "Device activity"
    for i, (left, right) in enumerate(windows, 1):
        if left <= a < right and b <= right:
            return i, f"Window {i} / Device activity"
        if a < right and b > left:
            return 6, "Boundary crossing / Device activity"
    return 7, "Outside windows / Device activity"


def encode(lanes, windows):
    """Fresh wire objects. Keep every event, gap, duplicate and exact duration."""
    require(lanes and 0 < sum(map(len, lanes.values())) <= 1_000_000, "device event limit")
    start = min(a for line in lanes.values() for a, b in line)
    finish = max(b for line in lanes.values() for a, b in line)
    if windows is not None:
        start = min(start, windows[0][0])
        finish = max(finish, windows[-1][1])
    require(0 < finish - start < HOUR_PS, "inconsistent device clocks")
    space = XSpace()
    planes = {}
    for (chip, _), spans in lanes.items():
        if chip not in planes:
            ordinal = len(planes)
            planes[chip] = space.planes.add(id=ordinal, name=f"/device:TPU:{ordinal}")
        p = planes[chip]
        i = len(p.lines) + 1
        line = p.lines.add(id=i, name=f"Lane {i:02d}", duration_ps=finish-start)
        # Nested events with equal starts are displayed outside in.
        spans.sort(key=lambda t: (t[0], -t[1]))
        for a, b in spans:
            kind, label = _category(a, b, windows)
            if kind not in p.event_metadata:
                meta = p.event_metadata[kind]
                meta.id, meta.name = kind, label
            line.events.add(metadata_id=kind, offset_ps=a-start, duration_ps=b-a)
    payload = space.SerializeToString(deterministic=True)
    # Check the allowlisted descriptor survives round trip without unknowns.
    clean = XSpace.FromString(payload)
    clean.DiscardUnknownFields()
    require(clean.SerializeToString(deterministic=True) == payload, "unexpected wire data")
    for chip, plane in zip(planes, clean.planes, strict=True):
        expected = (v for (k, _), v in lanes.items() if k == chip)
        for spans, line in zip(expected, plane.lines, strict=True):
            for (a, b), e in zip(spans, line.events, strict=True):
                require(e.WhichOneof("data") == "offset_ps"
                        and e.offset_ps == a-start and e.duration_ps == b-a, "changed device timing")
    return payload, start


def convert(trace, plane, rank, timing, source):
    measured, markers, base = kineto(trace, rank, timing)
    spans = sorted((a, b) for line in measured.values() for a, b in line if a < b)
    covered = [coverage(spans, a, b) for a, b in markers]
    require(min(covered) > 0, "empty active window")
    del spans
    if source == "kineto":
        lanes, aligned = measured, markers
    else:
        require(source == "xplane", "unknown source")
        lanes = native(plane)
        aligned = native_windows(lanes, measured, markers, base)
    raw, origin = encode(lanes, aligned)
    # A separate marker clock is never overlaid on the native timeline.
    offsets = ([a-origin for a, b in aligned] if aligned is not None
               else [a-markers[0][0] for a, b in markers])
    note = dict(planes=len({p for p, _ in lanes}), lanes=len(lanes),
                device_events=sum(map(len, lanes.values())),
                marker_origin="timeline" if aligned is not None else "first_marker_only",
                marker_start_ps=offsets, marker_duration_ps=[b-a for a, b in markers],
                kineto_device_union_ps=covered)
    return raw, note


def _regular(file):
    require(file.is_file() and file.absolute() == file.resolve()
            and file.stat().st_size > 0, "unsafe or missing capture file")
    return file


def _input(root, rank, pattern, digest, seen, *, digest_only=False):
    files = list((root / f"rank-{rank}").rglob(pattern))
    require(len(files) == 1, "expected exactly one file per rank and format")
    path = _regular(files[0])
    if pattern == "*.xplane.pb":
        require(path.name.endswith(f"_{rank}.xplane.pb"), "wrong XPlane rank")
    if digest_only:
        with path.open("rb") as stream:
            actual = file_digest(stream, "sha256").hexdigest()
        blob = None
    else:
        blob = path.read_bytes()
        actual = sha256(blob).hexdigest()
    require(actual == digest and digest not in seen, "altered or duplicate capture")
    seen.add(digest)
    return blob


def _receipt(root, seed):
    receipt = json.loads(_regular(root / "capture.json").read_bytes(), object_pairs_hook=_pairs)
    require(all(type(receipt[k]) is type(v) and receipt[k] == v for k, v in PROFILE.items())
            and receipt.get("seed", seed) == seed, "unexpected reader capture")
    require({p.name for p in root.glob("rank-*")} == {f"rank-{r}" for r in range(4)}
            and len(receipt["ranks"]) == len(receipt["timing"]) == 4, "unexpected rank set")
    for pattern in ("*.xplane.pb", "*.trace.json"):
        require(len(list(root.rglob(pattern))) == 4, "unexpected capture file count")
    return receipt


def export(seed42, seed43, output, source):
    """Eight separate sessions. The four profile owners took sequential turns."""
    roots = (seed42.absolute(), seed43.absolute())
    output = output.absolute()
    require(output.suffix == ".zip" and output.parent.is_dir() and not os.path.lexists(output)
            and output.resolve() == output, "use a fresh ZIP under an existing directory")
    require(roots[0] != roots[1] and all(r.is_dir() and r.resolve() == r
            and r not in output.parents for r in roots), "unsafe or reused profile roots")
    require(source in ("xplane", "kineto"), "unsupported source")
    notes = dict(reader_family="B", intervention="A", phase="native_vision_decode",
                 source=source, sessions=[])
    seen = set()
    with TemporaryDirectory(dir=output.parent) as scratch:
        stage = Path(scratch) / "timeline.zip"
        with ZipFile(stage, "x") as archive:
            def add(name, data):
                # Only generated names, fixed nonprivate ZIP metadata, no source files.
                archive.writestr(ZipInfo(name), data, compress_type=ZIP_DEFLATED, compresslevel=9)
                require(stage.stat().st_size <= 64*MIB, "compressed export exceeds 64 MiB")

            for seed, root in zip((42, 43), roots, strict=True):
                receipt = _receipt(root, seed)
                for rank, pins in enumerate(receipt["ranks"]):
                    require(type(pins["rank"]) is int and pins["rank"] == rank, "rank order changed")
                    trace = _input(root, rank, "*.trace.json", pins["trace_sha256"], seen)
                    plane = _input(root, rank, "*.xplane.pb", pins["xplane_sha256"], seen,
                                   digest_only=source == "kineto")
                    raw, note = convert(trace, plane, rank, receipt["timing"][rank], source)
                    del trace, plane
                    session = f"B{seed}-A-rank{rank}"
                    add(f"plugins/profile/{session}/device.xplane.pb", raw)
                    notes["sessions"].append(dict(seed=seed, rank=rank, **note))
                    del raw
            add("windows.json", (json.dumps(notes, sort_keys=True, indent=2) + "\n").encode())
        with ZipFile(stage) as verify:
            require(stage.stat().st_size <= 64*MIB and len(verify.namelist()) == 9
                    and verify.testzip() is None, "size or archive integrity failure")
        stage.chmod(0o600)
        os.link(stage, output)  # Atomic and exclusive, no partial or replacement files.
    return notes


def _fixture(seed, rank):
    """Synthetic only. Host and device metadata contain a redaction canary."""
    canary = "PRIVATE_TEST_VALUE"
    epoch = 1_693_000_000_000_000_000
    start = 11_000_000 + 10_000 * seed + 100 * rank
    label = "/device:TPU:973"
    events = [dict(ph="M", pid=945, name="process_name", args=dict(name=label))]
    x = Native()
    host = x.planes.add(name="/host:CPU")
    host.lines.add(name=canary).events.add(offset_ps=1, duration_ps=44)
    p = x.planes.add(name=label, id=945)
    p.event_metadata[47].name = canary
    lines = [p.lines.add(id=k, name=canary, timestamp_ns=epoch + start*1000)
             for k in (934, 935)]
    union = []
    for i in range(5):
        t = start + 1000*i
        events.append(dict(ph="X", pid=721, tid=821, ts=t, dur=800, cat="user_annotation",
                           name=f"textaware_A_r{rank}#{3+i}"))
        # Nested duplicates, picosecond offsets and an unsplit boundary event.
        for lane, offset, width in ((0, 100.000001, 301.000001), (0, 175, 10),
                                    (0, 175, 10), (1, 220, 200), (1, 700, 180)):
            events.append(dict(ph="X", pid=945, tid=934+lane, ts=t+offset, dur=width,
                               name=canary, args=dict(path=canary, tensor=canary)))
            lines[lane].events.add(metadata_id=47, offset_ps=(t-start)*10**6+round(offset*10**6),
                                   duration_ps=round(width*10**6))
        union.append((t+420 - (t+100.000001) + 100) / 1000)
    raw = dict(distributedInfo=dict(rank=rank, world_size=4, backend="tpu_dist"),
               baseTimeNanoseconds=epoch, traceEvents=events, path=canary)
    timing = dict(rank=rank, active_steps=5, marker_ms=[.8]*5, tpu_event_union_ms=union)
    return json.dumps(raw).encode(), x.SerializeToString(), timing


def self_test():
    """Exercise the full CLI pipeline in a disposable synthetic tree only."""
    with TemporaryDirectory(dir=Path(__file__).resolve().parent) as scratch:
        root = Path(scratch)
        for seed in (42, 43):
            folder = root / str(seed)
            receipt = dict(**PROFILE, seed=seed, ranks=[], timing=[])
            for rank in range(4):
                sub = folder / f"rank-{rank}"
                sub.mkdir(parents=True)
                trace, plane, timing = _fixture(seed, rank)
                (sub / "PRIVATE_TEST_VALUE.trace.json").write_bytes(trace)
                (sub / f"PRIVATE_TEST_VALUE_{rank}.xplane.pb").write_bytes(plane)
                receipt["ranks"].append(dict(rank=rank, xplane_sha256=sha256(plane).hexdigest(),
                                             trace_sha256=sha256(trace).hexdigest()))
                receipt["timing"].append(timing)
            (folder / "capture.json").write_text(json.dumps(receipt))
        roots = root/"42", root/"43"
        for source in ("kineto", "xplane"):
            path = root / (source + ".zip")
            notes = export(*roots, path, source)
            with ZipFile(path) as z:
                require(len(notes["sessions"]) == 8, "fixture lost rank")
                for name in z.namelist():
                    blob = z.read(name)
                    require(b"PRIVATE_TEST_VALUE" not in blob and "PRIVATE_TEST_VALUE" not in name
                            and b"textaware" not in blob and b"/host:" not in blob,
                            "fixture leaked private strings")
                    if name == "windows.json":
                        require(json.loads(blob) == notes, "wrong marker sidecar")
                        continue
                    plane, = XSpace.FromString(blob).planes
                    first, second = plane.lines
                    require(plane.name == "/device:TPU:0" and [first.id, second.id] == [1, 2]
                            and len(first.events) == 15 and len(second.events) == 10
                            and first.events[0].offset_ps == 100000001
                            and first.events[0].duration_ps == 301000001
                            and second.events[-1].duration_ps == 180000000
                            and second.events[-1].metadata_id == 6, "round trip failed")
            require(all(s["marker_origin"] == "timeline"
                        and s["marker_start_ps"] == [i*10**9 for i in range(5)]
                        and s["kineto_device_union_ps"] == [419999999]*5
                        for s in notes["sessions"]), "wrong window accounting")
        trace, plane, timing = _fixture(43, 3)
        # A second device may share the same source line id. Its clock
        # includes a different line base. Preserve an actual zero-width event.
        source = Native.FromString(plane)
        device = source.planes.add(name="/device:TPU:511")
        lane = device.lines.add(id=934, timestamp_ns=source.planes[1].lines[0].timestamp_ns+500)
        lane.events.add(offset_ps=7, duration_ps=0)
        wire, note = convert(trace, source.SerializeToString(), 3, timing, "xplane")
        p, q = XSpace.FromString(wire).planes
        point = q.lines[0].events[0]
        require(note["device_events"] == 26 and len(p.lines) == 2 and len(q.lines) == 1
                and point.offset_ps == 500007 and point.duration_ps == 0, "multi-device fixture")
        lane.events.add(num_occurrences=15, duration_ps=55)
        try:
            native(source.SerializeToString())
        except Invalid:
            pass
        else:
            raise Invalid("fabricated occurrence times")
        badclock = json.loads(trace)
        badclock.pop("baseTimeNanoseconds")
        _, separate = convert(json.dumps(badclock).encode(), plane, 3, timing, "xplane")
        require(separate["marker_origin"] == "first_marker_only", "inferred clock")
        badclock["traceEvents"].pop(1)
        try:
            convert(json.dumps(badclock).encode(), plane, 3, timing, "kineto")
        except Invalid:
            pass
        else:
            raise Invalid("accepted missing marker")
        (sub / "PRIVATE_TEST_VALUE.trace.json").write_bytes(b"changed")
        try:
            export(*roots, root/"bad.zip", "kineto")
        except Invalid:
            require(not (root/"bad.zip").exists(), "partial file")
        else:
            raise Invalid("accepted changed profile")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--seed42", type=Path, help="sealed seed 42 profile root")
    parser.add_argument("--seed43", type=Path, help="sealed seed 43 profile root")
    parser.add_argument("--source", choices=("kineto", "xplane"), default="kineto",
                        help="timing source for the new XSpaces (default: Kineto with exact marker clock)")
    parser.add_argument("--output", type=Path, help="new .zip outside both private roots")
    parser.add_argument("--self-test", action="store_true", help="only temporary synthetic inputs")
    args = parser.parse_args()
    inputs = (args.seed42, args.seed43, args.output)
    if args.self_test:
        if any(inputs):
            parser.error("do not mix synthetic tests and capture paths")
        self_test()
        print("Synthetic tests passed. No export retained.")
        return
    if not all(inputs):
        parser.error("supply --seed42, --seed43 and --output")
    try:
        note = export(*inputs, args.source)
    except Invalid as e:
        parser.exit(1, f"Export stopped. {e}\n")
    except Exception:
        parser.exit(1, "Export stopped. Check the sealed inputs and the fresh output destination.\n")
    count = sum(s["marker_origin"] == "timeline" for s in note["sessions"])
    print(f"Eight independent XProf sessions. Aligned marker windows in {count}/8 sessions.")
    if count < 8:
        print("Unaligned markers have a separate origin. Use --source kineto for the shared clock.")


if __name__ == "__main__":
    main()

