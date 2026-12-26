"""Read one isolated PR #72 generation profile into a public numeric report.

No raw traces, absolute timestamps, prompts, paths, token IDs or HLO strings
enter the report. Conversion runs on the CPU, separate from the four TPU ranks.
The caller must supply the launcher exit code and unedited process log.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import median
from tempfile import TemporaryDirectory

from tools import report_refcoco_profiles as previous
from tools import textaware_profile_figures as figures
from tools.refcoco_decoder_stats import TAGS


def require(ok, message):
    if not ok:
        raise ValueError(message)


def identity(root, scores):
    """Require a clean job seal, externally checked replay and serialized owners."""
    load, fp = previous._read, previous._fingerprint
    outer, _ = load(root/"registration.json")
    seal, _ = load(root/"complete.json")
    folder = root/"capture"
    reg, _ = load(folder/"registration.json")
    capture, digest = load(folder/"capture.json")
    fit, = outer["fits"]
    decoder = outer["decoder"]
    require(fit in TAGS and decoder in ("scalar", "fixed") and outer["probe"] == "profile"
            and outer["schema"] == "decoder-probes-v1" and outer["host_level"] in (0, 1, 2)
            and outer["replay"] == scores["verification"]["seal_sha256"]
            and outer["checkpoints"] == {fit: scores["checkpoints"][fit]}
            and fp(outer) == seal["registration"] and seal["capture_sha256"] == digest,
            "Unbound profile job")
    width = 1 if decoder == "scalar" else 128
    expected = dict(arm=fit[-1], seed=int(fit[:2]), selector_sha256=previous._digest(reg["selector_sha256"]),
                    phase="decode", condition="matched", decoder=decoder, budget=72, world_size=4,
                    warmup=3, active=5, max_new_tokens=24, recipients_per_step=width,
                    prompt_width=None if width == 1 else 128)
    annotations = outer.get("annotations_only", False)
    require(type(annotations) is bool, "Invalid Kineto filter")
    if annotations:
        expected["annotations_only"] = True
    require(expected == reg and all(capture[k] == v for k, v in expected.items()) and
            capture["registration_sha256"] == fp(reg) and seal["checked_recipients_per_rank"] == width and
            capture["active_markers"] == 20 and len(capture["timing"]) == len(capture["ranks"]) == 4,
            "Unexpected profile settings")
    inputs = []
    for rank in range(4):
        owner, _ = load(folder/"turn-000000"/f"block-{rank}.done")
        require(owner == dict(plan=fp(reg), rank=rank, block=rank, ok=True), "Missing profile handoff")
        record, _ = load(folder/f"rank-{rank}"/"input.json")
        require(record == dict(rank=rank, sha256=previous._digest(record["sha256"])), "Wrong input binding")
        inputs.append(record)
        row = capture["ranks"][rank]
        require(row["rank"] == rank and capture["timing"][rank]["rank"] == rank, "Wrong owner")
        for key in ("xplane_sha256", "trace_sha256"):
            previous._digest(row[key])
    require(fp(inputs) == capture["input_sha256"] == seal["input_sha256"] and
            all(len({r[key] for r in capture["ranks"]}) == 4 for key in ("xplane_sha256", "trace_sha256")),
            "Duplicate traces or changed inputs")
    summary = dict(fit=fit, decoder=decoder, checkpoint=outer["checkpoints"][fit],
                   host_level=outer["host_level"], annotations_only=annotations,
                   capture_sha256=digest, replay_sha256=outer["replay"],
                   registration_sha256=fp(outer), input_sha256=fp(inputs),
                   selector_sha256=reg["selector_sha256"], recipients_per_step=width)
    return capture, summary


def _convert(plane, name, folder):
    from xprof.convert import raw_to_tool_data as rtd

    def extract(tool):
        try:
            raw, _ = rtd.xspace_to_tools_data_from_byte_string(
                [plane], [str(folder.resolve()/name)], tool, {"use_saved_result": False})
            return json.loads(raw) if raw else None
        except (RuntimeError, TypeError, ValueError):
            return None
    return extract("memory_profile"), extract("overview_page"), extract("roofline_model")


def _counters(memory, overview, payload):
    out = dict(memory=None, points_ps_bytes=[])
    if memory:
        try:
            stats, _ = figures._memory(memory)
            events = memory["memoryProfilePerAllocator"]["0"]["memoryProfileSnapshots"]
            ordered = sorted(events, key=lambda s: int(s["timeOffsetPs"]))
            first = int(ordered[0]["timeOffsetPs"])
            ps = [int(s["timeOffsetPs"])-first for s in ordered]
            size = [sum(int(s["aggregationStats"][k]) for k in ("heapAllocatedBytes", "stackReservedBytes"))
                    for s in ordered]
            out.update(memory=stats, points_ps_bytes=figures._points(ps, size))
        except (ValueError, KeyError, IndexError, TypeError):
            out["memory_status"] = "invalid_or_unsupported"
        else:
            out["memory_status"] = "verified"
    else:
        out["memory_status"] = "not_reported"
    out.update(figures._overview(overview))
    out["roofline"], out["roofline_efficiency_pct"] = previous._program(payload)
    return out


def _check_filter(raw):
    # Check what Kineto actually retained instead of trusting the requested flag.
    events = json.loads(raw)["traceEvents"]
    require(not any(e.get("cat") == "cpu_op" for e in events), "Kineto retained CPU operators")
    return sum(e.get("cat") == "user_annotation" for e in events)


def _monitor(root, wall, polls):
    """Return whole-launch display samples, never an inferred allocator peak."""
    from tools import report_refcoco_decoder_telemetry as telemetry

    receipt, digest = previous._read(wall)
    start, stop = telemetry._time(receipt["started"]), telemetry._time(receipt["ended"])
    require(receipt["exit"] == 0 and 0 < receipt["seconds"] and
            abs(stop - start - receipt["seconds"]) < 3 and
            start <= (root/"registration.json").stat().st_mtime <= (root/"complete.json").stat().st_mtime <= stop,
            "Wrong profile wall clock")
    require(re.fullmatch("[a-f0-9]{40}", receipt["source"]), "Invalid launch source")
    with polls.open("rb") as f:
        samples = telemetry._samples(f, start, stop)
    stats = telemetry._series(samples, 0, stop-start)
    return dict(source=receipt["source"], wall_sha256=digest, seconds=receipt["seconds"],
                hbm_pct=[[round(t, 6)] + [r[0] for r in ranks] for t, ranks in samples],
                **stats)


def summarize(root, scores, log, exit_code):
    require(type(exit_code) is int and exit_code == 0, "Exclude failed launcher")
    capture, out = identity(root, scores)
    text = log.read_text(errors="replace")
    require(text and "Verified "+out["fit"]+" profile "+out["decoder"] in text and
            not re.search(r"profiler teardown error|failed to start profiler|Traceback \(most recent call", text, re.I),
            "Missing clean profile completion")
    require(re.findall(r"Sealed decoder capture ([0-9a-f]{64})", text) == [out["capture_sha256"]],
            "Launcher log does not identify this capture")
    caps = re.findall(r"^.*(?:max(?:imum)?(?: number of)? events|event limit|too many trace events|"
                      r"truncat(?:ed|ing) trace|trace (?:was )?truncated|dropped [1-9][0-9,]* (?:trace )?events|"
                      r"(?:1,?000,?000|1000000) (?:trace )?events).*$", text, re.I | re.M)
    associations = re.findall(r"^.*(?:failed to (?:associate|match)|could not associate|"
                              r"failed to recover relationship|not maintained address stability|"
                              r"no matching (?:cpu|host) (?:event|activity)|unmatched (?:cpu|host) events?).*$",
                              text, re.I | re.M)
    out.update(log_sha256=sha256(log.read_bytes()).hexdigest(), event_cap_lines=len(caps),
               association_warning_lines=len(associations), ranks=[])
    for i, seals in enumerate(capture["ranks"]):
        folder = root/"capture"/f"rank-{i}"
        name, plane = figures._read(folder, "*.xplane.pb")
        require(name.endswith(f"_{i}.xplane.pb") and sha256(plane).hexdigest() == seals["xplane_sha256"],
                "Changed TPU XPlane")
        with TemporaryDirectory() as tmp:
            row = _counters(*_convert(plane, name, Path(tmp)))
        del plane
        _, trace = figures._read(folder, "*.trace.json")
        require(sha256(trace).hexdigest() == seals["trace_sha256"], "Changed Kineto")
        row.update(rank=i, xplane_sha256=seals["xplane_sha256"], trace_sha256=seals["trace_sha256"],
                   timing=None, timing_status="host_event_cap" if caps else "verified")
        if out["annotations_only"]:
            row["user_annotations"] = _check_filter(trace)
            require(row["user_annotations"] >= 5, "Missing generation annotations")
        if not caps:
            try:
                row["timing"] = previous._timing(trace, out["fit"], i, capture["timing"][i])
            except previous.Invalid as err:
                row["timing_status"] = str(err)
        del trace
        out["ranks"].append(row)
    if all(r["timing"] is not None for r in out["ranks"]):
        medians = [r["timing"]["marker_p50_ms"] for r in out["ranks"]]
        out.update(median_marker_ms=median(medians), marker_range_ms=[min(medians), max(medians)],
                   amortized_ms_per_recipient=median(medians)/out["recipients_per_step"])
    else:
        out.update(median_marker_ms=None, marker_range_ms=None, amortized_ms_per_recipient=None)
    return out


def _require_timing(row):
    """Keep partial reports available, but never combine their timing."""
    width = 1 if row["decoder"] == "scalar" else 128
    require(row.get("event_cap_lines") == 0 and row.get("recipients_per_step") == width,
            "Capped trace or wrong batch width")
    times = []
    for rank in row["ranks"]:
        timing = rank.get("timing")
        require(rank.get("timing_status") == "verified" and isinstance(timing, dict),
                "Unverified rank timing")
        starts = timing.get("marker_start_ps", [])
        spans = timing.get("marker_duration_ps", [])
        busy = timing.get("tpu_event_union_ps", [])
        require(len(spans) == len(busy) == 5 and
                all(type(m) is int and type(d) is int and 0 < d <= m for m, d in zip(spans, busy)),
                "Incomplete profile windows")
        require(type(timing.get("events")) is int and 0 < timing["events"] < 1_000_000 and
                len(starts) == 5 and starts[0] == 0 and all(type(t) is int for t in starts) and
                all(starts[i]+spans[i] <= starts[i+1] for i in range(4)), "Invalid marker timeline")
        times.append(median(spans) / 1e9)
        require(times[-1] == timing.get("marker_p50_ms"), "Changed marker median")
    require(row.get("median_marker_ms") == median(times) and
            row.get("marker_range_ms") == [min(times), max(times)] and
            row.get("amortized_ms_per_recipient") == median(times) / width, "Changed profile timing")


def pair(items):
    """Pair only captures with identical source checkpoints and companion hashes."""
    cells = {k: {} for k in TAGS}
    markers, planes = set(), set()
    parents = {previous._digest(row["replay_sha256"]) for row in items}
    require(len(parents) == 1, "Profile jobs use different primary replays")
    for row in items:
        fit, decoder = row["fit"], row["decoder"]
        require(fit in cells and decoder in ("scalar", "fixed") and decoder not in cells[fit],
                "Unknown or duplicate profile")
        require([r["rank"] for r in row["ranks"]] == list(range(4)),
                "Require one ordered four-rank capture per profile")
        _require_timing(row)
        for r in row["ranks"]:
            previous._digest(r["xplane_sha256"])
            previous._digest(r["trace_sha256"])
            require(r["xplane_sha256"] not in planes and r["trace_sha256"] not in markers, "Reused trace")
            planes.add(r["xplane_sha256"])
            markers.add(r["trace_sha256"])
        cells[fit][decoder] = row
    for cell in cells.values():
        require(set(cell) == {"scalar", "fixed"} and
                all(cell["scalar"][k] == cell["fixed"][k] for k in
                    ("checkpoint", "input_sha256", "selector_sha256", "host_level", "annotations_only")),
                "Unmatched capture pair")
    require(len(planes) == len(markers) == 32, "Incomplete profile set")
    require(len({(x["host_level"], x["annotations_only"]) for x in items}) == 1,
            "Mixed tracing settings across fits")
    if any("monitor" in x for x in items):
        require(all("monitor" in x for x in items) and
                len({x["monitor"]["source"] for x in items}) == 1 and
                len({x["monitor"]["wall_sha256"] for x in items}) == 8, "Mixed display evidence")
    return dict(profiles=cells, replay_sha256=parents.pop(), captures=8, ranks=32, warmup=3, active=5,
                scope="Serial rank windows, prepared visual inputs, generation only. "
                      "Each fixed call emits 24 positions for 128 recipients including post-EOS work. "
                      "Scalar stops at EOS or 24. Per-recipient fixed cost is amortized.")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--root", type=Path)
    p.add_argument("--scores", type=Path)
    p.add_argument("--launcher-log", type=Path)
    p.add_argument("--exit-code", type=int)
    p.add_argument("--combine", nargs=8, type=Path)
    p.add_argument("--wall", type=Path)
    p.add_argument("--polls", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    if bool(args.wall) != bool(args.polls) or (args.combine and args.wall):
        p.error("Supply both wall receipt and polls only for individual launches")
    if args.combine:
        result = pair([previous._read(path)[0] for path in args.combine])
    else:
        if any(v is None for v in (args.root, args.scores, args.launcher_log, args.exit_code)):
            p.error("Supply a single checked launch or combine eight summaries")
        result = summarize(args.root, previous._read(args.scores)[0], args.launcher_log, args.exit_code)
        if args.wall:
            result["monitor"] = _monitor(args.root, args.wall, args.polls)
    blob = (json.dumps(result, indent=2, sort_keys=True, allow_nan=False)+"\n").encode()
    with args.output.open("xb") as stream:
        stream.write(blob)
    print("Report SHA256", sha256(blob).hexdigest())


if __name__ == "__main__":
    main()
