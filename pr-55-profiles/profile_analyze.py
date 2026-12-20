"""Summarize all accepted PR55 traces one rank at a time, entirely offline."""
import argparse
import json
import os
from hashlib import sha256
from pathlib import Path
from statistics import median

import profile_bind
import profile_blocks
import profile_intervals
import profile_verify
from panel import ARMS, FIT_COMMIT, REPORTER, STUDY_SHA256, align, load, receipt, require

PROTOCOL = "0d0669bdf8b64a8428cafce389b6a3e7be9fbc7f872abd5cc88a253e876f51ad"
JOBS = ("smoke", "targets", *ARMS)
TIMES = ("duration", "ops", "modules_union", "ops_in_modules",
         "modules_no_ops", "ops_only", "neither", "longest_gap")


def pinned(root, extension, digest, seen):
    matches = list(root.rglob("*."+extension))
    require(len(matches) == 1 and matches[0].is_file() and not matches[0].is_symlink(),
            "Missing or ambiguous capture")
    raw = matches[0].read_bytes()
    require(sha256(raw).hexdigest() == digest and digest not in seen, "Wrong or duplicate capture")
    seen.add(digest)
    return raw


def extract_rank(folder, label, proof, seen):
    """No event contents or absolute timestamps leave this function."""
    plane, trace = proof["xplane_sha256"], proof["trace_sha256"]
    pinned(folder, "xplane.pb", plane, seen)
    events = json.loads(pinned(folder, "pt.trace.json", trace, seen))["traceEvents"]
    windows, ops, modules, sparse, meta = profile_bind.extract(events, label, proof)
    del events
    require(len(windows) == 5 and proof["active"] == 5, "Missing active step")
    results = []
    for win in windows:
        counts = profile_intervals.measure(win, ops, modules, sparse)
        profile_verify.verify(win, ops, modules, sparse, counts)
        results.append(counts)
    require(abs(median(x["duration"] for x in results)/1e6 - proof["profiled_p50_ms"]) < .001,
            "Rounded annotation duration disagrees with the original report")
    return dict(trace_sha256=trace, xplane_sha256=plane, meta=meta, steps_ns=results,
                million_flag=bool(meta["events"] >= 1_000_000))


def display_rank(row, proof):
    steps = [dict({field: x[field]/1e6 for field in TIMES}, op_spans=x["op_spans"])
             for x in row["steps_ns"]]
    return dict(steps=steps, peak=proof["peak_hbm_gib"], capacity=proof["hbm_capacity_gib"],
                hbm_bw=proof["hbm_bandwidth_pct"], duty=proof["duty_cycle_pct"],
                roofline=proof["roofline_efficiency_pct"], events=proof["events"])


def analyze(panel, seen):
    seed = panel.seed
    context = profile_blocks.summarize(panel.history)
    jobs = panel.published["jobs"]
    require(set(jobs) == set(JOBS), "Wrong job count")
    raw, view = {}, {}
    for name in JOBS:
        item = jobs[name]
        capture = item["xprof"]
        root = Path("personal") / f"pr55-{name}{seed}" / f"credit-{seed}"
        local = json.loads((root/"profiles.json").read_bytes())
        require(capture["seed"] == seed and capture["arm"] == name
                and len(local) == len(capture["ranks"]) == 4, "Unbound profile job")
        raw[name], ranks = [], []
        for rank, (proof, native) in enumerate(zip(capture["ranks"], local, strict=True)):
            label = f"{name}_r{rank}"
            require(proof["rank"] == native["rank"] == rank and label == native["method"]
                    and all(proof[f] == native[f] for f in ("xplane_sha256", "trace_sha256", "active")),
                    "Wrong raw rank binding")
            record = extract_rank(root/"xprof"/f"rank-{rank}", label, proof, seen)
            ranks.append(display_rank(record, proof))
            raw[name].append(record)
        unprofiled = None
        if name in ARMS:
            obs = context["arms"][name]["warm"]["step_ns"]
            unprofiled = dict(count=context["windows"]["warm"],
                              regular=obs["preceding"]["median"]/1e6,
                              scheduled=obs["scheduled"]["median"]/1e6,
                              delta=obs["excess"]["median"]/1e6)
        view[name] = dict(ranks=ranks, unprofiled=unprofiled)
        print("Verified profile and line coverage on four ranks", seed, name, flush=True)
    return dict(history=context, captures=raw, view=view)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("release", type=Path)
    p.add_argument("receipts", type=Path)
    p.add_argument("destination", type=Path)
    args = p.parse_args()
    require(os.environ.get("SOFTWHERE_BACKEND") == "cpu" and not args.destination.exists(),
            "Use offline CPU with a new location")
    require(sha256(Path(__file__).with_name("profile_protocol.md").read_bytes()).hexdigest()
            == PROTOCOL, "Wrong protocol")
    record = receipt(args.release)
    panels = [load(seed, record, args.receipts) for seed in (42, 43)]
    align(*panels)
    seen = set()
    out = dict(study_sha256=STUDY_SHA256, fit=FIT_COMMIT, reporter=REPORTER,
               protocol_sha256=PROTOCOL, ranks=56, active_markers=280,
               seeds={str(panel.seed): analyze(panel, seen) for panel in panels})
    require(len(seen) == 112, "Incomplete or repeated captures")
    content = (json.dumps(out, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n").encode()
    with args.destination.open("xb") as fh:
        fh.write(content)
    print("Verified PR55 profile anatomy", sha256(content).hexdigest(), flush=True)


if __name__ == "__main__":
    main()
