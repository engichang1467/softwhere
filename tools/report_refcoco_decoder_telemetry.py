"""Reduce the four-chip tpu-top samples for a single uninterrupted replay.

The display reports sampled values. They cannot stand in for allocator peaks
or unprofiled latency of either decoder. Only relative times are exported.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import median

from tools.verify_refcoco_decoder import TAGS, _check, _parse, _bytes, _fp


BATCH = re.compile(r"(?P<fit>4[23]-[CD]) rank=(?P<rank>\d+) batch=(?P<batch>\d+)/(?P<total>\d+) "
                   r"pairs=(?P<pairs>\d+) fresh=(?P<fresh>\d+) seconds=(?P<seconds>\d+\.\d+)")


def _time(value):
    t = datetime.fromisoformat(value)
    _check(t.tzinfo is not None, "Missing clock offset")
    return t.timestamp()


def _phases(log, fits, counts, root, start, end, factor):
    batches = {tag:{} for tag in fits}
    previous = start
    for m in BATCH.finditer(log):
        t, j, n, total, count, fresh, wall = m.groups()
        j, n, total, count = map(int, (j, n, total, count))
        elapsed = float(wall)
        _check(t in fits and fresh == "1" and 0 <= j < 4 and total == counts[j] and 0 < n <= total
               and elapsed > 0 and 0 < count <= 64 and (count == 64 or n == total)
               and (j,n) not in batches[t], "Wrong batch or resumed workload")
        path = root/t/f"rank-{j}"/f"batch-{n-1:06d}.json"
        _check(path.is_file() and not path.is_symlink(), "Missing batch receipt")
        stop = path.stat().st_mtime
        _check(start <= stop-elapsed < stop <= end, "Changed receipt timestamp")
        batches[t][j,n] = (stop-elapsed, stop, count)
    phases = {}
    for t, rows in batches.items():
        _check(set(rows) == {(j,k+1) for j, n in enumerate(counts) for k in range(n)}
               and sum(v[2] for v in rows.values()) == 5068, "Incomplete batch census")
        lo = min(x[0] for x in rows.values())
        hi = max(x[1] for x in rows.values())
        _check(lo >= previous, "Overlapping fit windows")
        previous = hi
        times = []
        for k in range(1, max(counts)+1):
            jobs = [v for (j,n),v in rows.items() if n == k]
            times.append(max(v[1] for v in jobs) - min(v[0] for v in jobs))
        phases[t] = dict(start_s=lo-start, end_s=hi-start, paired_judgments=5068*factor,
                         paired_per_s=5068*factor/(hi-lo), first_window_s=times[0],
                         median_full_warm_window_s=median(times[1:min(counts)-1]),
                         window_s=times, batches=len(rows))
    return phases


def _samples(lines, start, end):
    points = {}
    for line in lines:
        try:
            record = _parse(line)
        except json.JSONDecodeError:
            raise ValueError("Incomplete tpu-top file, use a snapshot of complete lines") from None
        moment = _time(record["time_utc"])
        if not start <= moment <= end:
            continue
        selected = record["hbm_mxu_duty_pct"]
        _check(set(selected) == {"0", "1", "2", "3"}, "Incomplete display sample")
        values = [selected[str(i)] for i in range(4)]
        _check(all(len(row) == 3 and all(type(v) in (float, int) and 0 <= v <= 100 for v in row)
                   for row in values), "Invalid sample value")
        _check(moment not in points, "Duplicate poll timestamp")
        points[moment] = values
    _check(len(points) >= 2, "No display samples")
    return [[t-start, points[t]] for t in sorted(points)]


def _series(points, begin, finish):
    local = [(t, values) for t, values in points if begin <= t <= finish]
    _check(len(local) >= 2, "Insufficient polls")
    times = [begin] + [t for t, _ in local] + [finish]
    stats = []
    for rank in range(4):
        hbm, mxu, duty = zip(*(v[rank] for _,v in local))
        stats.append(dict(rank=rank, max_hbm_pct=max(hbm), median_hbm_pct=median(hbm),
                          median_mxu_pct=median(mxu), median_duty_pct=median(duty)))
    return dict(polls=len(local), longest_gap_s=max(t2-t for t,t2 in zip(times,times[1:])), ranks=stats)


def build(root, launcher, timing, polls):
    meta = _parse(_bytes(timing))
    seal = _parse(_bytes(root/"complete.json"))
    reg = _parse(_bytes(root/"registration.json"))
    digest = _fp(reg)
    if reg["schema"] == "k72-decoders-v1":
        fits, counts, factor = TAGS, reg["batch_counts"], 4
        _check(not seal["smoke"] and seal["registration"] == digest and seal["paired_judgments"] == 81088,
               "Unsealed primary replay")
    else:
        _check(reg["schema"] == "k72-donors-v1" and seal["registration_sha256"] == digest
               and seal["matched_anchors_reproduced"] and seal["fixed_pair_means_reproduced"],
               "Unsealed donor replay")
        fits, counts, factor = TAGS[2:], [20, 21, 20, 20], 2
    begin, finish = _time(meta["started"]), _time(meta["ended"])
    _check(meta["exit"] == 0 and 0 < meta["seconds"] and math.isfinite(meta["seconds"])
           and abs(finish-begin-meta["seconds"]) < 3 and re.fullmatch("[a-f0-9]{40}", meta["source"]),
           "Missing or inconsistent launcher evidence")
    text = _bytes(launcher)
    stages = _phases(text.decode(errors="replace"), fits, counts, root, begin, finish, factor)
    with polls.open("rb") as file:
        points = _samples(file, begin, finish)
    duration = finish - begin
    for row in stages.values():
        row.update(_series(points, row["start_s"], row["end_s"]))
    total = sum(row["paired_judgments"] for row in stages.values())
    return dict(source=meta["source"], registration=digest, log_sha256=hashlib.sha256(text).hexdigest(),
                seconds=meta["seconds"], paired_judgments=total, paired_per_s=total/meta["seconds"],
                overall=_series(points, 0, duration), fits=stages,
                fields=["relative_seconds", "by_rank_hbm_mxu_duty_pct"], samples=points,
                scope="Four-chip display samples over the job wall clock. Per-fit windows use file write times "
                      "and reported elapsed time. Warm windows exclude startup and the last batch of each rank.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "launcher-log", "wall", "polls", "output"):
        parser.add_argument("--"+k, type=Path, required=True)
    args = parser.parse_args(argv)
    result = build(args.root, args.launcher_log, args.wall, args.polls)
    with args.output.open("x") as stream:
        json.dump(result, stream, sort_keys=True, separators=(",", ":"), allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
