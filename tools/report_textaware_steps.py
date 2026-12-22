"""Reduce independently restored TPU steps to matched four-rank timing evidence.

The private input is the allowlist of attempts to use, never a wildcard over
retries. Source and rank digests, launcher exit, phases, instrumentation and
row alignment must all agree before a comparison can be used.
"""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from statistics import mean, median

from textaware.step_parity import paired_times
from textaware.step_sensors import summarize_sensors
from textaware.step_trials import STREAMS, require, schedule, width


def _obj(pairs):
    data = dict(pairs)
    require(len(data) == len(pairs), "Duplicate key")
    return data


def _load(path):
    require(path.is_file() and not path.is_symlink(), "Expected an ordinary file")
    result = json.loads(path.read_bytes(), object_pairs_hook=_obj)
    json.dumps(result, allow_nan=False)
    return result


def _hash(path):
    require(path.is_file() and not path.is_symlink(), "Unexpected link")
    with path.open("rb") as fp:
        import hashlib
        return hashlib.file_digest(fp, "sha256").hexdigest()


def _hex(s):
    return type(s) is str and bool(re.fullmatch("[0-9a-f]{64}", s))


def _duration(s):
    return type(s) in (float, int) and math.isfinite(s) and s > 0


def _opened(parent, tag, seed, mode, candidate):
    require(type(tag) is str and re.fullmatch("[A-Za-z0-9]+", tag), "Invalid attempt tag")
    root = parent / tag
    require(root.is_dir() and not root.is_symlink(), "Bad attempt directory")
    timing = _load(root/"timing.json")
    exits = [_load(root/"exit"), timing.get("exit"), timing.get("driver_exit"), timing.get("service_exit")]
    require(all(type(code) is int and code == 0 for code in exits)
            and type(timing.get("monitor_exit")) is int and timing["monitor_exit"] in (0, -15)
            and all(timing.get(k) is True for k in ("ready", "shutdown_ack", "sensor_nonempty"))
            and (timing["seed"], timing["mode"]) == (seed, mode), "Incomplete launcher")
    previous = 0
    for phase in ("startup", "driver", "teardown"):
        start, end, duration = (timing.get(phase + key) for key in ("_start_epoch_s", "_end_epoch_s", "_s"))
        require(all(_duration(value) for value in (start, end, duration))
                and previous <= start < end
                and math.isclose(end-start, duration, abs_tol=1e-6, rel_tol=0.), "Invalid wall times")
        previous = end
    sealed = _load(root/"complete.json")
    info = sealed["source"]
    require((info["arm"], info["seed"], info["updates"], info["epoch"], info["sample_count"],
             info["mode"], info["candidate"]) == ("C", seed, 128, 0, 558115, mode, candidate)
            and all(_hex(info[k + "_sha256"]) for k in ("checkpoint", "selector", "teacher", "order")),
            "Wrong arm or checkpoint")
    files = [root/f"rank-{r}.json" for r in range(4)]
    require([_hash(p) for p in files] == sealed["rank_sha256"], "Rank data changed")
    shards = [_load(p) for p in files]
    require(all(x["source"] == info and x["rank"] == j and _duration(x["init_s"])
                for j, x in enumerate(shards)), "Rank receipt mismatch")
    return root, timing, info, shards


def _parity(group, base):
    """Keep bit comparisons distinct from sample-weighted scalar means."""
    require(len(base) == len(group) == 4, "Wrong rank count")
    for i, (x, ref) in enumerate(zip(group, base, strict=True)):
        require(ref["path"] == "native" and x["rank"] == ref["rank"] == i
                and all(x[k] == ref[k] for k in ("input_sha256", "start_sha256", "rows", "window",
                                                 "answer_tokens", "lr", "next_lr", "seed")),
                "Unpaired controls")
        cmp = x["comparison"]
        state = cmp["state"]
        p = cmp["predictions"]
        require(p["tokens"] == x["answer_tokens"] and p["rows"] == 64 and p["site_slots"] == 4608
                and state["before_step"] == 128 and state["step"] == 129
                and (x["end_sha256"] == ref["end_sha256"]) == state["exact"],
                "Wrong comparison denominator or optimizer state")
        require(all(type(v) is int and 0 <= v <= bound for v, bound in (
                    (p["site_changes"], 4608), (cmp["train_site_changes"], 4608),
                    (p["greedy_changes"], p["tokens"]), (p["logp_changes"], p["tokens"]),
                    (p["greedy_rows_changed"], min(64, p["greedy_changes"])),
                    (p["first_changes"], p["greedy_rows_changed"])))
                and bool(p["greedy_changes"]) == bool(p["greedy_rows_changed"]),
                "Inconsistent prediction counts")
        require(state["exact"] == all(state[f]["exact"] for f in
                ("params", "exp_avg", "exp_avg_sq", "grads", "update"))
                and all(state[f]["exact"] == (state[f]["changed"] == 0) for f in
                        ("params", "exp_avg", "exp_avg_sq", "grads", "update")),
                "Inconsistent state differences")
        exact = state["exact"] and cmp["train_site_changes"] == p["site_changes"] == 0
        exact = exact and p["greedy_changes"] == p["logp_changes"] == 0
        require(cmp["exact"] is exact, "Inconsistent parity decision")
        if x is ref:
            require(exact and cmp["loss_exact"] is True, "Native control self-comparison failed")
    comparisons = [x["comparison"] for x in group]
    states = [c["state"] for c in comparisons]
    preds = [c["predictions"] for c in comparisons]
    require(all(x == states[0] for x in states), "Update differs across ranks")
    state = states[0]
    require(0 < state["grads"]["candidate_l2"] <= 1.0001 and state["update"]["candidate_l2"] > 0
            and state["update"]["relative_l2"] is not None, "Invalid effective update")
    return dict(exact=all(c["exact"] for c in comparisons), state=state,
                loss_exact=all(c["loss_exact"] for c in comparisons),
                max_abs_logp=max(p["max_abs_logp"] for p in preds),
                **{k: sum(p[k] for p in preds) for k in (
                    "rows", "tokens", "site_changes", "greedy_changes", "first_changes", "logp_changes")},
                train_site_changes=sum(c["train_site_changes"] for c in comparisons))


def _aggregate(root, rows, native):
    path = rows[0]["path"]
    begin, end = min(x["begin"] for x in rows), max(x["end"] for x in rows)
    sensor = summarize_sensors(root/"sensor.jsonl", begin, end)
    ordering = ["input_sha256", "start_sha256", "end_sha256"]
    for j, x in enumerate(rows):
        require(x["rank"] == j and x["rows"] == 64 and x["answer_tokens"] > 0
                and x["width"] == width(path) and x["accumulation"] * width(path) == 64
                and _duration(x["preclip_l2"]) and _duration(x["elapsed_s"]) and abs(x["elapsed_s"] - (x["end"] - x["begin"])) < .1
                and all(0 <= x[k] <= x["elapsed_s"] for k in ("wait_s", "optimizer_tail_s"))
                and all(_hex(x[k]) for k in ordering), "Incomplete update")
    require(all(len({x[k] for x in rows}) == 1 for k in
                ("path", "seed", "window", "start_sha256", "end_sha256", "preclip_l2"))
            and len({x["input_sha256"] for x in rows}) == 4, "Inconsistent rank evidence")
    durations = [x["elapsed_s"] for x in rows]
    details = _parity(rows, native)
    def meter(name, key):
        if not sensor["sample_count"]:
            return None
        return [m[key] for m in sensor["metrics"][name]["chips"]]
    summary = dict(rate=256/max(durations), elapsed_s=max(durations),
                   wait_ms=1000*median(x["wait_s"] for x in rows),
                   tail_ms=1000*median(x["optimizer_tail_s"] for x in rows),
                   grad=rows[0]["preclip_l2"], clip=details["state"]["grads"]["candidate_l2"],
                   delta=details["state"]["update"]["candidate_l2"],
                   rel=details["state"]["update"]["relative_l2"], exact=details["exact"],
                   train_sites=details["train_site_changes"], tokens=details["tokens"],
                   greedy=details["greedy_changes"], hbm=meter("hbm_pct", "max"),
                   duty=meter("duty_pct", "median"), tc=meter("tensorcore_pct", "median"))
    return dict(summary=summary, comparison=details, elapsed=durations,
                device=[x["allocator"] for x in rows], sensor=sensor,
                restore_s=max(x["restore_s"] for x in rows),
                staging_s=max(x["staging_s"] for x in rows),
                rank_spread_ms=1000*(max(durations)-min(durations)),
                means={k: mean(x[k] for x in rows) for k in ("ce", "kl", "loss", "diversity")},
                order_digest=sha256("".join(x["input_sha256"] for x in rows).encode()).hexdigest(),
                start_sha256=rows[0]["start_sha256"], end_sha256=rows[0]["end_sha256"])


def _bridge(root, timing, seed, shards):
    """Compare cold → warm and warm → repeat for the same four shards."""
    phases = ("cold", "warm", "repeat")
    require(all(len(shard["records"]) == 3 for shard in shards), "Partial native triple")
    groups = list(zip(*(shard["records"] for shard in shards), strict=True))
    previous_end = timing["driver_start_epoch_s"]
    summary = {}
    for j, rows in enumerate(groups):
        for rank, x in enumerate(rows):
            require((x["phase"], x["sequence"], x["rank"], x["window"], x["seed"], x["path"])
                    == (phases[j], j, rank, 0, seed, "native")
                    and previous_end <= x["begin"] < x["end"] <= timing["driver_end_epoch_s"],
                    "Invalid native triple order")
        previous_end = max(x["end"] for x in rows)
        summary[phases[j]] = _aggregate(root, rows, groups[max(0, j - 1)])
    require(summary["repeat"]["comparison"]["exact"]
            and summary["repeat"]["comparison"]["loss_exact"], "Unstable warmed native repeats")
    return dict(order_digest=summary["cold"]["order_digest"],
                start_sha256=summary["cold"]["start_sha256"], native=summary)


def _check_native(runs):
    smoke = runs["smoke"]["smoke"]
    base = runs["screen"]["steps"]["0/native"]
    repeat = runs["screen"]["steps"]["0/repeat"]
    require(repeat["summary"]["exact"] and repeat["comparison"]["loss_exact"]
            and repeat["end_sha256"] == base["end_sha256"], "Native baseline does not reproduce")
    if "bridge" not in runs:
        require(base["end_sha256"] == smoke["end_sha256"], "Native baseline does not reproduce")
        return
    # Diagnostics only. The original cross-start acceptance check is still binding.
    triple = runs["bridge"]["native"]
    cold, warm = triple["cold"], triple["warm"]
    require(cold["end_sha256"] == smoke["end_sha256"] and
            warm["end_sha256"] == triple["repeat"]["end_sha256"] == base["end_sha256"],
            "Unmatched native triple")
    for name in ("screen", "b2", "b4", "b8"):
        if name in runs:
            require(runs[name]["cold_end_sha256"] == cold["end_sha256"]
                    and runs[name]["steps"]["0/native"]["end_sha256"] == warm["end_sha256"],
                    "Unmatched native start type")


def attempt(parent, tag, seed, mode, candidate=None):
    root, timing, info, shards = _opened(parent, tag, seed, mode, candidate)
    wall = {k+"_s": timing[k+"_s"] for k in ("startup", "driver", "teardown")}
    out = dict(tag=tag, info=info, wall=wall, init_s=max(x["init_s"] for x in shards))
    if mode == "bridge":
        require(candidate is None, "A bridge is native only")
        out.update(_bridge(root, timing, seed, shards))
    elif mode in ("screen", "pairs"):
        plan = [(phase, w, path) for phase, w, paths in schedule(seed, mode, candidate) for path in paths]
        for rank, shard in enumerate(shards):
            records = shard["records"]
            require(len(records) == len(plan), "Partial attempt")
            previous = timing["driver_start_epoch_s"]
            for i, (phase, w, path) in enumerate(plan):
                x = records[i]
                require((x["phase"], x["window"], x["path"], x["rank"], x["seed"], x["sequence"])
                        == (phase, w, path, rank, seed, i)
                        and previous <= x["begin"] < x["end"] <= timing["driver_end_epoch_s"],
                        "Wrong phase, exposure or clock range")
                require(x["rows"] == 64 and x["width"] == width(path)
                        and x["accumulation"] * x["width"] == 64
                        and x["start_sha256"] == records[0]["start_sha256"], "Restore failure")
                previous = x["end"]
            require(len({x["input_sha256"] for x in records}) == (7 if mode == "pairs" else 1)
                    and all(len({x["input_sha256"] for x in records if x["window"] == w}) == 1
                            for w in {t[1] for t in plan}), "Input replay mismatch")
        # Rotating a complete shard to a different rank must not manufacture a fresh window.
        require(len({row["input_sha256"] for shard in shards for row in shard["records"]})
                == (28 if mode == "pairs" else 4), "Duplicate rank or window")
        grouped = list(zip(*(x["records"] for x in shards), strict=True))
        require(all(max(x["end"] for x in grp) <= min(x["begin"] for x in nxt)
                    for grp, nxt in zip(grouped, grouped[1:])), "Overlapping updates")
        refs = {w: grouped[i] for i, (phase, w, path) in enumerate(plan)
                if path == "native" and phase in ("screen", "pair")}
        out.update(warm={}, steps={})
        for i, (phase, w, path) in enumerate(plan):
            rows = grouped[i]
            if mode == "screen" and i == 0:
                require(path == "native" and phase == "warm"
                        and len({x["end_sha256"] for x in rows}) == 1
                        and _hex(rows[0]["end_sha256"]), "Missing cold control")
                out["cold_end_sha256"] = rows[0]["end_sha256"]
            if phase == "warm":
                out["warm"][path] = max(x["elapsed_s"] for x in rows)
                continue
            label = "repeat" if phase == "repeat" else path
            out["steps"][f"{w}/{label}"] = _aggregate(root, rows, refs[w])
        if mode == "pairs":
            out["paired"] = paired_times(*[[out["steps"][f"{w}/{p}"]["elapsed"] for w in range(1, 7)]
                                           for p in ("native", candidate)])
    else:
        require(len({x["input_sha256"] for x in shards}) == 4, "Duplicate input shard")
        out["order_digest"] = sha256("".join(x["input_sha256"] for x in shards).encode()).hexdigest()
        if mode in ("smoke", "recovery"):
            require(all(x["verified_rows"] == 64 and x["ray_passes"] == 2 for x in shards)
                    and len({x["start_sha256"] for x in shards}) == 1, "Missing input verification")
            out["start_sha256"] = shards[0]["start_sha256"]
            if mode == "smoke":
                rows = [dict(x["smoke"], comparison=x["self_check"]) for x in shards]
                out["smoke"] = _aggregate(root, rows, rows)
                require(out["smoke"]["summary"]["exact"] and out["order_digest"] == out["smoke"]["order_digest"]
                        and out["smoke"]["start_sha256"] == out["start_sha256"], "Smoke failed")
        elif mode == "components":
            entries = [r["components"] for r in shards]
            require(all(r["active"] == 5 and r["warmup"] == 3 and _duration(r["loss"])
                        and len(r["native"]) == len(r["local"]) == 5 for r in entries), "Incomplete markers")
            out["components"] = {}
            for key in ("native", "local"):
                samples = [s for r in entries for s in r[key]]
                parts = ("h2d_ms", "valid_ms", "forward_ms", "backward_ms")
                require(all(all(_duration(s[f]) for f in parts)
                            and math.isclose(sum(s[f] for f in parts), s["total_ms"]) for s in samples),
                        "Inconsistent component times")
                out["components"][key] = [median(s[f] for s in samples) for f in parts]
        elif mode == "profile":
            out["profile"] = _profile(root, info)
        else:
            raise ValueError("Unknown mode")
    return out


def _profile(root, info):
    proof = _load(root / "profile" / "capture.json")
    report = _load(root / "figures" / "summary.json")
    require(all(proof[k] == info[k] for k in info if k not in ("order_sha256", "mode", "candidate"))
            and proof["path"] == info["candidate"] and proof["world_size"] == 4
            and proof["warmup"] == 3 and proof["active"] == report["active_steps"] == 5
            and proof["optimizer_updates"] == 0 and proof["updates_at_restore"] == 128
            and proof["grad_acc_steps"] == 64 // width(info["candidate"])
            and proof["batch_size"] == width(info["candidate"]) * 4
            and proof["fixed_padding"] is True and proof["deferred"] is (info["candidate"] == "deferred")
            and proof["phase"] == "training_microbatch_replay"
            and report["arm"] == "C" and report["seed"] == info["seed"]
            and len(proof["ranks"]) == len(report["ranks"]) == 4, "Wrong XProf protocol")
    data = []
    for i, row in enumerate(report["ranks"]):
        folder = root / "profile" / f"rank-{i}"
        plane, = folder.rglob("*.xplane.pb")
        trace, = folder.rglob("*.trace.json")
        check = proof["ranks"][i]
        require(check["rank"] == row["rank"] == i and check["xplane_sha256"] == row["xplane_sha256"] == _hash(plane)
                and check["trace_sha256"] == row["trace_sha256"] == _hash(trace)
                and 0 < row["peak_hbm_gib"] <= row["capacity_gib"], "Profile integrity failure")
        data.append({k:row[k] for k in ("peak_hbm_gib", "capacity_gib", "lifetime_peak_gib",
                                          "marker_median_ms", "duty_cycle_pct")})
    return data


def headroom(entry, profile=None):
    """Use capacity conservatively. Positive sampling alone is insufficient."""
    require(len(entry["device"]) == 4 and (profile is None or len(profile) == 4), "Missing rank evidence")
    sensor = entry["sensor"]
    if sensor["sample_count"] < 5 or any(sensor["flags"].values()):
        return None
    budget = 30.
    fractions = []
    for i, device in enumerate(entry["device"]):
        peaks = []
        capacity = budget
        if device["available"]:
            peaks.append(device["peak_bytes"] / 2**30)
            if device["capacity_bytes"]:
                capacity = min(capacity, device["capacity_bytes"] / 2**30)
        if profile is not None:
            capture = profile[i]
            capacity = min(capacity, capture["capacity_gib"])
            peaks.append(max(capture["peak_hbm_gib"], capture["lifetime_peak_gib"] or 0))
        if not peaks or not 0 < max(peaks) <= capacity:
            return None
        # Meter percentages use the monitor's own capacity. Use 32 GiB as
        # an upper bound for converting the samples to allocated bytes.
        used = max(max(peaks), 32 * entry["summary"]["hbm"][i]/100)
        fractions.append((capacity - used) / capacity)
    return min(fractions)


def can_double(margins):
    return len(margins) == 2 and all(x is not None and 2*(1-x) <= .9 for x in margins)


def choose(choices):
    """Rank common streaming changes by their weaker seed before looking at pairs."""
    require(all(k in STREAMS and len(v) == 2 for k, v in choices.items()), "Expected two seeds per candidate")
    supported = {}
    for path, rows in choices.items():
        if all(row["headroom"] is not None and row["headroom"] >= .1 for row in rows):
            rates = [row["ratio"] for row in rows]
            require(all(_duration(x) for x in rates), "Invalid screening ratio")
            exact = all(row["exact"] is True for row in rows)
            supported[path] = (exact, min(rates), mean(rates))
    def pick(keys):
        return sorted(keys, key=lambda p: (-supported[p][1], -supported[p][2], p))[0]
    for candidates in (
            [k for k,(ok,r,_) in supported.items() if ok and r > 1],
            [k for k,(_,r,_) in supported.items() if r > 1],
            [k for k,(ok,_,_) in supported.items() if ok],
            list(supported)):
        if candidates:
            return pick(candidates)
    return "resident"


def _same_source(baseline, item):
    for k in ("checkpoint_sha256", "selector_sha256", "teacher_sha256", "order_sha256", "seed"):
        require(baseline["info"][k] == item["info"][k], "Protocol source changed")


def study(parent, spec, *, final=False):
    """Validate a named set of attempts, including recovery and fresh-process checks."""
    require(set(spec) == {"42", "43"}, "Missing seed")
    tags = [t for block in spec.values() for t in block.values()]
    require(len(set(tags)) == len(tags), "Repeated attempt")
    bridged = ["bridge" in spec[key] for key in ("42", "43")]
    require(bridged[0] == bridged[1], "Both seeds require the same audit")
    seeds, decisions, margin, plots = {}, {}, {}, {}
    for key in ("42", "43"):
        jobs = spec[key]
        seed = int(key)
        standard = {"smoke", "recovery", "components", "screen"}
        if bridged[0]:
            standard.add("bridge")
        require(standard <= jobs.keys() <= (standard | {"b2","b4","b8"} | {"profile_" + p for p in
                ("native", *STREAMS, "resident")} | ({"pairs"} if final else set())), "Check attempt list")
        runs = {k: attempt(parent, jobs[k], seed, k) for k in sorted(standard)}
        for mode, tag in jobs.items():
            if mode.startswith("profile_"):
                runs[mode] = attempt(parent, tag, seed, "profile", mode[8:])
            elif mode in ("b2", "b4", "b8"):
                runs[mode] = attempt(parent, tag, seed, "screen", mode)
        first = runs["smoke"]
        base = runs["screen"]["steps"]["0/native"]
        for run in runs.values():
            _same_source(first, run)
            require(run.get("order_digest",first["order_digest"]) == first["order_digest"]
                    and run.get("start_sha256", first["start_sha256"]) == first["start_sha256"],
                    "Incorrect cold restore or input order")
            for x in run.get("steps", {}).values():
                require(x["order_digest"] == first["order_digest"] and x["start_sha256"] == first["start_sha256"],
                        "Recovery or input drift")
        _check_native(runs)
        screen = {p[2:]: x["summary"] for p,x in runs["screen"]["steps"].items()}
        for path in ("native", *STREAMS, "host", "resident"):
            separate = path in ("b2","b4","b8")
            if separate and path not in runs:
                continue
            run = runs[path] if separate else runs["screen"]
            ref = run["steps"]["0/native"]
            require(ref["end_sha256"] == base["end_sha256"], "Native control changed")
            sample = run["steps"]["0/"+path]
            screen[path] = sample["summary"]
            prof = runs.get("profile_"+path, {}).get("profile")
            free = headroom(sample, prof)
            margin.setdefault(path, []).append(free)
            if path in STREAMS:
                decisions.setdefault(path, []).append(dict(headroom=free, exact=sample["summary"]["exact"],
                    ratio=sample["summary"]["rate"]/ref["summary"]["rate"]))
        plots[key] = dict(screen=screen, components=runs["components"]["components"],
                          startup_s=runs["screen"]["wall"]["startup_s"],
                          teardown_s=runs["screen"]["wall"]["teardown_s"])
        seeds[key] = runs
    for before, path in zip(("native","b2","b4"), ("b2","b4","b8")):
        if path in margin:
            require(before in margin and can_double(margin[before]), "Unverified width increase")
    winner = choose(decisions)
    output = dict(candidate=winner, decisions=decisions, headroom=margin, attempts=seeds,
                  next_width=None, passed=False, final=final)
    for before, path in zip(("native","b2","b4"), ("b2","b4","b8")):
        if before in margin and path not in margin and can_double(margin[before]):
            output["next_width"] = path
            break
    output["bridge_diagnostic"] = bridged[0]
    output["cross_start_exact"] = {key: run["smoke"]["smoke"]["end_sha256"] ==
                                   run["screen"]["steps"]["0/native"]["end_sha256"]
                                   for key, run in seeds.items()}
    if not final:
        return output, None
    passed = winner in STREAMS and not output["bridge_diagnostic"]
    for key, runs in seeds.items():
        for path in ("native", winner):
            require("profile_"+path in runs, "Both treatment profiles are required")
        job = attempt(parent, spec[key]["pairs"], int(key), "pairs", winner)
        _same_source(runs["smoke"], job)
        runs["pairs"] = job
        pairs = []
        ids = {runs["smoke"]["order_digest"]}
        free = {}
        for w in range(1, 7):
            control = job["steps"][f"{w}/native"]
            other = job["steps"][f"{w}/{winner}"]
            require(control["order_digest"] == other["order_digest"] and control["order_digest"] not in ids
                    and control["start_sha256"] == other["start_sha256"] == runs["smoke"]["start_sha256"],
                    "Paired data mismatch")
            ids.add(control["order_digest"])
            pairs.append(dict(native=control["summary"], candidate=other["summary"]))
            for path, case in (("native", control), (winner, other)):
                room = headroom(case, runs["profile_"+path]["profile"])
                free[f"{w}/{path}"] = room
                passed &= room is not None and room >= .1 and case["summary"]["exact"]
        job["headroom"] = free
        plots[key]["pairs"] = pairs
        passed &= job["paired"]["all_over_5pct"]
    output["passed"] = bool(passed and all(x["exact"] for x in decisions.get(winner, ())))
    return output, dict(candidate=winner, seeds=plots)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for k in ("attempts", "manifest", "output"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument("--final", action="store_true")
    a = parser.parse_args(argv)
    report, charts = study(a.attempts, _load(a.manifest), final=a.final)
    a.output.mkdir(mode=0o700)
    for path, obj in (("report.json", report), ("charts.json", charts)):
        if obj is not None:
            with (a.output / path).open("x") as f:
                print(json.dumps(obj, allow_nan=False, sort_keys=True, indent=2), file=f)
    print(json.dumps({k:v for k,v in report.items() if k!="attempts"}, allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    main()
