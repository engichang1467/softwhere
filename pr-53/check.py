"""Verify the public aggregates and reconstruct the decision without private data."""

import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

P = Path(__file__).resolve().parent
SEEDS = ("42", "43")
ORDER = ("42A", "42B", "43B", "43A")
K = (16, 32, 48, 64, 72)
PATHS = [f"{family}{k}" for family in ("soft", "matched", "grid") for k in K] + ["skip64"]
PROBES = [f"soft{k}" for k in (*K, 219)] + ["matched72"]
if not __debug__:
    raise RuntimeError("Enable Python assertions to run the evidence checks")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(name):
    with (P/(name+".csv")).open(newline="") as stream:
        return list(csv.DictReader(stream))


def index(table, fields, n):
    data = read(table)
    out = {tuple(r[k] for k in fields.split()): r for r in data}
    assert len(out) == len(data) == n, table
    return out


def close(a, b):
    assert math.isclose(float(a), float(b), rel_tol=1e-10, abs_tol=1e-10), (a, b)


def interval(row, *, optional=False):
    if optional and not row["estimate"]:
        assert not row["lower"] and not row["upper"]
        assert int(row["denominator"]) == int(row["draws"]) == 0
        return
    estimate, lo, hi = map(float, (row["estimate"], row["lower"], row["upper"]))
    assert all(map(math.isfinite, (estimate, lo, hi))) and lo <= hi


def session_rows():
    med = index("latency", "seed session method", 64)
    blk = index("block-medians", "seed session method block", 2048)
    comparisons = index("timing-contrasts", "seed session candidate reference", 296)
    pairs = {(a, b) for a in PATHS[:5]+["skip64"] for b in PATHS[5:15]}
    pairs.update((f"{family}{k}", f"{family}72") for k in K[:-1] for family in ("soft", "matched", "grid"))
    pairs.update({("soft64","skip64"), ("skip64","soft72")})
    assert set(comparisons) == {(t[:2], t[-1], a, b) for t in ORDER for a, b in pairs}
    for t in ORDER:
        for m in PATHS:
            record = med[t[:2], t[-1], m]
            assert int(record["images"]) == 1024
            assert 0 < float(record["p50_ms"]) <= float(record["p90_ms"]) <= float(record["p95_ms"]) < math.inf
            for i in range(32):
                block = blk[t[:2], t[-1], m, str(i)]
                assert int(block["images"]) == 32 and int(block["rank"]) in range(4)
                assert 0 < float(block["p50_ms"]) <= float(block["p95_ms"]) < math.inf
    draws = np.random.default_rng(42).integers(32, size=(20000, 32))
    for (s, r, c, base), row in comparisons.items():
        assert s+r in ORDER and c in PATHS and base in PATHS and c != base
        a, b = [round(2e6 * float(med[s, r, name]["p50_ms"])) for name in (c, base)]
        close(row["pooled_median_ratio"], a/b)
        close(row["pooled_delta_ms"], (a-b)/2e6)
        x, y = (np.array([round(2e6 * float(blk[s, r, m, str(i)]["p50_ms"])) for i in range(32)])
                for m in (c, base))
        wins = int((x < y).sum())
        assert wins == int(row["wins"])
        gap = max(0, (20*a-19*b+39)//40, int(np.sort(x-y)[24])//2 + 1)
        assert gap == int(row["joint_required_ns"])
        close(row["joint_required_ms"], gap/1e6)
        assert row["screen"] in {"True", "False"}
        assert (gap == 0) == (wins >= 25 and 20*a <= 19*b) == (row["screen"] == "True")
        close(np.median(x/y), row["median_block_ratio"])
        close(np.median(x-y)/2e6, row["paired_block_delta_median_ms"])
        assert int(row["drop_first_n"]) == 896
        for values, field in ((x/y, "block_ci"), ((x-y)/2e6, "difference_ci_ms")):
            lo, hi = np.quantile(np.median(values[draws], axis=1), [.025, .975])
            close(lo, row[field+"_lo"])
            close(hi, row[field+"_hi"])
    return comparisons


def quality_check(timing):
    q = index("quality", "seed method metric", 192)
    contrasts = index("quality-contrasts", "seed candidate reference metric", 888)
    gates = index("gates", "method", 5)
    controls = index("controls", "method control", 18)
    adjusted = 0
    for (seed, method, metric), row in q.items():
        interval(row)
        value = float(row["estimate"])
        assert seed in SEEDS and method in PATHS and 0 <= value <= 100
        if row["denominator"]:
            close(100 * int(row["numerator"]) / int(row["denominator"]), value)
        if metric.startswith("crowded"):
            assert (int(row["images"]), int(row["denominator"])) == (810, 8489)
        if metric.startswith("eligible"):
            assert (int(row["images"]), int(row["denominator"])) == (1356, 10615)
    for (seed, method, base, metric), row in contrasts.items():
        interval(row)
        a, b = q[seed, method, metric], q[seed, base, metric]
        close(float(a["estimate"]) - float(b["estimate"]), row["estimate"])
        if row["gained"]:
            assert int(a["numerator"])-int(b["numerator"]) == int(row["gained"])-int(row["lost"])
        if row["lower_adjusted"]:
            adjusted += 1
            assert metric == "crowded" and base == "soft72" and method in PATHS[:4]
            assert float(row["lower_adjusted"]) <= float(row["lower"])
            assert float(row["upper_adjusted"]) >= float(row["upper"])
    assert adjusted == 8
    leaders = []
    for k in K:
        m = f"soft{k}"
        keep = 0 if k == 72 else min(float(contrasts[s,m,"soft72","crowded"]["lower"]) for s in SEEDS)
        faster, accurate = True, True
        for control in {f"grid{k}", f"matched{k}", "matched72", "grid72"}:
            v = controls[m, control]
            panels = [timing[t[:2], t[-1], m, control] for t in ORDER]
            speed = sum(r["screen"] == "True" for r in panels)
            assert speed == int(v["speed_sessions"])
            close(v["worst_ratio"], max(float(r["pooled_median_ratio"]) for r in panels))
            close(v["max_required_ms"], max(float(r["joint_required_ms"]) for r in panels))
            assert min(int(r["wins"]) for r in panels) == int(v["fewest_wins"])
            quality = min(float(contrasts[s, m, control, "miou"]["estimate"]) for s in SEEDS)
            close(quality, v["minimum_miou_pp"])
            faster &= speed == 4
            accurate &= quality >= .5
        row = gates[m,]
        against_72 = all(timing[t[:2], t[-1], m, base]["screen"] == "True"
                         for t in ORDER for base in ("grid72", "matched72"))
        assert row["faster_than_k72"] == str(against_72)
        if k == 16:
            assert json.loads((P/"study.json").read_text())["primary_k16_speed"] == against_72
        retained = round(keep, 12) >= -.50
        passes = faster and accurate and retained
        assert [row[key] for key in ("faster","accurate","retained","joint")] == list(
            map(str, (faster, accurate, retained, passes)))
        if passes:
            leaders.append(k)
    return leaders


def decisions_check():
    counts = index("decisions", "seed method", 14)
    rates = index("effects", "seed method metric", 14*29)
    owners = index("owners", "seed method owner", 50)
    specificity = index("specificity", "seed metric", 8)
    for r in [*rates.values(), *specificity.values()]:
        interval(r, optional=True)
        assert 0 <= int(r["draws"]) <= 20000 and int(r["denominator"]) >= 0
    result = {}
    for s in SEEDS:
        for m in PROBES:
            row = counts[s, m]
            def num(key):
                return int(row[key])
            assert all(0 <= num(k) <= 2019 for k in row if k not in {"seed","method","pilot_pass"})
            assert num("attempts") == 2019 and num("robust") <= num("changed_sets")
            assert num("confirmed_exchange_only") <= num("exchange_only")
            assert num("confirmed_replay_only") <= num("replay_only")
            if m == "matched72":
                assert num("later_map") == 0
            assert num("fallback") == num("original_fallback") + num("replay_fallback")
            assert num("legal") + num("suffix_conflicts") + num("no_neighbor") + num("fallback") == 2019
            assert num("accepted") + num("ties") + num("void") == num("legal")
            assert num("changed_order") + num("unchanged") == num("legal")
            assert num("changed_sets") <= num("changed_order")
            assert num("reversed") == num("exchange_only") + num("replay_only")
            assert num("accepted") == num("reversed") + num("prefer_both") + num("prefer_neither")
            assert num("confirmed") == num("confirmed_exchange_only") + num("confirmed_replay_only")
            assert num("confirmed") <= num("robust") <= num("reversed") <= num("accepted")
            assert num("reversed_confirmed") + num("numeric_disagreements") == num("reversed")
            for name in ("attempts","legal","accepted","reversed","confirmed","confirmed_exchange_only","confirmed_replay_only"):
                assert num(name) == sum(int(owners[s,m,str(j)][name]) for j in range(1 if m=="matched72" else 4))
            assert num("later_map") == sum(int(owners[s,m,str(j)]["later_map"]) for j in range(1 if m=="matched72" else 4))
            if m != "soft219":
                assert num("fallback") == 0
            for name in ("legal","accepted","reversed","robust","confirmed"):
                r = rates[s,m,name+"_pct"]
                assert int(r["denominator"]) == 2019 and int(r["draws"]) == 20000
                close(r["estimate"], 100*num(name)/2019)
            def point(name):
                return float(rates[s,m,name]["estimate"])
            if num("legal") > num("void"):
                close(point("native_minus_replay") - point("native_minus_exchange"), point("exchange_minus_replay"))
                close(point("exchange_ce")-point("replay_ce"), point("exchange_minus_replay"))
            for key in ("robust", "confirmed"):
                if num(key):
                    name = "abs_replay_gain_" + key
                    close(point(name)*num(key)/2019,
                          point("abs_replay_gain_per_attempt" if key=="robust" else name+"_per_attempt"))
            if m=="soft72":
                result[s] = all(float(rates[s,m,k]["lower"])>1 for k in ("robust_pct","confirmed_pct"))
                assert result[s] == (row["pilot_pass"] == "True")
            else:
                assert row["pilot_pass"] == ""
        for name in ("legal","changed_sets","reversed","confirmed"):
            close(specificity[s,name]["estimate"], 100*(int(counts[s,"soft72"][name])
                  -int(counts[s,"matched72"][name]))/2019)
    return result


def check_profiles():
    burst = index("burst", "seed method", 32)
    windows = index("burst-windows", "seed method window", 512)
    captures = index("captures", "seed method", 32)
    profiles = index("profiles", "seed method", 32)
    jobs = index("runs", "seed role", 18)
    traces = set()
    for s in SEEDS:
        for m in PATHS:
            a, b, c = captures[s,m], profiles[s,m], burst[s,m]
            step = PATHS.index(m)
            role = "P"+str(step % 4)
            rank = (step//4 - (int(s)-42)) % 4
            assert a["role"] == b["role"] == role and int(a["rank"]) == int(b["rank"]) == rank
            assert jobs[s, role]["wandb_url"] == b["run"]
            assert int(a["active"]) == 5 and int(a["min_step_events"]) > 0
            assert a["xplane_sha256"] == b["xplane_sha256"]
            traces.add(b["xplane_sha256"])
            assert 0 < float(b["peak_hbm_gib"]) <= float(b["hbm_capacity_gib"])
            assert 0 < float(b["duty_cycle_pct"]) <= 100
            elapsed = sum(int(windows[s,m,str(i)]["span_ns"]) for i in range(16))
            close(c["images_per_s"], 1024e9 / elapsed)
            if m.startswith("grid"):
                assert int(c["b1_changed_sites"]) == 0
    assert len(traces)==32


def check_followup(study):
    followup = study["batch_audit"]
    assert followup["stage"] == "posthoc" and followup["paired_outputs"] == 32768
    ledger = read("verification")
    assert len(ledger) == len({r["run"] for r in ledger}) == 24
    assert [r["seed"] for r in ledger if r["role"] == "drift"] == list(SEEDS)
    assert all(r["stage"] == "posthoc" and r["commit"] == followup["commit"]
               for r in ledger if r["role"] == "drift")
    bursts = index("burst", "seed method", 32)
    groups = {}
    for r in read("batch-drift"):
        s, m, name = r["seed"], r["method"], r["scope"]
        assert (s, m) in bursts and name in {"all", "same_sites", "different_sites"}
        group = groups.setdefault((s, m), {})
        assert name not in group
        group[name] = r
        n = int(r["images"])
        count = int(r["total_pixels"])
        changed = int(r["pixels_changed"])
        valid = int(r["valid_pixels"])
        diff = int(r["valid_changed"])
        assert count == n * 518 ** 2 and 0 < n <= 1024
        assert 0 <= diff <= min(changed, valid) and 0 <= changed-diff <= count-valid
        assert 0 <= int(r["masks_changed"]) <= min(changed, n)
        assert 0 <= float(r["p50"]) <= float(r["p95"]) <= int(r["maximum"]) <= 518 ** 2
        close(r["all_pct"], 100 * changed / count)
        assert 0 <= int(r["above_ten_pct"]) <= int(r["above_five_pct"]) <= int(r["above_one_pct"]) <= int(r["nonvoid_images"]) <= n
        if valid:
            assert 0 <= float(r["image_valid_p50_pct"]) <= float(r["image_valid_p95_pct"]) <= float(r["image_valid_max_pct"]) <= 100
            close(r["valid_pct"], 100 * diff / valid)
            for field in ("miou", "pixel"):
                close(r[field+"_delta_pp"], float(r["b8_"+field]) - float(r["b1_"+field]))
            assert abs(float(r["pixel_delta_pp"])) <= float(r["valid_pct"]) + 1e-10
    assert groups.keys() == bursts.keys()
    for pair, group in groups.items():
        a, b = group["all"], bursts[pair]
        assert int(a["images"]) == 1024
        for key in ("masks", "sites"):
            assert int(a[key+"_changed"]) == int(b["b1_changed_"+key])
        for key in ("images", "masks_changed", "sites_changed", "pixels_changed",
                    "total_pixels", "valid_changed", "valid_pixels", "nonvoid_images",
                    "above_one_pct", "above_five_pct", "above_ten_pct"):
            assert int(a[key]) == sum(int(r[key]) for k, r in group.items() if k != "all")
        assert int(a["sites_changed"]) == int(group.get("different_sites", {}).get("images", 0))


def audit():
    study = json.loads((P/"study.json").read_text())
    assert len(study["shape_file_sha256"]) == 18*4
    for m in PATHS:
        k=int("".join(c for c in m if c.isdigit()))
        assert study["observed_shapes"][m] == dict(prefix=5, sequence=[1,k+5,768], sparse=[1,k,768])
    runs = read("runs")
    tags = ["42score","43score",*ORDER,"42probe","43probe","42burst","43burst"]
    tags += [s+"P"+str(i) for s in SEEDS for i in range(4)]
    assert [r["seed"]+r["role"] for r in runs] == tags
    assert {r["commit"] for r in runs} == {study["commit"]}
    assert len({r["lock_sha256"] for r in runs}) == len({r["packages_sha256"] for r in runs}) == 1
    for k in ("receipt_sha256","wandb_url"):
        assert len({r[k] for r in runs}) == 18
    assert {r["seed"] for r in read("calibration")} == set(SEEDS)
    assert len({r["canonical_labels_sha256"] for r in read("calibration")}) == 1
    assert sum(int(r["images"]) for r in read("latency")) == 65_536
    check_profiles()
    check_followup(study)
    leaders = quality_check(session_rows())
    decisions = decisions_check()
    assert study["joint_widths"] == leaders and study["replay_pass"] == decisions
    return leaders, decisions


if __name__=="__main__":
    manifest = P/"SHA256SUMS"
    if not manifest.exists():
        raise RuntimeError("Download the complete release including SHA256SUMS")
    seen = set()
    for line in manifest.read_text().splitlines():
        key, name = line.split("  ")
        assert name not in seen and Path(name).name == name and sha(P/name) == key
        seen.add(name)
    assert {"study.json","check.py","render.py"}.issubset(seen)
    assert {p.name for p in P.glob("*.csv")}.issubset(seen)
    assert len(seen) == 101 and sum(f.endswith(".png") for f in seen) == 77
    print("Passing physical widths and K72 decision screens", audit())
