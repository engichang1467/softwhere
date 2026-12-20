"""Verify aggregate PR50 arithmetic using NumPy. No model, data or network needed."""
import csv
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

if not __debug__:
    raise RuntimeError("Run verification with Python assertions enabled")

ROOT = Path(__file__).resolve().parent
ORDER = ["42A", "42B", "43B", "43A"]
METHODS = ["soft_rank8", "grid", "cached_sites", "cached_plan"]
TAGS = ["a42", "b42", "b43", "a43"]


def read(name):
    return json.loads((ROOT / (name + ".json")).read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=1e-11, atol=1e-11)


def manifest():
    lines = (ROOT / "SHA256SUMS").read_text().splitlines()
    files = {name: h for h, name in (s.split("  ") for s in lines)}
    assert len(files) == len(lines) and "check.py" in files
    for name, h in files.items():
        assert Path(name).name == name and sha(ROOT / name) == h, name
    print("Verified", len(files), "published checksums")


def coverage():
    outcomes = {}
    for seed in ("42", "43"):
        data = read("coverage-" + seed)
        assert data["inputs"]["seed"] == int(seed)
        assert data["draws"] == 20000 and data["bootstrap_seed"] == 42
        outcomes[seed] = data
        for name in ("soft", "matched"):
            arm = data[name]
            assert arm["certifications"] == 2019*2*9
            for scope in (arm, arm["native_only"]):
                for name2, n, count in (("crowded", 810, 8489), ("eligible", 1356, 10615)):
                    c = scope[name2]
                    assert (c["images"], c["components"]) == (n, count)
                    old, base = c["native"], c["anchors"]
                    assert old - base == c["lost_on_removal"]
                    assert c["native_reinsertion"][0] == base and c["native_reinsertion"][-1] == old
                    assert all(np.diff(c["native_reinsertion"]) >= 0)
                    assert c["rank8"][0] == c["cap8"][0]
                    assert c["rank8"][0]["max_hits"] == old + c["surplus"] - c["shortfall"]
                    for key in ("rank8", "cap8"):
                        path = c[key]
                        assert len(path) == 9 and path[-1]["hits"] == path[-1]["max_hits"]
                        for i, v in enumerate(path):
                            assert i == v["step"] and base <= v["hits"] <= v["max_hits"] <= count
                            assert v["hits"] == base + v["new"] + v["restored"]
                            assert v["missed"] == old - base - v["restored"]
                            assert v["remaining_gain"] == v["max_hits"] - v["hits"]
                            assert v["forfeited"] == path[max(0, i-1)]["max_hits"] - v["max_hits"] >= 0
                            if i:
                                assert v["hits"] >= path[i-1]["hits"]
                            if scope is arm["native_only"]:
                                assert v["new"] == 0 and v["max_hits"] <= old
                                assert v["restored"] == arm[name2][key][i]["restored"]
                                assert v["max_hits"] <= arm[name2][key][i]["max_hits"]
                            for k, f in (("hits", "actual_pp"), ("max_hits", "ceiling_pp")):
                                close(v[f][0], 100*(v[k] - old) / count)
                                assert v[f][3] <= v[f][1] <= v[f][2] <= v[f][4]
    for k in ("scene_order_sha256", "matched_layouts_sha256", "canonical_labels_sha256"):
        assert outcomes["42"]["inputs"][k] == outcomes["43"]["inputs"][k]
    for k in ("crowded", "eligible", "native_only"):
        assert outcomes["42"]["matched"][k] == outcomes["43"]["matched"][k]
    checks = read("witness-audit")
    assert checks["checked_witnesses"] == 290736
    for k, stats in checks["checks"].items():
        name, s, pop = k.split("_")
        a = outcomes[s][name]
        group, only = a[pop], a["native_only"][pop]
        assert group["rank8"][0]["max_hits"] - only["rank8"][0]["max_hits"] == stats["minimum_novel_at_max"]
        for field, record in (("max", group), ("restore", only)):
            h = stats[field + "_deficits"]
            assert sum(h) == record["images"] and h[0] == record["native_hit_count_attainable_images"]
            assert sum(i*n for i, n in enumerate(h)) == record["shortfall"]
    with gzip.open(ROOT / "pooled-draws.csv.gz", "rt") as f:
        columns = next(csv.reader(f))
        draws = np.loadtxt(f, dtype=np.int64, delimiter=",")
    assert draws.shape == (20000, 11) and (draws[:, 0] > 0).all()
    passes = []
    for s, data in outcomes.items():
        a = data["soft"]["crowded"]
        b = data["soft"]["native_only"]["crowded"]
        for key, estimate in [("joint", a["rank8"][0]["ceiling_pp"]),
                              ("restore", b["rank8"][0]["ceiling_pp"]),
                              ("rank8", a["rank8"][8]["actual_pp"]),
                              ("cap8", a["cap8"][8]["actual_pp"]),
                              ("anchors", a["cap8"][0]["actual_pp"])]:
            intervals = np.quantile(100*draws[:, columns.index(key+s)]/draws[:, 0],
                                    [.025, .975, .0125, .9875])
            close(intervals, estimate[1:])
        passes.append(round(a["rank8"][0]["ceiling_pp"][1], 12) >= -.5)
        assert a["passes_ceiling"] == passes[-1]
    assert all(passes) == read("decision")["coverage_feasible"]
    print("Crowded joint feasibility", all(passes), "using 20,000 pooled draws")


def ordinary(label):
    times = np.full((32, 32, 4), -1, np.int64)
    orders = np.full_like(times, -1)
    with (ROOT / "ordinary.csv").open(newline="") as f:
        for entry in csv.DictReader(f):
            assert entry["session"] in ORDER
            if entry["session"] != label:
                continue
            b, r, p = (int(entry[k]) for k in ("block", "row", "position"))
            assert 0 <= b < 32 and 0 <= r < 32 and 0 <= p < 4 and int(entry["rank"]) == b % 4
            m = METHODS.index(entry["method"])
            assert times[b, r, m] == orders[b, r, p] == -1
            times[b, r, m] = int(entry["elapsed_ns"])
            orders[b, r, p] = m
    assert times.min() > 0 and orders.min() >= 0
    for block in orders:
        assert np.array_equal(block[::2], block[1::2, ::-1])
        assert all(sorted(line) == [0, 1, 2, 3] for line in block)
        assert all(Counter(col) == {k: 8 for k in range(4)} for col in block.T)
        pairs = Counter((a, b) for line in block for a, b in zip(line, line[1:]))
        assert len(pairs) == 12 and set(pairs.values()) == {8}
    return times, orders


def fenced(label, times, session):
    cols = read("measurements")[TAGS[ORDER.index(label)]]["config"]["fence_stages"]
    spans = np.full((32, 4, 2, len(cols)), -1, np.int64)
    with (ROOT / "fenced.csv").open(newline="") as f:
        for item in csv.DictReader(f):
            assert item["session"] in ORDER
            if item["session"] != label:
                continue
            b, r, k = int(item["block"]), int(item["row"]), METHODS[:2].index(item["method"])
            assert 0 <= b < 32 and 0 <= r < 4 and int(item["rank"]) == b % 4
            assert spans[b, r, k, 0] == -1
            spans[b, r, k] = [int(item[name+"_ns"]) for name in cols]
    assert spans.min() >= 0 and spans[:, :, 0].min() > 0 and not spans[:, :, 1, 3:7].any()
    for j, method in enumerate(METHODS[:2]):
        field = "stage_" + method + "/"
        close(np.median(spans[:, :, j].sum(axis=2) / times[:, :4, j]),
              session["metrics"][field+"relative_time"])
        close(np.median(spans[:, :, j], axis=(0, 1))/1e6,
              [session["metrics"][field+c+"_ms"] for c in cols])


def timing():
    data, runs, telemetry = read("timing"), read("measurements"), read("telemetry")
    assert data["order"] == ORDER and len(data["sessions"]) == 4
    assert len(runs) == len(telemetry) == len(set(a["run"] for a in runs.values())) == 5
    ids = []
    decisions = {k: [] for k in METHODS if k != "grid"}
    first = None
    draws = np.random.Generator(np.random.PCG64(42)).integers(32, size=(20000, 32))
    timings = {}
    for label, s, tag in zip(ORDER, data["sessions"], TAGS, strict=True):
        times, order = ordinary(label)
        timings[label] = times
        assert str(s["seed"])+s["role"] == label and s["receipt"] == runs[tag]["receipt"]
        assert s["url"] == runs[tag]["run"] and not runs[tag]["preflight"]
        assert s["commit"] == runs[tag]["commit"] and s["lock"] == telemetry[tag]["lock"]
        assert len(s["blocks"]) == len(s["stages"]) == 32
        assert s["metrics"]["audit/exact"] == 1 and s["metrics"]["audit/timed"] == 4096
        assert s["metrics"]["audit/fenced"] == 256
        for record in s["profiles"]:
            p = runs[tag]["profiles"][record["rank"]]
            assert record["xplane_sha256"] == p["sha256"] and record["method"] == p["method"]
        addresses = [c["pci"][0] for c in s["chips"]]
        assert len(set(addresses)) == len({chip["vfio_groups"][0] for chip in s["chips"]}) == 4
        ids.append(addresses)
        # A block i appears at (i + 1) mod 32 during B.
        aligned = np.roll(order, -1, axis=0) if label.endswith("B") else order
        if first is None:
            first = aligned
        assert np.array_equal(aligned, first)
        fenced(label, times, s)
        med = np.median(times, axis=1)
        for i, method in enumerate(METHODS):
            stat = s["summary"][method]
            close(np.percentile(times[:, :, i], [50, 90, 95])/1e6, [stat[f"p{k}_ms"] for k in (50, 90, 95)])
            assert not (stat["site_changes"] or stat["count_changes"] or stat["mask_changes"])
            if i == 1:
                continue
            case = s["comparisons"][method]
            ratio = np.median(times[:, :, i]) / np.median(times[:, :, 1])
            r = med[:, i] / med[:, 1]
            wins = int((r < 1).sum())
            close(ratio, case["pooled_median_ratio"])
            close(np.median(r), case["median_block_ratio"])
            close(np.quantile(np.median(r[draws], axis=1), [.025, .975]), case["block_ci"])
            ok = ratio <= .95 and wins >= 25
            assert wins == case["wins"] and ok == case["screen"]
            decisions[method].append(ok)
            # Check the minimum common integer shift by testing both neighbours.
            n = case["joint_required_ns"]
            for delta, passed in [(n, True), (n-1, False)]:
                if delta >= 0:
                    assert bool((np.median(times[:, :, i])-delta <= .95*np.median(times[:, :, 1]))
                                and ((med[:, i]-delta < med[:, 1]).sum() >= 25)) == passed
        for i, j in [(0, 2), (2, 3), (3, 1), (0, 1)]:
            d = s["deltas"][METHODS[i]+"_minus_"+METHODS[j]]
            diff = (med[:, i]-med[:, j])/1e6
            close(np.median(diff), d["median_ms"])
            close(np.quantile(np.median(diff[draws], axis=1), [.025, .975]), d["ci_ms"])
    assert all(group == ids[0] for group in ids)
    for seed, audit in data["cross_session"].items():
        assert audit["rotated_blocks"] == 32
        ratio = np.median(np.roll(timings[seed+"B"], -1, axis=0), axis=1) / np.median(timings[seed+"A"], axis=1)
        for k, name in enumerate(METHODS):
            row = audit["comparisons"][name]
            assert row["sites"] == row["stamps"] == row["counts"] == 0
            close(np.median(ratio[:, k]), row["median_rotated_ratio"])
    assert data["all_sessions_pass"] == {m: all(v) for m, v in decisions.items()}
    for tag, run in runs.items():
        assert len(run["profiles"]) == 4 and run["preflight"] == (tag == "pre")
        obs = telemetry[tag]
        assert obs["launcher_status"] == 0 and not obs["failures"]
        assert [tr["spans"] for tr in obs["trace"]] == [5]*4
        log = obs["telemetry"]
        ts = [r[0] for r in log["series"]]
        assert len(ts) == log["samples"] and ts == sorted(ts)
    print("Recomputed 16,384 ordinary timings, 1,024 fenced calls and four sessions")
    print("All-session speed decision", data["all_sessions_pass"])


if __name__ == "__main__":
    manifest()
    coverage()
    timing()
