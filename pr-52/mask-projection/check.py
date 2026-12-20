"""Run with Python 3.11+ and NumPy 2.x from an intact PR #52 aggregate download."""

from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import re
import numpy as np

if not __debug__:
    raise RuntimeError("Run the public audit without -O")

P = Path(__file__).resolve().parent
ARMS = ("soft_rank72", "soft_full64", "soft_skip64", "soft_native72", "matched64", "matched72", "grid64", "grid72")
PANELS = ("mask", "project", "both")
SESSIONS = ("42A", "42B", "43B", "43A")


def read(name, n):
    with (P / (name + ".csv")).open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == n, name
    return rows


def close(a, b):
    np.testing.assert_allclose(np.asarray(a, float), b, rtol=1e-10, atol=1e-10)


def files():
    found = set()
    for entry in (P / "SHA256SUMS").read_text().splitlines():
        sha, name = entry.split("  ")
        assert re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]+", name) and name not in found
        path = P / name
        assert not path.is_symlink() and path.is_file()
        assert hashlib.sha256(path.read_bytes()).hexdigest() == sha, name
        found.add(name)
    assets = {"study.json", "check.py", "render.py", "README.md", "softwhere-pr52.pdf"}
    tables = ("activity telemetry captures profiles quality latency screen runs blocks "
              "paired interaction robustness carryover").split()
    assert assets | {name + ".csv" for name in tables} == {f for f in found if not f.endswith(".png")}
    assert len(found) == 68
    return found


def verify_timings():
    draws = np.random.Generator(np.random.PCG64(42)).integers(32, size=(20_000, 32))
    intervals = lambda x: np.quantile(x, [.025, .975])
    key = lambda r: (r["session"], r["panel"], r["variant"], r["method"])
    pct, median = {}, {}
    for row in read("latency", 192):
        k = key(row)
        p = [float(row[f"p{i}_ms"]) for i in (50, 90, 95)]
        assert int(row["n"]) == 1024 and 0 < p[0] <= p[1] <= p[2] and k not in pct
        pct[k] = p[0]
        median[k] = np.zeros(32)
    positions = {}
    for row in read("blocks", 6144):
        tag, panel, v, m = k = key(row)
        slot = int(row["slot"])
        assert 0 <= slot < 32 and int(row["rank"]) == slot % 4 and int(row["n"]) == 32
        pos = int(row["panel_position"])
        assert pos in range(3) and positions.setdefault((tag, slot, panel), pos) == pos and median[k][slot] == 0
        median[k][slot] = float(row["median_ns"])
    assert min(v.min() for v in median.values()) > 0

    assert len(positions) == 4 * 32 * 3
    for session in SESSIONS:
        order = Counter()
        for slot in range(32):
            sequence = tuple(positions[session, slot, panel] for panel in PANELS)
            assert sorted(sequence) == [0,1,2]
            order[sequence] += 1
            if session.endswith("A"):
                assert sequence == tuple(positions[session[:2]+"B", (slot+1) % 32, p] for p in PANELS)
        assert sorted(order.values()) == [5,5,5,5,6,6]
    carry = {}
    for r in read("carryover", 9216):
        k = r["session"], r["panel"], r["candidate"], r["reference"]
        spans = carry.setdefault(k, np.zeros((32,2)))
        slot = int(r["slot"])
        assert int(r["n"]) == 28 and slot in range(32) and not spans[slot].any()
        spans[slot] = float(r["candidate_ns"]), float(r["reference_ns"])
    assert len(carry) == 288 and min(q.min() for q in carry.values()) > 0
    robust = {(r["session"], r["panel"], r["method"]): r for r in read("robustness", 96)}
    got, support, diffs, boots = set(), {}, {}, {}
    for r in read("paired", 288):
        s, p, a, b = r["session"], r["panel"], r["candidate"], r["reference"]
        assert s in SESSIONS and p in PANELS and (s,p,a,b) not in got
        got.add((s,p,a,b))
        assert r["kind"] in ("primary", "equal_implementation")
        direct = r["kind"] == "primary"
        assert (a == b and a in ARMS) if direct else (a in ARMS[:4] and b in ARMS[4:])
        ka = s, p, p, a
        kb = s, p, "base" if direct else p, b
        am, bm = median[ka], median[kb]
        ratio, delta = am / bm, (am - bm) / 1.e6
        close(r["pooled_ratio"], pct[ka] / pct[kb])
        close(r["median_block_ratio"], np.median(ratio))
        close(r["median_delta_ms"], np.median(delta))
        close([r["ratio_lo"], r["ratio_hi"]], intervals(np.median(ratio[draws], axis=1)))
        boot = np.median(delta[draws], axis=1)
        close([r["delta_lo_ms"], r["delta_hi_ms"]], intervals(boot))
        wins = int((am < bm).sum())
        screen = wins >= 25 and 20 * round(pct[ka] * 2e6) <= 19 * round(pct[kb] * 2e6)
        assert wins == int(r["wins"]) and int(r["screen"]) == int(screen)
        a2, b2 = round(pct[ka]*2e6), round(pct[kb]*2e6)
        need = max(0, (20*a2-19*b2+39)//40, int(np.sort(2*(am-bm))[24])//2+1)
        close(r["extra_needed_ms"], need/1.e6)
        assert (need == 0) == screen
        q, z = carry.pop((s,p,a,b)).T
        assert int(r["restricted_n"]) == 896 and int(r["restricted_wins"]) == (q < z).sum()
        assert float(r["restricted_ratio"]) > 0
        close(r["restricted_median_block_ratio"], np.median(q/z))
        close(r["restricted_delta_ms"], np.median(q-z)/1.e6)
        close([r["restricted_lo"], r["restricted_hi"]], intervals(np.median((q/z)[draws], axis=1)))
        close([r["restricted_delta_lo_ms"], r["restricted_delta_hi_ms"]],
              intervals(np.median((q-z)[draws], axis=1)/1.e6))
        if direct:
            support[p,a] = support.get((p,a),0) + int(screen)
            boots[s,p,a], diffs[s,p,a] = boot, np.median(delta)
            gap = (19 * bm - 20 * am) / 20e6
            z = robust[s,p,a]
            assert int(z["blocks_at_5pct"]) == (gap >= 0).sum()
            close(z["median_margin_ms"], np.median(gap))
            close([z["lo_ms"], z["hi_ms"]], intervals(np.median(gap[draws], axis=1)))
            for chip in range(4):
                close(z[f"omit_rank_{chip}"], np.median(ratio[np.arange(32) % 4 != chip]))
    assert len(got) == 288 and len(boots) == 96 and not carry
    interactions = {(s, m) for s in SESSIONS for m in ARMS}
    for r in read("interaction", 32):
        s, m = r["session"], r["method"]
        interactions.remove((s, m))
        extra = lambda x: x[s,"mask",m] + x[s,"project",m] - x[s,"both",m]
        close(r["extra_savings_ms"], extra(diffs))
        close([r["lo_ms"], r["hi_ms"]], intervals(extra(boots)))
    assert not interactions
    for r in read("screen", 24):
        n = support.pop((r["panel"], r["method"]))
        assert n == int(r["passed_sessions"]) and int(n == 4) == int(r["qualified"])
    assert not support
    print("Verified 96 primary and 192 fair comparisons, 32 interactions and 24 four-session decisions")


def baseline_diagnostics():
    """Descriptive A/A of fresh baseline copies for the same block, rank and policy."""
    blocks = read("blocks", 6144)
    aa = {}
    for tag in SESSIONS:
        sel = [x for x in blocks if x["session"] == tag]
        rows = {(int(x["slot"]),x["method"],x["panel"],x["variant"]):x for x in sel}
        assert len(rows) == 1536
        val = lambda r: float(r["median_ns"])/1e6
        pooled, spread, pairs, change, first, last = [], [], [], [], [], []
        for slot in range(32):
            by_policy = []
            for method in ARMS:
                base = [rows[slot,method,p,"base"] for p in PANELS]
                assert len({r["rank"] for r in base}) == 1
                assert sorted(int(r["panel_position"]) for r in base) == [0, 1, 2]
                by_position = sorted(base,key=lambda r:int(r["panel_position"]))
                v = list(map(val,base))
                spread.append(max(v)-min(v))
                pairs.extend(abs(v[i]-v[j]) for i,j in [(0,1),(0,2),(1,2)])
                by_policy.append(np.median(v))
                change.append(abs(val(rows[slot,method,"project","project"])-v[1]))
                first.append(val(by_position[1])-val(by_position[0]))
                last.append(val(by_position[2])-val(by_position[0]))
            pooled.append(np.median(by_policy))
        aa[tag] = dict(median_base_range_ms=float(np.median(spread)),
                       median_abs_baseline_pair_ms=float(np.median(pairs)),
                       median_abs_proj_delta_ms=float(np.median(change)),
                       median_second_minus_first_ms=float(np.median(first)),
                       median_third_minus_first_ms=float(np.median(last)),
                       quartiles_ms=[float(np.median(pooled[i:i+8])) for i in range(0,32,8)])
    return aa

def verify_audits(study):
    runs = read("runs", 22)
    assert [r["seed"] + r["role"] for r in runs[2:6]] == list(SESSIONS)
    assert len({r["commit"] for r in runs}) == len({r["lock_sha256"] for r in runs}) == 1
    assert len({r["wandb_url"] for r in runs}) == len({r["receipt_sha256"] for r in runs}) == 22
    quality = read("quality", 16)
    assert len({(r["seed"], r["method"]) for r in quality}) == 16
    for r in quality:
        assert (int(r["images"]), int(r["crowded_images"]), int(r["components"])) == (2019, 810, 8489)
        close(r["recall_pct"], int(r["hits"]) * 100 / 8489)
        assert 0 <= float(r["miou_pct"]) <= 100
    assert study["baseline_repeats"] == baseline_diagnostics()
    captures, profiles = read("captures", 64), read("profiles", 64)
    key = lambda r: (r["seed"],r["role"],r["rank"],r["variant"],r["method"],r["xplane_sha256"])
    assert len(set(map(key,captures))) == 64 and set(map(key,captures)) == set(map(key,profiles))
    for seed in ("42","43"):
        assert {(r["role"], r["rank"]) for r in captures if r["seed"] == seed} == {
            (f"P{i}",str(rank)) for i in range(8) for rank in range(4)}
    assert {r["xplane_sha256"] for r in captures} == {r["xplane_sha256"] for r in profiles}
    for r in profiles:
        assert int(r["fw_argmax_n"]) >= 5 and int(r["fw_bilinear_n"]) >= 5
        for key in ["f32","pred"]:
            n = int(r[f"resize_{key}_count"])
            size = int(r[f"resize_{key}_max_bytes"])
            assert 0 <= n <= int(r["allocation_snapshots"]) and size >= 0
            assert (n == 0) == (size == 0)
        by_type = sum(float(r[f"fw_{name}_us"]) for name in study["framework_groups"])
        assert 0 < by_type <= float(r["fw_total_us"])+1.e-6
    for r in captures:
        assert int(r["active"]) == 5 and 0 < int(r["min_step_events"]) <= int(r["tpu_events"]) < int(r["events"])
        duration = 1000*float(r["profiled_p50_ms"])
        pack, projection, suffix = [float(r[k]) for k in ("host_pack_us","host_projection_us","host_mask_tail_us")]
        assert 0 <= pack < projection < duration and 0 < suffix < duration
        assert 0 <= float(r["host_pack_active_us"]) <= pack + .1
        assert float(r["host_projection_ops"]) > 0 and (pack > 0) == (r["variant"] in ("project","both"))
    for m in ARMS:
        owners = []
        for seed in ("42","43"):
            c = [r for r in captures if r["seed"] == seed and r["method"] == m]
            assert sorted(r["variant"] for r in c) == sorted(("base", *PANELS))
            ranks = set(int(r["rank"]) for r in c)
            assert len(ranks) == 1
            owners.append(ranks.pop())
        assert len(set(owners)) == 2
    print("Verified quality denominators and capture accounting for all 64 isolated profiles")


def packing_trigger():
    source = read("captures", 64)
    data = read("profiles", 64)
    key = lambda r: (r["seed"], r["method"], r["variant"])
    caps, fw = [{key(r): r for r in t} for t in (source, data)]

    def specific(a, b):
        for op, suffix in [("index_select", "select"), ("constant_pad_nd", "pad")]:
            f = f"marker_{op}"
            h = f"host_{suffix}_n"
            if (float(caps[a][h]) == 1 and float(caps[b][h]) == 0
                    and float(fw[a][f+"_n"]) >= 5 and float(fw[a][f+"_us"]) > 0
                    and float(fw[b][f+"_n"]) == float(fw[b][f+"_us"]) == 0):
                return True
        return False

    passed = []
    for width in ("64", "72"):
        pack, extra, supported = [], [], []
        for (s, m, v), r in caps.items():
            if not m.endswith(width) or v not in ("project", "both"):
                continue
            b = s, m, ("base" if v == "project" else "mask")
            assert caps[b]["rank"] == r["rank"]
            pack.append(float(r["host_pack_active_us"]))
            extra.append(float(r["host_projection_ops"]) - float(caps[b]["host_projection_ops"]))
            supported.append(specific((s, m, v), b))
        assert len(pack) == 16
        print("K"+width, "median packing ATen time (us)", np.median(pack),
              "extra outer calls", np.median(extra), "matched markers", sum(supported), "/16")
        passed.append(np.median(pack) >= 100 and np.median(extra) > 0 and all(supported))
    print("Exploratory probe justified", all(passed))


def verify_projections(study):
    extra = study["raw_supplement"]
    assert [row["seed"] for row in extra] == [42, 43]
    assert len({row["commit"] for row in extra}) == 1 and extra[0]["commit"] != study["commit"]
    assert len({row["run"] for row in extra}) == 2
    for job in extra:
        assert job["history_rows"] > 0
        metrics = job["metrics"]
        totals = job["rank_totals"]
        assert len(totals) == 4
        n = tokens = scalars = 0
        for rank, rows in enumerate(totals):
            assert [d[0] for d in rows] == list(ARMS)
            for name, images, k, size, changed, patches, errors, max_abs in rows:
                assert images == (504 if rank == 3 else 505)
                assert k == images * int(name[-2:]) and size == k * 768
                assert 0 <= changed <= images and changed <= patches <= k
                assert patches <= errors <= patches * 768 and np.isfinite(max_abs) and max_abs >= 0
                n, tokens, scalars = n + images, tokens + k, scalars + size
        assert n == metrics["raw/comparisons"] == 16_152
        assert tokens == 1_098_336 and scalars == metrics["raw/scalars"] == 843_522_048
        for col, arm in enumerate(ARMS):
            for idx, stat in enumerate(["image_changes","patch_changes","scalar_changes","max_abs"], 4):
                reducer = max if idx == 7 else sum
                assert metrics[arm + "/" + stat] == reducer(q[col][idx] for q in totals)
    assert [v["seed"] for v in study["stages"]] == [42,43]
    for job in study["stages"]:
        assert job["inputs"] == 28 and job["checked"] == 896 and job["commit"] == extra[0]["commit"]
        costs = job["median_us"]
        assert len(costs) == 32
        for arm in ("base",*PANELS):
            for m in ARMS:
                expected = set("prepare upload selector embed vit readout interpolate guard resize argmax return mask_total projection_total".split())
                if not m.startswith("grid"):
                    expected.update(("scores", "nms", "site_upload", "neighbors"))
                if m in ARMS[:3]:
                    expected.add("layout")
                if arm in ("project", "both"):
                    expected.update(("gather", "pack"))
                times = costs[arm+"__"+m]
                quartiles = job["quartiles_us"][arm+"__"+m]
                assert expected == set(quartiles)
                assert all(0 < lo <= times[k] <= hi for k, (lo, hi) in quartiles.items())
                assert expected == set(times) and all(np.isfinite(x) and x>0 for x in times.values())
    print("Verified stage coverage for both seeds and all 32 paths")
    print("Verified raw projection accounting across 32,304 image and layout pairs")


if __name__ == "__main__":
    inventory = files()
    m = json.loads((P / "study.json").read_bytes())
    assert len([n for n in inventory if n.endswith(".png")]) == m["figures"]
    verify_timings()
    verify_audits(m)
    verify_projections(m)
    packing_trigger()
    print(f"Checked {len(inventory)} published files. Verifying raw requests or model outputs needs private inputs.")
