"""Audit only synthetic measurements and unit tests. No private replay input."""

import csv
import hashlib
import json
import math
import sys
import xml.etree.ElementTree as ET
from itertools import permutations, product
from pathlib import Path
from statistics import median


def guard(ok):
    if not ok:
        raise ValueError("Incomplete or inconsistent synthetic evidence")


def fingerprint(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    guard(p.is_file() and not p.is_symlink())
    return json.loads(p.read_bytes())


def main():
    f = Path("projection-probe.json")
    q = read(f)
    guard(
        (q["backend"], q["precision"], q["layers"], q["patches"])
        == ("cpu", "FP32", 1, 72)
    )
    guard(
        [q["hidden"], q["heads"], q["dim_head"]] == [2048, 8, 64]
        and [q["warmup"], q["repeated"]] == [5, 30]
    )
    guard(
        all(
            q[key] is False
            for key in ("training", "tpu_measurement", "model_predictions")
        )
    )
    tests = ET.parse("shadow.xml").findall(".//testcase")
    guard(
        tests
        and all(
            not any(t.find(k) is not None for k in ("error", "failure", "skipped"))
            for t in tests
        )
    )
    cases = {}
    for t in tests:
        module = t.attrib["classname"].split(".")[-1]
        guard(
            module
            in (
                "test_both",
                "test_deferred",
                "test_scope_replay",
                "test_visual_projection",
            )
        )
        cases[module] = cases.get(module, 0) + 1
    guard(
        cases
        == {
            "test_both": 8,
            "test_deferred": 23,
            "test_scope_replay": 8,
            "test_visual_projection": 16,
        }
    )
    t = read(Path("token-check.json"))
    guard(
        t["synthetic_boxes"] == t["distinct_text"] == t["distinct_sequences"] == 64
        and t["round_trip"] is True
        and t["minimum_tokens"] == t["maximum_tokens"] == 17
    )
    table = []
    for group in q["timings"]:
        length = group["steps"]
        guard(
            group["all_steps_bitwise_equal"] is True
            and group["baseline_projections"] == length
            and group["scoped_projections"] == 1
        )
        times = group["measured"]
        guard(len(times) == q["repeated"])
        orders = ["".join(order) for order in permutations("ABC")]
        guard(
            all(
                w["order"] == orders[i % 6]
                and set(w["ns"]) == set("ABC")
                and all(type(x) is int and x > 0 for x in w["ns"].values())
                for i, w in enumerate(times)
            )
        )
        ratios = [w["ns"]["A"] / w["ns"]["B"] for w in times]
        control = [w["ns"]["C"] / w["ns"]["B"] for w in times]
        ms = {mode: median(w["ns"][mode] for w in times) / 1e6 for mode in "ABC"}
        wins = sum(r > 1 for r in ratios)
        guard(
            ms == group["median_ms"]
            and median(ratios) == group["median_paired_a_over_b"]
            and median(control) == group["median_paired_c_over_b"]
            and wins == group["wins"]
        )
        table.append(
            dict(
                seed=group["seed"],
                prompt=group["prompt"],
                steps=length,
                native_ms=ms["A"],
                reused_ms=ms["B"],
                reset_ms=ms["C"],
                paired_ratio=median(ratios),
                reset_ratio=median(control),
                faster_windows=wins,
                windows=len(times),
            )
        )
    guard(
        len(table) == 24
        and len({tuple(r[k] for k in ("seed", "prompt", "steps")) for r in table}) == 24
        and {tuple(r[k] for k in ("seed", "prompt", "steps")) for r in table}
        == set(product((42, 43), (32, 64, 128), (1, 8, 16, 24)))
    )
    groups = []
    for steps in (1, 8, 16, 24):
        points = [r for r in table if r["steps"] == steps]
        ratios = [r["paired_ratio"] for r in points]
        groups.append(
            dict(
                steps=steps,
                lo=min(ratios),
                mid=median(ratios),
                hi=max(ratios),
                wins=sum(r["faster_windows"] for r in points),
                total=sum(r["windows"] for r in points),
            )
        )
    guard(
        all(
            math.isfinite(x) and x > 0
            for r in table
            for k, x in r.items()
            if k != "faster_windows"
        )
    )
    public = Path(sys.argv[1])
    public.mkdir(mode=0o700, exist_ok=False)
    with (public / "summary.csv").open("x") as stream:
        out = csv.DictWriter(stream, fieldnames=list(table[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(table)
    summary = dict(
        schema="cpu-single-layer-engineering-v1",
        source=fingerprint(f),
        conditions=13,
        correctness_tests=cases,
        tests_passed=len(tests),
        tokenizer=t,
        paired_windows=len(table) * q["repeated"],
        groups=groups,
        checkpoint_used=False,
        study_data_used=False,
        accelerator_measured=False,
        production_change=False,
        training=False,
        torch=q["torch"],
    )
    with (public / "summary.json").open("x") as stream:
        json.dump(summary, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    (public / "projection-probe.json").write_bytes(f.read_bytes())
    print(
        json.dumps(
            dict(
                groups=groups,
                tests=len(tests),
                files={p.name: fingerprint(p) for p in public.iterdir()},
            )
        )
    )


if __name__ == "__main__":
    main()
