"""Additional checks for the PR #52 exploratory packing trigger, using public aggregates."""

import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
from statistics import median

from .dense_mask_xprof import targets


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def check_evidence(study, profiles, captures, runs):
    audits = study["raw_supplement"]
    require([a["seed"] for a in audits] == [42, 43], "Incomplete raw audit")
    for audit in audits:
        m = audit["metrics"]
        require(m["raw/changed_images"] == 0 and m["raw/scalars"] == 843_522_048
                and sum(t[3] for rank in audit["rank_totals"] for t in rank) == m["raw/scalars"]
                and all(not any(t[4:]) for rank in audit["rank_totals"] for t in rank),
                "Raw projection mismatch")

    planes = Counter()
    require(len({r["xplane_sha256"] for r in profiles}) == 64, "Duplicate or missing XPlane")
    for row in profiles:
        require(int(row["xplane_bytes"]) > 0, "Empty XPlane")
        planes[row["xprof_artifact"]] += int(row["xplane_bytes"])
    claimed = [job["artifact"] for job in study["measurements"] if job.get("artifact")]
    require(len(claimed) == len(planes) == 16 and all(a["files"] == 4 for a in claimed)
            and set(Counter(r["xprof_artifact"] for r in profiles).values()) == {4}
            and planes == {a["url"]: a["bytes"] for a in claimed}, "Incorrect XPlane totals")

    def index(data):
        by_key = {(r["seed"], r["method"], r["variant"]): r for r in data}
        require(len(by_key) == len(data) == 64, "Duplicate or missing capture")
        return by_key

    host, device = index(captures), index(profiles)
    require(host.keys() == device.keys()
            and all(host[k]["xplane_sha256"] == device[k]["xplane_sha256"]
                    and host[k]["rank"] == device[k]["rank"] for k in host), "Unpaired captures")
    jobs = {(str(j["seed"]), j["role"]): j for j in study["measurements"] if j.get("artifact")}
    group_ids = {(str(s), f"P{i}") for s in (42, 43) for i in range(8)}
    listed = [r for r in runs if r["role"].startswith("P")]
    require(set(jobs) == group_ids and len(listed) == len({j["run"] for j in jobs.values()}) == 16
            and {(r["seed"], r["role"], r["wandb_url"]) for r in listed}
            == {(s, role, job["run"]) for (s, role), job in jobs.items()}, "Missing or misassigned run")
    for (s, role), job in jobs.items():
        run = job["run"]
        project, run_id = run.rsplit("/runs/", 1)
        url = job["artifact"]["url"]
        require(run_id and url == f"{project}/artifacts/xprof-profile/xprof-{run_id}/v0",
                "Wrong artifact owner")
        for rank, label in enumerate(targets(int(s), role)):
            variant, method = label.split("__")
            k = (s, method, variant)
            require(k in device and host[k]["role"] == device[k]["role"] == role
                    and device[k]["rank"] == str(rank)
                    and device[k]["wandb_url"] == run and device[k]["xprof_artifact"] == url,
                    "Incorrect profile assignment")
    summary = {}
    for k in ("64", "72"):
        times, calls = [], []
        for a, row in host.items():
            seed, method, version = a
            if version not in ("project", "both") or not method.endswith(k):
                continue
            b = seed, method, "base" if version == "project" else "mask"
            require(b in host and row["rank"] == host[b]["rank"], "Changed TPU")
            require(any(float(row[f"host_{h}_n"]) == 1 and float(host[b][f"host_{h}_n"]) == 0
                        and float(device[a][f"marker_{op}_n"]) >= 5
                        and float(device[a][f"marker_{op}_us"]) > 0
                        and float(device[b][f"marker_{op}_n"]) == float(device[b][f"marker_{op}_us"]) == 0
                        for op, h in (("index_select", "select"), ("constant_pad_nd", "pad"))),
                    "Ambiguous packing marker")
            times.append(float(row["host_pack_active_us"]))
            calls.append(float(row["host_projection_ops"]) - float(host[b]["host_projection_ops"]))
        require(len(times) == 16 and all(math.isfinite(v) for v in times + calls)
                and median(times) >= 100 and median(calls) > 0,
                "Insufficient packing evidence")
        summary[k] = (median(times), median(calls))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path)
    root = parser.parse_args().release
    manifest = json.loads((root / "study.json").read_bytes())

    def read(name):
        with (root / name).open(newline="") as f:
            return list(csv.DictReader(f))

    print(check_evidence(manifest, read("profiles.csv"), read("captures.csv"), read("runs.csv")))
