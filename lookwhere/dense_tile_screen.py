"""Compute the mathematical local-placement ceiling. Never emit label-informed sites."""
import argparse
import fcntl
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess

import numpy as np

from .dense_audit import write_json
from .dense_credit_public import PINS
from .dense_credit_reference import component_grid, references
from .dense_credit_report import _common
from .dense_overlap import load_overlap
from .dense_retention_stats import decision


def previous(path, expected_sha256):
    """The caller pins the independently verified PR57 public study archive."""
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected_sha256:
        raise ValueError("Wrong predecessor receipt")
    r = json.loads(gzip.decompress(data))
    if (r["commit"] != PINS["pr57"] or set(r["study"]) != {"42", "43"}
            or r["bootstrap_seed"] != 42 or r["draws"] != 20_000):
        raise ValueError("Incompatible retention study")
    gate = decision({int(s): v["contrasts"] for s, v in r["study"].items()})
    if (gate["pass"] is not False
            or json.dumps(gate, sort_keys=True) != json.dumps(r["gate"], sort_keys=True)):
        raise ValueError("Conditional geometry test is inactive")


def certificate(fields, reference):
    """Cross-check every stationary hit and target, keeping private sites out of the report."""
    if not (np.array_equal(fields["targets"], reference["grid"]["targets"])
            and np.array_equal(fields["center_hits"], reference["grid"]["hits"])):
        raise ValueError("Stationary reference did not reproduce")
    for low, high in (("center_hits", "maximum"), ("maximum", "reachable"), ("reachable", "targets")):
        if (fields[low] > fields[high]).any():
            raise ValueError("Impossible coverage envelope")
    return np.column_stack([fields[k] for k in ("targets", "center_hits", "reachable", "maximum")])


def measure(base):
    from .dense_tile_capacity import capacity
    from .dense_tile_stats import geometry

    groups = load_overlap(base / "ade-neighbors", audit=base / "ade-audit")
    canonical, results = None, {}
    for seed in (42, 43):
        _, keys, scenes, _ = _common(base, groups, seed)
        reference = references(base, keys, scenes, seed)
        labels = component_grid(base, keys, scenes, seed)
        fields = capacity(labels)
        table = np.column_stack([certificate(fields, reference), reference["lookwhere"]["hits"]])
        aligned = {key: (scene, *row.tolist()) for key, scene, row in zip(keys, scenes, table, strict=True)}
        if canonical is not None and canonical != aligned:
            raise ValueError("Seed orders describe different geometry")
        canonical = aligned
        results[str(seed)] = geometry(fields, reference["lookwhere"]["hits"], scenes, draws=20_000)
    return dict(by_seed=results, **{"pass": all(x["pass"] for x in results.values())})


def require_screen(data, commit):
    if (data["commit"] != commit or data["draws"] != 20_000 or data["bootstrap_seed"] != 42
            or not re.fullmatch(r"[0-9a-f]{64}", data["predecessor_sha256"])
            or data["geometry"]["pass"] is not True or set(data["geometry"]["by_seed"]) != {"42", "43"}):
        raise ValueError("No authenticated tile screen")
    for item in data["geometry"]["by_seed"].values():
        if item["pass"] is not True or not item["low"] > 0 or not item["delta"] >= .5:
            raise ValueError("Insufficient geometric headroom")


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("prior", type=Path)
    p.add_argument("sha256")
    args = p.parse_args()
    base = Path("personal")
    path = base / "tile-screen.json"
    with (base / "tpu-study.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if path.is_symlink() or path.exists() or subprocess.check_output(["git", "status", "--porcelain"]):
            raise ValueError("Require clean revision and fresh screen path")
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        previous(args.prior, args.sha256)
        record = dict(commit=commit, draws=20_000, bootstrap_seed=42,
                      predecessor_sha256=args.sha256, geometry=measure(base))
        write_json(path, record)
        print(json.dumps(record, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
