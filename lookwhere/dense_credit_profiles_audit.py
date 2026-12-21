"""Rebuild a complete K72 study's profile plots on CPU from sealed jobs and offline readbacks.

From the analysis checkout with the same personal/ binding as dense_credit_report:
python -m lookwhere.dense_credit_profiles_audit ../checks ../audited

No W&B client is used. The monitor digest binds the local file at audit time,
independently of the original run artifacts. PNGs use the current renderer.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from .dense_credit_profile import profile_figures
from .dense_credit_protocol import protocol, select_study
from .dense_tile_contract import TILE
from .dense_credit_public import PINS
from .dense_credit_readback import _file, _local, _sha


MEASURED = PINS["pr54"]
ARMS = ("smoke", "targets", "control", "exchange", "replay", "exchange1", "replay1")
CELLS = tuple((seed, arm) for seed in (42, 43) for arm in ARMS)


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _digest(value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def _remember(seen, key, value):
    pool = seen.setdefault(key, set())
    _require(value not in pool, "Repeated " + key)
    pool.add(value)


def _prepare(checks, seed, arm, seen, *, live=False, weight=False, retention=False, tile=False):
    tag = f"{arm}{seed}"
    series = TILE.series if tile else protocol(live, weight, retention).series
    root = Path("personal") / f"{series}-{tag}" / f"credit-{seed}"
    role = arm if arm in ("smoke", "targets") else ("score" if tile else "train")
    identity = dict(seed=seed, arm=arm, role=role)
    steps = (7 if arm == "smoke" else 1) if tile else (10 if arm == "smoke" else 568)
    _require(root.with_suffix(".status").is_file() and (root.parent / "confirmed.sha256").is_file(),
             "Missing launcher confirmation")
    done, _, sources = _local(root)
    cfg = done["config"]
    _require(cfg["commit"] == PINS[series] and cfg.get("study", "pr54") == series
              and all(cfg[k] == v for k, v in identity.items())
             and cfg["steps"] == steps, "Wrong measured job")
    _remember(seen, "run", done["run_id"])
    capture = _file(checks, checks / tag / "capture.json").read_bytes()
    readback = _file(checks, checks / tag / "readback.json").read_bytes()
    reference, audit = json.loads(capture), json.loads(readback)
    complete = _sha(root / "complete.json")
    _require(all(audit[k] == cfg[k] for k in (*identity, "commit"))
             and audit["run_id"] == done["run_id"] and audit["url"] == done["url"]
             and audit["complete_sha256"] == complete
             and audit["profiles_sha256"] == done["profiles_sha256"], "Wrong readback receipt")
    _require(set(audit["artifacts"]) == set(sources), "Wrong artifact set")
    for kind, name in zip((f"{series}-evidence", "xprof-profile"), done["artifacts"], strict=True):
        artifact = audit["artifacts"][kind]
        collection, _, version = artifact["name"].partition(":")
        base = done["url"].rsplit("/runs/", 1)[0]
        _require(collection == name and re.fullmatch(r"v[0-9]+", version)
                 and artifact["url"] == f"{base}/artifacts/{kind}/{name}/{version}"
                 and artifact["sha256"] == {k: _sha(p) for k, p in sources[kind].items()},
                 "Wrong artifact identity or contents")
        _remember(seen, "artifact", artifact["url"])
    monitor = _sha(_file(root, root / "monitor.jsonl"))
    _remember(seen, "monitor", monitor)
    index = dict(**identity, complete_sha256=complete, monitor_sha256=monitor,
                 readback_sha256=hashlib.sha256(readback).hexdigest(),
                 capture_sha256=hashlib.sha256(capture).hexdigest(),
                 profiles_sha256=_sha(root / "profiles.json"))
    return dict(**identity, root=root), reference, index


def _verify(row, reference, index, report, plots, seen):
    from PIL import Image

    root = row["root"]
    _require(_sha(_file(root, root / "monitor.jsonl")) == index["monitor_sha256"]
             and _sha(root / "profiles.json") == index["profiles_sha256"]
             and _sha(root / "complete.json") == index["complete_sha256"], "Changed audit inputs")
    tag = f"{row['arm']}{row['seed']}"
    _require(all(report[k] == row[k] for k in ("seed", "role", "arm"))
             and len(report["ranks"]) == 4 and report["monitor"], f"Missing capture evidence for {tag}")
    for field in ("ranks", "monitor"):
        _require(_digest(report[field]) == _digest(reference.get(field)),
                 f"Changed {field} in exact replay for {tag}")
    _require(_digest(report) == _digest(reference), f"Changed capture summary for {tag}")
    proof = json.loads((root / "profiles.json").read_bytes())
    ranks = []
    for i, (rank, receipt) in enumerate(zip(report["ranks"], proof, strict=True)):
        _require(rank["rank"] == i and rank["active"] == 5
                 and all(rank[k] == receipt[k] for k in ("xplane_sha256", "trace_sha256")),
                 "Wrong rank in replay")
        for key in ("xplane_sha256", "trace_sha256"):
            _remember(seen, "capture bytes", rank[key])
        ranks.append(dict(rank=i, xplane_sha256=rank["xplane_sha256"], trace_sha256=rank["trace_sha256"]))
    stem = f"credit-{row['seed']}-{row['role']}-{row['arm']}"
    names = [stem + "-xprof.png", stem + "-monitor.png"]
    _require(report["figures"] == names, "Unexpected figure filenames")
    figures = {}
    for name in names:
        path = _file(plots, plots / name)
        with Image.open(path, formats=["PNG"]) as image:
            image.verify()
        figures[name] = _sha(path)
        _remember(seen, "figure", figures[name])
    return dict(**index, ranks=ranks, ranks_sha256=_digest(report["ranks"]),
                monitor_metrics_sha256=_digest(report["monitor"]), figures=figures)


def audit(checks: Path, output: Path, *, live=False, weight=False, retention=False, tile=False):
    """Seal a fresh directory only after every cell, metric and file matches."""
    checks, output = Path(checks), Path(output)
    _require(not output.exists() and not output.is_symlink(), "Choose a fresh audit directory")
    seen = {}
    _require(not tile or not (live or weight or retention), "Choose one study")
    study = TILE if tile else protocol(live, weight, retention)
    if live or weight or retention or tile:
        jobs = [_prepare(checks, seed, arm, seen, live=live, weight=weight, retention=retention, tile=tile)
                for seed in (42, 43) for arm in study.cells]
    else:
        jobs = [_prepare(checks, seed, arm, seen) for seed, arm in CELLS]
    with TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "audit"
        stage.mkdir(mode=0o700)
        plots = stage / "plots"
        plots.mkdir(mode=0o700)
        reports = profile_figures([row for row, _, _ in jobs], plots)
        records = [_verify(*job, report, plots, seen) for job, report in zip(jobs, reports, strict=True)]
        names = {name for record in records for name in record["figures"]}
        _require(len(records) == len(jobs) and len(names) == 2 * len(jobs)
                 and {p.name for p in plots.iterdir()} == names,
                 "Incomplete or unexpected plot inventory")
        result = dict(measured_commit=PINS[study.series], runs=records, plots=len(names),
                      monitor_source="local monitor.jsonl at audit time")
        with (stage / "audit.json").open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
        _require(not output.exists() and not output.is_symlink(), "Audit directory appeared")
        stage.rename(output)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checks", type=Path)
    parser.add_argument("output", type=Path)
    select_study(parser)
    parser.add_argument("--tile-study", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    result = audit(args.checks, args.output, live=args.live_study, weight=args.weight_study,
                   retention=args.retention_study, tile=args.tile_study)
    jobs = len(result["runs"])
    print(f"Verified {jobs} jobs, {4 * jobs} rank captures and {result['plots']} profile plots.")


if __name__ == "__main__":
    main()
