"""Rebuild aggregate results from authentic score shards and independent receipts."""
import argparse
from hashlib import sha256
from pathlib import Path
import shlex

import numpy as np
import torch

from .dense_audit import digest, write_json
from .dense_budget import grid
from .dense_credit import fingerprint
from .dense_credit_profiles_audit import _prepare
from .dense_credit_public import PINS, _hashes, _keys, verify_evidence
from .dense_credit_reference import _SCORE, _score
from .dense_credit_report import _common, _scores, require
from .dense_engine import _checksum
from .dense_overlap import load_overlap
from .dense_parity import _read
from .dense_shift_run import _probe
from .dense_tile_contract import TILE, config, order, score_row, verify_scope
from .dense_tile_eval import collect
from .dense_tile_run import REFERENCES, check_panel
from .dense_tile_screen import measure, previous, require_screen
from .dense_tile_stats import compare, decision
from .dense_tile_windows import windows


COMMIT = PINS[TILE.series]
BASE = Path("personal")


def validate(done, audit, capture, history):
    cfg = done["config"]
    verify_scope(cfg, done["metrics"], history)
    pins = {"metrics_sha256", "profiles_sha256", "history_sha256", "bindings_sha256",
            "evaluation_sha256", "windows_sha256"}
    _keys(done, pins | {"config", "artifacts", "metrics", "run_id", "url"})
    _hashes(done, pins)
    identity = {k: cfg[k] for k in ("seed", "arm", "role")}
    verify_evidence(done, audit, capture, identity, TILE, cfg["steps"])
    require(capture["monitor"] and cfg["commit"] == COMMIT, "Missing monitor or foreign revision")


def load_job(seed, arm, checks, seen):
    row, capture, _ = _prepare(checks, seed, arm, seen, tile=True)
    root = row["root"]
    expected = ["./tpu/run_tpu_dist.sh", "-m", "lookwhere.dense_tile_run",
                "--seed", str(seed), "--arm", arm, "--output", str(root)]
    require(shlex.split(root.with_suffix(".command").read_text()) == expected
            and (root.parent / "commit").read_text().strip() == COMMIT, "Changed launcher")
    done = _read(root / "complete.json")
    hist = _read(root / "history.json")
    audit = _read(checks / f"{arm}{seed}" / "readback.json")
    validate(done, audit, capture, hist)
    for name, sha in audit["media"].items():
        require(_checksum(root / "xprof" / "rank-0" / f"xprof_{name}.png") == sha, "Wrong W&B plot")
    bounds, monitor = windows(root)
    wall = int(root.with_suffix(".wall").read_text())
    require(wall > 0 and wall + 1 >= done["metrics"]["eval/wall_s"], "Inconsistent launcher time")
    record = dict(done=done, wandb=audit, xprof=capture, trial_s=wall, score_monitor=monitor,
                  packages_sha256=_checksum(root.parent / "packages.txt"))
    return root, record, hist["score"], bounds


def offsets(arms):
    """Confirm the actual 36-cell displacement for every recipient, including stationary cells."""
    center = grid(72)
    out = {}
    for name in ("soft", "teacher"):
        delta, shifted = (arms[k]["sites"] - center for k in (name, name + "_shift"))
        require(np.array_equal(np.roll(delta, 36, axis=1), shifted), "Changed recipient offset multiset")
        out[name] = dict(cells=delta.size, moved=int((delta != 0).sum()), shift_same=int((delta == shifted).sum()))
    return out


def invariant(keys, scenes, arms):
    """Check site-level agreement by recipient without publishing IDs."""
    order_ids = np.argsort(keys)
    facts = {"scenes": digest([scenes[i] for i in order_ids])}
    for name in ("grid", "matched", "teacher", "teacher_shift"):
        for k in ("sites", "targets", "hits"):
            ordered = arms[name][k][order_ids].astype("<i8")
            facts[name, k] = sha256(ordered.tobytes()).hexdigest()
    return facts


def assemble(seed, prior_cfg, checks, seen):
    groups = load_overlap(BASE / "ade-neighbors", audit=BASE / "ade-audit")
    _, keys, scenes, source = _common(BASE, groups, seed)
    receipt = source["provenance"]["shared"]["receipt"]
    probe = _probe(BASE / f"pr44-rfast{seed}" / f"pilot-{seed}", receipt, seed, torch.device("cpu"))
    pins = dict(commit=COMMIT, initial_sha256=prior_cfg["initial_sha256"], calibration_order=digest(keys),
                inputs_sha256=digest(dict(source["config"], commit=COMMIT)), probe_sha256=fingerprint(probe),
                readout_sha256=receipt["readout_sha256"], lock_sha256=_checksum(Path("uv.lock")),
                registration_sha256=_checksum(Path(f"docs/{TILE.document}.md")), reference_sha256=_SCORE[seed],
                capacity_sha256=_checksum(BASE / "tile-screen.json"))
    reference = _score(BASE / f"pr53-score{seed}" / f"budget-{seed}", keys, seed, return_panel=True)
    cells, jobs, spans, smoke_rows, arms = order(seed, "smoke"), {}, {}, {}, {}
    for arm in ("smoke", *cells):
        root, jobs[arm], history, spans[arm] = load_job(seed, arm, checks, seen)
        info = jobs[arm]["done"]
        require(info["config"] == config(seed, arm, pins), "Changed study, readout, seed, population or input")
        smoke = arm == "smoke"
        proof = {}
        for i, name in enumerate(order(seed, arm)):
            row, evidence = collect(root / name, keys, scenes, seed, name, smoke=smoke)
            if name in REFERENCES:
                check_panel(row, reference[REFERENCES[name]])
            require(evidence["head_sha256"] == pins["initial_sha256"]
                    and evidence["probe_sha256"] == pins["probe_sha256"]
                    and score_row(i, name, evidence["metrics"], history[i]["seconds"]) == history[i],
                    "Shard disagrees with the measured model or history")
            proof[name] = evidence
            if smoke:
                smoke_rows[name] = row
                continue
            require(all(np.array_equal(v[:8], smoke_rows[name][k]) for k, v in row.items()),
                    "Full score disagrees with smoke on the shared recipients")
            require(all(evidence["metrics"][k] == value for k, value in info["metrics"].items()
                        if k.endswith("_pct")), "Different evaluated quality")
            arms[name] = row
        require(digest(proof) == info["evaluation_sha256"], "Changed private score proof")
    public = dict(order=list(cells), jobs=jobs, score={k: _scores(v) for k, v in arms.items()},
                  offsets=offsets(arms), contrasts=compare(arms, scenes, draws=20_000))
    return public, spans, invariant(keys, scenes, arms)


def chronology(study, spans):
    timeline = [spans[s]["smoke"] for s in (42, 43)]
    for s in (42, 43):
        timeline.extend(spans[s][k] for k in study[s]["order"])
    require(len(timeline) == 16 and all(a[1] < b[0] for a, b in zip(timeline, timeline[1:])),
            "Out-of-order or overlapping measurement windows")


def analyze(prior, expected, checks):
    import gzip
    import json

    previous(prior, expected)
    old = json.loads(gzip.decompress(prior.read_bytes()))
    record = _read(BASE / "tile-screen.json")
    require_screen(record, COMMIT)
    require(record == dict(commit=COMMIT, draws=20_000, bootstrap_seed=42,
                           predecessor_sha256=expected, geometry=measure(BASE)),
            "Failed to reproduce geometric capacity")
    study, checksums, spans, seen = {}, {}, {}, {}
    for s in (42, 43):
        cfg = old["study"][str(s)]["jobs"]["control"]["done"]["config"]
        study[s], spans[s], checksums[s] = assemble(s, cfg, checks, seen)
    chronology(study, spans)
    require(checksums[42] == checksums[43], "Teacher or control geometry changed by recipient")
    require(len({job["packages_sha256"] for p in study.values() for job in p["jobs"].values()}) == 1,
            "Package list changed")
    gate = decision({s: p["contrasts"] for s, p in study.items()})
    return dict(record, study={str(s): v for s, v in study.items()}, gate=gate)


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("prior", type=Path)
    p.add_argument("sha256")
    p.add_argument("checks", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    if args.output.exists() or args.output.is_symlink():
        raise ValueError("Choose a fresh study output")
    record = analyze(args.prior, args.sha256, args.checks)
    write_json(args.output, record)
    print("Follow-up timing criterion", record["gate"]["pass"])


if __name__ == "__main__":
    main()
