"""Paired readout sensitivity for the K=72 training-only calibration.

The historical control hashes bind all original settings and scoring shard
digests. Never publish the private input rows or per-image policy choices.
"""

import argparse
import json
from pathlib import Path
import re

import numpy as np

from .dense_analysis import _validate
from .dense_audit import digest
from .dense_engine import create_probe, restore_progress
from .dense_overlap import load_overlap
from .dense_parity import _inputs, _read
from .dense_pilot import _membership
from .dense_protocol import ADE_GROUPS_SHA256
from .dense_stats import miou, paired_miou_interactions
from .dense_verify import _check_cell, _check_config, _distinct_runs, _fit_cursor, _receipt


_CONTROLS = {
    42: ("27iv27pm",
         "1aba9838f685733f056d34811c9b943306483b89143a850f99e5e0752d36b394",
         "da818b53f96f8ab65002416604349bb5dc6457fac9325271834b264f3806cbe3",
         "a3e2548efd130009e071158526427cc03e90db25387df15672e65e282c773182"),
    43: ("wl65c04u",
         "0203cd8b05f4d46a3660ab5bd87e5bc6934e807a37c7c863a90fea129b91445f",
         "f33af8606d5c37b89cad628789cdb16785e5684c8688c147692d8f4654d15815",
         "7ef95f73adc20940f6531daea56f57514c328a20f67659dedbab06f4cd6f3b37"),
}
_REFERENCES = ("lookwhere_nms", "lookwhere", "lookthere_fixed", "grid")


def _verify_arm(root, config, report, identity):
    _receipt(root)
    _fit_cursor(root, 0)
    probe, opt = create_probe(config["seed"], "cpu")
    cursor = restore_progress(root / "readout.pt", digest(config), probe, opt, 568)
    if (cursor != 568 or len(opt.state) != 2
            or any(float(state["step"]) != 568 for state in opt.state.values())):
        raise ValueError("Expected two complete AdamW states")
    if report != _read(root / "k72-report.json"):
        raise ValueError("K=72 report changed")
    return _check_cell(root, config, identity, 72, report)


def _match(control, trial, commit, members):
    _check_config(control)
    if not re.fullmatch("[0-9a-f]{40}", commit):
        raise ValueError("Pin the full tested commit")
    fit = {key: "dense" for key, (part, _) in members.items() if part == "fit"}
    expected = dict(control, commit=commit, eval_k=[72], train_k=37**2,
                    fit_policy="dense", projection="direct_raster",
                    assignment_counts={"dense": 18176}, assignment_sha256=digest(fit),
                    profile_fit=True, profile_policy=None)
    if len(fit) != 18176 or digest(expected) != digest(trial):
        raise ValueError("Unmatched fitting protocol or inference inputs")


def _effects(left, right, candidate, scenes, *, draws=20_000):
    ids, names, shared, sites, pixels = _validate(left, candidate)
    other, methods, dense, selected, valid = _validate(right, candidate)
    if (names != methods or "grid" not in names or not np.array_equal(ids, other)
            or not np.array_equal(pixels, valid) or not np.array_equal(sites, selected)
            or shared.shape != dense.shape or set(ids) != set(scenes)):
        raise ValueError("Mismatched IDs, policies, counts, valid pixels or ordered sites")
    order = np.argsort(ids)
    columns = [names.index(name) for name in (candidate, *_REFERENCES)]
    # Use the same image/scene multiplicities for both models, both readouts
    # and every reference. Recompute pooled mIoU, including class support.
    panel = np.stack([arm[order, j] for r in columns[1:] for arm in (shared, dense)
                      for j in (columns[0], r)], axis=1)
    intervals = {}
    for unit, groups in [("image", list(range(len(ids)))), ("scene", [scenes[k] for k in ids[order]])]:
        effects = paired_miou_interactions(panel, groups=groups, draws=draws, seed=42)
        intervals[unit] = {ref: dict(shared=row["d1"], dense=row["d2"], interaction=row["interaction"])
                           for ref, row in zip(_REFERENCES, effects, strict=True)}
    scores = {name: dict(shared=100 * miou(shared[:, j]), dense=100 * miou(dense[:, j]))
              for j, name in enumerate(names)}
    supported = all(unit["lookwhere_nms"][key]["ci_low_pp"] > 0
                    for unit in intervals.values() for key in ("dense", "interaction"))
    return dict(images=len(ids), scenes=len(set(scenes.values())), valid_pixels=int(pixels.sum()),
                policies=len(names), candidate=candidate, miou_pct=scores, contrasts_pp=intervals,
                positive_bounds=supported, selection_sha256=left["selection_sha256"],
                bootstrap=dict(draws=draws, seed=42, nominal_ci=0.95))


def joint_decision(first, second):
    """Require all eight lower bounds on the same trial revision and population."""
    rows = (first, second)
    if ({r["seed"] for r in rows} != {42, 43}
            or len({r["provenance"]["dense"]["commit"] for r in rows}) != 1
            or len({r["provenance"][arm]["run"] for r in rows for arm in ("shared", "dense")}) != 4
            or first["valid_pixels"] != second["valid_pixels"]):
        raise ValueError("Expected two matched seeds with distinct runs on a single revision")
    bounds = [r["contrasts_pp"][unit]["lookwhere_nms"][key]["ci_low_pp"]
              for r in rows for unit in ("image", "scene") for key in ("dense", "interaction")]
    if not np.isfinite(bounds).all():
        raise ValueError("Nonfinite lower bound")
    positive = sum(float(v) > 0 for v in bounds)
    return dict(positive=positive, required=len(bounds), advance=positive == len(bounds))


def _crosscheck(result, arm, report):
    panel = report["analysis"]["splits"]["calibration"]
    if report["analysis"]["bootstrap"] != dict(result["bootstrap"], unit="image"):
        raise ValueError("Unexpected bootstrap design")
    for name, scores in result["miou_pct"].items():
        if not np.isclose(scores[arm], panel["methods"][name]["miou_pct"], rtol=0, atol=1e-9):
            raise ValueError("Published mIoU does not match counts")
    for unit, source in [("image", panel), ("scene", panel["scene_sensitivity"])]:
        for ref in _REFERENCES[:-1]:
            recomputed = result["contrasts_pp"][unit][ref][arm]
            recorded = source["comparisons"][ref]
            if any(not np.isclose(value, recorded[key], rtol=0, atol=1e-9)
                   for key, value in recomputed.items()):
                raise ValueError("Recomputed paired interval does not match single-arm report")


def compare(reference, trial, groups, commit):
    _distinct_runs(reference, trial)
    if digest(groups) != ADE_GROUPS_SHA256:
        raise ValueError("Unexpected ADE partition digest")
    members = _membership(groups)
    scenes = {key: scene for key, (part, scene) in members.items() if part == "calibration"}
    if len(scenes) != 2019 or len(set(scenes.values())) != 2010:
        raise ValueError("Unexpected calibration inventory")
    a, old, _, first = _inputs(reference)
    b, new, _, second = _inputs(trial)
    _match(a, b, commit, members)
    seed = a["seed"]
    provenance, rows = {}, []
    for arm, root, config, reports, identity in (
            ("shared", reference, a, old, first), ("dense", trial, b, new, second)):
        metrics = _read(root / "metrics.json")
        run, receipt = metrics["wandb_id"], metrics["result"]
        if arm == "shared" and (run, receipt["identity"], receipt["readout_sha256"],
                                receipt["scoring_sha256"]) != _CONTROLS[seed]:
            raise ValueError("Wrong archived control")
        if receipt["profile"] is not True:
            raise ValueError("Expected profiled runs")
        report = reports["72"]
        rows.append(_verify_arm(root, config, report, identity))
        provenance[arm] = dict(run=run, commit=config["commit"], receipt=receipt,
                               shard_sha256=report["shard_sha256"],
                               predictions_sha256=report["predictions_sha256"])
    if digest(old["72"]["coverage"]) != digest(new["72"]["coverage"]):
        raise ValueError("Coverage changed between readouts")
    result = _effects(*rows, f"t2{seed}_d2", scenes)
    _crosscheck(result, "shared", old["72"])
    _crosscheck(result, "dense", new["72"])
    return dict(result, seed=seed, provenance=provenance,
                coverage_sha256=digest(new["72"]["coverage"]),
                training_order_sha256=a["training_order_sha256"], donor_sha256=a["donor_sha256"],
                evaluation_order_sha256=a["evaluation_order_sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shared", type=Path)
    parser.add_argument("dense", type=Path)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--groups", type=Path, default=Path("personal/ade-neighbors"))
    args = parser.parse_args()
    print(json.dumps(compare(args.shared, args.dense, load_overlap(args.groups), args.commit),
                     sort_keys=True, allow_nan=False, indent=2))
