"""Reconcile ten private development replays and emit only aggregate K72 evidence.

One invocation per panel. The localized CPU audit receipts and the manifest pin
are inputs from the experiment owner. No images or checkpoints are opened here.
The original caption timings include every registered budget, even when the
paired analysis retains only K72, dense and question-only answers.
"""

import argparse
import math
from pathlib import Path
import re

from textaware.mixed_regions import _FIT
from textaware.offline_stats import _check_result, _questions, _require
from textaware.pilot import digest
from textaware.pilot_restore import _receipt
from textaware.region_protocol import MICROSTEPS, TRIALS, fingerprint
from textaware.region_stats import summarize_regions
from tools.audit_textaware_regions import _order
from tools.replay_textaware import _write, verify
from tools.replay_textaware_regions import PANELS, _rank_bindings
from tools.textaware_pilot_report import _decode
from tools.textaware_recovery_audit import _bytes, _sha


def _read(path):
    return _decode(path.read_text(encoding="utf-8"))


def _hash(value):
    _require(isinstance(value, str) and re.fullmatch("[a-f0-9]{64}", value), "Invalid SHA-256")
    return value


def _positive(x):
    return type(x) in (float, int) and math.isfinite(x) and x > 0


def _identities(pilot, receipts, seed):
    old = {arm: _receipt(pilot, seed, arm) for arm in ("A", "C")}
    teacher = _hash(old["A"]["teacher_sha256"])
    selector = _hash(old["A"]["selector_sha256"])
    checkpoints, initial = {}, {}
    for arm, info in old.items():
        _require(info["teacher_sha256"] == teacher and info["selector_sha256"] == selector
                 and (info["seed"], info["stage"], info["update"], info["microbatches"], info["horizon"])
                 == (seed, arm, 128, MICROSTEPS, 2000), "Wrong caption pilot identity")
        checkpoints[arm] = _hash(info["checkpoint_sha256"])
    order = _order(seed)
    token_hashes = set()
    for trial, arm in TRIALS.items():
        receipt = _read(receipts / f"{trial}{seed}-128.json")
        token_hashes.add(_hash(receipt.get("tokens_sha256")))
        p = receipt["pilot"]
        _require(type(receipt["updates"]) is int and receipt["updates"] == 128
                 and type(receipt["microbatches"]) is int and receipt["microbatches"] == MICROSTEPS
                 and receipt["horizon"] == 2000 and receipt["control_sha256"] == _sha(old[arm]),
                 "Wrong localized checkpoint boundary or historical control")
        initial[trial] = _hash(p["init_sha256"])
        expected = dict(seed=seed, arm=arm, trial=trial, recipe="region-1in4-v1",
                        selector_sha256=selector, fit_sha256=fingerprint(_FIT),
                        order_sha256=order, init_sha256=initial[trial])
        _require(int(initial[trial], 16) and _bytes(p) == _bytes(expected),
                 "Localized trial, selector, fit panel, initialization or sample order changed")
        checkpoints[trial] = _hash(receipt["checkpoint_sha256"])
    _require(len(token_hashes) == 1, "Localized token counts differ within seed")
    # LA has no question projection and thus has a different trainable state.
    _require(initial["LC"] == initial["LX"] != initial["LA"], "Localized initialization mismatch")
    return teacher, checkpoints


def _caption_results(row, budgets):
    """Check even the discarded color budgets, including ordered donor replay."""
    pair = _questions(row["questions"])
    aware = row["arm"] == "C"
    modes = ("matched", "swapped") if aware else ("image_only",)
    expected = {(k, c) for k in budgets for c in modes} | {(0, "question_only"), (1369, "dense")}
    found, lengths = {}, {}
    for r in row["results"]:
        i, k, c = r["question"], r["budget"], r["condition"]
        _require(type(i) is int and i in (0, 1) and type(k) is int and (k, c) in expected
                 and (k, c, i) not in found, "Unexpected or duplicate caption result")
        _check_result(r, pair[i], k)
        tokens = r["reference_tokens"]
        _require(tokens <= 16 and lengths.setdefault(i, tokens) == tokens, "Caption reference length")
        found[k, c, i] = r
    _require(len(found) == 2 * len(expected), "Incomplete caption results")
    for k in budgets:
        if not aware:
            _require(found[k, "image_only", 0]["sites"] == found[k, "image_only", 1]["sites"],
                     "Caption image-only selection changed")
            continue
        for i in (0, 1):
            own, swap = found[k, "matched", i], found[k, "swapped", i]
            _require(swap["sites"] == found[k, "matched", 1-i]["sites"], "Caption donor order changed")
            if own["sites"] == swap["sites"]:
                _require(own["prediction"] == swap["prediction"] and own["reference_logp"] == swap["reference_logp"],
                         "Different caption outputs for identical sites")
    return [r for r in row["results"] if r["budget"] in (0, 72, 1369)]


def _job(folder, expected, panel, trial):
    _require(_bytes(_read(folder / "registration.json")) == _bytes(expected), "Registration mismatch")
    shards, rows = verify(folder, expected, panel)
    n = len(panel) // 4
    for s in shards:
        _require(all(type(s[k]) is int for k in ("images", "questions", "decodes", "parity"))
                 and s["questions"] == 2*n and s["parity"] == 0 and _positive(s["wall_s"]),
                 "Invalid scoring shard counters")
    wall = max(s["wall_s"] for s in shards)
    source_count = sum(s["decodes"] for s in shards)
    final = _read(folder / "complete.json")
    elapsed = final["elapsed_s"]
    completion = dict(expected, elapsed_s=elapsed, max_shard_s=wall, decodes=source_count)
    if trial in TRIALS:
        completion["rank_bindings_sha256"] = _rank_bindings(expected, shards)
    _require(_positive(elapsed) and wall <= elapsed and _bytes(final) == _bytes(completion),
             "Completion mismatch")
    selected = []
    for row in rows:
        _require("trial" not in row and row["parity"] is None and _positive(row["seconds"])
                 and type(row["index"]) is int and type(row["seed"]) is int, "Invalid score record")
        results = row["results"] if trial in TRIALS else _caption_results(row, expected["budgets"])
        # Remap only after the original arm, rank, questions and digest were checked.
        selected.append(dict(row, arm=trial, results=results))
    return selected, dict(checkpoint_sha256=expected["checkpoint_sha256"], source_decodes=source_count,
                          decodes=sum(len(row["results"]) for row in selected),
                          elapsed_s=elapsed, max_shard_s=wall)


def aggregate(captions, regions, manifest, manifest_sha256, pilot, receipts):
    """Return a JSON-safe report for one fixed, training-side development panel."""
    _require(_hash(manifest_sha256) in (PANELS["color"], PANELS["relation"])
             and digest(manifest) == manifest_sha256, "Incorrect development manifest digest")
    budgets = [72, 16, 128, 136] if manifest_sha256 == PANELS["color"] else [72]
    panel = [_decode(line) for line in manifest.read_text(encoding="utf-8").splitlines()]
    n = len(panel)
    _require(n and n % 4 == 0 and len({_hash(r["sha256"]) for r in panel}) == n
             and len({r["id"] for r in panel}) == n, "Incomplete or duplicate panel")
    for r in panel:
        _require(re.fullmatch(r"ADE_train_[0-9]{8}", r["id"]) and r["image"] == f"images/training/{r['id']}.jpg"
                 and r["fresh"] is False and r["reviewed"] is False and r["visual_checks"] == 2,
                 "Expected a twice-screened training-side development pair")
        _questions(r["questions"])
    records, timings = [], {}
    for seed in (42, 43):
        teacher, checkpoints = _identities(pilot, receipts, seed)
        for trial, checkpoint in checkpoints.items():
            tag = trial + str(seed)
            localized = trial in TRIALS
            folder = (regions if localized else captions) / tag
            expected = dict(arm=TRIALS.get(trial, trial), seed=seed, checkpoint_sha256=checkpoint,
                            teacher_sha256=teacher, pilot_updates=128, horizon=2000, development_only=True,
                            image_count=n, manifest_sha256=manifest_sha256, budgets=[72] if localized else budgets,
                            mode="score", dense=True, world_size=4)
            if localized:
                expected["trial"] = trial
            rows, timings[tag] = _job(folder, expected, panel, trial)
            records.extend(rows)
    _require(len({s["checkpoint_sha256"] for s in timings.values()}) == 10, "Repeated checkpoint")
    _require(digest(manifest) == manifest_sha256, "Manifest changed during scoring readback")
    stats = summarize_regions(records)
    _require(stats["image_count"] == n and stats["status"] == "exploratory", "Unexpected report scope")
    stats.update(panel="color" if len(budgets) > 1 else "relation",
                 manifest_sha256=manifest_sha256, timings=timings, caption_budgets=budgets,
                 decodes=sum(s["decodes"] for s in timings.values()),
                 source_decodes=sum(s["source_decodes"] for s in timings.values()),
                 adjusted_positive=sum(c["primary"] and c["bonferroni_95"][0] > 0
                                       for c in stats["contrasts"].values()))
    return stats


def _path(value):
    if not value.strip():
        raise argparse.ArgumentTypeError("Expected nonempty path")
    return Path(value)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("captions", "regions", "manifest", "pilot", "receipts", "output"):
        parser.add_argument("--" + name, type=_path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    args = parser.parse_args(argv)
    out = args.output
    _require(out.suffix == ".json" and not out.exists() and not out.is_symlink(), "Choose a new JSON output")
    stats = aggregate(args.captions, args.regions, args.manifest, args.manifest_sha256, args.pilot, args.receipts)
    _write(out, stats)
    print(stats["image_count"], "paired images,", stats["decodes"], "analyzed answers,",
          stats["adjusted_positive"], "of 8 adjusted lower limits above zero (exploratory)")


if __name__ == "__main__":
    main()
