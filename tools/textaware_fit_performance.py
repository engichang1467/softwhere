"""Optional CPU readback of the six completed localized training runs.

Use python -m tools.textaware_fit_performance --directory ROOT [--tag LA42].
Only the registered launcher durations include startup, restore, probes, saves
and teardown. Step seconds come from the rank-zero host tracker. Sensor medians
pool four display slots at equally weighted polls. Imbalance is max minus min
within a poll (percentage points), not a mapping from ranks to physical chips.
Coverage is the observed time span, not a guarantee of continuous sampling.

Early/late means weight updates 1..32/97..128 equally. Source CE is the mean
per-example loss in nats and KL is in nats per image. Supervised token totals
include the chat suffix. Clipping counts pre-clip norms strictly above 1.
Answer-only gradients are rank-zero diagnostics on the final microbatch after
each probed update. These descriptive summaries do not measure generalization.
"""

import argparse
from contextlib import redirect_stdout
from decimal import Decimal
from hashlib import sha256
from io import StringIO
import json
import math
import os
from pathlib import Path
import re
from statistics import fmean, median

from textaware.step_sensors import summarize_sensors
from tools import textaware_pilot_report as pilot
from tools.verify_textaware_region_fit import check, verify


INPUTS_SHA256 = "9d6e2700a73577e7d3353d08260430df455e8297bf7d731cd0520180e5829851"
TRIALS = {"LA": "A", "LC": "C", "LX": "C"}
TAGS = ("LA42", "LC42", "LX42", "LX43", "LC43", "LA43")
STOPS = (1, 32, 64, 96, 128)
SOURCES = {"caption": 192, "region": 64}


def _digest(obj):
    return sha256(json.dumps(obj, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _file(path):
    check(path.is_file() and not path.is_symlink(), "Missing or unsafe evidence")
    return path


def _directory(path):
    check(path.is_dir() and not path.is_symlink(), "Missing or unsafe directory")
    return path


def _read(path):
    row = pilot._decode(_file(path).read_bytes())
    json.dumps(row, allow_nan=False)
    return row


def _hashes(values):
    check(isinstance(values, list) and len(values) == 4
          and all(isinstance(v, str) and re.fullmatch("[0-9a-f]{64}", v) for v in values)
          and len(set(values)) == 4, "Incomplete rank receipt")


def _preflight(root):
    path = _file(_directory(root / "preflight") / "inputs.json")
    data = path.read_bytes()
    check(sha256(data).hexdigest() == INPUTS_SHA256, "Unrecognized preflight receipt")
    pre = pilot._decode(data)
    check(pre["trials"] == list(TRIALS) and set(pre["seeds"]) == {"42", "43"}
          and pre["updates"] == 128 and pre["steps_per_rank"] == 8192, "Wrong preflight population")
    for branch in pre["seeds"].values():
        order = branch["rank_order_sha256"]
        _hashes(order)
        check(sha256(b"".join(bytes.fromhex(v) for v in order)).hexdigest() == branch["order_sha256"],
              "Wrong joined rank order")
        inputs = branch["rank_input_sha256"]
        check(inputs.keys() == TRIALS.keys(), "Incomplete trial inputs")
        for trial in TRIALS:
            _hashes(inputs[trial])
        check(all(len(set(row)) == 3 for row in zip(*inputs.values(), strict=True))
              and _digest(inputs) == branch["inputs_sha256"], "Wrong prepared inputs")
    check(_digest({s: v["inputs_sha256"] for s, v in pre["seeds"].items()}) == pre["inputs_sha256"],
          "Wrong preflight digest")
    return pre


def _capture(root, tag, stop):
    matches = []
    for folder in _directory(root / "captures").glob(f"{tag}-fit-{stop}.*"):
        status = _file(_directory(folder) / "exit").read_text().strip()
        check(re.fullmatch(r"0|[1-9][0-9]*", status), "Invalid launcher status")
        if status == "0":
            matches.append(folder)
    check(len(matches) == 1, "Expected exactly one successful fit capture")
    folder, = matches
    check(_file(folder / "identity").read_text().strip() == f"{tag} fit {stop}", "Wrong fit identity")
    start, end = (Decimal(_file(folder / k).read_text().strip()) for k in ("begin", "end"))
    sensor = summarize_sensors(_file(folder / "sensor.jsonl"), start, end)
    check(sensor["sample_count"] and not sensor["incomplete_count"], "Missing four-slot telemetry")
    if sensor["interval_s"] is None:  # A single pane has no interval statistic.
        del sensor["interval_s"]
    sensor["snapshots_per_s"] = sensor["sample_count"] / sensor["window_s"]
    return start, end, sensor


def _stats(seq):
    values = list(seq)
    return dict(count=len(values), min=min(values), median=median(values), mean=fmean(values), max=max(values))


def _source(rows, source):
    def summary(group):
        return dict(updates=len(group), examples=len(group)*SOURCES[source],
                    ce_nats=fmean(r[f"train/{source}_ce"] for r in group),
                    kl_nats=fmean(r[f"train/{source}_kl"] for r in group),
                    answer_tokens=sum(int(r[f"train/{source}_answer_tokens"]) for r in group))

    return dict(all=summary(rows), early=summary(rows[:32]), late=summary(rows[-32:]))


def _journal(root, tag, pre):
    trial, seed = tag[:2], int(tag[2:])
    fit = _directory(_directory(root / "fits") / tag)
    receipts = _directory(root / "receipts")
    lines = _file(fit / "metrics.jsonl").read_bytes().splitlines(keepends=True)
    check(len(lines) == 128 and all(line.endswith(b"\n") for line in lines), "Incomplete journal")
    rows = [pilot._decode(line) for line in lines]
    tokens, probes, seconds, norms = [], [], [], []
    previous = None
    for i, full in enumerate(rows, 1):
        row = full.copy()
        pair = []
        for source, n in SOURCES.items():
            ce, kl, count = (row.pop(f"train/{source}_{k}") for k in ("ce", "kl", "answer_tokens"))
            check(all(pilot._numeric(v) for v in (ce, kl, count)) and ce >= 0 and kl >= -1e-5
                  and n <= count <= n*126 and int(count) == count, "Invalid source metrics")
            pair.append(int(count))
        update, probe, _ = pilot._row(row, seed, TRIALS[trial], i, {"max_seq_len": 128}, 32)
        for key, total in (("ce", "ce_nats"), ("kl", "kl_nats")):
            mean = .75 * full["train/caption_" + key] + .25 * full["train/region_" + key]
            check(math.isclose(mean, update[total], rel_tol=1e-5, abs_tol=1e-6), "Wrong source weighting")
        text = update["mean_text_tokens"] * 256
        check(text == int(text) and sum(pair) + 512 <= text, "Impossible token accounting")
        tokens.append([*pair, int(text)])
        seconds.append(update["step_s"])
        norms.append(update["grad_norm"])
        check(norms[-1] > 0 and update["trainable_parameters"] == rows[0]["train/trainable_parameters"],
              "Gradient or trainable count mismatch")
        if probe is not None:
            probes.append(probe)
        if i not in STOPS:
            continue
        receipt = _read(receipts / f"{tag}-{i}.json")
        # The existing verifier authenticates the checkpoint bytes, journal
        # prefix, preflight token vector and available matched-arm receipts.
        with redirect_stdout(StringIO()):
            verify(root, tag, i)
        identity = receipt["pilot"]
        check(identity["arm"] == TRIALS[trial] and identity["recipe"] == "region-1in4-v1"
              and identity["fit_sha256"] == pre["fit_sha256"]
              and all(re.fullmatch("[0-9a-f]{64}", identity[k]) and int(identity[k], 16)
                      for k in ("selector_sha256", "init_sha256"))
              and (previous is None or previous == identity), "Boundary identity changed")
        previous = identity
        check(receipt["horizon"] == 2000 and receipt["elements"] == update["trainable_parameters"]
              and receipt["next_lr"] == update["next_lr"] and receipt["probes"] == len(probes)
              and receipt["metrics_sha256"] == sha256(b"".join(lines[:i])).hexdigest()
              and receipt["tokens_sha256"] == _digest(tokens), "Unmatched boundary receipt")
    check(len(probes) == len(STOPS), "Wrong probe count")
    gradients = {"head": _stats(p["head_grad"] for p in probes)}
    if trial != "LA":
        gradients["question"] = _stats(p["question_grad"] for p in probes)
    clipped = sum(n > pilot.FIXED["max_grad_norm"] for n in norms)
    stats = dict(updates=len(rows), microbatches=len(rows)*64, boundaries=len(STOPS),
                 step_s=dict(update1=seconds[0], update2=seconds[1], sum=math.fsum(seconds),
                             warm_count=len(seconds[2:]), warm_median=median(seconds[2:])),
                 preclip_norm=_stats(norms), clipped_count=clipped, clipped_fraction=clipped/len(rows),
                 answer_grad=gradients, sources={s: _source(rows, s) for s in SOURCES})
    return stats, previous


def _one(root, tag, pre):
    check(tag in TAGS, "Unknown fit tag")
    first, resumed = (_capture(root, tag, stop) for stop in (1, 128))
    check(first[1] <= resumed[0], "Overlapping or reversed launches")
    stats, identity = _journal(root, tag, pre)
    a, b = first[2]["window_s"], resumed[2]["window_s"]
    check(stats["step_s"]["update1"] <= a and stats["step_s"]["sum"] - stats["step_s"]["update1"] <= b,
          "Step durations exceed launcher wall")
    stats.update(wall_s=dict(update1=a, resumed=b, total=a+b), sensors=dict(update1=first[2], resumed=resumed[2]))
    return stats, identity


def report_tag(root, tag):
    """Return one completed fit's numeric record. No pending sibling fits required."""
    root = _directory(Path(root))
    return _one(root, tag, _preflight(root))[0]


def report(root):
    """Return a tag-to-record mapping only after all six fits pass."""
    root = _directory(Path(root))
    pre = _preflight(root)
    stats, identities = {}, {}
    for tag in TAGS:
        stats[tag], identities[tag] = _one(root, tag, pre)
    for seed in ("42", "43"):
        a, c, x = (identities[t + seed] for t in TRIALS)
        check(a["selector_sha256"] == c["selector_sha256"] and dict(c, trial="LX") == x,
              "Mismatched shared selector or question-aware initialization")
    return stats


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--tag", choices=TAGS)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    try:
        data = report(args.directory) if args.tag is None else {args.tag: report_tag(args.directory, args.tag)}
        payload = json.dumps(data, allow_nan=False, indent=2) + "\n"
        if args.output is None:
            print(payload, end="")
        else:
            with open(args.output, "x", encoding="utf-8", opener=lambda p, flags: os.open(p, flags, 0o600)) as stream:
                stream.write(payload)
    except (ValueError, KeyError, TypeError, OSError, ArithmeticError):
        raise SystemExit("Invalid or incomplete localized fit evidence or output") from None
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
