"""Descriptive repeatability checks for PR #72. No further model execution.

Reconcile the archived #71 prefix against its overlapping rows in the full
study. The old report contains aggregate counts only. By contrast the separate
#72 smoke process saved whole generations that can be checked for exact
repeatability across launches. Only aggregate results are written.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

import numpy as np

from tools import report_refcoco_decoder as primary
from tools import verify_refcoco_decoder as v


SHADOW = "0b3b815d05338901a7b5f83edbff4c1ade884907a70a288283e298e0345b9df4"
WITNESS = "ed256ef4c6778b919d983b8834c4deeb73d2b43dba1e9dcea6ff8e346335c3bd"


def _summary(rows, condition):
    """Same frozen prefix and counters used by the #71 scalar comparison."""
    out = Counter()
    for row in rows:
        a, b = (row[condition][name] for name in ("scalar", "fixed"))
        for name, p in (("scalar", a), ("batched", b)):
            out[name+"_predictions"] += 1
            out[name+"_iou_sum"] += p["iou"]
            for key in ("correct", "invalid", "at_limit", "eos"):
                out[name+"_"+key] += int(bool(p[key]))
        for key in ("tokens", "box", "correct", "invalid", "at_limit", "eos", "iou"):
            out[key+"_mismatches"] += int(a[key] != b[key])
        out["absolute_iou_sum"] += abs(a["iou"] - b["iou"])
        out["scalar_only_correct"] += int(a["correct"] and not b["correct"])
        out["batched_only_correct"] += int(b["correct"] and not a["correct"])
    for i in range(0, len(rows), 2):
        pair = rows[i:i+2]
        v._check(len(pair) == 2 and pair[0]["photo"] == pair[1]["photo"], "Unpaired shadow rows")
        for k in ("tokens", "box", "iou", "correct", "invalid", "at_limit", "eos"):
            out[k+"_mismatch_photos"] += int(any(
                p[condition]["scalar"][k] != p[condition]["fixed"][k] for p in pair))
        out["net_correct_changed_photos"] += int(sum(
            p[condition]["fixed"]["correct"] - p[condition]["scalar"]["correct"] for p in pair) != 0)
    out["correct_drift_pp"] = 100*(out["batched_correct"] - out["scalar_correct"])/len(rows)
    out["mean_abs_iou"] = out["absolute_iou_sum"]/len(rows)
    return dict(out)


def _joint(rows, summaries):
    """Preserve cancellations, pair directions and within-photo reversals."""
    out = Counter()
    for i in range(0, len(rows), 2):
        net = []
        for mode, dec in (("scalar", "scalar"), ("batched", "fixed")):
            a = rows[i:i+2]
            diff = sum(row["matched"][dec]["correct"] - row["swapped"][dec]["correct"] for row in a)
            net.append(diff)
            out[mode+"_net"] += diff
            out[mode+"_iou_net"] += sum(row["matched"][dec]["iou"] - row["swapped"][dec]["iou"]
                                        for row in a)
        out["changed_photos"] += int(net[0] != net[1])
        out["sign_reversal_photos"] += int(net[0]*net[1] < 0)
        out["absolute_photo_drift_sum"] += abs(net[0]-net[1])
    n = len(rows)
    return dict(out, scalar_pp=100*out["scalar_net"]/n, batched_pp=100*out["batched_net"]/n,
                mean_iou_gap_drift=(out["batched_iou_net"]-out["scalar_iou_net"])/n,
                difference_in_differences_pp=100*(out["batched_net"]-out["scalar_net"])/n,
                mean_abs_photo_drift_pp=100*out["absolute_photo_drift_sum"]/n,
                disagreement_bound_pp=100*sum(s["correct_mismatches"] for s in summaries.values())/n)


def _contrasts(x):
    a, b, c, d = 100*np.mean(x, axis=0)
    return dict(scalar_ms_pp=a-b, fixed_ms_pp=c-d, interaction_pp=(c-d)-(a-b))


def _check_smoke(root, tag, selected, seal):
    changes = Counter()
    hashes = []
    for rank in range(4):
        filename = root/tag/f"rank-{rank}"/"batch-000000.json"
        payload = v._parse(v._bytes(filename, digests=hashes))
        v._check(len(payload["rows"]) == 2, "Incomplete smoke batch")
        for side, w in enumerate(payload["rows"]):
            key = (w["photo"], w["pair"], w["side"])
            v._check(key == (rank, 0, side), "Smoke and full panel must overlap exactly")
            for condition in v.CONDITIONS:
                for decoder in ("scalar", "fixed"):
                    prev = w[condition][decoder]
                    fresh = selected[key][condition][decoder]
                    changes[decoder+"_token_sequences"] += int(prev["tokens"] != fresh["tokens"])
                    changes[decoder+"_records"] += int(v._fp(prev) != v._fp(fresh))
    v._check(v._fp(hashes) == seal["cells"][tag]["sha256"], "Smoke seal mismatch")
    return dict(changes)


def compare(rows, ref):
    # Rows are already identity-checked by the primary verifier. Every rank
    # owns photos rank, rank + 4, ... so the first eight per rank are 0..31.
    x, _ = primary.summarize(rows, 1538)
    selected = {(r["photo"], r["pair"], r["side"]): r
                for r in rows if r["photo"] < 32 and r["pair"] == 0}
    keys = [(p, 0, side) for p in range(32) for side in range(2)]
    v._check(set(selected) == set(keys) and (ref["photos"], ref["recipients"]) == (32, 64),
             "Wrong historical comparison size")
    prefix = [selected[k] for k in keys]
    recovery = {}
    summaries = {c: _summary(prefix, c) for c in v.CONDITIONS}
    joint = _joint(prefix, summaries)
    for c, new in [*summaries.items(), ("matched_minus_swapped", joint)]:
        old = ref["conditions"][c] if c in v.CONDITIONS else ref["effects"][c]
        v._check(set(old) == set(new), "Wrong historical counter support")
        changed = {k: value-old[k] for k, value in new.items()
                   if not math.isclose(value, old[k], abs_tol=1e-12, rel_tol=0)}
        recovery[c] = dict(checked=len(new), delta=changed)
    first = np.array([[r[c][d]["correct"] for d in ("scalar", "fixed") for c in v.CONDITIONS]
                      for r in prefix], dtype=float)
    return selected, dict(
        history=recovery, prefix_pairs=_contrasts(first), prefix_all=_contrasts(x[:32]),
        remainder=_contrasts(x[32:]), all_photos=_contrasts(x),
    )


def analyze(root, scores, shadow, witness, witness_seal=WITNESS):
    report = v._parse(v._bytes(scores))
    check = report["verification"]
    parent = v._parse(v._bytes(shadow, SHADOW))
    smoke = v._parse(v._bytes(witness/"complete.json", witness_seal))
    job = v._parse(v._bytes(root/"registration.json"))
    seal = v._parse(v._bytes(root/"complete.json"))
    v._check(v._fp(job) == check["registration_sha256"] and v._fp(seal) == check["seal_sha256"]
             and seal["registration"] == v._fp(job) and check["paired_judgments"] == 81088
             and smoke["smoke"] and smoke["paired_judgments"] == 64
             and job["checkpoints"] == report["checkpoints"], "Unverified parent or witness")
    output = {}
    for t in v.TAGS:
        ref = parent["cells"][t+"-refcoco-K72"]
        v._check(ref["checkpoint"] == job["checkpoints"][t], "Changed source weights")
        rows = list(primary._rows(root, t, job, seal))
        selected, values = compare(rows, ref["counts"])
        for k, value in values["all_photos"].items():
            v._check(math.isclose(value, report["cells"][t][k.removesuffix("_pp")]["estimate"],
                                  rel_tol=0, abs_tol=1e-10), "Full effect drift")
        values["repeat_changes"] = _check_smoke(witness, t, selected, smoke)
        output[t] = values
    return dict(cells=output, primary_seal=check["seal_sha256"], historical_sha256=SHADOW,
                witness_seal_sha256=witness_seal, responses_per_decoder_per_fit=16,
                prefix_photos=32, remaining_photos=1506, historical_recipients_per_condition=64,
                reproduced_history=all(not c["delta"] for o in output.values() for c in o["history"].values()),
                reproduced_smoke=all(not any(o["repeat_changes"].values()) for o in output.values()),
                scope="Descriptive overlap and repeatability only. All photos belong to development.")


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "scores", "shadow", "witness", "output"):
        a.add_argument("--"+key, type=Path, required=True)
    a.add_argument("--witness-seal-sha256", default=WITNESS)
    args = a.parse_args(argv)
    r = analyze(args.root, args.scores, args.shadow, args.witness, args.witness_seal_sha256)
    with args.output.open("x") as f:
        f.write(json.dumps(r, indent=2, sort_keys=True, allow_nan=False)+"\n")
    return int(not (r["reproduced_history"] and r["reproduced_smoke"]))


if __name__ == "__main__":
    raise SystemExit(main())
