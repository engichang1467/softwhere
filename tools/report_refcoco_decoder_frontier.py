"""Recheck the private common-prefix probe receipts and reduce them to counts.

The fixed cohort was selected by position. Extra divergent examples were
selected by outcome. Keep their denominators and their estimates separate.
No identities, generated values or individual logit vectors are exported.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import median

from tools.verify_refcoco_decoder import TAGS, CONDITIONS, _bytes, _parse, _fp, _check


CHAIN = ("wrapper", "mask", "padding", "batching", "cache_only", "capacity", "incremental")
EDGES = CHAIN + ("singleton_cache", "cached_batching", "static", "batch_cache", "endpoint")
PATHS = ("scalar", "last", "unpadded", "padded", "batch", "tight", "fresh", "single_kv", "fixed")
# Decode the primary route separately from the reversed batch/cache order.
ROUTE = (*PATHS[:7], "fixed")
LINKS = dict(zip(CHAIN, zip(ROUTE[:-1], ROUTE[1:], strict=True), strict=True),
             singleton_cache=("padded", "single_kv"), cached_batching=("single_kv", "fixed"),
             static=("batch", "fresh"), batch_cache=("batch", "fixed"), endpoint=("scalar", "fixed"))
PREFILL = ("same_sites", "repeated_logits", "repeated_keys", "repeated_values", "intervening_logits_changed")


def _range(seq):
    vals = list(seq)
    if not vals:
        return None
    return dict(n=len(vals), minimum=min(vals), median=median(vals), maximum=max(vals))


def _joint(diffs, first, second):
    """Paired winner changes under two orders of the same intervention."""
    pairs = [(r[first+"_flip"], r[second+"_flip"]) for r in diffs]
    return {"both": pairs.count((1, 1)), "neither": pairs.count((0, 0)),
            first+"_only": pairs.count((1, 0)), second+"_only": pairs.count((0, 1))}


def _geometry(diffs):
    output = {}
    for name in ("repeat", "pad_content", "unpadded_width", "padded_width", "companions", "row_rotation"):
        rows = [r for r in diffs if name != "pad_content" or r["has_padding"]]
        for row in rows:
            _check(row["has_padding"] in (0, 1) and row[name+"_flip"] in (0, 1)
                   and row[name+"_max_abs"] >= 0 and (not row[name+"_flip"] or row[name+"_max_abs"] > 0),
                   "Invalid geometry test")
        output[name] = dict(checked=len(rows), flips=sum(r[name+"_flip"] for r in rows),
                            nonzero=sum(r[name+"_max_abs"] > 0 for r in rows),
                            max_abs=_range(r[name+"_max_abs"] for r in rows))
    return output


def _group(observations):
    diffs = [row for row in observations if row["diverged"]]
    for row in observations:
        _check(all(type(v) in (float, int) and math.isfinite(v) for v in row.values())
               and row["diverged"] in (0, 1) and (row["step"] > 0) == bool(row["diverged"]),
               "Unverified observation")
    for row in diffs:
        _check(1 <= row["first_logit_step"] <= row["step"] <= 24
               and row.get("fixed_rows_verified") == 128
               and row["cached_mask_steps"] == row["step"] and row["endpoint_flip"] == 1
               and row["scalar_scalar_win"] == row["fixed_fixed_win"] == 1
               and row["scalar_fixed_win"] == row["fixed_scalar_win"] == 0
               and all(row[k+"_margin"] >= 0 for k in PATHS)
               and any(row[k+"_flip"] for k in CHAIN), "Inconsistent endpoint")
        for k in ("key", "value"):
            _check(row[k+"_changed"] >= 0 and row[k+"_first_layer"] >= 0
                   and (row[k+"_changed"] > 0) == (row[k+"_first_layer"] > 0)
                   == (row[k+"_max_abs"] > 0), "Incorrect changed cache layer")
        choices = {p: (row[p+"_scalar_win"], row[p+"_fixed_win"]) for p in PATHS}
        _check(all(c in ((0, 1), (1, 0), (0, 0)) for c in choices.values()), "Impossible winner")
        for k, (a, b) in LINKS.items():
            # When both chose a third token, we cannot infer identity from these flags.
            if any(choices[a]) or any(choices[b]):
                _check(row[k+"_flip"] == (choices[a] != choices[b]), "Flip contradicts winner")
            _check(row[k+"_flip"] in (0, 1) and row[k+"_max_abs"] >= 0
                   and (not row[k+"_flip"] or row[k+"_max_abs"] > 0), "Invalid logit comparison")
    edges = {}
    for k in EDGES:
        edges[k] = dict(flips=sum(r[k+"_flip"] for r in diffs),
                        nonzero=sum(r[k+"_max_abs"] > 0 for r in diffs),
                        max_abs=_range(r[k+"_max_abs"] for r in diffs))
    first = [next(k for k in CHAIN if r[k+"_flip"]) for r in diffs]
    repeated = [r for r in diffs if r["step"] == 1]
    return dict(probed=len(observations), diverged=len(diffs), edges=edges,
                fixed_rows_verified=sum(r["fixed_rows_verified"] for r in diffs),
                geometry=_geometry(diffs),
                order_checks=dict(batching=_joint(diffs, "batching", "cached_batching"),
                                  cache=_joint(diffs, "singleton_cache", "batch_cache")),
                first_changed_edge={k: first.count(k) for k in CHAIN},
                multi_edge=sum(sum(r[k+"_flip"] for k in CHAIN) > 1 for r in diffs),
                step=_range(r["step"] for r in diffs),
                first_logit_step=_range(r["first_logit_step"] for r in diffs),
                earlier_logit_change=sum(r["first_logit_step"] < r["step"] for r in diffs),
                prefill_choices=len(repeated),
                prefill_mismatch=sum(any(r[k] for k in ("incremental_max_abs", "key_changed", "value_changed"))
                                     for r in repeated),
                numeric_changes={k: _range(r[k] for r in diffs)
                                 for k in ("key_max_abs", "value_max_abs", "key_changed", "value_changed")},
                cache={k: dict(unchanged=sum(r[k+"_changed"] == 0 for r in diffs),
                               first_layer=_range(r[k+"_first_layer"] for r in diffs if r[k+"_changed"] > 0))
                       for k in ("key", "value")},
                flags={k: sum(r[k] for r in diffs)
                       for k in ("scalar_eos", "fixed_eos", "attention_sdpa", "attention_eager")},
                paths={k: dict(top_two_gap=_range(r[k+"_margin"] for r in diffs),
                               ties=sum(r[k+"_margin"] == 0 for r in diffs),
                               scalar_choice=sum(r[k+"_scalar_win"] for r in diffs),
                               fixed_choice=sum(r[k+"_fixed_win"] for r in diffs)) for k in PATHS})


def summarize(root, scores):
    reg = _parse(_bytes(root/"registration.json"))
    seal = _parse(_bytes(root/"complete.json"))
    _check(reg["schema"] == "decoder-probes-v1" and reg["probe"] == "trace" and reg["decoder"] is None
           and reg["replay"] == scores["verification"]["seal_sha256"]
           and reg["fits"] == list(TAGS) and reg["checkpoints"] == scores["checkpoints"]
           and _fp(reg) == seal["registration"], "Trace binding mismatch")
    fits = {}
    for t in TAGS:
        records, repeats = [], []
        for rank in range(4):
            proof = _parse(_bytes(root/f"{t}-{rank}.json"))
            rows, test = proof["records"], proof["prefill"]
            _check(proof["sha256"] == _fp([reg, t, rank, rows, test]), "Changed probe record")
            _check(all(d["condition"] in CONDITIONS for d in rows), "Unknown probe condition")
            for cond in CONDITIONS:
                entries = [r for r in rows if r["condition"] == cond]
                _check([d["group"] for d in entries] in (["registered"], ["registered", "exploratory"])
                       and (len(entries) == 1 or (not entries[0]["observation"]["diverged"]
                                                 and entries[1]["observation"]["diverged"])),
                       "Probe cohort drift")
            records.extend(rows)
            if t.endswith("D"):
                _check(isinstance(test, dict) and all(type(v) is bool for v in test.values())
                       and set(test) == ({"distinct_media", *PREFILL} if test["distinct_media"]
                                         else {"distinct_media"}), "Invalid repeat")
                repeats.append(test)
            else:
                _check(test is None, "Unexpected repeat")
        _check(seal["fits"][t] == records and seal["prefill"].get(t, []) == repeats, "Seal mismatch")
        fits[t] = {}
        if repeats:
            fits[t]["prefill"] = {k: sum(r.get(k, False) for r in repeats) for k in ("distinct_media", *PREFILL)}
        for cohort in ("registered", "exploratory"):
            group = [row for row in records if row["group"] == cohort]
            stats = _group([r["observation"] for r in group])
            stats["by_condition"] = {}
            for c in CONDITIONS:
                obs = [r["observation"] for r in group if r["condition"] == c]
                stats["by_condition"][c] = dict(probed=len(obs), diverged=sum(o["diverged"] for o in obs))
            fits[t][cohort] = stats
    return dict(fits=fits, registration_sha256=_fp(reg), replay_sha256=reg["replay"], chain=list(CHAIN),
                scope="Flips on the common prefix at the first changed token. Edge order affects attribution.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "scores", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args(argv)
    report = summarize(args.root, _parse(_bytes(args.scores)))
    with args.output.open("x") as f:
        f.write(json.dumps(report, indent=2, sort_keys=True, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
