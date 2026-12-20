"""Recompute the PR55 supplementary analyses from private, authenticated archives."""

import argparse
import json
import os
from hashlib import sha256
from pathlib import Path

import churn
import concordance
import costs
import sensitivity
import turnover
import utility
from panel import FIT_COMMIT, REPORTER, STUDY_SHA256, load, receipt, require


def analyze(panel):
    a = panel.arms
    hist = panel.history
    outputs = {}
    for tag, method, args in (
        ("value", utility.analyze, (panel.cache,)),
        ("drift", churn.analyze, (hist, panel.frozen_active)),
        ("turnover", turnover.analyze, (a, panel.labels, panel.scenes)),
        ("sensitivity", sensitivity.analyze, (a, panel.scenes)),
        ("cost", costs.analyze, (hist, panel.targets_s)),
    ):
        data = method(*args)
        json.dumps(data, allow_nan=False)
        outputs[tag] = data
        print(panel.seed, tag, "OK", flush=True)
    for part, bound, expected in (("crowded", 6, (810, 8489)), ("small", 3, (1356, 10615))):
        population = outputs["turnover"]["population"][part]
        require((population["images"], population["targets"]) == expected, "Incorrect population")
        for arm, arr in a.items():
            value = outputs["turnover"]["arms"][arm][part]
            actual = int(arr["hits"][arr["targets"] >= bound].sum())
            require(value["unique"] == actual, "Incorrect component count")
            require(abs(value["recall_pct"] - panel.published["score"][arm][part+"_recall"]) < 1e-9,
                    "Wrong threshold or component count")
    for key, diagnostic in outputs["sensitivity"]["contrasts"].items():
        prior = panel.published["contrasts"][key]["miou"]["delta"]
        require(abs(prior - diagnostic["delta_pp"]) < 1e-9, "Changed mIoU contrast")
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("release", type=Path)
    parser.add_argument("receipts", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    require(os.environ.get("SOFTWHERE_BACKEND") == "cpu", "Offline CPU analysis only")
    require(not args.destination.exists(), "Refuse to overwrite evidence")
    original = receipt(args.release)
    panels, results = [], {}
    for seed in (42, 43):
        panel = load(seed, original, args.receipts)
        panels.append(panel)
        results[str(seed)] = analyze(panel)
    linked = concordance.analyze(*panels)
    report = dict(fit=FIT_COMMIT, reporter=REPORTER, study_sha256=STUDY_SHA256,
                  draws=20000, bootstrap_seed=42, results=results, linked=linked)
    rendered = (json.dumps(report, sort_keys=True, separators=(",", ":"), allow_nan=False)
                + "\n").encode("utf-8")
    with args.destination.open("xb") as stream:
        stream.write(rendered)
    print("Joint analyses verified", sha256(rendered).hexdigest(), flush=True)


if __name__ == "__main__":
    main()
