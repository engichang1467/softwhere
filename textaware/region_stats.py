"""Paired, development-only K72 statistics for the localized TextAware pilot.

One panel per invocation. The caller authenticates image fingerprints, checkpoint
identities and the panel manifest. Here the same two recipient questions must
appear for every image in all ten checkpoints. No private rows leave this module.
"""

import numpy as np

from .localized import normalize
from .offline_stats import (
    _DENSE, _SEEDS, _check_result, _comparison, _condition, _questions, _require, _selection,
)
from .paired_stats import FAMILY, METRICS, paired_intervals


_ARMS = ("A", "C", "LA", "LC", "LX")
_AWARE = ("C", "LC", "LX")
_PRIMARY = ("LC-LA", "LC-swap")
_LOGS = ("reference_logp", "reference_logp_per_token")


def _results(results, pair, arm, lengths):
    """Index both recipients and verify the ordered donor layout, including LX."""
    _require(isinstance(results, list), "Missing results")
    expected = {(0, "question_only"), (_DENSE, "dense")}
    expected.update({(72, "matched"), (72, "swapped")} if arm in _AWARE else {(72, "image_only")})
    found = {}
    for r in results:
        _require(isinstance(r, dict), "Invalid result")
        i, k, c = r.get("question"), r.get("budget"), r.get("condition")
        _require(type(i) is int and i in (0, 1) and type(k) is int and isinstance(c, str)
                 and (k, c) in expected and (k, c, i) not in found, "Unexpected or duplicate result")
        # score_answers sums FP32 log probabilities. Reject implausibly large
        # finite magnitudes before aggregation, even when all arms cancel.
        logp = r.get("reference_logp")
        _require(type(logp) in (int, float) and -float(np.finfo(np.float32).max) <= logp <= 0,
                 "Reference likelihood outside the scoring range")
        _check_result(r, pair[i], k)
        tokens = r["reference_tokens"]
        # offline.score_answers limits references to MAX_NEW = 16.
        _require(tokens <= 16 and lengths.setdefault(i, tokens) == tokens, "Invalid reference length")
        found[k, c, i] = r
    _require(len(found) == 2 * len(expected), "Missing condition or question")
    if arm in _AWARE:
        for i in (0, 1):
            own, swap = found[72, "matched", i], found[72, "swapped", i]
            _require(swap["sites"] == found[72, "matched", 1-i]["sites"], "Wrong ordered swap")
            if own["sites"] == swap["sites"]:
                _require(own["prediction"] == swap["prediction"]
                         and own["reference_logp"] == swap["reference_logp"],
                         "Different outputs for identical prompt and sites")
    else:
        _require(found[72, "image_only", 0]["sites"] == found[72, "image_only", 1]["sites"],
                 "Image-only selection changed between questions")
    return {(k, c): (found[k, c, 0], found[k, c, 1]) for k, c in expected}


def _panel(rows):
    _require(isinstance(rows, (list, tuple)) and rows, "Expected a nonempty paired panel")
    questions, lengths, indices, records = {}, {}, {}, {}
    for row in rows:
        _require(isinstance(row, dict), "Invalid image row")
        seed, arm, image = row.get("seed"), row.get("arm"), row.get("sha256")
        _require(type(seed) is int and seed in _SEEDS and arm in _ARMS
                 and isinstance(image, str) and image.strip(), "Invalid seed, arm or image")
        if "index" in row:
            index = row["index"]
            _require(type(index) is int and index >= 0 and indices.setdefault(image, index) == index,
                     "Inconsistent panel index")
        pair = _questions(row.get("questions"))
        _require(normalize(pair[0][1]) != normalize(pair[1][1]), "Expected two distinct answers")
        _require(questions.setdefault(image, pair) == pair, "Question, reference or target mismatch")
        group = records.setdefault((seed, arm), {})
        _require(image not in group, "Duplicate image in checkpoint")
        group[image] = _results(row.get("results"), pair, arm, lengths.setdefault(image, {}))
    n = len(questions)
    _require(not indices or (len(set(indices.values())) == n and all("index" in r for r in rows)),
             "Missing or duplicate panel index")
    _require(len(rows) == n * len(_ARMS) * len(_SEEDS), "Incomplete ten-checkpoint panel")
    images = sorted(questions)
    targets = [q[2] for image in images for q in questions[image]]
    cells = {}
    for (seed, arm), group in sorted(records.items()):
        for k, c in sorted(group[images[0]]):
            cells[seed, arm, k, c] = [r for image in images for r in group[image][k, c]]
    return targets, cells


def summarize_regions(rows):
    """Return aggregate fractions and nats. Positive differences favor the left side.

    conditions: seed/arm/budget/condition. selection: seed/arm/72. comparisons:
    seed/72/name, with question discordances and paired log-probability effects.
    contrasts: seed/72/name/metric. 'swap' subtracts the same arm's swapped
    inference from matched inference, including for LX. LC-swap_minus_C-swap
    and LC-swap_minus_LX-swap subtract two such effects within each image.
    LC-LA_minus_C-A compares the question-aware advantage under localized
    training with the caption-only advantage, on the same paired draws.
    Controls compare the ordinary K72 path with that checkpoint's text-only
    or dense path. Text-only has no targeting endpoint.

    All endpoints share 20,000 draws of whole images, ordered by fingerprint.
    Only LC-LA and LC-swap on the two binary endpoints in both seeds have
    family-wise 95% intervals. No seed pooling or confirmation decision.
    """
    targets, records = _panel(rows)
    n = len(targets) // 2
    values, conditions, means = {}, {}, {}
    for key, cell in records.items():
        name = "/".join(map(str, key))
        values[key], conditions[name] = _condition(cell)
        if key[2] == 72:
            means[name] = {metric: conditions[name][metric] for metric in METRICS}

    selection, comparisons, contrasts = {}, {}, {}
    columns, entries = [], []
    for seed in _SEEDS:
        prefix = f"{seed}/72/"
        own = {arm: (seed, arm, 72, "matched" if arm in _AWARE else "image_only") for arm in _ARMS}
        pairs = {f"{a}-{b}": (own[a], own[b]) for a, b in
                 (("LC", "LA"), ("LC", "C"), ("LA", "A"), ("LC", "LX"), ("C", "A"))}
        for arm, left in own.items():
            selection[f"{seed}/{arm}/72"] = _selection(records[left], targets)
            if arm in _AWARE:
                pairs[arm + "-swap"] = (left, (seed, arm, 72, "swapped"))
            pairs[arm + "-question_only"] = (left, (seed, arm, 0, "question_only"))
            pairs[arm + "-dense"] = (left, (seed, arm, _DENSE, "dense"))

        effects = {}
        for name, (left, right) in pairs.items():
            diff = values[left] - values[right]
            effects[name] = diff
            comparisons[prefix + name] = _comparison(records[left], records[right], diff)
        for first, second in (("LC-swap", "C-swap"), ("LC-swap", "LX-swap"), ("LC-LA", "C-A")):
            name = first + "_minus_" + second
            effects[name] = effects[first] - effects[second]
            comparisons[prefix + name] = {}

        for name, diff in effects.items():
            paired = diff.reshape(n, 2, 4).mean(axis=1)
            for j, metric in enumerate((*METRICS, *_LOGS)):
                if j == 0 and name.endswith("-question_only"):
                    continue
                entry = {"difference": float(paired[:, j].mean())}
                if metric in METRICS:
                    entry["primary"] = name in _PRIMARY
                    if entry["primary"]:
                        entry["discordance"] = float(np.abs(diff[:, j]).mean())
                    contrasts[prefix + name + "/" + metric] = entry
                else:
                    comparisons[prefix + name][metric] = entry
                columns.append(paired[:, j])
                entries.append(entry)

    _require(sum(row["primary"] for row in contrasts.values()) == FAMILY, "Incorrect primary family")
    intervals = paired_intervals(np.column_stack(columns))
    _require(np.isfinite(intervals).all(), "Nonfinite paired intervals")
    for entry, bounds in zip(entries, intervals, strict=True):
        entry["nominal_95"] = bounds[:2].tolist()
        if entry.get("primary"):
            entry["bonferroni_95"] = bounds[2:].tolist()
    return dict(status="exploratory", split="development", full_schedule=False, primary="mlp",
                exploratory_reasons=["Reused development panel and short training schedules"],
                image_count=n, seeds=list(_SEEDS), budgets=[72], dense=True, bootstrap_seed=42,
                draws=20_000, family_size=FAMILY, means=means, conditions=conditions,
                selection=selection, comparisons=comparisons, contrasts=contrasts)
