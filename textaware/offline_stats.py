"""Aggregate the short TextAware pilot on paired development questions only.

All rates and paired effects are fractions. Each image contributes two questions
with equal weight. Log probabilities are in nats, averaged across questions
after optional per-answer length normalization. Contrasts are left minus right.
Only the original paired_stats family has multiplicity-adjusted intervals.
No prompt, prediction, image key, patch ID or per-image effect is returned.
"""

import math
from statistics import fmean

import numpy as np

from .localized import normalize, validate_pair
from .paired_stats import BUDGETS, CONNECTORS, METRICS, analyze, paired_intervals


_SEEDS = (42, 43)
_ARMS = ("A", "B", "C", "D")
_GRID = 37
_DENSE = _GRID**2


def _require(valid, message):
    if not valid:
        raise ValueError(message)


def _questions(questions):
    _require(isinstance(questions, list) and len(questions) == 2 and all(
        isinstance(q, dict) and isinstance(q.get("target"), list)
        and isinstance(q.get("question"), str) and isinstance(q.get("answer"), str)
        for q in questions), "Invalid question pair")
    validate_pair(questions)
    return tuple((q["question"], q["answer"], frozenset(q["target"])) for q in questions)


def _sites(sites, k):
    _require(isinstance(sites, list) and len(sites) == k
             and all(type(i) is int and 0 <= i < _DENSE for i in sites) and len(set(sites)) == k,
             "Invalid site list")
    if k == _DENSE:
        _require(sites == list(range(_DENSE)), "Expected raster-order dense sites")
    elif k:
        # At all supported budgets even (K-1)*9 < 1369, so D2 cannot exhaust.
        points = {divmod(i, _GRID) for i in sites}
        _require(not any((y + dy, x + dx) in points for y, x in points
                         for dy, dx in ((0, 1), (1, -1), (1, 0), (1, 1))),
                 "Sites violate D2 spacing")


def _check_result(row, question, k):
    _, answer, target = question
    _sites(row.get("sites"), k)
    _require(row.get("hit") is bool(target.intersection(row["sites"])), "Inconsistent target hit")
    prediction = row.get("prediction")
    _require(isinstance(prediction, str) and row.get("correct") is (normalize(prediction) == normalize(answer)),
             "Inconsistent normalized answer")
    logp, tokens = row.get("reference_logp"), row.get("reference_tokens")
    _require(type(tokens) is int and tokens > 0 and type(logp) in (float, int)
             and math.isfinite(logp) and logp <= 0, "Invalid reference likelihood")


def _index(rows, budgets):
    """Validate the complete factorial panel before computing any summaries."""
    _require(isinstance(rows, (tuple, list)) and rows, "Expected nonempty development rows")
    questions, lengths, cells = {}, {}, {}
    dense = None
    for row in rows:
        _require(isinstance(row, dict), "Invalid image row")
        seed, arm, image = row.get("seed"), row.get("arm"), row.get("sha256")
        _require(type(seed) is int and seed in _SEEDS and arm in _ARMS
                 and isinstance(image, str) and image.strip(), "Invalid seed, arm or image identity")
        pair = _questions(row.get("questions"))
        _require(questions.setdefault(image, pair) == pair, "Question or target mismatch across arms")
        results = row.get("results")
        _require(isinstance(results, list) and all(isinstance(r, dict) for r in results),
                 "Invalid result list")
        if dense is None:
            dense = any(r.get("condition") == "dense" for r in results)
        aware = arm in ("C", "D")
        conditions = ("matched", "swapped") if aware else ("image_only",)
        expected = {(k, c) for k in budgets for c in conditions} | {(0, "question_only")}
        if dense:
            expected.add((_DENSE, "dense"))
        found = {}
        for r in results:
            i, k, c = r.get("question"), r.get("budget"), r.get("condition")
            _require(type(i) is int and i in (0, 1) and type(k) is int and isinstance(c, str)
                     and (k, c) in expected and (k, c, i) not in found, "Unexpected or duplicate result")
            _check_result(r, pair[i], k)
            tokens = r["reference_tokens"]
            _require(lengths.setdefault((image, i), tokens) == tokens, "Reference token count changed")
            found[k, c, i] = r
        _require(len(found) == 2 * len(expected), "Incomplete question, budget or control")
        for k in budgets:
            if not aware:
                _require(found[k, "image_only", 0]["sites"] == found[k, "image_only", 1]["sites"],
                         "Image-only sites depend on the question")
                continue
            for i in (0, 1):
                own, swap = found[k, "matched", i], found[k, "swapped", i]
                _require(swap["sites"] == found[k, "matched", 1-i]["sites"], "Wrong ordered swap")
                if own["sites"] == swap["sites"]:
                    _require(own["prediction"] == swap["prediction"]
                             and own["reference_logp"] == swap["reference_logp"],
                             "Same prompt and ordered sites produced different outputs")
        for k, c in expected:
            group = cells.setdefault((seed, arm, k, c), {})
            _require(image not in group, "Duplicate image within a seed and arm")
            group[image] = (found[k, c, 0], found[k, c, 1])
    images = sorted(questions)
    _require(len(rows) == len(images) * len(_SEEDS) * len(_ARMS)
             and all(len(group) == len(images) for group in cells.values()),
             "Expected the same images for all eight checkpoints")
    return images, questions, cells, dense


def _condition(records):
    """Records in canonical image order, question zero then one per image."""
    values = np.array([(r["hit"], r["correct"], r["reference_logp"],
                        r["reference_logp"] / r["reference_tokens"]) for r in records], dtype=float)
    means = values.mean(axis=0)
    stats = dict(questions=len(records), answer_accuracy=float(means[1]),
                 blank_rate=fmean(not r["prediction"].strip() for r in records),
                 normalized_blank_rate=fmean(not normalize(r["prediction"]) for r in records),
                 reference_logp=float(means[2]), reference_logp_per_token=float(means[3]))
    if records[0]["budget"]:
        stats["target_recall"] = float(means[0])
    return values, stats


def _selection(records, targets):
    """Compare the two ordered own layouts once per image, and both target directions."""
    same_order = same_set = 0
    jaccard, own, other = [], [], []
    for i in range(0, len(records), 2):
        x, y = records[i]["sites"], records[i+1]["sites"]
        left, right = set(x), set(y)
        same_order += x == y
        same_set += left == right
        jaccard.append(len(left & right) / len(left | right))
        for j, a, b in ((i, left, right), (i+1, right, left)):
            own.append(len(a & targets[j]))
            other.append(len(b & targets[j]))
    return dict(images=len(jaccard), unchanged_order=same_order, unchanged_set=same_set,
                order_only=same_set - same_order, mean_jaccard=fmean(jaccard),
                questions=len(own), mean_own_target_sites=fmean(own), mean_other_target_sites=fmean(other),
                own_more=sum(a > b for a, b in zip(own, other)),
                other_more=sum(a < b for a, b in zip(own, other)),
                own_only_hits=sum(a > 0 and b == 0 for a, b in zip(own, other)),
                other_only_hits=sum(b > 0 and a == 0 for a, b in zip(own, other)))


def _comparison(left, right, diff):
    """Raw and normalized prediction changes and signed binary discordances."""
    changes = sum(normalize(x["prediction"]) != normalize(y["prediction"]) for x, y in zip(left, right))
    out = dict(questions=len(left), prediction_changes=changes, prediction_change_rate=changes / len(left),
               raw_prediction_changes=sum(x["prediction"] != y["prediction"] for x, y in zip(left, right)))
    for j, name in enumerate(METRICS):
        if j == 0 and not right[0]["budget"]:
            continue
        delta = diff[:, j]
        wins, losses = int((delta > 0).sum()), int((delta < 0).sum())
        # Opposite question effects are two discordances but a tied image.
        pairs = delta.reshape(-1, 2)
        net = pairs.sum(axis=1)
        out[name] = dict(wins=wins, losses=losses, discordant=wins + losses,
                         discordant_images=int(np.any(pairs != 0, axis=1).sum()),
                         win_images=int((net > 0).sum()), loss_images=int((net < 0).sum()),
                         tie_images=int((net == 0).sum()), difference=float(delta.mean()))
    return out


def summarize(rows, budgets=(72,)):
    """Return exploratory paired_stats results plus aggregate development diagnostics.

    conditions and selection use seed/arm/budget[/condition]. Comparisons use
    seed/budget/contrast, e.g. C-A, C-swap, C-question_only or C-dense.
    Selection compares the two questions once per image. Each target is
    scored against its own layout and the opposite layout. Wins and losses
    count question outcomes, *_images counts use the net image direction.
    Blank means whitespace-only. Prediction changes use normalized text
    unless labeled raw. The bootstrap uses sorted image fingerprints.
    The interaction is (D-B) minus (C-A). Reference intervals are descriptive
    paired 95% intervals, using the same image order and RNG as paired_stats.
    """
    _require(isinstance(budgets, (list, tuple)) and all(type(k) is int and k in BUDGETS for k in budgets)
             and len(set(budgets)) == len(budgets) and 72 in budgets, "Invalid development budgets")
    images, questions, cells, dense = _index(rows, budgets)
    targets = [q[2] for image in images for q in questions[image]]
    scores, values, records, conditions = {}, {}, {}, {}
    for key in sorted(cells):
        records[key] = [r for image in images for r in cells[key][image]]
        values[key], conditions["/".join(map(str, key))] = _condition(records[key])
        scores[key] = values[key][:, :2].reshape(len(images), 2, 2)
    report = analyze(scores, primary="mlp", seeds=_SEEDS, connectors=CONNECTORS, budgets=budgets,
                     images=images, minimum_gain=.05, eligible=False)
    del report["images"]
    selection, comparisons, effects = {}, {}, {}

    def contrast(name, left, right):
        diff = values[left] - values[right]
        comparisons[name] = _comparison(records[left], records[right], diff)
        effects[name] = diff[:, 2:].reshape(len(images), 2, 2).mean(axis=1)

    for seed in _SEEDS:
        for k in budgets:
            prefix = f"{seed}/{k}/"
            for baseline, aware in CONNECTORS.values():
                image_only, matched = (seed, baseline, k, "image_only"), (seed, aware, k, "matched")
                contrast(prefix + aware + "-" + baseline, matched, image_only)
                contrast(prefix + aware + "-swap", matched, (seed, aware, k, "swapped"))
                for key in (image_only, matched):
                    arm = key[1]
                    selection[f"{seed}/{arm}/{k}"] = _selection(records[key], targets)
                    contrast(prefix + arm + "-question_only", key, (seed, arm, 0, "question_only"))
                    if dense:
                        contrast(prefix + arm + "-dense", key, (seed, arm, _DENSE, "dense"))
            name = prefix + "interaction"
            comparisons[name] = {}
            effects[name] = effects[prefix + "D-B"] - effects[prefix + "C-A"]

    bounds = paired_intervals(np.column_stack(list(effects.values())))
    for i, (name, effect) in enumerate(effects.items()):
        for j, label in enumerate(("reference_logp", "reference_logp_per_token")):
            comparisons[name][label] = dict(difference=float(effect[:, j].mean()),
                                            nominal_95=bounds[2*i+j, :2].tolist())
    report.update(conditions=conditions, selection=selection, comparisons=comparisons,
                  seeds=list(_SEEDS), budgets=list(budgets), dense=dense, full_schedule=False)
    return report
