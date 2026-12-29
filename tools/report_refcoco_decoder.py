"""Verify the full development replay, then publishable aggregates only.

python -m tools.report_refcoco_decoder --root NEW --original K72 \
  --data-dir MANIFESTS --output NEW_SUMMARY.json

Private inputs never enter a tracking run. Seal and independently check every
batch before the bootstrap. Nonzero exit after a successful write signals a
difference from the historical fixed-cache outcomes.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from tools import refcoco_decoder_stats as stats
from tools import verify_refcoco_decoder as verifier


def first_difference(left, right):
    """One-based position, with 0 reserved for equal sequences through termination."""
    for position, (a, b) in enumerate(zip(left, right), 1):
        if a != b:
            return position
    return 0 if len(left) == len(right) else min(len(left), len(right)) + 1


def summarize(rows, photo_count):
    """Check the second reduction against the independent rational arithmetic verifier."""
    dx = np.zeros((photo_count, 4), dtype=np.float64)
    lengths = np.zeros(photo_count, dtype=int)
    totals = np.zeros((photo_count, 4, 5), dtype=np.float64)
    frontiers = np.zeros((2, 24), dtype=int)
    counts = np.zeros((photo_count, 2, 2), dtype=int)
    extras = [Counter() for _ in range(2)]
    seen = set()
    for row in rows:
        i = row["photo"]
        key = (i, row["pair"], row["side"])
        if (type(i) is not int or not 0 <= i < photo_count or type(key[1]) is not int or key[1] < 0
                or type(key[2]) is not int or key[2] not in (0, 1) or key in seen):
            raise ValueError("Unexpected observation")
        seen.add(key)
        lengths[i] += 1
        for col, name in enumerate(stats.COLUMNS):
            dec, cond = name.split("_")
            pred = row[cond][dec]
            dx[i, col] += pred["correct"]
            totals[i, col] += [pred["iou"], pred["invalid"], pred["at_limit"],
                               pred["eos"] is not None, len(pred["tokens"])]
        for c, cond in enumerate(verifier.CONDITIONS):
            a, b = (row[cond][d] for d in ("scalar", "fixed"))
            pos = first_difference(a["tokens"], b["tokens"])
            if pos:
                frontiers[c, pos-1] += 1
            counts[i, c, 0] += b["correct"] - a["correct"]
            counts[i, c, 1] += b["correct"] != a["correct"]
            extras[c].update(scalar_correct=a["correct"], fixed_correct=b["correct"],
                             scalar_invalid=a["invalid"], fixed_invalid=b["invalid"],
                             correct_both=a["correct"] and b["correct"],
                             incorrect_both=not a["correct"] and not b["correct"],
                             stop_at_cap_scalar=a["at_limit"] and a["eos"] is not None,
                             stop_at_cap_fixed=b["at_limit"] and b["eos"] is not None)
    if (photo_count <= 0 or np.any(lengths <= 0) or np.any(lengths % 2)
            or any((i, j, 1-side) not in seen for i, j, side in seen)):
        raise ValueError("Incomplete photographic panel")
    props = dx / lengths[:, None]
    mean = np.mean(totals / lengths[:, None, None], axis=0)
    aux = {}
    for col, name in enumerate(stats.COLUMNS):
        iou, invalid, at_limit, eos, tokens = mean[col]
        aux[name] = dict(mean_iou=iou, invalid_pct=100*invalid, at_limit_pct=100*at_limit,
                         stop_pct=100*eos, mean_tokens=tokens)
    by_condition = {}
    for c, name in enumerate(verifier.CONDITIONS):
        net, disagree = counts[:, c, :].T
        by_condition[name] = dict(
            first_differing_token=frontiers[c].tolist(), **extras[c],
            photos_with_disagreement=int((disagree > 0).sum()),
            balanced_changes_within_photo=int(((net == 0) & (disagree > 0)).sum()),
            positive_photos=int((net > 0).sum()), negative_photos=int((net < 0).sum()),
            photo_weighted_disagreement_pct=float(100*np.mean(disagree / lengths)),
        )
    a, b = dx[:, 0]-dx[:, 1], dx[:, 2]-dx[:, 3]
    return props, dict(
        outcomes=aux, conditions=by_condition,
        effect_reversals_within_photo=int((a*b < 0).sum()),
        effect_changed_within_photo=int((a != b).sum()),
        effect_to_or_from_zero_within_photo=int(((a == 0) != (b == 0)).sum()))


def _rows(root, tag, job, seal):
    digests = []
    for rank, count in enumerate(job["batch_counts"]):
        for batch in range(count):
            path = root/tag/f"rank-{rank}"/f"batch-{batch:06d}.json"
            content = verifier._bytes(path, digests=digests)
            yield from verifier._parse(content)["rows"]
    if verifier._fp(digests) != seal["cells"][tag]["sha256"]:
        raise ValueError("Replay changed during analysis")


def _exact_effects(fit, effects):
    """Reconcile floating-point bootstrap centers with photo-wise rational sums."""
    for name, value in effects.items():
        effect = fit[name]
        if not math.isclose(effect["estimate"], value, abs_tol=1e-10, rel_tol=0):
            raise ValueError("Photo average differs from independent reduction")
        effect.update(estimate=value, sign=int(value > 0) - int(value < 0))
        if "abs_estimate" in effect:
            effect["abs_estimate"] = abs(value)
    fit["sign_reversal"] = fit["scalar_ms"]["sign"] * fit["fixed_ms"]["sign"] == -1
    fit["effect_to_or_from_zero"] = (fit["scalar_ms"]["sign"] == 0) != (fit["fixed_ms"]["sign"] == 0)


def analyze(root, original, data_dir, *, registration_sha256=None):
    checked = verifier.verify(root, original, data_dir, registration_sha256=registration_sha256)
    root = Path(root)
    job = verifier._parse(verifier._bytes(root/"registration.json"))
    seal = verifier._parse(verifier._bytes(root/"complete.json"))
    if (verifier._fp(job) != checked["registration_sha256"] or
            verifier._fp(seal) != checked["seal_sha256"]):
        raise ValueError("Replay metadata changed")
    cells, details = {}, {}
    for tag in stats.TAGS:
        cells[tag], details[tag] = summarize(_rows(root, tag, job, seal), stats.PHOTOS)
    result = stats.analyze(cells)
    for tag, fit in result["cells"].items():
        independent = checked["cells"][tag]
        for name, value in independent["accuracy_pct"].items():
            if not math.isclose(fit["accuracy_pct"][name], value, abs_tol=1e-10, rel_tol=0):
                raise ValueError("Photo accuracy differs from independent reduction")
        _exact_effects(fit, independent["effects_pp"])
        for cond, counts in independent["recipient_counts"].items():
            item = details[tag]["conditions"][cond]
            if (sum(item["first_differing_token"]) != counts["tokens_changed"]
                    or item["scalar_correct"] - item["fixed_correct"] != counts["lost"] - counts["gained"]
                    or item["correct_both"] + item["incorrect_both"] + counts["correct_changed"]
                    != checked["recipients_per_fit"]):
                raise ValueError("Recipient census mismatch")
        fit.update(details[tag], recipient_counts=independent["recipient_counts"])
    result["verification"] = {k: v for k, v in checked.items() if k != "cells"}
    result["versions"] = job["versions"]
    result["checkpoints"] = job["checkpoints"]
    result["exact_token_parity"] = not any(
        counts["tokens_changed"] for fit in result["cells"].values()
        for counts in fit["recipient_counts"].values())
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "original", "data-dir", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--registration-sha256", help="Precommitted canonical replay fingerprint")
    args = parser.parse_args(argv)
    report = analyze(args.root, args.original, args.data_dir, registration_sha256=args.registration_sha256)
    data = (json.dumps(report, allow_nan=False, indent=2, sort_keys=True) + "\n").encode()
    with args.output.open("xb") as stream:
        stream.write(data)
    print("Verified judgments", report["verification"]["paired_judgments"],
          "summary SHA256", hashlib.sha256(data).hexdigest())
    return int(not report["verification"]["fixed_metrics_reproduced"])


if __name__ == "__main__":
    raise SystemExit(main())
