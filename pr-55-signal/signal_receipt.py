"""Authenticate fixed PR53 soft72 calibration probes for a post hoc PR55 analysis.

hydrate consumes panel.load(..., exposures=True) in original seed order.
Only audit is public. P stays in private memory and must never be serialized.
The decisions predate the five fits. Score alignment at these fixed choices
does not measure delivered training supervision, mediation or deployment gains.
"""

from collections import Counter
from hashlib import blake2b, sha256
from io import BytesIO
import json
from math import isfinite
import re

import numpy as np

from lookwhere import dense_budget_probes as probes
from lookwhere import dense_credit_eval as credit
from lookwhere import dense_credit_reference as reference
from lookwhere.dense_audit import digest
from lookwhere.dense_budget import layout
from lookwhere.dense_budget_report import audit_choice
from lookwhere.dense_live import ARMS


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _array(x, shape, dtype):
    _require(isinstance(x, np.ndarray) and x.shape == shape and x.dtype == dtype,
             "Invalid panel column")
    return x


def _hash(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def _object(pairs):
    obj = dict(pairs)
    _require(len(obj) == len(pairs), "Duplicate probe field")
    return obj


def _archive(seed, keys):
    """The completion pin authenticates run.json and scoring.json via _archive."""
    pin = credit._PROBE[seed]
    root, info, report = credit._archive(seed, "probe", pin)
    expected = dict(mode="budget-replay", role="probe", seed=seed, commit=reference._COMMIT,
                    calibrated=len(keys), calibration_order=digest(keys), world_size=4,
                    inference_batch=1, mask="eager_bounded", projection="dense", distance=2,
                    updates=0, sparse_update=0, ignore_index=255, tie=1e-6, robust=1e-4,
                    interventions=probes.PROBES, probe_sha256=reference._READOUT[seed],
                    score_sha256=[reference._SCORE[s] for s in (42, 43)],
                    reference_sha256=reference.PHYSICAL[seed])
    _require(all(info[k] == v for k, v in expected.items()), "Wrong PR53 probe design")
    pins = report["probes"]
    _require(isinstance(pins, list) and len(pins) == 4 and all(map(_hash, pins))
             and len(set(pins)) == 4, "Invalid probe shard pins")
    hashes = dict(receipt_sha256=pin, identity_sha256=digest(info),
                  scoring_sha256=digest(report), shard_sha256=pins.copy())
    return root, report["metrics"], hashes


def _records(root, hashes, keys):
    """Read each authenticated byte string once, in the original rank stride."""
    for rank, pin in enumerate(hashes["shard_sha256"]):
        raw = (root / f"probes-{rank}.jsonl").read_bytes()
        _require(sha256(raw).hexdigest() == pin, "PR53 probe shard checksum changed")
        stream = BytesIO(raw)
        for i in range(rank, len(keys), 4):
            line = stream.readline()
            _require(line, "Short PR53 probe shard")
            record = json.loads(line, object_pairs_hook=_object)
            _require(type(record["rank"]) is int and record["rank"] == rank
                     and record["identity"] == hashes["identity_sha256"]
                     and record["key"] == keys[i], "Incorrect probe rank, identity or order")
            group = record["probes"]
            _require(set(group) == set(probes.PROBES), "Incomplete probe methods")
            row = group["soft72"]
            _require(_hash(row["score_sha256"]) and all(
                group[m]["score_sha256"] == row["score_sha256"]
                for m in probes.PROBES if m.startswith("soft")), "Mismatched frozen score maps")
            yield i, row
        _require(not stream.read(1), "Extra PR53 probe rows")


def _losses(values):
    _require(type(values) is list and len(values) == 3 and all(
        type(v) in (float, int) and isfinite(v) and v >= 0 for v in values),
        "Invalid per-image CE evidence")


def _check(row, seed, key, original, pixels):
    """Rebuild slot, D2 eligibility, rejection priority and both CE thresholds."""
    draw = blake2b(f"{seed}:0:{key!r}".encode(), digest_size=16)
    t = int.from_bytes(draw.digest(), "big") % 72
    _require(all(type(row[k]) is int for k in ("step", "owner", "eligible", "valid"))
             and row["step"] == t and row["owner"] == t // 18 and row["valid"] == pixels
             and row["skip"] in (None, "no eligible neighbor", "exchange: illegal")
             and np.array_equal(row["original"], original), "Invalid PR53 K72 draw or support")
    proposal = row["skip"] != "no eligible neighbor"
    _require(all((k in row) == proposal for k in ("exchange", "replay", "alternative_score"))
             and type(row["mismatch"]) is bool, "Missing or unexpected proposal")
    if not row["skip"]:
        _require(type(row["slots"]) is int and type(row["changed"]) is int
                 and type(row["later_map"]) is bool, "Invalid suffix metadata")
    for field in ("original", "exchange", "replay"):
        if field in row:
            _require(type(row[field]) is list and len(row[field]) == 72
                     and all(type(v) is int and 0 <= v < 1369 for v in row[field]),
                     "Invalid K72 sites")
    _require(isfinite(row["original_score"]) and audit_choice(row, 72) == 72,
             "Incorrect PR53 eligibility or exclusion")
    probes.verify_pair(row, "soft72", pixels)
    _require(row["outcome"] == probes.classify(row), "Changed PR53 outcome")
    if row["skip"] is not None or not pixels:
        return False, False

    _losses(row["loss"])
    for field in ("masks", "features"):
        _require(len(row[field]) == 3 and all(map(_hash, row[field])), "Invalid branch fingerprints")
    if row["slots"] == 0:
        _require(all(row[k][1] == row[k][2] for k in ("loss", "masks", "features")),
                 "Different evidence for identical layouts")
    reversal = probes.reverse(row["loss"])
    _require(reversal == ("fp64" in row), "Wrong FP64 check support")
    if reversal:
        _losses(row["fp64"])
    return True, bool(probes.confirmed(row))


def _verify_arms(panel, p, pixels):
    # The PR55 outcome sign is the REPLAY preference on the confirmed rows.
    # A fitted arm can legitimately give either score ordering on that pair.
    n = len(pixels)
    idx = np.flatnonzero(p["robust"])
    t = p["step"][idx]
    before = p["sites"][idx, 0, t]
    alt = p["sites"][idx, 1, t]
    signs = np.zeros(n, np.int8)
    signs[idx] = np.sign(p["gain"][idx, 1])
    for name in ARMS:
        a = panel.arms[name]
        scores = _array(a["scores"], (n, 4, 1369), np.float32)
        sites = _array(a["sites"], (n, 72), np.int64)
        _require(np.isfinite(scores).all() and np.array_equal(a["pixels"], pixels)
                 and np.array_equal(_array(a["signs"], (n,), np.int8), signs),
                 "Different PR55 score, pixel or confirmation support")
        for i in idx:
            _require(np.array_equal(layout(scores[i], "soft72"), sites[i]),
                     "PR55 ordered picks disagree with stored scores")
        margins = np.zeros(n, np.float64)
        margins[idx] = (scores[idx, t // 18, alt].astype(np.float64)
                        - scores[idx, t // 18, before].astype(np.float64))
        _require(np.array_equal(_array(a["margins"], (n,), np.float64), margins),
                 "Different PR55 owner-score margins")
        signed = signs[idx] * margins[idx]
        metrics = panel.published["jobs"][name]["done"]["metrics"]
        _require(metrics["eval/confirmed"] == len(idx)
                 and metrics["eval/agreed"] == int((signed > 0).sum())
                 and metrics["eval/margin_ties"] == int((signed == 0).sum())
                 and metrics["eval/signed_margin"] == float(signed.mean()),
                 "PR55 published diagnostic mismatch")
    return len(ARMS) * len(idx)


def _hydrate(panel):
    seed = panel.seed
    _require(len(panel.keys) == 2019 and len(panel.scenes) == 2019 and len(set(panel.scenes)) == 2010,
             "Expected the full PR55 calibration panel")
    keys = credit._keys(panel.keys, seed, False)
    n = len(keys)
    frozen = panel.arms["frozen"]
    original = _array(frozen["sites"], (n, 72), np.int64)
    pixels = _array(frozen["pixels"], (n,), np.int64)
    targets = _array(panel.labels, (n, 1369), np.int16).max(axis=1) + 1
    crowded = targets >= 6
    _require(np.all((pixels >= 0) & (pixels <= 518**2))
             and np.array_equal(targets, frozen["targets"])
             and crowded.sum() == 810 and targets[crowded].sum() == 8489,
             "Invalid pixel or crowded support")

    root, metrics, hashes = _archive(seed, keys)
    p = dict(ok=np.zeros(n, bool), robust=np.zeros(n, bool),
             sites=np.repeat(original[:, None, :], 3, axis=1),
             step=np.full(n, -1, np.int64), gain=np.zeros((n, 2), np.float64))
    outcomes = Counter()
    changed = 0
    for i, row in _records(root, hashes, keys):
        ok, robust = _check(row, seed, keys[i], original[i], int(pixels[i]))
        outcomes[row["outcome"]] += 1
        changed += int(bool(row.get("changed")))
        p["step"][i] = row["step"]
        if ok:
            p["ok"][i] = True
            p["robust"][i] = robust
            p["sites"][i, 1:] = row["exchange"], row["replay"]
            a, b, c = row["loss"]
            p["gain"][i] = a - b, a - c

    ok, robust = p["ok"], p["robust"]
    counts = dict(images=n, no_neighbor=outcomes["no eligible neighbor"],
                  conflict=outcomes["exchange: illegal"], void=outcomes["void"],
                  legal=int(ok.sum()) + outcomes["void"], ok=int(ok.sum()), ties=outcomes["tie"],
                  accepted=int(ok.sum()) - outcomes["tie"], changed=changed,
                  exchange_only=outcomes["exchange_only"], replay_only=outcomes["replay_only"],
                  reversed=outcomes["exchange_only"] + outcomes["replay_only"],
                  robust=int(robust.sum()), crowded=int(crowded.sum()),
                  crowded_components=int(targets[crowded].sum()), crowded_ok=int((ok & crowded).sum()),
                  crowded_robust=int((robust & crowded).sum()))
    _require((p["step"] >= 0).all() and sum(outcomes.values()) == n
             and counts["legal"] + counts["no_neighbor"] + counts["conflict"] == n
             and metrics["audit/exact"] == 1 and metrics["probe/attempted"] == n * len(probes.PROBES)
             and counts["robust"] == credit._CONFIRMED[seed]
             and all(metrics["soft72/" + k] == counts[k] for k in ("legal", "changed", "reversed", "robust")),
             "PR53 aggregate or confirmation count mismatch")
    counts["arm_checks"] = _verify_arms(panel, p, pixels)
    return p, {**counts, **hashes}


def hydrate(panel) -> tuple[dict[str, np.ndarray], dict]:
    """Return (P, audit) for one seed. P includes all 2,019 rows in panel order.

    ok includes legal nonvoid ties. For all other rows the three layouts
    duplicate the original and gains are zero. step always holds the drawn
    zero-based K72 slot. gain is original CE minus exchange and replay CE,
    respectively, in nats per valid pixel. Positive favors the alternative.
    Subtraction uses float64 on the stored FP32 losses. The separate FP64
    check only determines confirmation of changed-set reversals with both
    absolute margins strictly above 1e-4 in both precisions and matching signs.

    Audit counts cover the full calibration panel unless prefixed crowded.
    changed includes legal voids, matching the PR53 receipt. accepted drops
    joint ties at 1e-6. arm_checks counts confirmed rows times five fits.
    """
    try:
        return _hydrate(panel)
    except (KeyError, TypeError, IndexError, AttributeError, OSError, OverflowError,
            json.JSONDecodeError, UnicodeError):
        raise ValueError("Missing or malformed PR53/55 signal evidence") from None
