"""CPU-only audit of the four RefCOCO K72 gated rerun journals.

python -m tools.refcoco_gate_audit --pilot-dir PILOT --evidence-dir SAFE --output NEW.json

PILOT contains seed-42 and seed-43. SAFE contains the released replayfit
(#69) and pathway (#70) aggregates. Only bounded JSON and CSV are read.
No model, checkpoint, tokenizer or tracking-service dependency.
"""

import argparse
import csv
from hashlib import sha256
from io import StringIO
import json
import math
import os
from pathlib import Path
import re
from statistics import fmean, median


# Bind the historical reruns and controls, independently of user-supplied paths.
PINS = {
    "replayfit/trajectory.csv": "9e3664a084f8fc0c8e48ea9f0f48dfb61d0df0825914eb0cf5907f77fcafa6c4",
    "replayfit/summary.json": "4c65f56cdcb04c536ac67aa9880068ee3c24f2704c03225468b448394192b477",
    "pathway/report.json": "d55c1fd696ff89349b5f0ce2d1e7eaa73a4f0bfa8886ffc00b3dfd334b687afc",
}
FITS = tuple((s, a) for s in (42, 43) for a in "BD")
STEPS, LIMIT, EPS = 128, 1.0, 1e-6
PROBES = (1, 32, 64, 96, 128)
SCHEDULE = dict(dataset="refcoco", engineering=False, batch_size=64, grad_acc_steps=4,
                distill_steps=600, max_steps=2000, max_seq_len=128, max_grad_norm=LIMIT,
                lr=.0001, weight_decay=0., warmup_ratio=.03)
TERMS = ("matched", "wrong_image", "swapped", "sham", "feedforward_only", "attention_only", "identity")
TERMS += ("wrong_image_attention_only", "wrong_image_feedforward_only", "wrong_image_identity")
DIFFERENCES = (
    "matched-wrong_image", "matched-swapped", "matched-feedforward_only", "matched-sham",
    "matched-attention_only", "attention_only-wrong_image_attention_only",
    "feedforward_only-wrong_image_feedforward_only", "identity-wrong_image_identity",
)


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _read(path, pin=None):
    _check(path.is_file() and not any(p.is_symlink() for p in (path, *path.parents)), "Missing or linked input")
    with path.open("rb") as f:
        data = f.read((2 << 20)+1)
    _check(0 < len(data) <= 2 << 20, "Invalid input size")
    _check(pin is None or sha256(data).hexdigest() == pin, "Historical aggregate digest mismatch")
    return data


def _object(items):
    result = dict(items)
    _check(len(items) == len(result), "Duplicate JSON field")
    return result


def _json(blob):
    return json.loads(blob, object_pairs_hook=_object)


def _matches(d, **expected):
    _check(isinstance(d, dict) and all(type(d.get(k)) is type(v) and d[k] == v for k, v in expected.items()),
           "Wrong identity, schedule or scope")


def _number(x, low=0., high=1e30):
    _check(type(x) in (int, float) and low <= x <= high and math.isfinite(x), "Invalid numeric observation")
    return x


def _history(evidence):
    def sealed(name):
        return _read(evidence/name, PINS[name])

    rows = csv.DictReader(StringIO(sealed("replayfit/trajectory.csv").decode("utf8")))
    trajectory = {}
    for row in rows:
        key = int(row["seed"]), row["arm"], int(row["update"])
        _check(key not in trajectory, "Repeated reference update")
        trajectory[key] = tuple(_number(float(row[k])) for k in ("replay_preclip", "replay_loss", "replay_attention"))
    _check(set(trajectory) == {(s, a, j) for s, a in FITS for j in range(1, STEPS+1)}, "Wrong reference coverage")
    history = _json(sealed("replayfit/summary.json"))
    _matches(history, updates=STEPS)
    lookup = {(r["seed"], r["arm"]): r for r in history["runs"]}
    _check(len(history["runs"]) == len(FITS) and set(lookup) == set(FITS), "Wrong rerun roster")
    return trajectory, lookup, _json(sealed("pathway/report.json"))


def _gates(row, kind):
    return [_number(row[f"train/gates/{kind}_layer_{j}"], 0, 1) for j in range(0, 28, 4)]


def _journal(path, seed, arm, trajectory):
    raw = _read(path)
    _check(raw.endswith(b"\n") and raw.count(b"\n") == STEPS, "Incomplete or extra updates")
    rows = [_json(line) for line in raw.splitlines()]
    _check(len(rows) == STEPS, "Unexpected journal size")
    for j, row in enumerate(rows, 1):
        _matches(row, **{"train/step": j})
        norm, loss, ce = (_number(row[k]) for k in ("train/grad_norm", "train/loss", "train/ce_loss"))
        kl = _number(row["train/spatial_kl"], -1e-6)
        _check(math.isclose(loss, ce+kl, abs_tol=2e-5, rel_tol=2e-5), "Inconsistent CE plus spatial KL")
        _check(row["train/visual_length"] == 72 and row["train/decoder_length"] == 128,
               "Wrong visual or language length")
        peak = max(_gates(row, "attn"))
        _gates(row, "ff")
        _check((norm, loss, peak) == trajectory[seed, arm, j], "Rerun trajectory mismatch")
        delta = "train/parameter_delta_l2"
        _check((delta in row) == (j in (1, STEPS)), "Wrong displacement cadence")
        if delta in row:
            _check(_number(row[delta]) > 0, "Missing finite displacement")
        keys = {"probe/answer_head_grad", "probe/attention_gate"}
        if arm == "D":
            keys.add("probe/answer_question_grad")
        _check({k for k in row if k.startswith("probe/")} == (keys if j in PROBES else set()),
               "Wrong answer probe cadence")
        if j in PROBES:
            _check(all(_number(row[k]) > 0 for k in keys)
                   and abs(math.tanh(row["probe/attention_gate"]) - peak) < 1e-6, "Invalid answer probe")
    return rows


def _scale(norm):
    """Estimate from the logged preclip norm, before AdamW moment normalization."""
    return min(1., LIMIT/(norm+EPS))


def _window(rows):
    norms = [r["train/grad_norm"] for r in rows]
    factors = [_scale(g) for g in norms]
    return dict(first=rows[0]["train/step"], last=rows[-1]["train/step"], updates=len(rows),
                above_limit=sum(g > LIMIT for g in norms), norm_min=min(norms),
                norm_median=median(norms), norm_max=max(norms),
                median_scale_estimate=median(factors), median_contraction_pct=100*(1-median(factors)),
                mean_ce=fmean(r["train/ce_loss"] for r in rows),
                mean_spatial_kl=fmean(r["train/spatial_kl"] for r in rows),
                median_peak_abs_tanh_attention=median(max(_gates(r, "attn")) for r in rows),
                median_peak_abs_tanh_ff=median(max(_gates(r, "ff")) for r in rows))


def _fit(rows, reference):
    norms = [r["train/grad_norm"] for r in rows]
    total = _window(rows)
    _check(reference["replay_clipped"] == total["above_limit"] and reference["replay_end"] == rows[-1]["train/loss"]
           and reference["replay_peak_attention"] == max(max(_gates(r, "attn")) for r in rows),
           "Rerun summary mismatch")
    probes = []
    for j in PROBES:
        r = rows[j-1]
        probes.append(dict(update=j, answer_head_l2=r["probe/answer_head_grad"],
                           answer_question_last_parameter_l2=r.get("probe/answer_question_grad"),
                           peak_abs_tanh_attention=max(_gates(r, "attn")), peak_abs_tanh_ff=max(_gates(r, "ff"))))
    return dict(overall=total, windows_32=[_window(rows[i:i+32]) for i in range(0, STEPS, 32)],
                norm_l2_by_update=norms, scale_estimate_by_update=[_scale(g) for g in norms],
                first_max_update=norms.index(max(norms))+1,
                strict_exceedances={str(t): sum(g > t for g in norms) for t in (1, 10, 100, 1000)},
                parameter_delta_l2={str(j): rows[j-1]["train/parameter_delta_l2"] for j in (1, STEPS)},
                probes=probes)


def _visual(report):
    """Use the recorded simultaneous intervals. Do not rebootstrap or pool seeds."""
    _matches(report, study="pathways", split="development", partial=False, restricted=False, limit=None,
             update=STEPS, budget=72, images=1538, pairs=5068, recipients=10136, groups=769,
             available=[f"{s}-{a}" for s, a in FITS], missing=[])
    _matches(report["method"], primary="free_accuracy_iou_0.5", unit="whole_donor_group",
             weighting="equal_photo_after_pair_and_recipient_means", simultaneous="max_abs_standardized_deviation_95",
             draws=20000, seed=42, inference="diagnostic", sampler="PCG64", supported=830,
             family="all supported levels, contrasts, metrics and seeds at this update")
    _matches(report["execution"], parallel_score=True, scalar_shadow=True, reuse_vision=True)
    rows = [r for r in report["rows"] if r["metric"] == "accuracy"]
    lookup = {(r["seed"], r["arm"], r["term"]): r for r in rows}
    _check(len(lookup) == len(rows), "Duplicate pathway contrast")

    def effect(seed, arm, term, estimate):
        r = lookup[seed, arm, term]
        _matches(r, unit="pp", photos=1538)
        point = _number(r["estimate"], -100, 100)
        _check(math.isclose(point, estimate, abs_tol=1e-9), "Paired difference mismatch")
        if r["support"] == "constant":
            _check(r["sim_low"] is r["sim_high"] is None, "Unexpected constant interval")
            bounds = None
        else:
            _check(r["support"] == "supported", "Missing contrast support")
            bounds = [_number(r[k], -1000, 1000) for k in ("sim_low", "sim_high")]
            _check(bounds[0] <= point <= bounds[1], "Unordered interval")
        return dict(estimate_pp=point, simultaneous_95_pp=bounds)

    results = {}
    for seed, arm in FITS:
        levels = {}
        for term in TERMS:
            r = lookup[seed, arm, term]
            _matches(r, unit="percent", photos=1538)
            levels[term] = _number(r["estimate"], 0, 100)
        effects = {}
        for contrast in DIFFERENCES:
            left, right = contrast.split("-")
            effects[contrast] = effect(seed, arm, contrast, levels[left] - levels[right])
        interaction_pp = (effects["matched-wrong_image"]["estimate_pp"]
                          - effects["attention_only-wrong_image_attention_only"]["estimate_pp"])
        effects["wrong_ff_interaction"] = effect(seed, arm, "wrong_ff_interaction", interaction_pp)
        for role in ("identity", "feedforward_only"):
            _check(effects[f"{role}-wrong_image_{role}"]["estimate_pp"] == 0, "Failed no-attention control")
        _check(effects["matched-sham"]["estimate_pp"] == 0 and
               (arm != "B" or effects["matched-swapped"]["estimate_pp"] == 0), "Failed invariant control")
        results[f"{seed}-{arm}"] = dict(accuracy_pct=levels, contrasts=effects)
    interaction = {}
    for seed in (42, 43):
        term = "matched-wrong_image"
        d, b = (results[f"{seed}-{arm}"]["contrasts"][term]["estimate_pp"] for arm in "DB")
        interaction[str(seed)] = effect(seed, "D-B", term, d-b)
    return dict(decoder="fixed-cache", development_photos=1538, donor_groups=769, pairs=5068,
                recipients=10136, draws=20000, bootstrap_seed=42, supported_family=830,
                architecture="B uses image-only selection. D uses question-aware selection. "
                             "Both native gated readers have attention and feedforward paths enabled.",
                wrong_ff_interaction="Native matched minus wrong-image accuracy gap less the same gap "
                                     "under attention only. Positive means a larger native gap.",
                method="Equal photo weight after averaging directions and pairs. Simultaneous 95% intervals "
                       "over all supported #70 endpoints using whole donor groups. "
                       "Constant contrasts have no interval.",
                accuracy="Free box IoU at least 0.5. Differences are first minus second in percentage points.",
                fits=results, wrong_image_gap_D_minus_B=interaction)


def audit(pilot_dir, evidence_dir):
    """Validate the recovered cohort and produce a fixed, public-safe numeric projection."""
    trajectory, runs, pathways = _history(Path(evidence_dir))
    visual = _visual(pathways)
    fits = {}
    for seed in (42, 43):
        base = Path(pilot_dir)/f"seed-{seed}"
        protocol = _json(_read(base/"protocol.json"))
        _matches(protocol, **SCHEDULE, seed=seed, world_size=4, effective_batch=256, device_type="tpu",
                 sites=72, maps=4, distance=2)
        heads = set()
        for arm in "BD":
            run = base/f"seed-{seed}-{arm}"
            cfg = _json(_read(run/"config.json"))
            args = cfg["args"]
            common = dict(connector_type="gated", trainable_precision="fp32", cross_attn_every_n_layers=4,
                          selection_mode="image_only" if arm == "B" else "question_aware")
            _matches(args, **SCHEDULE, **common, arm=arm, seed=seed, device="tpu", fixed_padding=True,
                     check_answer_every=32, stop_after_updates=STEPS, diversity_loss_weight=0.)
            _matches(cfg["model_config"], **common, softwhere_topk_patches=72, softwhere_nms_min_dist=2,
                     num_foveal_tokens=4, llm_revision=protocol["llm_revision"])
            _check(re.fullmatch(r"[a-f0-9]{64}", args["head_digest"]), "Invalid initial selector")
            heads.add(args["head_digest"])
            rows = _journal(run/"metrics.jsonl", seed, arm, trajectory)
            fits[f"{seed}-{arm}"] = _fit(rows, runs[seed, arm])
        _check(len(heads) == 1, "Mismatched initial selectors")
    return dict(
        schema="refcoco_gated_replay_audit_v1", update=STEPS, schedule_updates=2000, budget=72,
        global_microbatch=64, accumulation=4, max_grad_norm=LIMIT, eps=EPS, optimizer="AdamW",
        history="PR #69 replacement gated fits. Each of 512 preclip norms, losses and peak attention "
                "magnitudes agrees with the archived replay trajectory. Arrays start at update 1.",
        training=fits, reader=visual,
        evidence_sha256=dict(rerun_trajectory=PINS["replayfit/trajectory.csv"],
                             rerun_summary=PINS["replayfit/summary.json"], pathways=PINS["pathway/report.json"]),
        caveats=[
            "The reported norm is the unscaled accumulated global L2 for answer CE plus spatial KL. "
            "Counts use strict > thresholds. Scale is estimated as min(1, 1/(norm+1e-6)) before rounding. "
            "Median contraction is 100 times one minus the median scale. This cannot determine AdamW displacement.",
            "Gate values are absolute tanh magnitudes across seven blocks. Probes use the logged rank's last "
            "microbatch in evaluation mode after the step. The question probe measures the last projection "
            "parameter. These probes cannot decompose the preclip training gradient.",
            "The recorded boundary displacements cover updates 1 and 128 only. No checkpoint was loaded. "
            "Intervals for the reader comparison come from #70. There is no inference over training updates.",
            "With attention disabled, the feedforward-only and identity comparisons have no visual input. "
            "Their wrong-image outputs could be reused after the first batch check. These are invariants.",
            "The reader comparisons use the fixed-cache decoding protocol on the complete development panel. "
            "Attention alone rarely produced correct boxes. Interpret the interaction in light of this floor.",
            "Replacing the image tests image dependence. Swapping sites within the same photo tests selection "
            "specificity. Neither comparison identifies a causal effect of clipping. Scalar parity remains open.",
        ],
    )


def write_summary(result, output):
    """Exclusive creation after validation. Never write inside an existing file."""
    path = Path(output)
    _check(path.name and ".." not in path.parts and not any(p.is_symlink() for p in (path, *path.parents)),
           "Unsafe output")
    blob = (json.dumps(result, sort_keys=True, allow_nan=False, indent=2)+"\n").encode("utf8")
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with os.fdopen(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "wb") as stream:
        stream.write(blob)
    return sha256(blob).hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--pilot-dir", required=True, type=Path)
    parser.add_argument("--evidence-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        result = audit(args.pilot_dir, args.evidence_dir)
        digest = write_summary(result, args.output)
    except (ArithmeticError, KeyError, IndexError, TypeError, ValueError, OSError, csv.Error, RecursionError):
        parser.error("Invalid or incomplete pilot evidence, or output unavailable")
    print(json.dumps({"verified_updates": 512, "fits": len(result["training"]), "summary_sha256": digest}))


if __name__ == "__main__":
    main()
