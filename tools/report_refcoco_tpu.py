"""Build the independent PR 69 RefCOCO TPU training report with no model imports.

python -m tools.report_refcoco_tpu --root RUNS --output NEW_FOLDER
python -m tools.report_refcoco_tpu --root RUNS --verify EXISTING_FOLDER

Only distill.jsonl, config.json and metrics.jsonl are read under the run root.
Optional --checkpoint-digests and --expected-digests accept separate JSON maps
from scope/seed/arm/optimizer-update to SHA256, e.g. pilot/42/C/128.
Comparing two receipts cannot rehash weights or prove a clean exit.
Pass --gate-audit with the separate pinned gate report's audit.json for context.
Use --require-complete to require every selected history at its target.
"""

import argparse
import csv
import hashlib
import json
import math
import re
from io import BytesIO, StringIO
from pathlib import Path
from statistics import fmean, median

import matplotlib as mpl
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle


SCOPES = ("pilot", "eng", "small")
SEEDS = (42, 43)
ARMS = ("A", "C", "X", "B", "D")
NAMES = dict(S="Distillation", A="Image MLP", C="Recipient MLP", X="Donor MLP",
             B="Image gated", D="Recipient gated")
LABELS = {"pilot": "Independent TPU fit", "eng": "32-image engineering", "small": "4-photo smoke"}
GATE_SHA256 = "95c15c3db425c67c7510cec3def750e7a106a4aa4d898428278328dca44fc47e"
COMMON = {"train/step", "train/spatial_kl", "perf/step_ms", "perf/imgs_per_sec"}
ALIGN = {"train/" + k for k in ("loss", "ce_loss", "diversity_loss", "text_length", "decoder_length",
                               "trainable_parameters", "visual_length", "grad_norm", "lr")}
DELTA = "train/parameter_delta_l2"
PROBES = ("probe/answer_head_grad", "probe/answer_question_grad", "probe/attention_gate")
LAYERS = tuple(range(0, 28, 4))
GATES = {f"train/gates/{kind}_layer_{i}" for i in LAYERS for kind in ("attn", "ff")}


def _check(ok, msg):
    if not ok:
        raise ValueError(msg)


def _sha(blob):
    return hashlib.sha256(blob).hexdigest()


def _digest(s):
    return isinstance(s, str) and bool(re.fullmatch("[0-9a-f]{64}", s))


def _object(pairs):
    obj = dict(pairs)
    _check(len(obj) == len(pairs), "Duplicate field")
    return obj


def _decode(blob):
    try:
        obj = json.loads(blob, object_pairs_hook=_object)
        _check(type(obj) is dict, "Expected object")
        return obj
    except (ValueError, RecursionError):
        raise ValueError("Invalid or duplicate JSON field") from None


def _read(path, missing=False):
    _check(not path.is_symlink(), "Symlinked input")
    if missing and not path.exists():
        return None
    _check(path.is_file() and path.stat().st_size <= 16 << 20, "Invalid input file")
    return path.read_bytes()


def _lines(blob):
    if not blob:
        return []
    _check(blob.endswith(b"\n"), "Torn history, retry once the writer has finished")
    return [_decode(line) for line in blob.splitlines()]


def _number(v):
    return type(v) in (int, float) and abs(v) < 1e100 and math.isfinite(v)


def _integer(v, lo=1):
    return type(v) is int and lo <= v <= 1_000_000


def _matches(d, **fields):
    _check(isinstance(d, dict) and all(type(d.get(k)) is type(v) and d[k] == v for k, v in fields.items()),
           "Config disagrees with scope, model or arm")


def _config(blob, scope, seed, arm):
    cfg = _decode(blob)
    args, model = cfg.get("args"), cfg.get("model_config")
    gated = arm in "BD"
    common = dict(connector_type="gated" if gated else "mlp",
                  selection_mode="question_aware" if arm in "CXD" else "image_only",
                  trainable_precision="fp32", softwhere_variant="v10", softwhere_agg="max",
                  cross_attn_every_n_layers=4)
    _matches(args, **common, arm=arm, seed=seed, dataset="refcoco", device="tpu", llm="qwen3",
             fixed_padding=True, resampler="softwhere", nms_min_dist=2)
    _matches(model, **common, softwhere_topk_patches=72, softwhere_nms_min_dist=2,
             num_foveal_tokens=4, image_size=518, vision_grid_size=37,
             llm_model_name="Qwen/Qwen3-1.7B", llm_revision="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
             vision_model_name="vit_base_patch14_reg4_dinov2.lvd142m")
    _check(type(args.get("engineering")) is bool and
           args["engineering"] == (scope != "pilot"), "Wrong partition flag")
    _check(_digest(args.get("head_digest")), "Missing selector digest")
    keys = ("batch_size", "grad_acc_steps", "max_steps", "distill_steps", "max_seq_len")
    _check(all(_integer(args.get(k)) for k in keys) and args["batch_size"] % 4 == 0
           and _integer(args.get("check_answer_every"), 0), "Invalid batch or schedule")
    a = {k: args[k] for k in (*keys, "head_digest", "check_answer_every", "engineering")}
    for k, v in dict(lr=1e-4, weight_decay=0., warmup_ratio=.03, max_grad_norm=1.,
                     diversity_loss_weight=0.).items():
        _check(_number(args.get(k)) and args[k] == v, "Wrong optimizer or objective")
    stop = args.get("stop_after_updates")
    _check(stop is None or _integer(stop, 0) and stop <= a["max_steps"], "Invalid pause")
    a["limit"] = stop or a["max_steps"]
    a["batch"] = a["batch_size"] * a["grad_acc_steps"]
    if scope == "pilot":
        _matches(a, distill_steps=600, max_steps=2000, batch=256, max_seq_len=128)
    else:
        _matches(a, distill_steps=2, max_steps=128, batch=8 if scope == "eng" else 4, max_seq_len=128)
    _check(a["limit"] <= 128, "Alignment extends beyond the reporting boundary")
    return a


def _lr(step, horizon):
    warm = int(.03 * horizon)
    if step <= warm:
        return 1e-8 + (1e-4 - 1e-8) * step / warm
    return 1e-6 + 9.9e-5 * (1 + math.cos(math.pi*(step-warm)/(horizon-warm))) / 2


def _validate(rows, arm, batch, cfg=None):
    """Check the exact fixed-padding RefCOCO log schema before exporting any values."""
    for j, row in enumerate(rows, 1):
        _check(all(_number(v) for v in row.values()) and type(row.get("train/step")) is int
               and row["train/step"] == j, "Invalid scalar or missing, duplicate or reordered update")
        _check(COMMON <= row.keys() and row["train/spatial_kl"] >= -1e-6, "Missing or invalid KL")
        ms, speed = row["perf/step_ms"], row["perf/imgs_per_sec"]
        _check(ms > 0 and speed > 0 and math.isclose(ms * speed, 1000 * batch, rel_tol=1e-10),
               "Timing disagrees with effective batch")
        if arm == "S":
            _check(row.keys() == COMMON, "Unexpected distillation fields")
            continue
        gated = arm in "BD"
        cadence = cfg["check_answer_every"]
        expected = COMMON | ALIGN | (GATES if gated else set())
        if j in (1, cfg["limit"]) or DELTA in row:
            expected.add(DELTA)
            _check(row.get(DELTA, 0) > 0, "Missing boundary change")
        if j == 1 or (j % cadence == 0 if cadence else PROBES[0] in row):
            expected.add(PROBES[0])
            if arm in "CXD":
                expected.add(PROBES[1])
            if gated:
                expected.add(PROBES[2])
        _check(expected == row.keys(), "Wrong gate, probe cadence or metric keys")
        _check(all(row[k] > 0 for k in PROBES if k in row), "Failed answer probe")
        _check(row["train/grad_norm"] >= 0 and row["train/ce_loss"] >= 0 and
               math.isclose(row["train/loss"], row["train/ce_loss"] + row["train/spatial_kl"],
                            abs_tol=2e-5, rel_tol=2e-5), "Loss or gradient inconsistent")
        _check(row["train/visual_length"] == 72 and 0 < row["train/text_length"] <= cfg["max_seq_len"]
               and row["train/decoder_length"] == cfg["max_seq_len"] + (0 if gated else 71)
               and type(row["train/trainable_parameters"]) is int and 0 < row["train/trainable_parameters"] < 10**9, "Wrong token or parameter count")
        _check(row["train/trainable_parameters"] == rows[0]["train/trainable_parameters"]
               and math.isclose(row["train/lr"], _lr(j, cfg["max_steps"]), rel_tol=1e-7, abs_tol=1e-12),
               "Parameters changed or scheduler drift")
        if gated:
            _check(all(0 <= row[k] <= 1 for k in GATES), "Invalid tanh magnitude")
            if PROBES[2] in row:
                _check(abs(math.tanh(row[PROBES[2]]) - _gate(row, "attn")[0]) < 1e-6,
                       "Raw probe disagrees with attention gates")


def _gate(row, kind):
    return max((row[f"train/gates/{kind}_layer_{i}"], i) for i in LAYERS)


def _summary(rows, info):
    n, target, arm = len(rows), info["target"], info["arm"]
    info.update(updates=n, state="logged" if n and n == target else "partial" if n else "missing")
    if not n:
        return
    tail = rows[-32:]
    info.update(tail_n=len(tail), first_kl=rows[0]["train/spatial_kl"], final_kl=rows[-1]["train/spatial_kl"],
                mean_kl=fmean(r["train/spatial_kl"] for r in tail), exposures=n*info["batch"])
    if n > 5:
        ms = [r["perf/step_ms"] for r in rows[5:]]
        info.update(step_p50_ms=median(ms), tracker_examples_s=1000*info["batch"]/fmean(ms),
                    timed_updates=len(ms))
    if arm == "S":
        return
    info.update(mean_ce=fmean(r["train/ce_loss"] for r in tail),
                mean_loss=fmean(r["train/loss"] for r in tail),
                grad_p50=median(r["train/grad_norm"] for r in rows),
                clipped_pct=100*sum(r["train/grad_norm"] > 1. for r in rows)/n,
                params=rows[-1]["train/trainable_parameters"],
                probe_count=sum(PROBES[0] in r for r in rows))
    if DELTA in rows[-1]:
        info["endpoint_delta_l2"] = rows[-1][DELTA]
    for key in PROBES:
        vals = [r[key] for r in rows if key in r]
        if vals:
            info[key.split("/")[1] + "_min"] = min(vals)
    if arm in "BD":
        for kind in ("attn", "ff"):
            mag, idx = _gate(rows[-1], kind)
            info[kind + "_end_tanh"], info[kind + "_end_layer"] = mag, idx
            info[kind + "_peak_tanh"] = max(_gate(r, kind)[0] for r in rows)


def _seed(folder, scope, seed):
    _check(not folder.is_symlink(), "Linked seed folder")
    arms = (ARMS if seed == 42 else ARMS[::-1]) if scope == "pilot" else ("C",)
    distill = _read(folder / "distill.jsonl", True)
    stages, shared = {}, None
    for arm in arms:
        run = folder / f"seed-{seed}-{arm}"
        _check(not run.is_symlink(), "Linked arm folder")
        cfg = _read(run / "config.json", True)
        blob = _read(run / "metrics.jsonl", True)
        _check(cfg is not None or blob is None, "Metrics lack configuration")
        if cfg is None:
            stages[arm] = ({}, [])
            continue
        a = _config(cfg, scope, seed, arm)
        shared_keys = {k: v for k, v in a.items() if k != "limit"}
        _check(shared is None or shared == shared_keys, "Inconsistent alignment config or selector")
        shared = shared_keys
        rows = _lines(blob)
        target = 128
        _check(len(rows) <= min(a["limit"], target), "Unexpected post-boundary history")
        _validate(rows, arm, a["batch"], a)
        stages[arm] = (dict(target=target, batch=a["batch"], horizon=a["max_steps"],
                            config_sha256=_sha(cfg), selector_sha256=a["head_digest"],
                            cadence=a["check_answer_every"], global_microbatch=a["batch_size"],
                            accumulation=a["grad_acc_steps"], metrics_sha256=_sha(blob or b"")), rows)
    sr = _lines(distill)
    dtarget = 600 if scope == "pilot" else 2
    batch = {"pilot": 256, "eng": 8, "small": 4}[scope]
    _check(len(sr) <= dtarget, "Excess distillation history")
    _check(not any(rows for _, rows in stages.values()) or len(sr) == dtarget,
           "Alignment without complete distillation")
    _validate(sr, "S", batch)
    d = dict(target=dtarget, batch=batch, horizon=dtarget, has_alignment_config=bool(shared))
    if distill is not None:
        d["metrics_sha256"] = _sha(distill)
    for arm, (fields, rows) in {"S": (d, sr), **stages}.items():
        info = dict(scope=scope, arm=arm, seed=seed, target=128)
        info.update(fields)
        _summary(rows, info)
        yield info, rows


def _receipts(data, observed, expected):
    _check((observed is None) == (expected is None), "Supply observed and expected digests together")
    if observed is None:
        return {}
    _check(not Path(observed).samefile(expected), "Digest lists must have distinct sources")
    obs, exp = (_decode(_read(Path(p))) for p in (observed, expected))
    _check(obs and obs == exp and all(_digest(v) for v in exp.values()), "Digest mismatch")
    _check(len(set(obs.values())) == len(obs), "Repeated checkpoint digest")
    for key in obs:
        parts = key.split("/")
        _check(len(parts) == 4 and parts[3].isascii() and parts[3].isdecimal(), "Invalid digest key")
        prefix, step = key.rsplit("/", 1)
        _check(prefix in data and _integer(int(step)) and str(int(step)) == step
               and int(step) <= data[prefix]["updates"], "Checkpoint outside observed updates")
    return dict(sorted(obs.items()))


def collect(root, *, scopes=SCOPES, checkpoint_digests=None, expected_digests=None, gate_audit=None,
            require_complete=False):
    """Return only bounded public scalar data. Seed-level protocol files are not opened."""
    root = Path(root)
    _check(root.is_dir() and not root.is_symlink() and scopes and set(scopes) <= set(SCOPES)
           and len(set(scopes)) == len(scopes), "Bad input root or scope")
    summary, series = {}, {}
    for scope in SCOPES:
        if scope not in scopes:
            continue
        folder = root / scope
        _check(not folder.is_symlink(), "Linked scope")
        for seed in SEEDS if scope == "pilot" else (42,):
            for info, rows in _seed(folder / f"seed-{seed}", scope, seed):
                key = f"{scope}/{seed}/{info['arm']}"
                summary[key], series[key] = info, rows
    _check(any(series.values()), "No training metrics in selected scopes")
    pilot = [v for v in summary.values() if v["scope"] == "pilot" and "global_microbatch" in v]
    _check(len({(r["global_microbatch"], r["accumulation"], r["cadence"]) for r in pilot}) <= 1,
           "Unmatched pilot batch shapes or cadence")
    for arm in ARMS:
        pair = [summary.get(f"pilot/{s}/{arm}", {}) for s in SEEDS]
        if all(x.get("updates") for x in pair):
            _check(all(pair[0][k] == pair[1][k] for k in ("params", "global_microbatch", "accumulation", "cadence")),
                   "Unmatched pilot seeds")
    receipts = _receipts(summary, checkpoint_digests, expected_digests)
    for key, info in summary.items():
        info["endpoint_digest_matched"] = f"{key}/{info['updates']}" in receipts
    complete = all(r["state"] == "logged" for r in summary.values())
    if require_complete:
        _check(complete and (not receipts or all(r["endpoint_digest_matched"] for r in summary.values())),
               "Incomplete requested coverage")
    gate = None
    if gate_audit is not None:
        blob = _read(Path(gate_audit))
        _check(_sha(blob) == GATE_SHA256, "Wrong independent gate report")
        groups = _decode(blob)["groups"]
        gate = {dtype: sum(r["changed"] for r in groups if r["weight"] == dtype)
                for dtype in ("FP32", "BF16")}
        gate["audit_sha256"] = GATE_SHA256
    return dict(summary=summary, series=series, complete=complete, digests=receipts, gate_context=gate)


INK, MUTED, PALE, RULE = "#142f42", "#435b6a", "#eef5f6", "#d4e0e5"
TEAL, BLUE, RUST, PLUM, GOLD = "#007065", "#2455ac", "#ab4630", "#79448d", "#956409"
COLORS = dict(A=TEAL, C=BLUE, X=GOLD, B=PLUM, D=RUST, S=TEAL)


def _text(fig, x, y, s, size=11, color=INK, bold=False, align="left"):
    return fig.text(x/1440, 1-y/900, str(s), ha=align, va="center", color=color, fontsize=size,
                    fontweight="bold" if bold else "normal", parse_math=False)


def _band(fig, x, y, w, h, color):
    fig.add_artist(Rectangle((x/1440, 1-(y+h)/900), w/1440, h/900,
                             transform=fig.transFigure, color=color, lw=0, zorder=-1))


def _page(data, topic, title, sub, notes):
    fig = Figure(figsize=(14.4, 9), dpi=100, facecolor="white")
    FigureCanvasAgg(fig)
    _band(fig, 50, 29, 7, 20, TEAL)
    _text(fig, 70, 39, "TEXTAWARE   /   REFCOCO   /   " + topic, 11, TEAL, True)
    status = "SELECTED LOGS AT TARGET" if data["complete"] else "INCOMPLETE COVERAGE"
    _text(fig, 1390, 39, "PR 69   /   TPU    •    " + status, 10.5, TEAL if data["complete"] else RUST, True, "right")
    _text(fig, 50, 90, title, 22.5, INK, True)
    _text(fig, 50, 136, sub, 12.3, MUTED)
    _band(fig, 50, 748, 1340, 1, RULE)
    for i, note in enumerate(notes):
        _text(fig, 50, 772 + i*28, note, 11.2, MUTED)
    _band(fig, 0, 847, 1440, 53, INK)
    _text(fig, 50, 873, "SOFTWHERE     /     K72    •    Training telemetry only    /    No localization scores or validation intervals", 10.5, "white")
    return fig


def _axis(fig, index, title):
    x, y = (110, 824)[index % 2], (225, 509)[index // 2]
    _text(fig, x-30, y-32, title, 12.2, INK, True)
    ax = fig.add_axes([x/1440, 1-(y+177)/900, 548/1440, 177/900])
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(RULE)
    ax.grid(axis="y", color=RULE, lw=.65)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, length=0, pad=5, labelsize=9)
    return ax


def _curve(ax, series, field, limit, *, log=False, line=None):
    seen = False
    for label, color, rows in series:
        key = field[label] if isinstance(field, dict) else field
        points = [(r["train/step"], key(r) if callable(key) else r[key])
                  for r in rows if callable(key) or key in r]
        if not points:
            continue
        xs, ys = zip(*points)
        ax.plot(xs, ys, color=color, label=label, lw=1.35, marker="o" if len(xs) < 10 else None, ms=3)
        seen = True
    if not seen:
        ax.set_axis_off()
        ax.text(.5, .5, "No logged observations", ha="center", va="center",
                color=MUTED, transform=ax.transAxes)
        return
    if line is not None:
        ax.axhline(line, color=MUTED, linestyle="--", linewidth=1, zorder=0)
    if log and ax.dataLim.ymin > 0:
        ax.set_yscale("log")
    ax.set_xlim(.5, max(limit, 2)+.5)
    ax.legend(frameon=False, fontsize=8.5, ncol=5, loc="upper right",
              handlelength=1.3, columnspacing=1.0, bbox_to_anchor=(1.02, 1.23))


def _value(x, places=3):
    return "—" if x is None else f"{x:.{places}f}"


def _overview(data):
    items = list(data["summary"].values())
    matched = sum(x["endpoint_digest_matched"] for x in items)
    observed = sum(x["state"] == "logged" for x in items)
    receipt_note = (f"{matched} of {len(items)} endpoint digests matched supplied references." if data["digests"]
                    else "No checkpoint digest lists were supplied.")
    fig = _page(data, "COVERAGE", f"{observed} of {len(items)} selected histories reached their logging target",
                "Trailing means use up to 32 logged updates. Steps and rates exclude the first five updates. A dash means unavailable or inapplicable.",
                ["S is shared distillation. A, C and X use an MLP. B and D use gated attention. Image counts for engineering and smoke are operator labels.",
                 "Clip % counts pre-clip norms above 1. Rate divides exposures by summed tracker seconds. Logging, probes and saves sit outside that interval.",
                 f"{receipt_note} Log coverage cannot establish checkpoint durability, clean job exit or grounding performance."])
    centers = (139, 325, 463, 595, 720, 833, 941, 1060, 1191, 1321)
    labels = ("Stage", "Status", "Updates", "Horizon", "Batch", "CE", "KL", "Clip %", "Step p50 ms", "Examples/s")
    for x, title in zip(centers, labels, strict=True):
        _text(fig, x, 183, title, 10.6, MUTED, True, "center")
    for i, r in enumerate(items):
        y = 221 + 32*i
        if i % 2 == 0:
            _band(fig, 50, y-15, 1340, 30, PALE)
        desc = f"{r['scope']}  {r['seed']}  {r['arm']}"
        fields = [desc, r["state"], f"{r['updates']} / {r['target'] or '—'}", r.get("horizon") or "—",
                  r.get("batch") or "—", _value(r.get("mean_ce")), _value(r.get("mean_kl")),
                  _value(r.get("clipped_pct"), 1), _value(r.get("step_p50_ms"), 1),
                  _value(r.get("tracker_examples_s"), 2)]
        for j, (x, val) in enumerate(zip(centers, fields, strict=True)):
            color = (TEAL if r["state"] == "logged" else RUST) if j == 1 else INK
            _text(fig, x, y, val, 11, color, j < 2, "center")
    if len(items) <= 4:
        _text(fig, 50, 408, "Scope of this export", 14, TEAL, True)
        _text(fig, 50, 455, "Only selected engineering checks are included. Repeated images do not constitute a new development sample.", 13)
        _text(fig, 50, 497, "No training checkpoint, prediction, official evaluation split or comparison against a prior GPU run enters these curves.", 13)
    return fig


def _pilot(data, seed):
    series = [(arm, COLORS[arm], data["series"][f"pilot/{seed}/{arm}"]) for arm in ARMS]
    n = sum(len(rows) == 128 for _, _, rows in series)
    fig = _page(data, f"INDEPENDENT FIT   /   SEED {seed}", f"Seed {seed}   ·   {n} of five arms logged 128 updates",
                "Each line stops at the last logged optimizer update. The scheduler retains its 2,000-update horizon. The dashed line marks the clipping threshold.",
                ["A and B use images alone for selection. C and D use the recipient expression. X supplies a donor expression to the selector.",
                 "Each curve shows training updates 1–128, without smoothing. Total loss is CE plus spatial KL. The diversity coefficient is zero.",
                 "Update order, correlated examples and model capacity limit interpretation. These losses do not measure localization or cause."])
    for i, (title, field) in enumerate([("Total loss", "loss"), ("Answer CE (nats)", "ce_loss"),
                                        ("Spatial KL (nats)", "spatial_kl"), ("Pre-clip gradient L2", "grad_norm")]):
        _curve(_axis(fig, i, title), series, "train/" + field, 128, log=i == 3, line=1 if i == 3 else None)
    return fig


def _performance(data):
    fig = _page(data, "INDEPENDENT FIT   /   TIMING", "Shared distillation and logged training speed",
                "Horizontal axes count optimizer updates. Distillation targets 600 updates. Alignment targets 128 per arm at an effective batch of 256.",
                ["The tracker records global examples divided by a rank-zero host interval. It synchronizes periodically. Compilation and input work can affect steps.",
                 "Curves include update 1. The coverage table removes updates 1–5 and uses pooled time, so averaging rates will not recover its entries.",
                 "These are training intervals. They cannot establish end-to-end throughput, inference latency, device utilization or a hardware speed advantage."])
    shared = [(str(s), c, data["series"][f"pilot/{s}/S"]) for s, c in zip(SEEDS, (TEAL, PLUM))]
    _curve(_axis(fig, 0, "Distillation KL (nats)"), shared, "train/spatial_kl", 600)
    _curve(_axis(fig, 1, "Distillation examples/s"), shared, "perf/imgs_per_sec", 600)
    for i, seed in enumerate(SEEDS):
        lines = [(a, COLORS[a], data["series"][f"pilot/{seed}/{a}"]) for a in ARMS]
        _curve(_axis(fig, i + 2, f"Seed {seed} alignment examples/s"), lines, "perf/imgs_per_sec", 128)
    return fig


def _gate_page(data):
    control = data["gate_context"]
    note = (f"In the separate synthetic probe FP32 moved {control['FP32']}/128 times and BF16 moved {control['BF16']}/128. Its inputs differ from these fits."
            if control else "No independent gate-probe report was supplied. The training histories do not isolate storage precision.")
    fig = _page(data, "INDEPENDENT FIT   /   GATES", "How far did the gated blocks open?",
                "Each point is the maximum absolute tanh magnitude across seven layers after an update. The maximizing layer can change.",
                ["B selects from the image. D also conditions selection on the recipient expression. The horizontal axis counts optimizer updates.",
                 note, "Gate opening cannot establish visual dependence, the effect of a precision change or a change in localization accuracy."])
    for i, seed in enumerate(SEEDS):
        series = [(a, COLORS[a], data["series"][f"pilot/{seed}/{a}"]) for a in "BD"]
        for j, (kind, label) in enumerate([("attn", "attention"), ("ff", "feed-forward")]):
            _curve(_axis(fig, 2*i+j, f"Seed {seed}   ·   {label}"), series,
                   lambda r, k=kind: _gate(r, k)[0], 128)
    return fig


def _probes(data):
    fig = _page(data, "INDEPENDENT FIT   /   ANSWER PROBES", "Answer-only gradient checks by update",
                "Post-update checks use the last microbatch. Values come from rank zero. Measurements are sparse and do not describe every optimizer step.",
                ["The head norm combines selector gradients. The question norm is the final question-projection parameter norm recorded by the trainer.",
                 "Only C, X and D have a question projection. Raw attention gate parameters on probe updates are separate from the tanh magnitudes.",
                 "Positive gradients show a differentiable path. They cannot establish that expression-conditioned selection improves predictions."])
    for i, seed in enumerate(SEEDS):
        for j, field in enumerate(PROBES[:2]):
            series = [(a, COLORS[a], data["series"][f"pilot/{seed}/{a}"]) for a in ARMS]
            _curve(_axis(fig, i*2+j, f"Seed {seed}   ·   " + ("head" if not j else "question")),
                   series, field, 128, log=True)
    return fig


def _engineering(data, scope):
    r = data["summary"][scope + "/42/C"]
    s = data["summary"][scope + "/42/S"]
    rows = data["series"][scope + "/42/C"]
    limit = r["target"] or 1
    fig = _page(data, "ENGINEERING ONLY   /   C42", LABELS[scope] + "   ·   training checks only",
                f"Distillation logged {s['updates']} updates. C42 logged {len(rows)}. The horizontal axis counts alignment updates. No independent pilot data enter this page.",
                [f"Operator-defined training subset. Distillation KL changed from {_value(s.get('first_kl'), 5)} to {_value(s.get('final_kl'), 5)}. "
                 f"The alignment scheduler horizon is {r.get('horizon') or 'unknown'} updates.",
                 f"The trainer recorded {r.get('probe_count', 0)} answer-path checks. The dashed line marks the clipping threshold. Timing uses rank-zero host intervals.",
                 "This is a repeated-data engineering check. It cannot provide a comparison with the independent fit or a claim about unseen expressions."])
    one = [("C", BLUE, rows)]
    _curve(_axis(fig, 0, "CE and total loss (nats)"), [("CE", BLUE, rows), ("Total", RUST, rows)],
           {"CE": "train/ce_loss", "Total": "train/loss"}, limit)
    _curve(_axis(fig, 1, "Spatial KL (nats)"), one, "train/spatial_kl", limit)
    _curve(_axis(fig, 2, "Pre-clip gradient L2"), one, "train/grad_norm", limit, log=True, line=1)
    _curve(_axis(fig, 3, "Logged examples/s"), one, "perf/imgs_per_sec", limit)
    return fig


def _pages(data):
    yield "01-coverage", _overview(data)
    if "pilot/42/S" in data["summary"]:
        yield "02-distillation-and-speed", _performance(data)
        for i, seed in enumerate(SEEDS):
            yield f"0{i+3}-fit-{seed}", _pilot(data, seed)
        yield "05-gate-opening", _gate_page(data)
        yield "06-answer-probes", _probes(data)
    for scope, name in (("eng", "07-engineering"), ("small", "08-smoke")):
        if scope + "/42/S" in data["summary"]:
            yield name, _engineering(data, scope)


def _figures(data):
    files, pages, stream = {}, {}, BytesIO()
    defaults = {k: v for k, v in mpl.rcParamsDefault.items() if k != "backend"}
    defaults.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "text.usetex": False})
    metadata = {"Title": "RefCOCO TPU training telemetry", "Creator": "SoftWhere TextAware",
                "CreationDate": None, "ModDate": None}
    with mpl.rc_context(defaults), PdfPages(stream, metadata=metadata) as book:
        for name, fig in _pages(data):
            _text(fig, 1390, 873, f"{len(pages)+1:02}", 11, "white", True, "right")
            fig.canvas.draw()
            boxes = []
            for text in fig.texts:
                box = text.get_window_extent(fig.canvas.get_renderer())
                _check(fig.bbox.contains(*box.min) and fig.bbox.contains(*box.max)
                       and not any(box.overlaps(b) for b in boxes), "Clipped or overlapping figure labels")
                boxes.append(box)
            buf = BytesIO()
            fig.savefig(buf, format="png", dpi=150, metadata={"Software": "SoftWhere TextAware"})
            files[name + ".png"] = buf.getvalue()
            pages[name + ".png"] = fig.texts[2].get_text()
            book.savefig(fig)
            fig.clear()
    files["refcoco-tpu.pdf"] = stream.getvalue()
    return files, pages


def _json(obj):
    return (json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def _csv(rows):
    stream = StringIO()
    cols = list(dict.fromkeys(k for r in rows for k in r))
    out = csv.DictWriter(stream, fieldnames=cols, lineterminator="\n")
    out.writeheader()
    out.writerows(rows)
    return stream.getvalue().encode()


def wandb_summary(data):
    """Numeric, scoped summary for offline import. Missing measurements stay absent."""
    metrics = {"coverage/logs_at_target": int(data["complete"])}
    for key, info in data["summary"].items():
        for name, v in info.items():
            if type(v) in (bool, int, float) and name != "seed":
                metrics[f"{key}/{name}"] = int(v) if type(v) is bool else v
    if data["gate_context"]:
        for dt in ("BF16", "FP32"):
            metrics[f"standalone_probe/{dt}_changed_of_128"] = data["gate_context"][dt]
    return metrics


NOTES = """# Independent TPU RefCOCO training telemetry

This report contains aggregate training measurements only. Each stage has its
own scope and seed. Engineering and smoke refer to operator-designated 32-image
and four-photo training subsets. The reader cannot validate image counts, sample
identity, split membership or overlap from scalar logs. No earlier GPU results,
checkpoint tensors, examples, prompts or predictions enter these tables.

## Coverage

The pilot targets 600 shared selector updates per seed and 128 alignment
updates for each of A, C, X, B and D on a 2,000-update learning-rate schedule.
Engineering uses its own shorter horizon. Smoke uses two distillation and 128 alignment updates.
The seed order is for display. Logs alone do not prove execution order.
Missing and partial stages remain in summary.csv. Every history must be a
contiguous prefix. Distillation targets before an alignment config appears
are planned values, with batch cross-checked against recorded throughput.
A missing arm config never authenticates the device. Empty cells are missing.

Logged means that the target number of updates is present. Logs can precede
checkpoint publication, truncation on restart or driver teardown. A digest
match compares independently supplied observed and expected lists. Checkpoint
bytes and clean launch receipts need separate verification. Digest keys use
optimizer steps, while alignment checkpoint filenames use microbatch steps.
Logged selector digests must agree across configured arms of the same seed.
No checkpoint input is opened. Gate context, when supplied, comes from the
separate fixed-gradient control. Its units are signed steps, never fit updates.

## Quantities

Loss = answer CE + spatial KL, both in nats. The diversity coefficient is zero.
Tail means weight each of the last min(32, observed) updates equally. Endpoints
on partial histories are provisional and cannot be compared as matched runs.
The gradient norm precedes clipping. Clip percentage counts norms above 1
across the full logged prefix. The LR field is the post-scheduler value.
Gate trajectories are absolute tanh values by layer. Probe attention is the
maximum absolute raw gate. Answer-only probes are post-update, on the final
microbatch, reported by rank zero. No missing probes are imputed.

Step medians and rate summaries start at update 6. Rate uses effective batch
times the number of included updates divided by summed tracker seconds. This
rank-zero host tracker synchronizes periodically and excludes subsequent
checks, logging and saves. Exposure counts include repeat visits.
No end-to-end speed, hardware utilization, causal effect, accuracy claim
or uncertainty interval is supported by these autocorrelated training curves.

Verification rebuilds all files against the same input snapshot and rendering
environment. If a live log advances, create a fresh report in a new directory.
Use the separate failure ledger and checkpoint audit before release.
"""


def _bundle(root, **options):
    data = collect(root, **options)
    files, pages = _figures(data)
    updates, gates, probes = [], [], []
    for key, rows in data["series"].items():
        for r in rows:
            tags = dict(stage=key, update=r["train/step"])
            updates.append({**tags, **{k: r[k] for k in sorted((COMMON | ALIGN | {DELTA}) - {"train/step"})
                                       if k in r}})
            if PROBES[0] in r:
                probes.append({**tags, **{k: r[k] for k in PROBES if k in r}})
            if GATES <= r.keys():
                gates.append({**tags, **{k: r[k] for k in sorted(GATES)}})
    for name, table in (("updates", updates), ("probes", probes), ("gates", gates),
                        ("summary", list(data["summary"].values()))):
        if table:
            files[name + ".csv"] = _csv(table)
    files["README.md"] = NOTES.encode()
    files["wandb_summary.json"] = _json(wandb_summary(data))
    files["aggregate.json"] = _json({k: v for k, v in data.items() if k != "series"})
    files["manifest.json"] = _json(dict(pages=pages, matplotlib=mpl.__version__,
                                        renderer_sha256=_sha(Path(__file__).read_bytes()),
                                        sha256={k: _sha(v) for k, v in files.items()}))
    files["SHA256SUMS"] = "".join(f"{_sha(files[k])}  {k}\n" for k in sorted(files)).encode()
    return files


def report(root, output, *, verify=False, **options):
    """Write exclusively, or compare the entire regenerated export in memory."""
    folder = Path(output)
    _check(folder.name and ".." not in folder.parts and
           not any(x.is_symlink() for x in (folder, *folder.parents))
           and not folder.resolve().is_relative_to(Path(root).resolve()), "Unsafe output directory")
    if not verify and folder.exists():
        raise FileExistsError("Require a fresh report directory")
    files = _bundle(root, **options)
    if verify:
        _check(folder.is_dir() and {p.name for p in folder.iterdir()} == files.keys(), "Wrong inventory")
        for key, expected in files.items():
            _check(_read(folder / key) == expected, "Changed output or advanced input")
    else:
        folder.mkdir(parents=True, exist_ok=False)
        for key, content in files.items():
            with (folder / key).open("xb") as f:
                f.write(content)
    summary = json.loads(files["aggregate.json"])
    return dict(status="verified" if verify else "created", coverage_complete=summary["complete"],
                histories_at_target=sum(r["state"] == "logged" for r in summary["summary"].values()),
                histories_expected=len(summary["summary"]), pages=sum(k.endswith(".png") for k in files),
                sha256sums_sha256=_sha(files["SHA256SUMS"]))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--scopes", choices=SCOPES, nargs="+", default=SCOPES)
    p.add_argument("--checkpoint-digests", type=Path)
    p.add_argument("--expected-digests", type=Path)
    p.add_argument("--gate-audit", type=Path)
    p.add_argument("--require-complete", action="store_true")
    action = p.add_mutually_exclusive_group(required=True)
    action.add_argument("--output", type=Path)
    action.add_argument("--verify", type=Path)
    a = p.parse_args(argv)
    result = report(a.root, a.output or a.verify, verify=a.verify is not None, scopes=a.scopes,
                    checkpoint_digests=a.checkpoint_digests, expected_digests=a.expected_digests,
                    gate_audit=a.gate_audit, require_complete=a.require_complete)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
