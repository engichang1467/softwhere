"""Render independent RefCOCO restart and decoding diagnostics from aggregate JSON.

Pass --restart state.json and/or --batched report.json repeatedly, in acquisition
order within each kind. An observed parity failure is publishable evidence.
Inconsistent receipts fail the renderer. No model, raw examples or rank shards
are read. A matching SHA binds this rendering to the supplied summary only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path
from statistics import median

import matplotlib as mpl
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

FIELDS = {"token": "Token sequence", "text": "Decoded text", "eos": "End of sequence",
          "limit": "Token limit", "box": "Parsed box", "iou": "Box IoU",
          "correct": "IoU ≥ 0.5 decision", "preference": "Margin sign"}
STATES = {"weights": "tensors", "optimizer": "optimizer", "scheduler": "scheduler"}
DELTA = ("weights", "exp_avg", "exp_avg_sq")


def _check(ok, msg="Inconsistent aggregate"):
    if not ok:
        raise ValueError(msg)


def _int(v, low=0, high=10**12):
    _check(type(v) is int and low <= v <= high, "Invalid count")
    return v


def _number(v):
    _check(type(v) in (float, int) and math.isfinite(v) and v >= 0, "Invalid magnitude")
    return v


def _sha(v):
    _check(isinstance(v, str) and re.fullmatch("[0-9a-f]{64}", v), "Invalid digest")
    return v


def _pair(v):
    _check(type(v) is list and len(v) == 2)
    return v


def _point(p, acc):
    u, n, leaves = _int(p["updates"], 1), _int(p["elements"], 1), _int(p["leaves"], 1)
    _check(_int(p["microbatches"]) == u * acc)
    a, b = p["uninterrupted"], p["resumed"]
    for row in (a, b):
        _check(_int(row["optimizer_step_counts"][str(u)]) == leaves and len(row["optimizer_step_counts"]) == 1)
        _number(row["next_lr"])
    exact = {key: _sha(a[key2 + "_sha256"]) == _sha(b[key2 + "_sha256"])
             for key, key2 in STATES.items()}
    _check(all(p[k + "_exact"] is v for k, v in exact.items()) and p["exact"] is all(exact.values()),
           "Checkpoint verdict disagrees with state digests")
    _check(not exact["scheduler"] or a["next_lr"] == b["next_lr"])
    out = dict(update=u, elements=n, exact=exact)
    if not all(exact.values()):
        d = p["drift"]
        _check(_int(d["updates"]) == u and _sha(d["checkpoint_sha256"]) == _sha(a["checkpoint_sha256"]))
        out["retyped_elements"] = _int(d["retyped_elements"], 0, n)
        out["drift"] = {}
        for k in DELTA:
            m = d[k]
            count = _int(m["changed"], 0, n)
            maximum, norm = _number(m["max_abs"]), _number(m["l2"])
            _check(_int(m["elements"]) == n and (count == 0) == (maximum == 0)
                   and maximum <= norm <= maximum * math.sqrt(count) * (1 + 1e-12))
            _check(not count or not exact["weights" if k == "weights" else "optimizer"])
            out["drift"][k] = dict(changed=count, max_abs=maximum, l2=norm)
    return out


def restart(r):
    end = _int(r["updates"], 2, _int(r["horizon"], 2))
    pause = _int(r["pause"], 1, end-1)
    batch, effective = _int(r["global_batch"], 4), _int(r["effective_batch"], 4)
    acc, residue = divmod(effective, batch)
    _check(r["arm"] in tuple("ACXBD") and _int(r["seed"]) in (42, 43) and type(r["engineering"]) is bool
           and _int(r["world_size"]) == 4 and _int(r["master_version"]) == 1 and not batch % 4 and not residue and acc)
    expected = dict(microbatches=end*acc, pause_microbatches=pause*acc, effective_samples=end*effective,
                    samples_before_pause=pause*effective, samples_after_pause=(end-pause)*effective,
                    per_rank_samples=end*effective//4)
    _check(all(_int(r[k]) == v for k, v in expected.items()), "Restart exposure")
    points = [_point(p, acc) for p in r["checkpoints"]]
    updates = [p["update"] for p in points]
    _check(updates and pause in updates and updates == [*range(updates[0], end, updates[0]), end]
           and len({p["elements"] for p in points}) == 1, "Checkpoint sequence")
    history = _int(r["history_differences"], 0, end)
    first = r["first_history_difference"]
    x, y = _pair(r["history_sha256"])
    _check((_sha(x) == _sha(y)) == (history == 0))
    _check(_int(first, 1, end-history+1) if history else first is None)
    exact = history == 0 and all(all(p["exact"].values()) for p in points)
    logs = r["launches"]
    verified = False
    if logs is not None:
        verified = logs["exits_verified"]
        _check(type(verified) is bool)
        segments = logs["segments"]
        _check([(_int(x["first"]), _int(x["last"])) for x in segments] == [(1, end), (1, pause), (pause+1, end)])
        for x in segments:
            _sha(x["log_sha256"])
    _check(r["pause_verified"] is verified and r["state_exact"] is exact, "Restart proof")
    passed, cold = verified and exact, None
    test = r["inference"]
    if test is not None:
        _check(passed and test["device"] in ("tpu", "cuda") and test["engineering_prompts"] == 1
               and test["installed_masters_exact"] is True)
        cold = {k: test[k] for k in ("ordered_sites_exact", "first_logits_exact", "generated_tokens_exact", "eos_exact")}
        _check(all(type(v) is bool for v in cold.values()) and test["exact"] is all(cold.values()))
        passed = test["exact"]
        cold.update(device=test["device"], exact=passed, first_logits_max_abs=_number(test["first_logits_max_abs"]))
        _check(not cold["first_logits_exact"] or cold["first_logits_max_abs"] == 0)
    _check(r["passed"] is passed, "Restart verdict")
    return dict(arm=r["arm"], seed=r["seed"], split="engineering" if r["engineering"] else "fit",
                pause=pause, updates=end, horizon=r["horizon"], effective_batch=effective,
                ranks=4, accumulation=acc, samples_per_path=end*effective, pause_verified=verified, state_exact=exact, history_differences=history,
                first_history_difference=first, checkpoints=points, inference=cold, passed=passed)


def _unique_range(total, pairs, ranks):
    """Possible distinct recipient counts with zero, one or two shared positives."""
    others = 2 * ranks * (pairs - 1)
    _int(total, 0, others + 2*ranks)
    counts = [total - (ranks-1)*s for s in range(3) if 0 <= total - ranks*s <= others]
    _check(counts, "Count contradicts shared-pair consensus")
    return [min(counts), max(counts)]


def _comparison(row, r):
    pairs, ranks, atol = r["pairs_per_rank"], r["ranks"], r["margin_atol"]
    p = row["parity"]
    n = 2*pairs*ranks
    _check(_int(p["recipients"]) == n)
    mismatch = {k: _unique_range(p[k+"_mismatches"], pairs, ranks) for k in FIELDS}
    for k in ("scalar_eos", "scalar_at_limit", "scalar_valid", "scalar_correct", "batched_correct"):
        _unique_range(p[k], pairs, ranks)
    a, b, diff = p["scalar_correct"], p["batched_correct"], p["correct_mismatches"]
    _check(abs(a-b) <= diff <= min(a+b, 2*n-a-b) and not (a+b-diff) % 2)
    # Both right, scalar only, batched only, neither. Two recipients must
    # each occupy a whole four-rank block in one of these mutually exclusive cells.
    both = (a+b-diff)//2
    cells = (both, a-both, b-both, n-a-b+both)
    _check(sum(cell//ranks for cell in cells) >= 2, "Shared-pair decisions")
    same = cells[0]//ranks + cells[3]//ranks
    flips = cells[1]//ranks + cells[2]//ranks
    mismatch["correct"] = [diff - (ranks-1)*min(2, flips), diff - (ranks-1)*max(0, 2-same)]
    _check(p["scalar_valid"] >= a and p["scalar_eos"]+p["scalar_at_limit"] >= n)
    for k in ("scalar_tokens", "batched_tokens"):
        _check(_int(p[k], n, 24*n) and (pairs > 1 or p[k] % ranks == 0))
    _check(p["token_mismatches"] or p["scalar_tokens"] == p["batched_tokens"])
    _check(p["token_mismatches"] >= p["text_mismatches"] >= p["box_mismatches"]
           >= p["iou_mismatches"] >= diff and p["token_mismatches"] >= max(p["eos_mismatches"], p["limit_mismatches"]))
    nested = [n] + [p[key+"_mismatches"] for key in ("token", "text", "box", "iou", "correct")] + [0]
    _check(sum((x-y)//ranks for x, y in zip(nested, nested[1:])) >= 2, "Shared nested counts")
    maxima = {k: _number(p["max_abs_"+k]) for k in ("iou", "logp_nats", "margin_nats")}
    _check(maxima["iou"] <= 1 and bool(maxima["iou"]) == bool(p["iou_mismatches"]))
    _check(not p["preference_mismatches"] or maxima["margin_nats"] > 0)
    exact = not any(v[1] for k, v in mismatch.items() if k != "preference")
    close = None if atol is None else maxima["margin_nats"] <= atol
    passed = exact and close is not False
    _check(row["exact_generation"] is exact and row["margin_within_atol"] is close and row["passed"] is passed,
           "Decoder verdict")
    timing = {}
    for path in ("scalar", "batched"):
        t = row["throughput"][path]
        times = t["slowest_rank_s"]
        _check(len(times) == r["repeats"] and all(_number(x) > 0 for x in times))
        rate = n / median(times)
        _check(math.isclose(_number(t["recipients_per_s"]), rate, rel_tol=1e-10), "Work rate denominator")
        timing[path] = dict(median_slowest_rank_s=median(times), replicated_recipients_per_s=rate)
    return dict(exact_generation=exact, passed=passed, margin_within_atol=close,
                unique_correct=dict(scalar=_unique_range(a, pairs, ranks), batched=_unique_range(b, pairs, ranks)),
                unique_mismatches=mismatch, max_abs=maxima, timing=timing)


def batched(r):
    ranks, pairs = _int(r["ranks"]), _int(r["pairs_per_rank"], 1)
    arms, budgets = r["arms"], r["budgets"]
    _check(r["status"] == "diagnostic" and r["split"] in ("engineering", "development")
           and _int(r["seed"]) in (42, 43) and r["backend"] == "tpu" and ranks == 4
           and r["precision"] in ("auto", "legacy", "fp32") and r["amp"] == "torch.bfloat16"
           and r["warmups_per_path"] == 1 and r["training_k"] == 72)
    _check(r["scope"] == "matched decode, rendering and two box scores on projected media"
           and r["rate"] == "replicated recipient work per median slowest-rank second", "Timing scope")
    _check(isinstance(arms, list) and arms and len(arms) == len(set(arms)) and set(arms) <= set("ACXBD"))
    _check(isinstance(budgets, list) and budgets and budgets[0] == 72 and len(budgets) == len(set(budgets))
           and all(_int(k, 1, 1369) for k in budgets))
    _check(_int(r["unique_pairs"]) == 1 + ranks*(pairs-1), "Pair count")
    _check(set(r["results"]) == {f"{a}/{k}" for a in arms for k in budgets}, "Incomplete decoder panel")
    _int(r["repeats"], 1)
    if r["margin_atol"] is not None:
        _number(r["margin_atol"])
    rows = []
    for arm in arms:
        ref = r["results"][f"{arm}/72"]
        eng = ref["engineering_checkpoint"]
        _check(type(eng) is bool and (not eng or r["split"] == "engineering"))
        for k in budgets:
            m = r["results"][f"{arm}/{k}"]
            _check(m["engineering_checkpoint"] is eng and _sha(m["checkpoint_sha256"]) == ref["checkpoint_sha256"])
            rows.append(dict(arm=arm, k=k, engineering_checkpoint=eng, **_comparison(m, r)))
    _check(r["passed"] is all(m["passed"] for m in rows), "Capture verdict")
    return dict(seed=r["seed"], split=r["split"], update=_int(r["update"], 1), precision=r["precision"],
                prompt_width=_int(r["prompt_width"], 1), ranks=ranks, pairs_per_rank=pairs, unique_pairs=r["unique_pairs"],
                unique_recipients=2*r["unique_pairs"], replicated_recipients=2*ranks*pairs,
                repeats=r["repeats"], margin_atol=r["margin_atol"], results=rows, passed=r["passed"])


INK, SUB, TEAL, RUST, LIGHT, BAR = "#132e43", "#435e70", "#006f68", "#a34013", "#eef4f6", "#f1b48c"


def _text(ax, x, y, s, size=12, color=INK, bold=False, align="left"):
    ax.text(x, y, str(s), color=color, ha=align, va="center", fontsize=size,
            fontweight="bold" if bold else "normal", parse_math=False)


def _rect(ax, x, y, w, h, c):
    ax.add_patch(Rectangle((x, y), w, h, fc=c, lw=0))


def _page(topic, title, subtitle, notes, receipt, verdict, page):
    fig = Figure(figsize=(14.4, 9), dpi=100, facecolor="white")
    FigureCanvasAgg(fig)
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 1440), ylim=(900, 0))
    ax.set_axis_off()
    _rect(ax, 50, 29, 6, 20, TEAL)
    _text(ax, 70, 39, "TEXTAWARE    /    REFCOCO    /    " + topic, 11, TEAL, True)
    _text(ax, 1390, 39, verdict, 11, TEAL if verdict == "PASS" else RUST, True, "right")
    _text(ax, 50, 92, title, 23, INK, True)
    _text(ax, 50, 140, subtitle, 13, SUB)
    _rect(ax, 50, 724, 1340, 2, LIGHT)
    for i, line in enumerate(notes):
        _text(ax, 50, 753 + 31*i, line, 11.5, SUB)
    _rect(ax, 0, 850, 1440, 50, INK)
    _text(ax, 50, 875, "SOFTWHERE     /     FOUR TPU RANKS     •     AGGREGATE SHA256   " + receipt[:16], 11, "white")
    _text(ax, 1390, 875, f"{page:02}", 11, "white", True, "right")
    return ax


def _restart_page(r, number, start, page):
    cold = r["inference"]
    cold_note = "Cold inference was omitted."
    if cold:
        cold_note = f"One cold prompt ({cold['device'].upper()})   /   " + ("exact" if cold["exact"] else "differs")
    verdict = "PASS" if r["passed"] else "FAIL" if r["pause_verified"] else "RESTART UNVERIFIED"
    points = r["checkpoints"]
    rows = points[start:start+7]
    diff = next((p["update"] for p in points if not all(p["exact"].values())), None)
    headline = "All saved states match" if diff is None else f"Saved state first differs at update {diff}"
    subtitle = (f"Arm {r['arm']}   /   Seed {r['seed']}   /   {r['split'].capitalize()}   /   "
                f"Pause after {r['pause']}   /   {r['updates']} of {r['horizon']} updates   /   Effective batch {r['effective_batch']}")
    n = points[0]["elements"]
    notes = (f"Changed elements per tensor family out of {n:,}. The final column shows the largest absolute weight change.",
             "Exactness compares state digests and selected history fields. Reconstructed sampler order cannot verify worker reads.",
             "The comparison cannot isolate the source of any drift or establish its downstream impact.")
    ax = _page(f"RESTART {number:02}     •     RESUMED VS UNINTERRUPTED", headline, subtitle,
               notes, r["source_sha256"], verdict, page)
    proof = "Verified" if r["pause_verified"] else "Incomplete"
    _rect(ax, 50, 180, 1340, 77, LIGHT)
    _text(ax, 73, 219, "Launch evidence   /   " + proof, 12, INK, True)
    _text(ax, 478, 219, f"History differences   /   {r['history_differences']} of {r['updates']}", 12, INK, True)
    _text(ax, 1360, 219, cold_note, 12, SUB, False, "right")
    xs = [108, 269, 424, 579, 760, 918, 1076, 1288]
    _text(ax, 424, 300, "STATE DIGESTS", 11, TEAL, True, "center")
    _text(ax, 918, 300, "NUMERIC DIFFERENCES", 11, TEAL, True, "center")
    cols = ("Update", "Weights", "AdamW", "Schedule", "Weights", "1st moment", "2nd moment", "Max |Δ weight|")
    for x, key in zip(xs, cols, strict=True):
        _text(ax, x, 344, key, 11.5, SUB, True, "center")
    for i, p in enumerate(rows):
        h = min(76, 330 / len(rows))
        y = 369 + (i+.5)*h
        _rect(ax, 50, y-h/2, 1340, 1, LIGHT)
        _text(ax, xs[0], y, p["update"], 13, INK, True, "center")
        for x, k in zip(xs[1:4], STATES, strict=True):
            match = p["exact"][k]
            _rect(ax, x-71, y-18, 142, 36, "#e7f5f0" if match else "#fff0e6")
            _text(ax, x, y, "Match" if match else "Differs", 12, TEAL if match else RUST, True, "center")
        d = p.get("drift")
        for x, k in zip(xs[4:7], DELTA, strict=True):
            _text(ax, x, y, f"{d[k]['changed']:,}" if d else "0", 12, INK, False, "center")
        _text(ax, xs[-1], y, f"{d['weights']['max_abs']:.4g}" if d else "0", 12, INK, True, "center")
    return ax


def _decoder_page(r, m, number, page):
    checkpoint = "engineering" if m["engineering_checkpoint"] else "fit"
    title = "Batched and scalar generation " + ("match" if m["exact_generation"] else "differ")
    sub = (f"Arm {m['arm']}   /   Seed {r['seed']}   /   K{m['k']}   /   {checkpoint.capitalize()} checkpoint at "
           f"update {r['update']}   /   {r['split'].capitalize()} pairs   /   Precision {r['precision']}")
    n, work, pairs = r["unique_recipients"], r["replicated_recipients"], r["unique_pairs"]
    rep = r["repeats"]
    exposure = ("One pair shared across all four ranks. Two distinct recipients account for eight evaluations per path."
                if pairs == 1 else f"The first pair runs on every rank. {pairs} distinct pairs give {n} recipients and {work} evaluations per path.")
    note = ("Light bars show the possible range when the number of mismatches on the shared pair is unknown."
            if any(lo != hi for lo, hi in m["unique_mismatches"].values()) else
            "Rows describe the same recipients. Different tokens or boxes can leave the IoU threshold decision unchanged.")
    notes = (exposure, note,
             "Timing covers decoding, rendering and two likelihoods with precomputed media. It excludes selection and image encoding.")
    ax = _page(f"DECODE {number:02}     •     BATCHED VS SCALAR", title, sub, notes,
               r["source_sha256"], "PASS" if m["passed"] else "FAIL", page)
    _text(ax, 50, 213, "Recipients with a mismatch", 16, INK, True)
    _text(ax, 734, 213, f"Out of {n}", 12, SUB, True, "right")
    for i, (key, label) in enumerate(FIELDS.items()):
        lo, hi = m["unique_mismatches"][key]
        y = 277 + i*56
        _text(ax, 50, y, label, 13)
        _rect(ax, 300, y-10, 300, 20, LIGHT)
        _rect(ax, 300, y-10, 300*hi/n, 20, BAR)
        _rect(ax, 300, y-10, 300*lo/n, 20, RUST)
        _text(ax, 734, y, lo if lo == hi else f"{lo}–{hi}", 13, RUST if hi else SUB, True, "right")
    _rect(ax, 778, 180, 612, 520, LIGHT)
    _text(ax, 811, 218, "Maximum absolute differences", 15, INK, True)
    for i, (k, name) in enumerate(zip(("iou", "logp_nats", "margin_nats"),
                                      ("IoU", "Box log likelihood (nats)", "True − foil margin (nats)"), strict=True)):
        _text(ax, 811, 269+i*44, name, 12)
        _text(ax, 1355, 269+i*44, f"{m['max_abs'][k]:.6g}", 13, INK, True, "right")
    tol = r["margin_atol"]
    msg = "No margin tolerance was set." if tol is None else (
        f"Margin tolerance {tol:.4g} nats   /   " + ("Met" if m["margin_within_atol"] else "Exceeded"))
    _text(ax, 811, 407, msg, 11.5, SUB)
    _rect(ax, 811, 439, 544, 2, "white")
    _text(ax, 811, 480, "Replicated work per path", 15, INK, True)
    time_note = "Slowest rank in one timed repetition" if rep == 1 else f"Median slowest rank over {rep} timed repetitions"
    _text(ax, 811, 523, time_note, 11.5, SUB)
    for i, (key, row) in enumerate(m["timing"].items()):
        y = 582 + 53*i
        _text(ax, 811, y, key.capitalize(), 12, INK, True)
        _text(ax, 1070, y, f"{row['median_slowest_rank_s']:.4g} s", 13, INK, False, "right")
        _text(ax, 1355, y, f"{row['replicated_recipients_per_s']:.4g} recipients/s", 13, INK, False, "right")
    return ax


def _object(pairs):
    d = dict(pairs)
    _check(len(d) == len(pairs), "Duplicate JSON key")
    return d


def _capture(path, summarize):
    _check(path.is_file() and not path.is_symlink(), "Expected a regular aggregate JSON")
    data = path.read_bytes()
    return dict(source_sha256=hashlib.sha256(data).hexdigest(), **summarize(json.loads(data, object_pairs_hook=_object)))


def render(restarts, captures, output):
    summary = dict(restarts=[_capture(p, restart) for p in restarts],
                   batched=[_capture(p, batched) for p in captures],
                   interpretation="Separate diagnostics. No pooled estimates. Mismatch bounds are inclusive counts "
                   "of distinct recipient positions under shared-pair consensus. Timing includes replicated work.")
    hashes = [r["source_sha256"] for r in summary["restarts"] + summary["batched"]]
    _check(hashes and len(set(hashes)) == len(hashes), "Missing or duplicate capture")
    pages = [(f"restart-{i:02}-{start//7+1:02}", _restart_page, (r, i, start))
             for i, r in enumerate(summary["restarts"], 1) for start in range(0, len(r["checkpoints"]), 7)]
    pages += [(f"batched-{i:02}-{m['arm']}-k{m['k']}", _decoder_page, (r, m, i))
              for i, r in enumerate(summary["batched"], 1) for m in r["results"]]
    output.mkdir(mode=0o700, exist_ok=False)
    settings = {k: v for k, v in mpl.rcParamsDefault.items() if k != "backend"}
    settings.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "text.usetex": False})
    meta = {"Creator": "SoftWhere TextAware", "CreationDate": None, "ModDate": None}
    summary["pages"] = []
    with mpl.rc_context(settings), PdfPages(output/"parity.pdf", metadata=meta) as book:
        for page, (name, draw, args) in enumerate(pages, 1):
            ax = draw(*args, page)
            fig = ax.figure
            fig.canvas.draw()
            boxes = []
            for label in ax.texts:
                box = label.get_window_extent(fig.canvas.get_renderer())
                _check(fig.bbox.contains(*box.min) and fig.bbox.contains(*box.max)
                       and not any(box.overlaps(b) for b in boxes), "Overlapping or clipped labels")
                boxes.append(box)
            png = f"{page:02}-{name}.png"
            fig.savefig(output/png, dpi=150, metadata={"Software": "SoftWhere TextAware"})
            summary["pages"].append(png)
            book.savefig(fig)
            fig.clear()
    files = [*summary["pages"], "parity.pdf"]
    summary["sha256"] = {k: hashlib.sha256((output/k).read_bytes()).hexdigest() for k in files}
    (output/"summary.json").write_text(json.dumps(summary, allow_nan=False, sort_keys=True, indent=2)+"\n")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--restart", type=Path, action="append", default=[])
    parser.add_argument("--batched", type=Path, action="append", default=[])
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        report = render(args.restart, args.batched, args.output_dir)
    except (OSError, ValueError, TypeError, IndexError, KeyError, OverflowError):
        parser.error("Invalid aggregate, unsafe output directory or inconsistent parity evidence")
    print(json.dumps(dict(restarts=len(report["restarts"]), batched=len(report["batched"]), pages=len(report["pages"]))))


if __name__ == "__main__":
    main()
