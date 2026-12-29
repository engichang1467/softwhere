"""Read-only CPU audit of seed 42 RefCOCO A fits, from journals and small trainable states.

python -m tools.report_refcoco_fit_repeat --pilot PILOT --unbroken FULL \
    --shared-selector CLONE --output-dir NEW
Use --partial to inspect available journal prefixes during execution. Operator labels
describe launch history. The files prove state comparisons, not actual launch events.
"""
from __future__ import annotations

import argparse
from itertools import combinations
import os
from pathlib import Path
import sys

if __name__ == "__main__":
    os.environ.update(SOFTWHERE_BACKEND="cpu", TORCH_DEVICE_BACKEND_AUTOLOAD="0", TPU_VISIBLE_CHIPS="",
                      WANDB_MODE="disabled", HF_HUB_OFFLINE="1")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib as mpl
from matplotlib.backends.backend_pdf import PdfPages
import torch

from tools import check_refcoco_precision as audit
from tools import report_refcoco_tpu as fit
from tools.report_refcoco_tpu import INK, MUTED, RUST, TEAL, _band, _check, _text

rec = audit.recovery
POINTS = (32, 64, 96, 128)
NAMES = {"pilot": "Pilot", "unbroken": "Independent repeat", "shared": "Selector clone"}
KEYS = ("tensors", "optimizer", "scheduler")
HISTORY = ("train/ce_loss", "train/spatial_kl", "train/loss", "train/grad_norm", "train/text_length",
           "train/diversity_loss", "train/lr", "train/parameter_delta_l2", "probe/answer_head_grad")
FIXED = dict(seed=42, world_size=4, effective_batch=256, device_type="tpu", batch_size=64, grad_acc_steps=4,
             distill_steps=600, max_steps=2000, lr=1e-4, weight_decay=0., max_grad_norm=1., warmup_ratio=.03,
             max_seq_len=128, sites=72, maps=4, distance=2, variant="v10", aggregation="max",
             dataset="refcoco", engineering=False)


def _journal(path, stage, cfg=None):
    blob = fit._read(path)
    rows = fit._lines(blob)
    limit = 600 if stage == "S" else 128
    _check(0 < len(rows) <= limit, "Wrong journal length")
    fit._validate(rows, stage, 256, cfg)
    if stage == "A":
        _check(all(("train/parameter_delta_l2" in row) == (u in (1, 128))
                   for u, row in enumerate(rows, 1)), "Unexpected optimizer boundary")
    selected = [{k: row[k] for k in HISTORY if k in row} for row in rows]
    return selected, dict(updates=len(rows), journal_bytes=len(blob), journal_sha256=fit._sha(blob),
                          numeric_sha256=rec._sha(selected))


def _verify_prefix(path, receipt, allow_append):
    """Partial reports may lag the writer. Authenticate every byte used in the comparison."""
    blob = fit._read(path)
    size = receipt["journal_bytes"]
    _check((allow_append or len(blob) == size) and fit._sha(blob[:size]) == receipt["journal_sha256"],
           "Changed journal prefix")


def _history(a, b, *, width):
    """No clock or launch counters. Compare unrounded, same-update finite Python numbers."""
    n = min(len(a), len(b))
    if not n:
        return None
    _check(all(x.keys() == y.keys() for x, y in zip(a, b)), "Inconsistent diagnostic coverage")
    fields = {}
    for key in HISTORY:
        diffs = [(u, y[key]-x[key]) for u, (x, y) in enumerate(zip(a, b), 1) if key in x]
        if not diffs:
            continue
        changes = [(u, value) for u, value in diffs if value != 0]
        first, gap = changes[0] if changes else (None, None)
        fields[key] = dict(compared=len(diffs), different=len(changes), first=first, first_delta=gap,
                           max_abs=max(abs(d) for _, d in diffs), last_delta=diffs[-1][1])
        if first is not None:
            fields[key].update(first_left=a[first-1][key], first_right=b[first-1][key])
        if key in ("train/ce_loss", "train/spatial_kl", "train/grad_norm"):
            fields[key]["window_max_abs"] = [
                [group[-1][0], max(abs(d) for _, d in group)]
                for start in range(0, n, width) if (group := diffs[start:start+width])
            ]
    start = min((v["first"] for v in fields.values() if v["first"] is not None), default=None)
    return dict(compared=n, first=start, fields=fields,
                first_fields=[k for k, v in fields.items() if start is not None and v["first"] == start])


def _regular(path, max_mib):
    _check(path.is_file() and not path.is_symlink() and 0 < path.stat().st_size <= max_mib << 20,
           "Unexpected file type or size")
    return path


def _identity(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino


def _describe(snapshot):
    info, weights, _ = snapshot
    hashes = {k: info[k] for k in ("checkpoint_sha256", "tensors_sha256", "optimizer_sha256",
                                    "scheduler_sha256", "elements", "next_lr")}
    hashes["bf16_sha256"] = rec._sha({k: rec._tensor(v.bfloat16()) for k, v in weights.items()})
    return hashes


def _diff(left, right):
    """Compare FP32 model and moment values. BF16 is a CPU rounding sensitivity only."""
    a, x, m = left
    b, y, n = right
    _check(list(x) == list(y) and all(x[k].shape == y[k].shape and
           x[k].dtype == y[k].dtype == torch.float32 for k in x), "State layout mismatch")
    exact = {k: a[k+"_sha256"] == b[k+"_sha256"] for k in KEYS}
    out = dict(exact=exact, same_file_bytes=a["checkpoint_sha256"] == b["checkpoint_sha256"])
    for key, prefix in (("weights", ""), ("selector", "resampler.head."), ("projection", "resampler.project.")):
        names = [k for k in x if k.startswith(prefix)]
        if names:
            out[key] = audit._delta((x[k], y[k]) for k in names)
            out[key]["bf16_changed"] = audit._delta((x[k].bfloat16(), y[k].bfloat16()) for k in names)["changed"]
    for key in ("exp_avg", "exp_avg_sq"):
        out[key] = audit._delta((u[key], v[key]) for u, v in zip(m, n, strict=True))
    _check(out["weights"]["elements"] == a["elements"] == b["elements"]
           == out["exp_avg"]["elements"] == out["exp_avg_sq"]["elements"], "Incomplete state")
    return out


def _stage(folder, p):
    path = _regular(folder/"distill.pt", 8)
    info, head = rec._snapshot(path, p, "S", 600)
    shared, selector = rec._load(_regular(folder/"selector.pt", 8))
    expected = audit._head(p)
    _check(list(shared) == list(head) == list(expected) and
           all(t.dtype == torch.float32 and t.shape == expected[k].shape for k, t in head.items()) and
           rec._sha({k: rec._tensor(v) for k, v in shared.items()}) == info["head_sha256"], "Selector mismatch")
    state, digest = rec._load(path)
    _check(digest == info["checkpoint_sha256"], "Changed selector state")
    moments = [state["optimizer"]["state"][i] for i in range(len(head))]
    return (info, head, moments), selector


def _trial(root, label, partial):
    folder = root/"seed-42"
    run = folder/"seed-42-A"
    _check(folder.is_dir() and not folder.is_symlink() and not run.is_symlink(), "Trial directory")
    _regular(folder/"protocol.json", 1)
    p, study = rec._protocol(folder, 42)
    fit._matches(p, **FIXED)
    srows, s = _journal(folder/"distill.jsonl", "S")
    result = dict(S=s, A=None, checkpoints={}, protocol_sha256=rec._sha(p))
    trial = dict(result=result, S=srows, A=[], run=run, study=study, stage=None, saved={})
    final = len(srows) == 600 and (folder/"selector.pt").exists()
    if final:
        stage, selector = _stage(folder, p)
        trial["stage"] = stage
        s.update(state=_describe(stage), selector_sha256=selector)
    if not (run/"config.json").exists():
        _check(partial and label != "pilot" and not (run/"metrics.jsonl").exists()
               and not list(run.glob("checkpoint_*.pt")), "Missing A fit")
        return trial
    _check(final, "Alignment before selector")
    config = _regular(run/"config.json", 1)
    cfg = fit._config(config.read_bytes(), "pilot", 42, "A")
    schedule, cadence, mode = audit._settings(run, p, study, "A", selector)
    _check(cfg["limit"] == 128 and cadence == 32 and mode == "fp32"
           and rec._json(config)["args"]["save_steps"] == 32, "Unexpected alignment settings")
    trial["ctx"] = (run, p, "A", stage[1], schedule, cadence, mode)
    result["config_sha256"] = rec._file(config)
    result["schedule_sha256"] = rec._sha(schedule)
    result["schedule_without_head_sha256"] = rec._sha({k:v for k,v in schedule.items() if k != "head"})
    if (run/"metrics.jsonl").exists():
        trial["A"], result["A"] = _journal(run/"metrics.jsonl", "A", cfg)
    expected = ((1,) if label == "pilot" else ()) + POINTS
    present = set(run.glob("checkpoint_*.pt"))
    saved = {u: run/f"checkpoint_{4*u}.pt" for u in expected if run.joinpath(f"checkpoint_{4*u}.pt") in present}
    _check(len(saved) == len(present) and tuple(saved) == expected[:len(saved)] and
           max(saved, default=0) <= len(trial["A"]), "Unexpected checkpoint inventory")
    if label == "pilot" or not partial:
        _check(len(trial["A"]) == 128 and tuple(saved) == expected, "Incomplete A fit")
    trial["saved"] = saved
    return trial


def _load_a(trial, step):
    _regular(trial["saved"][step], 96)
    snap = audit._snapshot(*trial["ctx"], update=step, require_v1=True)
    info = snap[0]
    _check(info["origin"] == "fresh" and info["microbatches"] == step*4, "Unexpected master origin")
    trial["result"]["checkpoints"][str(step)] = _describe(snap)
    return snap


def collect(pilot, unbroken, shared_selector=None, *, partial=False):
    roots = dict(pilot=pilot, unbroken=unbroken)
    if shared_selector is not None:
        roots["shared"] = shared_selector
    trials = {k: _trial(Path(v), k, partial) for k, v in roots.items()}
    records = {k:t["result"] for k,t in trials.items()}
    _check(len({t["study"] for t in trials.values()}) == len(roots)
           and len({r["protocol_sha256"] for r in records.values()}) == 1
           and len({r["schedule_without_head_sha256"] for r in records.values() if "schedule_sha256" in r}) == 1,
           "Duplicate study or mismatched protocol")
    paths = [p for t in trials.values() for p in t["saved"].values()]
    paths += [t["run"]/"metrics.jsonl" for t in trials.values() if t["A"]]
    paths.extend(trials[k]["run"].parent/"distill.jsonl" for k in ("pilot", "unbroken"))
    _check(len({_identity(p) for p in paths}) == len(paths), "Reused fit artifact")
    if "shared" in records:
        _check(records["shared"]["S"] == records["pilot"]["S"], "Selector clone was not exact")
    comparisons = {}
    for left, right in combinations(trials, 2):
        x, y = trials[left], trials[right]
        sdiff = None
        if right != "shared" and x["stage"] and y["stage"]:
            sdiff = _diff(x["stage"], y["stage"])
        comparisons[left+"_"+right] = dict(left=left, right=right, S_state=sdiff,
            S=_history(x["S"], y["S"], width=10) if right != "shared" else None, A=_history(x["A"], y["A"], width=4), states={})
    # One boundary at a time. The pilot-only checkpoint validates its prefix without claiming parity.
    for step in (1, *POINTS):
        loaded = {key:_load_a(t, step) for key,t in trials.items() if step in t["saved"]}
        for item in comparisons.values():
            x, y = item["left"], item["right"]
            if x in loaded and y in loaded:
                item["states"][str(step)] = _diff(loaded[x], loaded[y])
        del loaded
    for item in comparisons.values():
        item["first_saved_difference"] = next((int(u) for u,d in item["states"].items()
                                                if not all(d["exact"].values())), None)
    for t in trials.values():
        if t["A"]:
            _verify_prefix(t["run"]/"metrics.jsonl", t["result"]["A"], partial and len(t["A"]) < 128)
        _verify_prefix(t["run"].parent/"distill.jsonl", t["result"]["S"], partial and len(t["S"]) < 600)
    return dict(arm="A", seed=42, complete=all(128 in t["saved"] for t in trials.values()), runs=records,
                comparisons=comparisons, notes=[
                    "Launch descriptions are supplied by the operator. S paused at 32 and pilot A at 1.",
                    "Journal differences use exact numeric comparisons. Deltas are right minus left. Timings excluded.",
                    "A common saved state can reveal a difference later than its onset. No intervening weights are inferred.",
                    "BF16 counts compare CPU-rounded FP32 trainables. No deployment, output or accuracy test.",
                    "Window maxima use [last update, max absolute difference] over 10 selector or 4 alignment updates.",
                    "A selector clone shares the pilot stage-one evidence and provides no independent distillation.",
                ])


def _value(x):
    return "—" if x is None else f"{x:.4g}"


def _history_page(d):
    comparisons = d["comparisons"]
    trial = comparisons["pilot_unbroken"]
    first = trial["S"]["first"]
    title = (f"Selector KL first differs at update {first}" if first else
             f"Selector KL matches through update {trial['S']['compared']}")
    sub = "A42    /    Image-only MLP    /    K72    /    Effective batch 256    /    600 selector updates, then 128 on a 2,000-update schedule"
    fig = fit._page(d, "FIT REPEAT   •   JOURNALS", title, sub, [
        "The pilot paused after selector update 32 and alignment update 1. The independent repeat was scheduled without pauses.",
        ("The clone reuses the pilot selector and repeats alignment only. All launch descriptions come from the operator."
         if "shared" in d["runs"] else "Launch descriptions come from the operator. The selector clone comparison was omitted."),
        "Each cell gives the first unequal update and the number of unequal observations. Match means exact numeric agreement over the overlap."])
    s = trial["S"]["fields"]["train/spatial_kl"]
    _band(fig, 50, 177, 1340, 100, fit.PALE)
    cards = [(75,"KL UPDATES COMPARED",f"{s['compared']} / 600"),(392,"DIFFERENT",s['different']),
             (666,"FIRST Δ  ·  REPEAT − PILOT",_value(s["first_delta"])),(1060,"LARGEST |Δ|",_value(s["max_abs"]))]
    for x, label, val in cards:
        _text(fig, x, 203, label, 10.5, MUTED, True)
        _text(fig, x, 243, val, 17, INK, True)
    _text(fig, 55, 326, "Alignment journal", 15, INK, True)
    _text(fig, 55, 363, "First update   /   count", 11, MUTED)
    fields = ("Cross entropy", "Spatial KL", "CE + KL", "Gradient norm", "Text length", "Diversity diagnostic",
              "Next learning rate", "Parameter change", "Answer gradient")
    for j, label in enumerate(fields):
        y = 408 + 38*j
        if j%2 == 0:
            _band(fig, 50, y-18, 1340, 36, fit.PALE)
        _text(fig, 63, y, label, 12)
    for i, c in enumerate(comparisons.values()):
        x = 530 + 338*i
        table = c["A"]
        left, right = (NAMES[c[k]].replace("Independent repeat", "Repeat") for k in ("left", "right"))
        _text(fig, x, 326, f"{right} − {left}", 13, INK, True, "center")
        label = f"{table['compared']} common updates" if table else "No common updates"
        _text(fig, x, 363, label, 11, MUTED, False, "center")
        for j, key in enumerate(HISTORY):
            row = table["fields"].get(key) if table else None
            changed = row and row["different"]
            cell = "—" if not row else (f"{row['first']}   /   {changed} of {row['compared']}" if changed else
                                       f"Match   /   {row['compared']}")
            _text(fig, x, 408+38*j, cell, 11.5, RUST if changed else TEAL if row else MUTED, bool(changed), "center")
    return fig


def _magnitude_page(d):
    fig = fit._page(d, "FIT REPEAT   •   MAGNITUDES", "How far the training journals diverge",
                    "A42    /    Largest absolute gap in each consecutive window, plotted at the final update in that window",
                    ["The horizontal axis counts optimizer updates. Windows span 10 selector updates or 4 alignment updates. The last may be shorter.",
                     "Each point compares the same updates across fits. Absolute differences do not indicate which fit performed better.",
                     "The first panel compares independent distillation histories. The clone contributes only to alignment comparisons."])
    series = (("pilot_unbroken", "Repeat vs pilot", TEAL, "o"),
              ("pilot_shared", "Clone vs pilot", RUST, "^"),
              ("unbroken_shared", "Clone vs repeat", "#51458c", "s"))
    for i, (pair, label, color, _) in enumerate(series):
        if pair in d["comparisons"] and (i == 0 or d["comparisons"][pair]["A"]):
            _text(fig, 855+i*208, 165, label, 10.4, color, True, "center")
    for i,(key, title) in enumerate((("train/spatial_kl","Selector KL  ·  nats"),
                                     ("train/ce_loss","Alignment CE  ·  nats"),
                                     ("train/spatial_kl","Alignment KL  ·  nats"),
                                     ("train/grad_norm","Alignment gradient norm  ·  before clipping"))):
        ax = fit._axis(fig, i, title)
        for pair, _, color, marker in series:
            c = d["comparisons"].get(pair)
            if c and (stage := c["A" if i else "S"]):
                points = stage["fields"][key]["window_max_abs"]
                xs, ys = zip(*points, strict=True)
                ax.plot(xs, ys, lw=1.4, color=color, marker=marker, ms=3.5, alpha=.9)
        ax.set_xlim(0, 129 if i else 605)
        ax.set_xticks([0,32,64,96,128] if i else [0,100,200,300,400,500,600])
        ax.set_ylim(bottom=0)
        if not ax.lines:
            ax.text(.5,.5,"No common updates",transform=ax.transAxes, ha="center", color=MUTED)
        ax.yaxis.set_major_formatter(mpl.ticker.StrMethodFormatter("{x:.2g}"))
    return fig


def _states_page(d, c):
    rows = ([("S600", c["S_state"])] if c["S_state"] else []) + [(f"A{u}", v) for u, v in c["states"].items()]
    title = f"{NAMES[c['right']]} vs {NAMES[c['left']]}".replace("vs Pilot","vs pilot")
    sub = ("Separate selector fits and alignment histories" if c["right"] != "shared" else
           "Same pilot selector, different alignment launch histories" if c["left"] == "pilot" else
           "Independent vs pilot selector with uninterrupted alignment in both runs")
    fig = fit._page(d, "A42   •   SAVED STATES", title, sub, [
        "Counts are unequal numeric elements. Digest checks cover trainables, the entire AdamW state and the learning rate scheduler.",
        "BF16 compares CPU-rounded copies of the FP32 trainables. Agreement after rounding cannot establish matching inference.",
        "The pilot-only update 1 has no matched state. These checks cannot date divergence between saves or isolate a restart effect."])
    _text(fig, 50, 199, "State digests and changed element counts", 15, INK, True)
    _text(fig, 1090, 199, "Match", 12, TEAL, True)
    _text(fig, 1240, 199, "Differs", 12, RUST, True)
    xs = [115, 285, 438, 587, 780, 945, 1105, 1298]
    for x, label in zip(xs, ("Update","Weights","AdamW","Schedule","FP32 Δ","BF16 Δ","Total","Max |Δ weight|"), strict=True):
        _text(fig, x, 250, label, 11.5, MUTED, True, "center")
    for i, (tag, row) in enumerate(rows):
        y = 298+48*i
        _text(fig, 115, y, tag, 12.5, INK, True, "center")
        for x, key in zip(xs[1:4], KEYS, strict=True):
            same = row["exact"][key]
            _band(fig, x-69, y-19, 138, 38, "#e5f4ef" if same else "#fff0e6")
            _text(fig, x, y, "Match" if same else "Differs", 11.5, TEAL if same else RUST, True, "center")
        w = row["weights"]
        for x, val in zip(xs[4:], [f"{w[k]:,}" for k in ("changed","bf16_changed","elements")] +
                          [_value(w["max_abs"])], strict=True):
            _text(fig, x, y, val, 11.5, INK, False, "center")
    _band(fig, 50, 539, 1340, 178, fit.PALE)
    tag, last = rows[-1]
    _text(fig, 75, 571, f"{tag}    /    Last comparable state", 13, INK, True)
    for x, key, label in zip((75,395,715,1035), ("selector", "projection", "exp_avg", "exp_avg_sq"),
                             ("Selector", "MLP projection", "AdamW first moment", "AdamW second moment"), strict=True):
        v = last.get(key) if key != "selector" or tag != "S600" else last["weights"]
        _text(fig, x, 620, label, 11.5, MUTED, True)
        _text(fig, x, 663, f"{v['changed']:,} / {v['elements']:,}" if v else "Not applicable", 14, INK, True)
    return fig


def render(data, output):
    """Write only aggregates to a fresh directory, with summary.json last."""
    output.mkdir(mode=0o700, exist_ok=False)
    pages = [("01-journals", _history_page)]
    if any(c["A"] for c in data["comparisons"].values()):
        pages.append(("02-magnitudes", _magnitude_page))
    for key, c in data["comparisons"].items():
        if c["S_state"] or c["states"]:
            pages.append((f"{len(pages)+1:02}-{key.replace('_','-')}", c))
    settings = {k:v for k,v in mpl.rcParamsDefault.items() if k != "backend"}
    settings.update({"pdf.fonttype":42, "font.family":"DejaVu Sans", "text.usetex":False})
    meta = {"Creator":"SoftWhere TextAware", "CreationDate":None, "ModDate":None}
    with mpl.rc_context(settings), PdfPages(output/"fit-repeat.pdf", metadata=meta) as pdf:
        for i, (name, comparison) in enumerate(pages, 1):
            fig = comparison(data) if callable(comparison) else _states_page(data, comparison)
            _text(fig, 1390, 873, f"{i:02}   /   {len(pages):02}", 11, "white", True, "right")
            fig.canvas.draw()
            boxes = []
            for label in fig.texts:
                box = label.get_window_extent(fig.canvas.get_renderer())
                _check(fig.bbox.contains(*box.min) and fig.bbox.contains(*box.max)
                       and not any(box.overlaps(b) for b in boxes), "Overlapping or clipped label")
                boxes.append(box)
            fig.savefig(output/(name+".png"), dpi=150, metadata={"Software":"SoftWhere TextAware"})
            pdf.savefig(fig)
            fig.clear()
    files = [name+".png" for name, _ in pages] + ["fit-repeat.pdf"]
    (output/"summary.json").write_bytes(fit._json(dict(data, sha256={k:rec._file(output/k) for k in files})))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("pilot", "unbroken", "shared-selector", "output-dir"):
        parser.add_argument("--"+name, type=Path, required=name != "shared-selector")
    parser.add_argument("--partial", action="store_true", help="Allow incomplete repeats. Require a complete pilot.")
    args = parser.parse_args(argv)
    try:
        output = args.output_dir
        roots = [p.resolve() for p in (args.pilot, args.unbroken, args.shared_selector) if p]
        _check(not any(output.resolve().is_relative_to(p) for p in roots), "Output inside input")
        data = collect(args.pilot, args.unbroken, args.shared_selector, partial=args.partial)
        render(data, output)
    except Exception as exc:
        parser.error(f"Repeat evidence incomplete or invalid ({type(exc).__name__}). Check inputs and output directory.")
    print(fit._json(dict(complete=data["complete"], first_kl=data["comparisons"]["pilot_unbroken"]["S"]["first"],
                         first_alignment={k:v["A"] and v["A"]["first"] for k,v in data["comparisons"].items()},
                         first_state={k:v["first_saved_difference"] for k,v in data["comparisons"].items()})).decode().strip())


if __name__ == "__main__":
    main()
