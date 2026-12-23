"""CPU-only report for the fixed two-seed TextAware real-caption pilot.

Read only seed-{seed}/protocol.json, distill.jsonl and
seed-{seed}/seed-{seed}-{arm}/metrics.jsonl under the native trainer output.
Use the launcher's --check-answer-every value. Only complete histories are
eligible. Recovery, parameter deltas, wall time, CPU utilization and the
failure ledger need separate evidence. Never load a model or training example.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import re
from statistics import fmean, median

SEEDS = (42, 43)
ARMS = ("A", "C", "B", "D")
PAIRS = (("C", "A"), ("D", "B"))
STEPS = {"S": 600, **dict.fromkeys(ARMS, 128)}
WINDOW, BATCH, WARMUP, HORIZON = 32, 256, 60, 2000
COMMON = {"train/step", "train/spatial_kl", "perf/step_ms", "perf/imgs_per_sec"}
ALIGN = {"train/" + k for k in ("ce_loss", "loss", "diversity_loss", "text_length", "decoder_length",
                                "grad_norm", "lr", "visual_length", "trainable_parameters")}
FIXED = dict(teacher="14c6bc607aca099e54ae717c4707f76b89b5552259e2bb586c87c53f0442aea1",
             llm_revision="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e", device_type="tpu",
             world_size=4, batch_size=4, grad_acc_steps=64, effective_batch=BATCH,
             distill_steps=600, max_steps=HORIZON, lr=1e-4, warmup_ratio=.03, max_grad_norm=1.,
             weight_decay=0., sites=72, maps=4, distance=2)
TABLES = ("training", "contrasts", "updates", "probes", "gates")
NOTES = (
    "Descriptive training results on matched update numbers. Shared examples preclude independent inference.",
    "A/C use an MLP and B/D use gated attention. C and D condition on the question. S is shared distillation.",
    "Rows follow the planned arm order. Matching mean lengths cannot verify sample IDs or launch order.",
    "Final means give each update equal weight. Differences are question-aware minus image-only within connector.",
    "CE averages per-example answer-token losses. Spatial KL is per image. Both are in nats. Overlap has zero weight.",
    "Step seconds are rank-zero host tracker intervals. Synchronization is periodic. Probes and saves follow the timer.",
    "The LR field is the scheduler value after each update. The total gradient norm is measured before clipping.",
    "Answer probes use the final microbatch after updating. Values are rank zero. The trainer verifies pass flags across ranks.",
    "Logged gates are absolute tanh magnitudes. Probe gate is the maximum absolute raw attention parameter.",
    "Training logs alone cannot establish parameter changes, downstream accuracy, full wall time or CPU utilization.",
)


def _check(condition, reason):
    if not condition:
        raise ValueError(reason)


def _object(pairs):
    result = dict(pairs)
    _check(len(pairs) == len(result), "Duplicate JSON field")
    return result


def _decode(line):
    try:
        row = json.loads(line, object_pairs_hook=_object)
    except (ValueError, RecursionError):
        raise ValueError("Malformed or duplicate JSON field") from None
    _check(isinstance(row, dict), "Expected a JSON object")
    return row


def _numeric(x):
    return type(x) in (float, int) and math.isfinite(x)


def _protocol(folder, seed):
    p = _decode((folder / "protocol.json").read_text(encoding="utf-8"))
    extra = {"seed", "manifest", "examples", "study_id", "max_seq_len", "variant", "aggregation",
             "cross_attn_every_n_layers", "xattn_heads", "xattn_head_dim"}
    _check(set(p) == set(FIXED) | extra, "Unexpected pilot protocol fields")
    for k, v in FIXED.items():
        _check(p[k] == v and (type(p[k]) is type(v) or type(v) is float and _numeric(p[k])),
               "Different pilot schedule, shape or model")
    _check(type(p["seed"]) is int and p["seed"] == seed
           and isinstance(p["study_id"], str) and re.fullmatch("[a-f0-9]{32}", p["study_id"])
           and isinstance(p["manifest"], str) and re.fullmatch("[a-f0-9]{64}", p["manifest"]),
           "Wrong protocol seed or fingerprint")
    _check(all(type(p[k]) is int and p[k] > 0 for k in ("max_seq_len", "examples", "cross_attn_every_n_layers",
                                                        "xattn_heads", "xattn_head_dim"))
           and 4 <= p["examples"] <= 558_128 and p["max_seq_len"] <= 2048 and p["max_seq_len"] % 128 == 0
           and p["variant"] in ("v10", "v11") and p["aggregation"] in ("max", "mean", "logsumexp"),
           "Invalid pilot input dimensions")
    return p


def _lr(step):
    """SequentialLR reports the upcoming rate after scheduler.step()."""
    if step <= WARMUP:
        return 1e-8 + (1e-4 - 1e-8)*step/WARMUP
    theta = math.pi*(step-WARMUP)/(HORIZON-WARMUP)
    return 1e-6 + (1e-4 - 1e-6)*(1+math.cos(theta))/2


def _row(row, seed, arm, step, protocol, cadence):
    gated, conditioned = arm in ("B", "D"), arm in ("C", "D")
    # The pinned Qwen3-1.7B has 28 layers. Cross-attention starts at layer zero.
    layers = range(0, 28, protocol["cross_attn_every_n_layers"]) if gated else ()
    expected = set(COMMON)
    probe = arm != "S" and (step == 1 or step % cadence == 0)
    if arm != "S":
        expected.update(ALIGN)
        expected.update(f"train/gates/{g}_layer_{i}" for g in ("attn", "ff") for i in layers)
    if probe:
        expected.add("probe/answer_head_grad")
        if gated:
            expected.add("probe/attention_gate")
        if conditioned:
            expected.add("probe/answer_question_grad")
    _check(set(row) == expected and all(_numeric(v) for v in row.values()), "Wrong keys or nonfinite scalar")
    _check(type(row["train/step"]) is int and row["train/step"] == step, "Missing or reordered update")
    ms, ips = row["perf/step_ms"], row["perf/imgs_per_sec"]
    _check(ms > 0 and ips > 0 and math.isclose(ms*ips, 1000*BATCH, rel_tol=1e-10),
           "Timing is inconsistent with 256 exposures")
    kl = row["train/spatial_kl"]
    _check(kl >= -1e-5, "Negative KL beyond FP32 roundoff")
    identity = dict(seed=seed, arm=arm, update=step)
    update = dict(identity, step_s=ms/1000, examples_per_s=ips, kl_nats=kl)
    if arm == "S":
        return update, None, []
    ce, total, grad, overlap = (row["train/"+k] for k in ("ce_loss", "loss", "grad_norm", "diversity_loss"))
    # Separately accumulated FP32 sums over 64 microbatches and four ranks.
    _check(ce >= 0 and grad >= 0 and 0 <= overlap <= 1.00001
           and math.isclose(total, ce+kl, abs_tol=1e-6, rel_tol=1e-5), "Invalid CE plus KL objective")
    text, decoded = row["train/text_length"], row["train/decoder_length"]
    params, rate = row["train/trainable_parameters"], row["train/lr"]
    length = protocol["max_seq_len"]
    _check(type(params) is int and params > 0 and row["train/visual_length"] == 72
           and 0 < text <= length and decoded == length + (0 if gated else 71),
           "Wrong trainable size, visual budget or padded sequence length")
    _check(math.isclose(rate, _lr(step), rel_tol=1e-8, abs_tol=1e-13), "Wrong alignment LR schedule")
    update.update(ce_nats=ce, objective=total, overlap=overlap, grad_norm=grad, next_lr=rate,
                  trainable_parameters=params, mean_text_tokens=text, decoder_tokens=decoded, visual_tokens=72)
    gates = [dict(identity, layer=i, attention=row[f"train/gates/attn_layer_{i}"],
                  feed_forward=row[f"train/gates/ff_layer_{i}"]) for i in layers]
    if gates:
        for k in ("attention", "feed_forward"):
            values = [g[k] for g in gates]
            _check(all(0 <= x <= 1 for x in values), "Gate outside absolute tanh range")
            update[k+"_gate_mean"] = fmean(values)
            update[k+"_gate_max"] = max(values)
    answer = None
    if probe:
        answer = dict(identity, head_grad=row["probe/answer_head_grad"],
                      question_grad=row.get("probe/answer_question_grad"),
                      raw_attention_gate=row.get("probe/attention_gate"))
        _check(all(v > 0 for k, v in row.items() if k.startswith("probe/")), "Failed answer-only diagnostic")
        if gated:
            # The raw gate can be BF16. Its tanh rounds at the stored precision.
            expected_gate = math.tanh(answer["raw_attention_gate"])
            _check(math.isclose(expected_gate, update["attention_gate_max"], rel_tol=2**-8),
                   "Probe disagrees with attention gate")
    return update, answer, gates


def _read(folder, seed, arm, protocol, cadence):
    path = folder / ("distill.jsonl" if arm == "S" else f"seed-{seed}-{arm}/metrics.jsonl")
    updates, probes, gates = [], [], []
    with path.open(encoding="utf-8") as stream:
        for step, line in enumerate(stream, 1):
            try:
                _check(step <= STEPS[arm] and line.endswith("\n"), "Extra or torn update")
                row, probe, gate = _row(_decode(line), seed, arm, step, protocol, cadence)
            except (ValueError, OverflowError) as exc:
                raise ValueError(f"Seed {seed} arm {arm} update {step}. {exc}") from None
            updates.append(row)
            if probe:
                probes.append(probe)
            gates.extend(gate)
    _check(len(updates) == STEPS[arm], f"Incomplete training history for seed {seed} arm {arm}")
    return updates, probes, gates


def _summary(rows, probes):
    first = rows[0]
    arm = first["arm"]
    times = [r["step_s"] for r in rows]
    out = dict(seed=first["seed"], arm=arm, updates=len(rows), exposures=BATCH*len(rows),
               first_in_window=rows[-WINDOW]["update"], last_in_window=rows[-1]["update"],
               sum_step_s=math.fsum(times), mean_step_s=fmean(times), median_step_s=median(times),
               final32_mean_step_s=fmean(times[-WINDOW:]), first_step_s=times[0],
               final32_kl_nats=fmean(r["kl_nats"] for r in rows[-WINDOW:]))
    if arm != "S":
        _check(len({r["trainable_parameters"] for r in rows}) == 1, "Trainable size drift")
        out.update(trainable_parameters=first["trainable_parameters"], decoder_tokens=first["decoder_tokens"],
                   final32_ce_nats=fmean(r["ce_nats"] for r in rows[-WINDOW:]),
                   final32_objective=fmean(r["objective"] for r in rows[-WINDOW:]),
                   grad_norm_max=max(r["grad_norm"] for r in rows),
                   above_clip_updates=sum(r["grad_norm"] > 1 for r in rows), probes=len(probes),
                   min_head_grad=min(p["head_grad"] for p in probes))
        if arm in ("C", "D"):
            out["min_question_grad"] = min(p["question_grad"] for p in probes)
        if arm in ("B", "D"):
            out.update(min_probe_gate=min(p["raw_attention_gate"] for p in probes),
                       final_attention_gate_max=rows[-1]["attention_gate_max"],
                       final_ff_gate_max=rows[-1]["feed_forward_gate_max"])
    return out


def analyze(root: Path, *, check_answer_every: int) -> dict:
    """Validate both seed trees. Return only numeric aggregates and fixed labels."""
    _check(type(check_answer_every) is int and 1 <= check_answer_every <= 128,
           "Use the declared interval with at least one later answer probe")
    root = Path(root)
    protocols = [_protocol(root / f"seed-{s}", s) for s in SEEDS]
    a, b = protocols
    _check(a["study_id"] != b["study_id"] and all(a[k] == b[k] for k in a if k not in ("seed", "study_id")),
           "Seed protocols or source manifests differ")
    data = {k: [] for k in TABLES}
    for seed, protocol in zip(SEEDS, protocols):
        series = {}
        order = ARMS if seed == 42 else ARMS[::-1]
        for arm in ("S", *order):
            rows, probes, gates = _read(root / f"seed-{seed}", seed, arm, protocol, check_answer_every)
            series[arm] = rows
            data["training"].append(_summary(rows, probes))
            data["updates"].extend(rows)
            data["probes"].extend(probes)
            data["gates"].extend(gates)
        for arm in ARMS:
            _check(all(r["mean_text_tokens"] == ref["mean_text_tokens"]
                       for r, ref in zip(series[arm], series["A"], strict=True)),
                   "Unmatched per-update caption lengths")
        for left, right in PAIRS:
            matched = list(zip(series[left][-WINDOW:], series[right][-WINDOW:], strict=True))
            data["contrasts"].append(dict(seed=seed, contrast=left+"-"+right, first=97, last=128, updates=WINDOW,
                **{k: fmean(x[k]-y[k] for x, y in matched) for k in ("ce_nats", "kl_nats", "objective")}))
    for arm in ARMS:
        _check(len({r["trainable_parameters"] for r in data["training"] if r["arm"] == arm}) == 1,
               "Unmatched trainable size between seeds")
    return dict(data, check_answer_every=check_answer_every, max_seq_len=a["max_seq_len"],
                source_examples=a["examples"], effective_batch=BATCH, notes=list(NOTES))


# Solid lines are question conditioned. Dashed lines are image only.
STYLE = {"S": ("#116766", "-", "Distillation"), "A": ("#526FA7", "--", "A   MLP · image"),
         "C": ("#063D70", "-", "C   MLP · question"), "B": ("#B65A2F", "--", "B   Gated · image"),
         "D": ("#873351", "-", "D   Gated · question")}
INK, MUTED = "#142B44", "#485D70"


def _pages(data):
    """Plot all measured updates. Probe markers deliberately have no interpolating line."""
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    specs = (
        ("distillation", "Shared image-only selector", "Stage 1   /   600 updates per seed",
         [("kl_nats", "Spatial KL (nats / image)"), ("step_s", "Host time (s / update)")]),
        ("alignment", "Caption loss and spatial supervision", "Stage 2   /   128 of 2,000 scheduled updates",
         [("ce_nats", "Answer CE (nats / token)"), ("kl_nats", "Spatial KL (nats / image)")]),
        ("optimization", "Update timing and gradient clipping", "Stage 2   /   Before answer probes and checkpoint saves",
         [("step_s", "Host time (s / update)"), ("grad_norm", "Pre-clip gradient norm")]),
        ("gates", "Gated connector strength", "Stage 2   /   Mean absolute tanh over cross-attention blocks",
         [("attention_gate_mean", "Attention (unitless)"), ("feed_forward_gate_mean", "Feed-forward (unitless)")]),
        ("probes", "Answer-only gradient checks", "Stage 2   /   Rank zero · final microbatch after each checked update",
         [("head_grad", "Selector gradient norm"), ("question_grad", "Question gradient norm"),
          ("raw_attention_gate", "Max |raw attention gate|")]),
    )
    for stem, title, subtitle, panels in specs:
        probe, stage1 = stem == "probes", stem == "distillation"
        methods = ("S",) if stage1 else (("B", "D") if stem == "gates" else ARMS)
        fig = Figure(figsize=(12, 9 if probe else 7.6), facecolor="white")
        axes = fig.subplots(len(panels), 2, sharex=True, sharey="row")
        fig.subplots_adjust(left=.115, right=.97, bottom=.16, top=.76, hspace=.24, wspace=.11)
        fig.text(.055, .94, title, size=19, weight="bold", color=INK)
        fig.text(.055, .899, subtitle, size=11, color=MUTED)
        markers = {"A": "o", "B": "s", "C": "^", "D": "D"}
        handles = [Line2D([], [], color=STYLE[a][0], ls="none" if probe else STYLE[a][1], label=STYLE[a][2],
                          markerfacecolor="none" if a in ("A", "B") else STYLE[a][0],
                          lw=2, marker=markers[a] if probe else None) for a in methods]
        if not stage1:
            fig.legend(handles=handles, ncol=len(methods), loc="center left", bbox_to_anchor=(.045, .847),
                       frameon=False, fontsize=10, labelcolor=INK)
        source = data["probes" if probe else "updates"]
        for j, seed in enumerate(SEEDS):
            axes[0, j].set_title(f"Seed {seed}", color=INK, size=12, weight="bold", pad=9)
            for i, (key, label) in enumerate(panels):
                ax = axes[i, j]
                _style(ax)
                end = 600 if stage1 else 128
                ax.axvspan(end-WINDOW+.5, end+.5, fc="#E7F4F1", zorder=0)
                ax.axvline(18 if stage1 else WARMUP, color="#939AA7", lw=.9, ls=":")
                if key == "grad_norm":
                    ax.axhline(1, color="#926521", ls=":", lw=1.3)
                if probe or key == "step_s":
                    ax.set_yscale("log")
                if j == 0:
                    ax.set_ylabel(label, color=INK, fontsize=10)
                if i == len(panels)-1:
                    ax.set_xlabel("Optimizer update", color=INK)
                    ax.set_xticks([1, 100, 200, 300, 400, 500, 600] if stage1 else [1, 32, 64, 96, 128])
                ax.set_xlim(-.01*end, 1.02*end)
                for arm in methods:
                    rows = [r for r in source if r["seed"] == seed and r["arm"] == arm and r.get(key) is not None]
                    if not rows:
                        continue
                    x, y = [r["update"] for r in rows], [r[key] for r in rows]
                    color, style, _ = STYLE[arm]
                    if probe:
                        ax.scatter(x, y, marker=markers[arm],
                                   s=32, edgecolors=color, facecolors="none" if arm in ("A", "B") else color)
                    else:
                        ax.plot(x, y, color=color, lw=1.15, ls=style, alpha=.93)
        note = {"distillation": "Timing uses the host tracker with periodic synchronization. The clock excludes checkpoint saves.",
                "alignment": "CE averages per-example token means. Arm differences are descriptive training diagnostics.",
                "optimization": "The horizontal dotted line marks clipping at 1. Host times use a log scale and exclude probe and save time.",
                "gates": "Only B and D have gated cross-attention. The CSV also reports every layer individually.",
                "probes": "Log scales. Question gradients apply to C/D and raw attention gates to B/D. Positive values show gradient flow only."}
        fig.text(.055, .064, "Vertical dots mark the warmup boundary. Shading marks the final 32 updates.", size=9, color=MUTED)
        fig.text(.055, .037, note[stem], size=9, color=MUTED)
        yield stem, fig

    fig = Figure(figsize=(11.8, 5.2), facecolor="white")
    axes = fig.subplots(1, 2)
    fig.subplots_adjust(left=.14, bottom=.24, top=.75, right=.96, wspace=.48)
    fig.text(.055, .9, "Question conditioning within each connector", color=INK, weight="bold", size=18)
    fig.text(.055, .83, "Mean difference over matched updates 97–128   /   Question-aware minus image-only", color=MUTED)
    rows = data["contrasts"]
    for ax, key, label in zip(axes, ("ce_nats", "kl_nats"), ("Answer CE (nats / token)", "Spatial KL (nats / image)")):
        _style(ax)
        ax.axvline(0, lw=1, color=MUTED, ls=":")
        limit = max(abs(r[key]) for r in rows) or 1e-6
        ax.set_xlim(-1.65*limit, 1.65*limit)
        ax.set_ylim(-.6, len(rows)-.4)
        ax.set_xlabel(label, color=INK)
        ax.set_yticks(range(len(rows)), [f"Seed {r['seed']}    {r['contrast']}" for r in rows])
        ax.invert_yaxis()
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        for j, row in enumerate(rows):
            x = row[key]
            c = STYLE[row["contrast"][0]][0]
            ax.hlines(j, 0, x, color=c, linewidth=2.2)
            ax.scatter(x, j, s=48, color=c)
            ax.annotate(f"{x:+.4g}", (x, j), xytext=(8 if x >= 0 else -8, 0), textcoords="offset points",
                        va="center", ha="left" if x >= 0 else "right", fontsize=9, color=c)
    fig.text(.055, .064, "C−A uses the MLP. D−B uses gated attention. Negative values indicate lower training loss with question conditioning.",
             fontsize=10, color=MUTED)
    yield "paired", fig


def _style(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#D9E2EB", lw=.65)
    ax.spines[["top", "right"]].set_visible(False)
    for side in ("bottom", "left"):
        ax.spines[side].set_color("#A2B5C6")
    ax.tick_params(labelsize=9, colors=MUTED)


def render(root: Path, output: Path, *, check_answer_every: int, allowance_pct: float | None = None) -> dict:
    """Create a fresh aggregate directory. Write the summary last as a completion marker."""
    _check(allowance_pct is None or (_numeric(allowance_pct) and allowance_pct >= 0), "Invalid time allowance")
    data = analyze(root, check_answer_every=check_answer_every)
    summary = {k: v for k, v in data.items() if k not in ("gates", "updates")}
    if allowance_pct is not None:
        hours = math.fsum(r["sum_step_s"] if r["arm"] == "S" else r["mean_step_s"]*HORIZON
                          for r in data["training"])/3600
        planned = hours*(1+allowance_pct/100)
        _check(math.isfinite(planned), "Invalid time projection")
        summary["projection"] = dict(full_update_hours=hours, allowance_pct=allowance_pct,
                                     planned_hours=planned, remaining_of_168_hours=168-planned)
        summary["notes"].append("Projection uses both measured S sums and 2,000 times each alignment mean, "
                                "including startup updates. Overhead for initialization, checkpointing, "
                                "evaluation and recovery is assumed. Negative remaining hours imply an overrun.")
    payload = json.dumps(summary, allow_nan=False, indent=2, sort_keys=True) + "\n"
    from matplotlib.backends.backend_pdf import PdfPages

    output = Path(output)
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    for name in TABLES:
        rows = data[name]
        with (output / f"{name}.csv").open("x", newline="", encoding="utf-8") as f:
            fields = list(dict.fromkeys(k for row in rows for k in row))
            writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    with PdfPages(output / "pilot.pdf", metadata={"CreationDate": None, "ModDate": None}) as pdf:
        for name, fig in _pages(data):
            fig.savefig(output / f"{name}.png", dpi=160)
            pdf.savefig(fig)
            fig.clear()
    with (output / "summary.json").open("x", encoding="utf-8") as stream:
        stream.write(payload)
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path, help="Parent of seed-42 and seed-43")
    p.add_argument("output", type=Path, help="New aggregate directory")
    p.add_argument("--check-answer-every", type=int, required=True, help="Same positive cadence as training")
    p.add_argument("--allowance-pct", type=float, help="Optional overhead percentage for a two-seed time projection")
    args = p.parse_args(argv)
    try:
        report = render(args.root, args.output, check_answer_every=args.check_answer_every,
                        allowance_pct=args.allowance_pct)
    except (OSError, UnicodeError):
        p.error("Input or output unavailable. Check all ten histories and use a fresh output directory.")
    except ValueError as exc:
        p.error(str(exc))
    print(json.dumps(report["contrasts"], allow_nan=False))


if __name__ == "__main__":
    main()
