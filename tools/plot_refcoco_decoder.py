"""PR #72 aggregate-only figures. Input is a verified analysis, never model data.

Choose the verified report(s) to include with the corresponding options.
The named directory must be new. Every page is also saved as a PNG.
"""
import argparse
import json
from pathlib import Path

import numpy as np


INK = "#152B42"
QUIET = "#445D72"
BLUE = "#145FAA"
TEAL = "#08796E"
AMBER = "#B65314"
PLUM = "#844E9A"
LIGHT = "#E0E8EE"
TAGS = ("42-C", "43-C", "42-D", "43-D")
READERS = ("42-B", "43-B", "42-D", "43-D")


def tag(t):
    return t[-1] + " · " + t[:2]


def page(title, caption, footer, section):
    import matplotlib.pyplot as plt

    f = plt.figure(figsize=(13, 7.65), facecolor="white")
    f.text(.064, .946, "SOFTWHERE     /     TEXTAWARE     /     K72", size=10, weight="bold", color=TEAL)
    f.text(.953, .946, section.upper(), ha="right", size=10, color=QUIET)
    f.text(.062, .879, title, size=21, weight="bold", color=INK)
    f.text(.064, .832, caption, size=11.4, color=QUIET)
    f.text(.065, .07, footer, va="top", size=10.5, color=QUIET, linespacing=1.4)
    return f


def panel(ax, title, *, grid="y"):
    ax.set_title(title, loc="left", fontsize=12, weight="bold", pad=11, color=INK)
    ax.spines[["left", "right", "top"]].set_visible(False)
    ax.spines["bottom"].set_color(LIGHT)
    ax.set_axisbelow(True)
    ax.grid(axis=grid, color=LIGHT, lw=.8)
    ax.tick_params(length=0, pad=5, colors=QUIET, labelsize=10)


def interval(ax, y, center, bounds, color, marker="o", label=None, weight=2):
    if bounds is not None:
        ax.hlines(y, *bounds, lw=weight, color=color)
        ax.vlines(bounds, y-.044, y+.044, lw=1.3, color=color)
    ax.scatter([center], [y], s=49, marker=marker, color=color, edgecolors="white",
               linewidth=.65, zorder=4, label=label)


def _gates(result):
    fits = result["training"]
    assert set(fits) == set(READERS) and result["update"] == 128 and result["max_grad_norm"] == 1
    for fit in fits.values():
        x = np.array(fit["norm_l2_by_update"])
        y = np.array(fit["scale_estimate_by_update"])
        assert x.shape == y.shape == (128,) and (x > 0).all() and np.isfinite(x).all()
        np.testing.assert_allclose(y, np.minimum(1, 1/(x+1e-6)))
        assert (x > 1).sum() == fit["strict_exceedances"]["1"]
    n = sum(t["strict_exceedances"]["1"] for t in fits.values())
    f = page(f"Gradient clipping triggered on {n} of 512 updates",
             "Four independent gated reruns from PR #69. Lines show individual updates. Dots show 32-update medians.",
             "The gradient includes answer cross-entropy and spatial KL. The threshold is 1. Retention estimates the fraction of the\n"
             "accumulated gradient left after clipping. AdamW can change the relationship between that fraction and weight movement.",
             "01    /    Gated reader")
    for col, arm in enumerate("BD"):
        x0 = .10 + col*.464
        for row, (key, label) in enumerate([("norm_l2_by_update", "Preclip L2"),
                                            ("scale_estimate_by_update", "Retained (%)")]):
            ax = f.add_axes([x0, .508-row*.355, .38, .235])
            panel(ax, ({"B":"B   Image-only selector", "D":"D   Question-aware selector"}[arm]
                       if row == 0 else "Estimated gradient retention"))
            ax.set_yscale("log")
            ax.set_ylim((.6, 2800) if row == 0 else (.032, 166))
            ax.set_xlim(0, 129)
            ax.set_xticks([1, 32, 64, 96, 128])
            ax.set_ylabel(label, color=QUIET)
            ticks = [1, 10, 100, 1000] if not row else [.1, 1, 10, 100]
            ax.set_yticks(ticks, [str(t) for t in ticks])
            ax.minorticks_off()
            ax.axhline(1 if not row else 100, ls="--", lw=1, color=INK)
            for j, (seed, color) in enumerate((("42", BLUE), ("43", AMBER))):
                series = np.asarray(fits[seed+"-"+arm][key])*(100 if row else 1)
                ax.plot(range(1, 129), series, color=color, lw=.97, alpha=.84, label="Seed "+seed)
                ax.scatter(np.arange(16, 128, 32), np.median(series.reshape(4,32), axis=1),
                           s=44, color=color, edgecolors="white", zorder=3)
            if row:
                ax.set_xlabel("Optimizer update", color=QUIET, labelpad=4)
            else:
                ax.legend(loc="upper right", fontsize=9, framealpha=.94, edgecolor="none", ncol=2)
    yield "01-clipping", f

    f = page("Gates opened while gradient norms fell",
             "First and last 32-update windows measure different parts of the pilot. The answer probes run after an update.",
             "Gate magnitudes are the largest absolute tanh values across seven blocks. Probe gradients use one logged microbatch\n"
             "in evaluation mode. They cannot decompose the full preclip training gradient. No causal effect is estimated.",
             "02    /    Gate diagnostics")
    for j, (key, title, ylab) in enumerate([
            ("norm_median", "Preclip gradient by window", "Median L2"),
            ("mean_ce", "Answer loss by window", "Mean cross-entropy"),
            ("peak_abs_tanh_attention", "Visual attention gates", "Peak gate magnitude"),
            ("answer_head_l2", "Answer probe on the head", "Probe gradient L2")]):
        ax = f.add_axes([.099 + (j%2)*.464, .541-(j//2)*.37, .38, .205])
        panel(ax, title)
        for t, color, marker in zip(READERS, (BLUE, TEAL, AMBER, PLUM), ("o", "^", "s", "D")):
            probes = fits[t]["windows_32" if j < 2 else "probes"]
            steps = [r["last" if j < 2 else "update"] for r in probes]
            ax.plot(steps, [r[key] for r in probes], lw=1.5, color=color, marker=marker, ms=4.6,
                    label=tag(t), ls="-" if t.endswith("D") else "--")
        ax.set_xticks(steps)
        ax.set_ylabel(ylab, color=QUIET)
        if j >= 2:
            ax.set_xlabel("Probe update", color=QUIET)
        if j != 1:
            ax.set_yscale("log")
            ax.minorticks_off()
        if j == 1:
            ax.legend(frameon=False, fontsize=9, ncol=2, loc="upper right")
    yield "02-gates", f

    f = page("What changes when the gated reader sees another image?",
             "Historical fixed-cache evidence from PR #70. Each row uses the same fitted reader across the interventions.",
             "The donor changes both pixels and visual prefix at the recipient’s coordinates. A site swap changes selection within one photo.\n"
             "Bars show the original family-wise 95% intervals across 830 supported endpoints. Constant comparisons have no interval.",
             "03    /    Fixed-cache controls")
    ax = f.add_axes([.113, .25, .385, .47])
    panel(ax, "Correct boxes (%)", grid="x")
    bx = f.add_axes([.57, .25, .367, .47])
    panel(bx, "Matched advantage (percentage points)", grid="x")
    bx.axvline(0, lw=1, color=INK)
    for i, t in enumerate(READERS):
        r = result["reader"]["fits"][t]
        for dy, k, c, short, sym in ((.25, "matched", BLUE, "Full reader", "o"),
                                      (0, "feedforward_only", AMBER, "Feedforward only", "s"),
                                      (-.25, "attention_only", TEAL, "Attention only", "^")):
            value = r["accuracy_pct"][k]
            ax.scatter(value, 3-i+dy, color=c, marker=sym, label=short if i == 0 else None)
            ax.text(value+.45, 3-i+dy, f"{value:.2f}", va="center", size=9.4, color=c)
        for dy, k, c, short, sym in ((.12,"wrong_image", BLUE, "Versus donor image", "o"),
                                      (-.12,"swapped", AMBER, "Versus swapped sites", "s")):
            effect = r["contrasts"]["matched-"+k]
            interval(bx, 3-i+dy, effect["estimate_pp"], effect["simultaneous_95_pp"], c, sym,
                     short if i == 0 else None)
    ax.set_xlim(-.5, 15.4)
    for a in (ax, bx):
        a.set_ylim(-.5, 3.5)
        a.set_yticks([3,2,1,0], [tag(t) for t in READERS])
        a.legend(ncol=2, frameon=False, loc="upper center", bbox_to_anchor=(.5, -.085),
                 fontsize=9.2, columnspacing=1.3, handletextpad=.5)
    yield "03-reader-controls", f


CONDITIONS = ("matched", "swapped")


def _table(ax, headers, rows, sizes, *, accent=(), fontsize=10.5):
    """A small column-aligned table. Widths are relative."""
    ax.set_axis_off()
    widths = np.array(sizes, dtype=float)
    centers = (np.cumsum(widths) - widths/2)/widths.sum()
    for i, row in enumerate([headers]+rows):
        low = 1-(i+1)/(len(rows)+1)
        height = 1/(len(rows)+1)
        ax.add_patch(plt_rect(0, low, 1, height, INK if not i else "#F0F5F8" if i%2 else "white"))
        for j, (x, label) in enumerate(zip(centers, row, strict=True)):
            ax.text(x, low+height/2, label, ha="center", va="center",
                    weight="bold" if i == 0 or j == 0 or j in accent else "normal",
                    color="white" if i == 0 else TEAL if j in accent else INK, fontsize=fontsize)


def plt_rect(x, y, width, height, color):
    from matplotlib.patches import Rectangle
    return Rectangle((x, y), width, height, color=color, linewidth=0)


def _scores(data):
    fits = data["cells"]
    if (set(fits) != set(TAGS) or data["photos"] != 1538 or data["draws"] != 20000
            or data["verification"]["paired_judgments"] != 81088):
        raise ValueError("Incomplete K72 study")
    rows = [(t, c, fits[t]["recipient_counts"][c], fits[t]["conditions"][c])
            for t in TAGS for c in CONDITIONS]
    for t, c, r, m in rows:
        if (r["recipients"] != 10136 or sum(m["first_differing_token"]) != r["tokens_changed"]
                or r["gained"] + r["lost"] != r["correct_changed"]):
            raise ValueError("Recipient census mismatch")
    f = page("Does using the intended expression improve localization?",
             "Each pair shares a photograph. Swapping changes the selected sites while keeping the answer question fixed.",
             "Each of 1,538 photos receives the same weight. Box IoU ≥ 0.5 counts as correct. Invalid boxes count as misses.\n"
             "Bars show descriptive 95% paired intervals from 20,000 whole-photo draws. C uses an MLP. D uses gated attention.",
             "04    /    Development accuracy")
    ax = f.add_axes([.107, .265, .375, .455])
    panel(ax, "Matched minus swapped accuracy (percentage points)", grid="x")
    ax.axvline(0, lw=1, color=INK)
    numbers = []
    for i, t in enumerate(TAGS):
        for j, (dec, name, col, sym) in enumerate((("scalar", "Scalar", BLUE, "o"),
                                                 ("fixed", "Fixed cache", AMBER, "s"))):
            r = fits[t][dec+"_ms"]
            interval(ax, 3-i+(.135 if j == 0 else -.135), r["estimate"], (r["lo95"], r["hi95"]),
                     col, sym, name if not i else None)
            a = fits[t]["accuracy_pct"]
            numbers.append([tag(t), name]+[f"{a[dec+'_'+c]:.3f}" for c in CONDITIONS]+[f"{r['estimate']:+.3f}"])
    ax.set_ylim(-.5, 3.5)
    ax.set_yticks([3,2,1,0], [tag(t) for t in TAGS])
    ax.legend(ncol=2, frameon=False, loc="upper center", bbox_to_anchor=(.5, -.1))
    _table(f.add_axes([.52,.206,.433,.528]), ["Fit", "Decoder", "Own %", "Swap %", "Δ pp"],
           numbers, [1,1.45,1.12,1.12,1.15], accent=(4,), fontsize=10.1)
    yield "04-selection", f

    n = sum(data["primary"]["by_fit"][t] == "resolved_within" for t in TAGS)
    f = page(f"{n} of 4 comparisons clear the ±0.25 point equivalence test",
             "Change in the matched advantage when switching from singleton generation to the fixed-cache decoder.",
             "Each 98.75% interval must lie strictly inside the shaded band. Dotted lines mark the ±0.50 point sensitivity test.\n"
             "The four adjusted intervals jointly target 95% coverage. A boundary crossing leaves equivalence unresolved.",
             "05    /    Preregistered decision")
    ax = f.add_axes([.108,.24,.435,.48])
    panel(ax, "Fixed minus scalar effect (percentage points)", grid="x")
    ax.axvspan(-.25, .25, color="#D9F1EB")
    for x in (-.5,.5):
        ax.axvline(x, lw=1.3, color=QUIET, ls=(0,(2,2)))
    ax.axvline(0, lw=1, color=INK)
    numbers = []
    for i, t in enumerate(TAGS):
        a = fits[t]["interaction"]
        interval(ax, 3-i, a["estimate"], (a["adj_lo"], a["adj_hi"]), PLUM,
                 label="98.75%" if not i else None, weight=1.45)
        ax.hlines(3-i, a["lo95"], a["hi95"], lw=4, color=PLUM,
                  label="95%" if not i else None)
        decision = {"resolved_within":"Within", "resolved_outside":"Outside", "inconclusive":"Unresolved"}
        numbers.append([tag(t), f"{a['estimate']:+.3f}",
                        f"{a['adj_lo']:+.3f} to {a['adj_hi']:+.3f}", decision[data["primary"]["by_fit"][t]]])
    width = max(.56, data["max_simultaneous_bound_pp"]*1.1)
    ax.set_xlim(-width,width)
    ax.set_ylim(-.5,3.5)
    ax.set_yticks([3,2,1,0], [tag(t) for t in TAGS])
    ax.legend(ncol=2, frameon=False, loc="upper center", bbox_to_anchor=(.5,-.095))
    _table(f.add_axes([.57,.298,.383,.422]), ["Fit", "Δ pp", "Adjusted interval", "±0.25"],
           numbers, [1,1.16,2.64,1.75], fontsize=10.1)
    bound = data["max_simultaneous_bound_pp"]
    f.text(.573,.228, f"Largest absolute adjusted endpoint    {bound:.4f} pp", color=INK, weight="bold", size=11)
    f.text(.573,.185, f"At ±0.50 pp    {decision[data['sensitivity']['status']]}", color=QUIET, size=11)
    yield "05-equivalence", f

    f = page("How often a decoder change alters a decision",
             "Counts per 10,136 answers in each row. The same answer can change in more than one column.",
             "Gain means only the fixed decoder got the answer right. Loss means only the scalar decoder did. Net is gain minus loss.\n"
             "These counts weight individual answers. The primary effect weights whole photographs.",
             "06    /    Paired outcomes")
    names = ["Tokens","Box","Valid","IoU","Stop","Limit","Correct","Gain","Loss"]
    keys = [k+"_changed" for k in ("tokens","box","invalid","iou","eos","at_limit","correct")]+["gained","lost"]
    numbers = [[tag(t), c.title(), *[f"{r[k]:,}" for k in keys], f"{r['gained']-r['lost']:+,}"]
               for t,c,r,m in rows]
    _table(f.add_axes([.064,.275,.89,.49]), ["Fit","Selection",*names,"Net"], numbers,
           [1,1.32,1,1,1,1,1,1,1.12,1,1,1], accent=(8,), fontsize=10.8)
    f.text(.067,.21, "Stop compares EOS presence, position and token. Limit includes answers that stop at position 24.",
           size=10.9, color=QUIET)
    bal = sum(m["balanced_changes_within_photo"] for t,c,r,m in rows)
    f.text(.067,.158, f"Gains and losses cancel within {bal:,} photo × fit × selection rows.", size=11.2, color=INK)
    yield "06-disagreement", f

    counts = np.array([m["first_differing_token"] for t,c,r,m in rows])
    total = int(counts.sum())
    f = page(f"{total:,} of 81,088 answers differ through the first stop",
             "Each changing answer contributes once, at the first position where the two token sequences differ.",
             "Positions use one-based indexing. Lighter cells below 1% still contribute to the row totals shown at right.\n"
             "Color uses the percentage of all 10,136 answers in a row. Only through-stop tokens enter this comparison.",
             "07    /    First difference")
    ax = f.add_axes([.163,.33,.71,.415])
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("softwhere", ["#F1F5F8","#80CCBF",TEAL,INK])
    cells = ax.imshow(100*counts/10136, aspect="auto", cmap=cmap, vmin=0,
                      vmax=max(1, 100*counts.max()/10136), interpolation="nearest")
    ax.set_yticks(range(8), [tag(t)+"    "+("Own" if c == "matched" else "Swap") for t,c,r,m in rows])
    ax.set_xticks(range(24), range(1,25))
    ax.set_xlabel("First differing output position",labelpad=6)
    ax.tick_params(length=0, pad=6, colors=QUIET, labelsize=10)
    ax.spines[:].set_visible(False)
    for y in (1.5,3.5,5.5):
        ax.axhline(y, color="white", lw=3)
    for i, val in enumerate(counts.sum(axis=1)):
        ax.text(24, i, f"{val:,}", va="center", color=INK, weight="bold")
    ax.text(24,-.86,"Total", color=QUIET, size=10)
    cb = f.colorbar(cells, cax=f.add_axes([.337,.177,.336,.017]), orientation="horizontal")
    cb.ax.tick_params(length=0, labelcolor=QUIET)
    cb.ax.text(1.04,.4,"% of row", va="center", transform=cb.ax.transAxes, color=QUIET)
    yield "07-first-position", f


def _history(data):
    cells = data["cells"]
    if set(cells) != set(TAGS) or data["prefix_photos"] != 32 or data["remaining_photos"] != 1506:
        raise ValueError("Wrong prefix")
    f = page("How representative was the 32-photo check?",
             "Matched minus swapped accuracy. The first column repeats the original first-pair sampling rule from PR #71.",
             "Dots are descriptive estimates in percentage points. All pairs means every eligible pair on each photo.\n"
             "The 1,506 remaining photos belong to the same development split. They do not provide independent confirmation.",
             "08    /    Overlap check")
    labels = (("prefix_pairs", "32 photos · first pair"), ("prefix_all", "32 photos · all pairs"),
              ("remainder", "Other 1,506 photos"), ("all_photos", "All 1,538 photos"))
    extent = max(abs(cells[t][k][d+"_ms_pp"]) for t in TAGS for k,_ in labels for d in ("fixed","scalar"))
    width = max(1, extent*1.09)
    for j, (key, heading) in enumerate(labels):
        ax = f.add_axes([.109+j*.215,.26,.185,.46])
        panel(ax, heading, grid="x")
        ax.axvline(0, lw=1, color=INK)
        for i, t in enumerate(TAGS):
            item = cells[t][key]
            x = [item["scalar_ms_pp"], item["fixed_ms_pp"]]
            y = 3-i
            ax.plot(x,[y+.08,y-.08], lw=1, color=QUIET)
            for w, (col, sym, lab) in enumerate(((BLUE,"o","Scalar"),(AMBER,"s","Fixed cache"))):
                interval(ax,y+.08-.16*w,x[w],None,col,sym,lab if not i else None)
        ax.set_xlim(-width, width)
        ax.set_ylim(-.5,3.5)
        ax.set_yticks([3,2,1,0], [tag(t) for t in TAGS] if j == 0 else [""]*4)
        if not j:
            handles, labs = ax.get_legend_handles_labels()
            f.legend(handles,labs,ncol=2, loc="center", bbox_to_anchor=(.53,.155), frameon=False)
    yield "08-history", f


def _geometry_rows(arms):
    labels = (("repeat", "Repeat unchanged batch"),
              ("pad_content", "Change masked values"),
              ("unpadded_width", "One → 128 copies, unpadded"),
              ("padded_width", "One → 128 copies, padded"),
              ("companions", "Replace other rows"),
              ("row_rotation", "Rotate complete rows"))
    rows = []
    for key, label in labels:
        row = [label]
        for group in ("registered", "exploratory"):
            checks = [arms[t][group] for t in TAGS]
            counts = [s["geometry"][key] for s in checks]
            for test, sample in zip(counts, checks, strict=True):
                if not (0 <= test["flips"] <= test["nonzero"] <= test["checked"] <= sample["diverged"]
                        and (key == "pad_content" or test["checked"] == sample["diverged"])):
                    raise ValueError("Inconsistent geometry counts")
            row.extend(sum(q[k] for q in counts) for k in ("checked", "nonzero", "flips"))
        rows.append(row)
    return rows


def _frontier(data):
    from matplotlib.ticker import MaxNLocator
    arms = data["fits"]
    path = data["chain"]
    edges = path + ["singleton_cache", "cached_batching"]
    if len(path) != 7 or set(arms) != set(TAGS):
        raise ValueError("Missing probes")
    labels = ["Generation wrapper", "Explicit attention mask", "Left padding", "Singleton to full batch",
              "Fresh cache at prefix length", "Unused cache capacity", "Incremental decoding",
              "Single-row incremental cache", "Batch with incremental cache"]
    f = page("Which changes can flip the next token?",
             "Each link compares two calls at the first differing token, using exactly the same earlier tokens.",
             "Counts are conditional on a sequence difference. Multiple links can flip a decision. The last two rows reverse the order\n"
             "of batching and caching. Incremental decoding also changes query shape. The two samples have different selection rules.",
             "09    /    Common-prefix checks")
    for i, (group, title, color) in enumerate((("registered","Prespecified",BLUE),
                                               ("exploratory","Selected after agreement",PLUM))):
        sample = [arms[t][group] for t in TAGS]
        n = sum(x["diverged"] for x in sample)
        m = sum(x["probed"] for x in sample)
        if not i and m != 32:
            raise ValueError("Incomplete registered sample")
        ax = f.add_axes([.277+.354*i,.221,.302,.501])
        panel(ax, f"{title}    ·    {n} of {m} differ", grid="x")
        nums = [sum(x["edges"][k]["flips"] for x in sample) for k in edges]
        ax.barh(np.arange(9), nums, height=.5, color=color)
        for j, value in enumerate(nums):
            ax.text(value+.03*max(1,n),j,str(value) if n else "—", va="center", size=10, color=INK)
        ax.axhline(6.5, lw=1, ls="--", color=QUIET)
        ax.set_yticks(range(9), labels if not i else [""]*9)
        ax.set_ylim(8.6,-.6)
        ax.set_xlim(0, max(1,n)*1.16)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6,integer=True))
        ax.set_xlabel("Next-token changes", labelpad=5)
    yield "09-path", f

    f = page("Does batch width matter with identical inputs?",
             "Supplementary tests at the first differing token, using the same history and an uncached full forward pass.",
             "A score change means any eligible logit differed. A winner change means the next token changed. Only padded rows can enter\n"
             "the masked-value check. These conditional comparisons cannot estimate the frequency of flips over the full sample.",
             "09B    /    Batch geometry")
    f.text(.462,.727, "Prespecified witnesses", color=BLUE, size=12, ha="center", weight="bold")
    f.text(.794,.727, "Exploratory witnesses", color=PLUM, size=12, ha="center", weight="bold")
    _table(f.add_axes([.063,.278,.885,.412]),
           ["Intervention", "Tested", "Score Δ", "Winner Δ", "Tested", "Score Δ", "Winner Δ"],
           _geometry_rows(arms), [2.55, 1, 1, 1, 1, 1, 1], accent=(3,6))
    f.text(.065,.195, "Replacing companions keeps the recipient slot fixed. Rotation moves each row, its history and its visual features together.",
           color=INK, size=10.8)
    f.text(.065,.153, "Both tests preserve the physical batch size. Only the two copy tests change the number of rows.",
           color=QUIET, size=10.8)
    yield "09-width", f

    f = page("Numerical drift and the first different choice",
             "Only pairs with different answers were replayed. Drift compares all eligible next-token scores on the shared prefix.",
             "Earlier means logits diverged before the first different choice. Multiple means at least two flips on the main path.\n"
             "Gap is the median winning margin over the runner-up, in logits. Dashes denote empty samples.",
             "10    /    First divergence")
    numbers = []
    for name, cohort in (("Prespecified","registered"), ("Exploratory","exploratory")):
        for t in TAGS:
            r = arms[t][cohort]
            def fmt(s, n):
                return f"{s['median']:.{n}f}" if s else "—"
            numbers.append([tag(t), name, f"{r['diverged']}/{r['probed']}",
                            fmt(r["first_logit_step"],1), fmt(r["step"],1), r["earlier_logit_change"],
                            r["multi_edge"], fmt(r["paths"]["scalar"]["top_two_gap"],3),
                            fmt(r["paths"]["fixed"]["top_two_gap"],3)])
    _table(f.add_axes([.064,.265,.89,.495]),
           ["Fit","Group","Changed","Logit step","Choice step","Earlier","Multiple","Scalar gap","Fixed gap"],
           numbers, [1,1.65,1.15,1.2,1.33,1,1.1,1.2,1.2], fontsize=10.5)
    repeats = [arms[t]["prefill"] for t in TAGS if t.endswith("D")]
    total = sum(r["distinct_media"] for r in repeats)
    def count(key):
        return sum(r[key] for r in repeats)
    f.text(.066,.203,"Gated prefill    /    Matched → swapped → matched", color=TEAL, weight="bold", size=11.2)
    f.text(.066,.153, f"Repeat agreement across {total} probes with different visual inputs     ·     "
           f"Logits {count('repeated_logits')}/{total}     ·     Keys {count('repeated_keys')}/{total}     ·     "
           f"Values {count('repeated_values')}/{total}     ·     Swap changed logits {count('intervening_logits_changed')}/{total}",
           color=INK, size=10.7)
    yield "10-margins", f


def _visual(data):
    if (data["groups"] != 769 or data["draws"] != 20000 or data["adjusted_level"] != .975
            or data["anchors_per_fit"] != 64 or not data["matched_anchors_reproduced"]
            or not data["fixed_pair_means_reproduced"]):
        raise ValueError("Invalid donor control")
    f = page("Does replacing the photograph hurt the gated reader?",
             "The expression and site coordinates stay fixed. The replacement supplies the image pixels and the visual prefix.",
             "Each interval covers a scalar effect at 97.5% after adjustment for two seeds. Resample the 769 paired donor groups together.\n"
             "Fixed-cache points are descriptive. Dependence on a photo does not establish the value of swapping sites within that photo.",
             "11    /    Visual dependence")
    ax = f.add_axes([.113,.304,.35,.392])
    panel(ax, "Matched minus wrong image (percentage points)", grid="x")
    ax.axvline(0,lw=1,color=INK)
    numbers = []
    for i, t in enumerate(("42-D", "43-D")):
        a = data["cells"][t]
        x = a["scalar_mw"]
        limits = None if x["adj_lo"] is None else (x["adj_lo"], x["adj_hi"])
        interval(ax,1-i+.1,x["estimate"],limits,BLUE,"o", "Scalar" if not i else None)
        interval(ax,1-i-.1,a["fixed_mw"],None,AMBER,"s", "Fixed cache" if not i else None)
        for k, name, val in (("scalar","Scalar",x["estimate"]), ("fixed","Fixed cache",a["fixed_mw"])):
            p = a["accuracy_pct"]
            numbers.append([tag(t),name,f"{p[k+'_matched']:.3f}",f"{p[k+'_wrong_image']:.3f}",f"{val:+.3f}"])
    ax.set_ylim(-.42,1.42)
    ax.set_yticks([1,0], ["D · 42","D · 43"])
    ax.legend(ncol=2,frameon=False,loc="upper center", bbox_to_anchor=(.5,-.13))
    _table(f.add_axes([.518,.34,.434,.357]),["Fit","Decoder","Own %","Donor %","Δ pp"],
           numbers,[.86,1.48,1.12,1.21,1.07],accent=(4,),fontsize=10.4)
    f.text(.522,.271,"Matched control checks",color=TEAL,weight="bold",size=11.6)
    f.text(.522,.214,"Per seed, each decoder reproduced 64 matched answers exactly.\n"
           "All 5,068 fixed pair averages matched their own #70 controls.",color=QUIET,size=10.5,linespacing=1.45,va="center")
    yield "11-visual", f


def _telemetry(data):
    """One sample in each bin represents its median. Keep raw maxima in the table."""
    full = data["paired_judgments"] == 81088
    if not full and data["paired_judgments"] != 20272:
        raise ValueError("Incomplete replay")
    order = TAGS if full else TAGS[2:]
    duration = data["seconds"]
    x = np.asarray([p[0] for p in data["samples"]])
    points = np.asarray([p[1] for p in data["samples"]])
    if (set(data["fits"]) != set(order) or not (np.diff(x) > 0).all()
            or points.shape != (data["overall"]["polls"],4,3)):
        raise ValueError("Wrong display timeline")
    label = "paired answers" if full else "donor comparisons"
    width = max(5, int(np.ceil(duration/750)))
    cuts = np.flatnonzero(np.diff(x//width)) + 1
    times = np.array([np.median(a) for a in np.split(x, cuts)])/3600
    binned = np.stack([np.median(a,axis=0) for a in np.split(points,cuts)])
    name = "Full K72 comparison" if full else "Wrong-image check"
    no = 12 if full else 13
    lost = data["overall"]["longest_gap_s"]
    f = page(f"{name} took {duration/3600:.2f} hours on four chips",
             f"{data['paired_judgments']:,} {label} including startup, visual processing and both decoders. "
             f"{len(x):,} complete tpu-top polls.",
             f"Lines show {width}-second medians per chip. Longest polling gap {lost:.1f} s. Shading estimates the active interval of each fit.\n"
             "The HBM table uses the highest display sample. The isolated XProf captures measure allocator peaks separately.",
             f"{no}    /    Sampled activity")
    colors = (BLUE,TEAL,AMBER,PLUM)
    for j, (k, lab) in enumerate(((2,"Duty cycle"), (0,"HBM occupancy"), (1,"Matrix activity"))):
        ax = f.add_axes([.1,.608-.211*j,.484,.132])
        for i,t in enumerate(order):
            fit = data["fits"][t]
            left, right = (fit[key]/3600 for key in ("start_s","end_s"))
            ax.axvspan(left,right,color="#F0F5F8" if i%2 else "#E6F2EF")
            if not j:
                ax.text((left+right)/2,1.07,tag(t),color=QUIET,ha="center",transform=ax.get_xaxis_transform())
        for i,c in enumerate(colors):
            ax.plot(times,binned[:,i,k],color=c,linewidth=1,alpha=.84,label="TPU "+str(i))
        ax.set_ylim(-.5,101 if k==2 else max(4,1.13*binned[:,:,k].max()))
        ax.set_xlim(0,duration/3600)
        ax.set_ylabel(lab+" (%)",size=9.3)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,colors=QUIET,pad=4,labelsize=9.3,labelbottom=j==2)
        if j == 2:
            ax.set_xlabel("Elapsed hours")
            ax.legend(ncol=2,frameon=False,bbox_to_anchor=(1.14,1),loc="upper left",
                      columnspacing=1.9, handlelength=2.3)
    nums = [[r["rank"],f"{r['max_hbm_pct']:.1f}", f"{r['median_duty_pct']:.1f}",
             f"{r['median_mxu_pct']:.1f}"] for r in data["overall"]["ranks"]]
    _table(f.add_axes([.627,.405,.32,.312]), ["Chip","HBM max","Duty p50","MXU p50"],
           nums, [.8,1.45,1.45,1.4], fontsize=10.4)
    f.text(.628,.749, "Display readings by chip (%)", weight="bold", size=11.7, color=INK)
    f.text(.63,.351,f"{data['paired_per_s']:.2f} {label} per second", color=TEAL, weight="bold", size=11.0)
    yield ("12-full-polls" if full else "13-donor-polls"), f


def _profiles(data):
    from matplotlib.lines import Line2D
    if (data["captures"], data["ranks"], data["warmup"], data["active"]) != (8,32,3,5):
        raise ValueError("Wrong profile scope")
    records = [(t,d,data["profiles"][t][d]) for t in TAGS for d in ("scalar","fixed")]
    for t,d,obs in records:
        if (obs["fit"] != t or obs["decoder"] != d or [x["rank"] for x in obs["ranks"]] != [0,1,2,3]
                or obs["recipients_per_step"] != (1 if d == "scalar" else 128)):
            raise ValueError("Warning, mismatched profile")
    f = page("Generation cost depends on the unit of comparison",
             "Matched prompts after visual preparation. Each chip has its own profiling window, with 3 warmups and 5 measured calls.",
             "Left shows a whole generation call. Right divides each call by the number of recipients. Fixed always computes 24 positions.\n"
             "A scalar call stops at EOS or 24. Markers include synchronization and tracing. These profiles cannot establish serving latency.",
             "14    /    Generation profiles")
    for j, title in enumerate(("Median generation time per call (ms)", "Amortized cost per recipient (ms, log scale)")):
        ax = f.add_axes([.115+.458*j,.271,.356,.452])
        panel(ax,title,grid="x")
        valid = []
        for t,d,obs in records:
            scale = obs["recipients_per_step"] if j else 1
            val = obs["median_marker_ms"]
            color, marker = (BLUE,"o") if d == "scalar" else (AMBER,"s")
            y = 3-TAGS.index(t)+(.13 if d == "scalar" else -.13)
            if val is None:
                ax.text(.97, y, "Unavailable", va="center", ha="right", transform=ax.get_yaxis_transform(), color=color)
                continue
            nums = np.array(obs["marker_range_ms"])/scale
            valid.extend(nums)
            interval(ax,y,val/scale,nums,color,marker)
            ax.annotate(f"{val/scale:,.2f}",(nums[1],y),xytext=(7,0),textcoords="offset points",
                        color=color,va="center",fontsize=9.8)
        if valid:
            if j:
                ax.set_xscale("log")
                ax.set_xlim(min(valid)/1.45,max(valid)*(max(valid)*1.45/min(valid))**.34*1.22)
            else:
                ax.set_xlim(0,max(valid)*1.37)
        ax.set_ylim(-.46,3.46)
        ax.set_yticks([3,2,1,0],[tag(t) for t in TAGS])
    legend = [Line2D([],[],marker=m,lw=1.7,color=c,label=lab) for c,m,lab in
              [(BLUE,"o","Scalar · one recipient"), (AMBER,"s","Fixed · 128 recipients")]]
    f.legend(handles=legend,ncol=2,loc="center",bbox_to_anchor=(.377,.156),frameon=False)
    f.text(.618,.151,"Whiskers span the four per-chip medians.",color=QUIET,size=10.1)
    yield "14-cost", f

    sampled = all("monitor" in obs and all(row["memory"] is None for row in obs["ranks"])
                  for _, _, obs in records)
    if sampled:
        f = page("Sampled HBM occupancy during each profile launch",
                 "Each chart includes startup, warmup, four serial chip windows and teardown. Values are percentages of chip capacity.",
                 "XProf allocator snapshots were unavailable. These tpu-top readings can miss short peaks and include idle time.\n"
                 "The labeled maximum is the highest sampled percentage across four chips during the entire launch.",
                 "15    /    HBM display samples")
    else:
        f = page("HBM during the isolated generation calls",
                 "Columns use independent elapsed times. Rows show the same checkpoint on four chips in successive capture windows.",
                 "XProf allocator snapshots sorted by integer picoseconds within each capture. Peaks come from allocator summaries.\n"
                 "Each axis begins at the first reported allocation. Traces are aligned by relative time only. Missing counters stay blank.",
                 "15    /    Memory by chip")
    colors = [BLUE,TEAL,AMBER,PLUM]
    for j,(t,d,obs) in enumerate(records):
        x0=.123+.446*(j%2)
        y0=.628-.147*(j//2)
        ax = f.add_axes([x0,y0,.344,.102])
        peaks = []
        for row in obs["ranks"]:
            if row["memory"] is None:
                continue
            peaks.append(row["memory"]["peak_hbm_gib"])
            pts = np.asarray(row["points_ps_bytes"])
            if np.any(np.diff(pts[:,0])<0):
                raise ValueError("Unsorted memory snapshot")
            ax.plot(pts[:,0]/1e12, pts[:,1]/2**30, lw=1.05, color=colors[row["rank"]], alpha=.84)
        if sampled:
            series = np.asarray(obs["monitor"]["hbm_pct"], dtype=float)
            if (series.shape != (obs["monitor"]["polls"], 5) or len(series) < 2 or not np.isfinite(series).all()
                    or np.any(np.diff(series[:, 0]) <= 0) or series[0, 0] < 0
                    or series[-1, 0] > obs["monitor"]["seconds"]+3
                    or np.any((series[:, 1:] < 0) | (series[:, 1:] > 100))):
                raise ValueError("Invalid chart samples")
            for idx, line in enumerate(colors):
                ax.plot(series[:, 0], series[:, idx+1], lw=1.1, color=line, alpha=.82)
            ax.set_ylim(0,100)
            ax.set_yticks([0,50,100], ["0%", "50%", "100%"])
            ax.text(.982,.76, f"Observed max {series[:, 1:].max():.1f}%", transform=ax.transAxes, ha="right",
                    fontsize=9.5, color=INK, bbox=dict(facecolor="white", edgecolor="none", alpha=.86, pad=1.2))
        elif peaks:
            ax.set_ylim(0, max(peaks)*1.22)
            ax.text(.982,.77, f"Peak {max(peaks):.2f} GiB · {len(peaks)}/4",transform=ax.transAxes,ha="right",
                    fontsize=9.5,color=INK, bbox=dict(facecolor="white",edgecolor="none",alpha=.82,pad=1.2))
        else:
            ax.text(.5,.5,"HBM snapshots unavailable",transform=ax.transAxes,ha="center",color=QUIET)
            ax.set_xticks([])
            ax.set_yticks([])
        if j<2:
            ax.set_title("Scalar" if not j else "Fixed cache", weight="bold", pad=10, loc="left", color=INK)
        if not j%2:
            ax.set_ylabel(tag(t),weight="bold",size=10)
        if j>=6:
            ax.set_xlabel("Seconds since launch" if sampled else "Seconds since first sample",size=9.2)
        ax.spines[["right","top"]].set_visible(False)
        ax.tick_params(length=0, labelcolor=QUIET, labelsize=8.5)
    handles = [Line2D([],[],lw=2,color=c,label=f"TPU {i}") for i,c in enumerate(colors)]
    f.legend(handles=handles,ncol=4,loc="center",bbox_to_anchor=(.52,.106),frameon=False,fontsize=9.2)
    yield "15-occupancy" if sampled else "15-allocator", f

    f = page("Compute and bandwidth in the captured programs",
             "Each point on the left is an XProf Program total for one chip, including infeed and outfeed.",
             "The line uses the hardware limits reported by XProf. Eligible Program totals contribute once per rank and capture.\n"
             "Dashes denote missing counters. Utilization reports device activity. Roofline efficiency compares achieved rate to the bound.",
             "16    /    XProf roofline")
    ax = f.add_axes([.109,.275,.335,.434])
    panel(ax,"Achieved GFLOP/s",grid="both")
    valid, table, limits = [], [], set()
    def pct(vals):
        values = [v for v in vals if v is not None]
        return f"{np.median(values):.2f}" if values else "—"
    for t,d,obs in records:
        ranks = obs["ranks"]
        roofs = [r["roofline"] for r in ranks if r["roofline"] is not None]
        for r in roofs:
            x, y = r["hbm_flop_per_byte"],r["measured_gflops"]
            valid.append((x,y))
            limits.add((r["peak_gflops"],r["peak_hbm_gib_s"]))
            ax.scatter(x,y,marker="o" if d=="scalar" else "s",color=BLUE if d=="scalar" else AMBER,
                       s=37,alpha=.78,edgecolors="white",lw=.5,zorder=4)
        table.append([tag(t),d.title(),f"{len(roofs)}/4",pct([r["duty_cycle_pct"] for r in ranks]),
                      pct([r["mxu_utilization_pct"] for r in ranks]),pct([r["program_hbm_bw_pct"] for r in roofs]),
                      pct([r["roofline_efficiency_pct"] for r in ranks])])
    if valid:
        ax.set_xscale("log")
        ax.set_yscale("log")
        if len(limits)==1:
            peak,bw = limits.pop()
            slope = bw*2**30/1e9
            a = [v[0] for v in valid]+[peak/slope]
            x = np.geomspace(min(a)*.59,max(a)*1.65,150)
            ax.plot(x,np.minimum(slope*x,peak),color=INK,lw=1.45)
        ax.set_xlabel("Arithmetic intensity (FLOP/byte)",labelpad=7)
    else:
        ax.text(.5,.5,"Inclusive totals unavailable",transform=ax.transAxes,ha="center",color=QUIET)
        ax.set_xticks([])
        ax.set_yticks([])
    handles = [Line2D([],[],lw=0,marker=m,color=c,label=lab) for c,m,lab in
               [(BLUE,"o","Scalar"),(AMBER,"s","Fixed cache")]]
    f.legend(handles=handles,ncol=2,loc="center",bbox_to_anchor=(.277,.15),frameon=False)
    _table(f.add_axes([.488,.202,.467,.522]),["Fit","Call","Rows","Duty","MXU","BW","Eff."],
           table,[1.1,1.1,1,1,1,1,1],fontsize=9.8)
    f.text(.489,.756,"XProf totals and median chip percentages",weight="bold",color=INK,size=11.7)
    f.text(.49,.154,"Rows counts available totals. BW is bandwidth versus peak.",color=QUIET,size=10)
    yield "16-roofline", f


def _sources(data):
    """Reject summaries from unrelated replays before creating the output directory."""
    parents = {data[key]["replay_sha256"] for key in ("frontier", "visual", "profiles") if key in data}
    if "history" in data:
        parents.add(data["history"]["primary_seal"])
    if "scores" in data:
        proof = data["scores"]["verification"]
        parents.add(proof["seal_sha256"])
        if "systems" in data and data["systems"]["registration"] != proof["registration_sha256"]:
            raise ValueError("Wrong primary telemetry")
    if "visual" in data and "donor-systems" in data:
        if data["visual"]["registration_sha256"] != data["donor-systems"]["registration"]:
            raise ValueError("Wrong donor telemetry")
    if len(parents) > 1:
        raise ValueError("Mixed decoder replay seals")


def main(argv=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    renderers = {"gates": _gates, "scores": _scores, "history": _history, "frontier": _frontier,
                 "visual": _visual, "systems": _telemetry, "donor-systems": _telemetry,
                 "profiles": _profiles}
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for key in renderers:
        parser.add_argument("--" + key, type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if not any(getattr(args, key.replace("-", "_")) for key in renderers):
        parser.error("Supply at least one analysis")
    reports = {}
    for key in renderers:
        path = getattr(args, key.replace("-", "_"))
        if path:
            reports[key] = json.loads(path.read_text())
    _sources(reports)
    out = args.output
    out.mkdir(mode=0o700, parents=True)
    with plt.rc_context({"font.family":"DejaVu Sans", "pdf.fonttype":42, "font.size":10,
                         "axes.edgecolor":LIGHT, "text.color":INK, "axes.labelcolor":QUIET}), \
            PdfPages(out/"decoder-report.pdf", metadata={"Title": "SoftWhere K72 decoder audit",
                                                          "CreationDate":None}) as pdf:
        for key, fn in renderers.items():
            if key in reports:
                for name, fig in fn(reports[key]):
                    fig.savefig(out/(name+".png"), dpi=144, facecolor="white")
                    pdf.savefig(fig)
                    plt.close(fig)
                    print(name)


if __name__ == "__main__":
    main()
