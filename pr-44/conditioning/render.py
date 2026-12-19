"""Render all six pages from public aggregate statistics only."""

from pathlib import Path
import json

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
import numpy as np


ROOT = Path(__file__).resolve().parent
Q = json.loads((ROOT / "quality.json").read_bytes())
assert Q["decision"] == dict(advance=False, positive=4, required=8)
SEEDS = Q["seeds"]
KEYS = [("42", "shared"), ("42", "dense"), ("43", "shared"), ("43", "dense")]
ROWS = ["42   ·   Sparse", "42   ·   Dense", "43   ·   Sparse", "43   ·   Dense"]
NAVY, TEAL, BLUE, RUST, MUTED = "#142E45", "#00746B", "#315FAA", "#9C491F", "#476173"
GRID, PALE = "#CFDCE3", "#EFF5F7"
mpl.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11.5, "text.color": NAVY,
    "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "figure.facecolor": "white",
    "xtick.color": MUTED, "ytick.color": NAVY, "xtick.major.size": 0, "ytick.major.size": 0,
    "axes.spines.top": False, "axes.spines.left": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "axes.unicode_minus": True,
})


def page(num, topic, title, subtitle, foot):
    fig = plt.figure(figsize=(14.2, 7.9))
    fig.text(.047, .928, "SOFTWHERE    /    PR 44     •     " + topic.upper(),
             color=TEAL, weight="bold", size=10.5)
    fig.text(.953, .928, f"ADE20K   /   K = 72   /   D = 2       {num:02}   /   06",
             ha="right", size=10.5, color=MUTED, weight="bold")
    fig.text(.046, .848, title, size=21, weight="bold")
    fig.text(.047, .791, subtitle, size=12.6, color=MUTED)
    fig.add_artist(Line2D([.047,.952], [.134,.134], color=GRID, lw=1.2))
    fig.text(.047, .075, foot, va="center", size=10.9, linespacing=1.56, color=MUTED)
    return fig


def axis(fig, region, title, limit, ticks, *, labels=None, n=4, zero=True):
    ax = fig.add_axes(region)
    ax.set_xlim(*limit)
    ax.set_xticks(ticks)
    ax.set_ylim(n-.48, -.55)
    ax.set_yticks(range(n), labels or [""]*n, fontsize=11.5)
    ax.tick_params(axis="y", pad=14)
    ax.tick_params(axis="x", pad=8, labelsize=10.8)
    ax.grid(axis="x", lw=.8, color=GRID, zorder=0)
    ax.set_axisbelow(True)
    if zero:
        ax.axvline(0, color="#7794A6", lw=1.45, ls=(0,(3,2)), zorder=1)
    ax.axhline(n/2-.5, color=GRID, lw=1)
    ax.set_title(title, loc="left", size=12.5, weight="bold", color=NAVY, pad=16)
    return ax


def fmt(x, n=3):
    return f"{x:+.{n}f}".replace("-", "−")


def interval(ax, y, val, color, *, marker="o", label=True):
    x, l, h = (val[k] for k in ("gain_pp", "ci_low_pp", "ci_high_pp"))
    ax.plot([l,h], [y,y], color=color, lw=2.3, solid_capstyle="round")
    ax.scatter([l,h], [y,y], s=45, marker="|", c=color, lw=1.5, zorder=3)
    ax.scatter(x, y, s=94, c=color, edgecolor="white", lw=1.3, marker=marker, zorder=4)
    if label:
        ax.annotate(fmt(x), (x,y), xytext=(0,10), textcoords="offset points", ha="center",
                    color=color, weight="bold", size=10.9)


def save(fig, pdf, name):
    fig.savefig(ROOT / (name + ".png"), dpi=148, facecolor="white")
    pdf.savefig(fig)
    plt.close(fig)


def effects(seed, arm, variant="native"):
    return SEEDS[seed]["results"][arm][variant]["contrasts_pp"]


def primary(pdf):
    fig = page(1, "Image-specific layout gain", "Both methods benefit from using the image’s own layout",
               "The extra benefit for SoftWhere is uncertain in every comparison. Values are pixel mIoU differences in percentage points.",
               "The 95% intervals use 20,000 paired draws of 1,000 groups linking donor cycles and repeated scenes within each seed.\n"
               "Four of eight required lower bounds cleared zero. All four came from the SoftWhere gain. The original defaults stay in place.")
    for i, (name, title, color) in enumerate([
        ("soft_gain", "SoftWhere gain", TEAL),
        ("matched_gain", "LookWhere + NMS gain", BLUE),
        ("interaction", "Difference in gains", RUST)]):
        ax = axis(fig, [.151+i*.281, .233, .237, .426], title, (-1.06,2.42),
                  [-1,0,1,2], labels=ROWS if i==0 else None)
        for y,(seed, arm) in enumerate(KEYS):
            interval(ax, y, effects(seed, arm)[name], color, marker=["o","s","D"][i])
    fig.text(.047,.685,"SEED   /   FIT",color=MUTED,size=10.4,weight="bold")
    fig.text(.151,.157,"Own minus borrowed layout",size=10.5,color=MUTED)
    fig.text(.432,.157,"Own minus borrowed layout",size=10.5,color=MUTED)
    fig.text(.713,.157,"SoftWhere minus matched control",size=10.5,color=MUTED)
    save(fig, pdf, "01-gains")


def scores(pdf):
    fig = page(2, "Absolute scores", "Borrowed layouts lower mIoU in all four comparisons",
               "The image, low-resolution prefix and labels stay fixed. A different scene supplies the 72 locations. Values are pixel mIoU (%).",
               "Sparse and dense name how the readout was fitted. Both evaluate sparse inputs. These comparisons use the same 2,019 calibration images.\n"
               "Each line connects two pooled scores. It does not describe the direction of change on each individual image.")
    for col,(prefix,title,color) in enumerate([("soft","SoftWhere",TEAL),("matched","LookWhere + NMS",BLUE)]):
        ax = axis(fig, [.153+col*.422, .239, .369, .424], title,(25.15,31.24),[26,27,28,29,30,31],
                  labels=ROWS if not col else None, zero=False)
        for y,(seed, arm) in enumerate(KEYS):
            p = SEEDS[seed]["results"][arm]["native"]["miou_pct"]
            a, b = p[prefix+"_donor"], p[prefix+"_own"]
            ax.plot([a,b], [y,y], color=color, lw=2.6)
            ax.scatter(a,y, s=80, c="white", edgecolors=color, lw=2.2, zorder=3)
            ax.scatter(b,y, s=85, c=color, edgecolors="white", lw=1.0, zorder=3)
            for x,dx,ha in ((a,-10,"right"),(b,10,"left")):
                ax.annotate(f"{x:.3f}",(x,y),xytext=(dx,0),textcoords="offset points",ha=ha,
                            va="center",color=color,size=10.8,weight="bold")
    fig.text(.047,.687,"SEED   /   FIT",color=MUTED,size=10.4,weight="bold")
    fig.text(.152,.157,"○   Borrowed layout          ●   Own layout",size=11,color=MUTED)
    save(fig,pdf,"02-scores")


def decompose(pdf):
    fig = page(3,"Paired method gaps","Neither layout condition establishes a lead for SoftWhere",
               "A positive gap favors SoftWhere over LookWhere + NMS. Subtracting the two gaps gives the difference in gains.",
               "Whiskers mark nominal 95% intervals in pixel mIoU points, conditional on the fits and assignments. Every interval includes zero.\n"
               "The difference in gains must be evaluated within the same draw. Subtracting two interval endpoints would give a different result.")
    for i,(key,title,color) in enumerate([("own_gap","Own-layout gap",TEAL),("donor_gap","Borrowed-layout gap",BLUE),
                                          ("interaction","Own gap − borrowed gap",RUST)]):
        ax=axis(fig,[.151+i*.281,.235,.237,.422],title,(-1,1),[-1,-.5,0,.5,1],labels=ROWS if not i else None)
        for y,(seed,arm) in enumerate(KEYS):
            interval(ax,y,effects(seed,arm)[key],color,marker=["o","s","D"][i])
    fig.text(.047,.685,"SEED   /   FIT",color=MUTED,size=10.4,weight="bold")
    save(fig,pdf,"03-gaps")


def allocation(pdf):
    fig=page(4,"Allocation sensitivity","No allocation rule shows a reliable difference in gains",
             "Each panel shows the SoftWhere gain minus the matched LookWhere gain in pixel mIoU points, with nominal 95% intervals.",
             "The native rule uses four quotas of 18 for SoftWhere and one ranking for LookWhere. Both sensitivity tests use one ranking per method.\n"
             "Each site takes its highest score across maps, either after spatial softmax on each map or directly from raw scores.")
    for i,(name,title,color) in enumerate([("native","Native allocation",RUST),
                                          ("common","Maximum after softmax",TEAL),
                                          ("raw","Maximum of raw scores",BLUE)]):
        ax=axis(fig,[.151+i*.281,.235,.237,.422],title,(-1.26,1.26),[-1,-.5,0,.5,1],labels=ROWS if i==0 else None)
        for y,(seed,arm) in enumerate(KEYS):
            interval(ax,y,effects(seed,arm,name)["interaction"],color,marker="D")
    fig.text(.047,.685,"SEED   /   FIT",color=MUTED,size=10.4,weight="bold")
    save(fig,pdf,"04-allocation")


def overlap(pdf):
    fig=page(5,"Perturbation severity","A borrowed layout keeps more of SoftWhere’s original sites",
             "The native median is 19 shared sites for SoftWhere and 9 for LookWhere + NMS. Each layout contains 72 unique sites.",
             "Dots show medians. Lines span the 10th to 90th percentiles over images. More shared sites mean less geometric disruption.\n"
             "No tested pair had the same site set. The uniform grid stays fixed by construction. A grid swap was not scored separately.")
    labels=["SoftWhere","LookWhere + NMS","SoftWhere · softmax","SoftWhere · raw"]
    for i,s in enumerate(("42","43")):
        v=SEEDS[s]
        ax=axis(fig,[.208+i*.391,.237,.342,.428],"Seed "+s,(0,41),[0,10,20,30,40],
                labels=labels if not i else None,zero=False)
        names=[*v["policies"]["native"],v["policies"]["common"][0],v["policies"]["raw"][0]]
        for y,n in enumerate(names):
            l,med,h=v["layout"][n]["shared_sites_p10_p50_p90"]
            color=BLUE if y==1 else TEAL
            ax.plot([l,h],[y,y],color=color,lw=3.2,solid_capstyle="round")
            ax.scatter(med,y,s=105,c=color,marker="s" if y==1 else "o",edgecolor="white",lw=1.4,zorder=4)
            ax.annotate(f"{med:.0f}",(med,y),xytext=(0,11),textcoords="offset points",ha="center",
                        weight="bold",size=11.6,color=color)
    fig.text(.047,.691,"NATIVE SELECTORS",color=MUTED,size=10,weight="bold")
    fig.text(.047,.437,"ONE RANKING",color=MUTED,size=10,weight="bold")
    fig.text(.208,.157,"Intersection size of the original and borrowed site sets",size=10.8,color=MUTED)
    save(fig,pdf,"05-overlap")


def coverage(pdf):
    fig=page(6,"Descriptive spatial coverage","Matched LookWhere covers more small regions on its own images",
             "Native layouts are compared by the share of eligible components containing at least one selected site. Both readouts use the same sites.",
             "Small components occupy 3–25 grid cells. Eligible images have at least three components. Crowded images have at least six.\n"
             "The crowded subset contains 8,489 components in 810 images. These are descriptive aggregates, separate from the mIoU decision.")
    for i,(key,title) in enumerate([("recall_pct","All eligible components (%)"),("crowded_recall_pct","Crowded subset (%)")]):
        ax=axis(fig,[.198+i*.39,.237,.346,.428],title,(34.5,74.5),[40,50,60,70],
                labels=["42   ·   SoftWhere","42   ·   Matched NMS","43   ·   SoftWhere","43   ·   Matched NMS"]
                if i==0 else None,zero=False)
        for y,(s,j) in enumerate([("42",0),("42",1),("43",0),("43",1)]):
            row=SEEDS[s]
            name=row["policies"]["native"][j]
            v=row["descriptive_coverage"]["methods"]
            a,b=v[name+"_reassigned"][key],v[name][key]
            color=(TEAL,BLUE)[j]
            ax.plot([a,b],[y,y],color=color,lw=2.5)
            ax.scatter(a,y,s=75,c="white",edgecolors=color,lw=2,zorder=4)
            ax.scatter(b,y,s=90,c=color,edgecolors="white",lw=1.2,zorder=4)
            for x,dx,ha in ((a,-10,"right"),(b,10,"left")):
                ax.annotate(f"{x:.2f}",(x,y),xytext=(dx,0),textcoords="offset points",ha=ha,
                            va="center",color=color,size=11,weight="bold")
    fig.text(.047,.689,"SEED   /   SELECTOR",color=MUTED,size=10,weight="bold")
    fig.text(.198,.157,"○   Borrowed layout          ●   Own layout          /          10,615 eligible components across 1,356 images",size=10.7,color=MUTED)
    save(fig,pdf,"06-coverage")


if __name__ == "__main__":
    with PdfPages(ROOT / "layout-conditioning.pdf",
                  metadata={"Title":"Do sparse layouts help their own images?",
                            "Author":"SoftWhere · PR 44", "CreationDate":None, "ModDate":None}) as pdf:
        for draw in (primary, scores, decompose, allocation, overlap, coverage):
            draw(pdf)
