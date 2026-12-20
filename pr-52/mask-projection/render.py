"""Recreate the PR #52 evidence figures from the published tables only."""

import csv
from io import BytesIO
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
import numpy as np

P = Path(__file__).resolve().parent
S = ("42A", "42B", "43B", "43A")
PANELS = ("mask", "project", "both")
V = ("base", *PANELS)
LABEL = {"base": "Reference", "mask": "Mask only", "project": "Projection only", "both": "Combined"}
N, R, F, K = "soft_native72", "soft_rank72", "soft_full64", "soft_skip64"
M, L, G, H = "matched72", "matched64", "grid72", "grid64"
ARMS = (N, R, F, K, M, L, G, H)
SOFT, CONTROLS = ARMS[:4], ARMS[4:]
NAME = dict(zip(ARMS, ["Native 72", "Rank 72", "Full 64", "Skip 64", "Matched 72", "Matched 64", "Grid 72", "Grid 64"]))
NAVY, INK, GRAY, HAIR = "#112C45", "#354E62", "#556D7E", "#CEDAE1"
TEAL, BLUE, RUST, PLUM = "#006959", "#225AA8", "#A34423", "#705199"
LIGHT, TINT, SALMON = "#F0F5F7", "#DAF1E8", "#FAE6DD"
PAL = [TEAL, BLUE, PLUM, RUST]
COL = dict(zip(V, [GRAY, TEAL, RUST, BLUE]))
mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11.5, "text.color": NAVY,
    "axes.edgecolor": HAIR, "axes.labelcolor": INK, "figure.facecolor": "white",
    "xtick.color": GRAY, "ytick.color": INK, "xtick.major.size": 0, "ytick.major.size": 0,
    "axes.spines.top": False, "axes.spines.left": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "axes.unicode_minus": True})

CHAPTERS = [
    ("decision", "Engineering decision"),
    ("mask-screen", "The mask screen"),
    ("projection", "Selected-patch projection"),
    ("quality", "Output equivalence"),
    ("latency", "Ordinary latency"),
    ("mask-only", "Mask only"),
    ("project-only", "Projection only"),
    ("both", "Combined implementation"),
    ("tails", "Tail latency and baseline drift"),
    ("interaction", "Interactions"),
    ("controls", "Equally optimized controls"),
    ("sensitivity", "Position and chip sensitivity"),
    ("telemetry", "Sampled four-chip activity"),
    ("xprof", "Isolated XProf measurements"),
    ("roofline", "Compute and memory"),
    ("operators", "Device operations"),
    ("hbm", "Sampled HBM occupancy"),
    ("research", "Research decision"),
]

def read(n):
    with (P / (n + ".csv")).open(newline="") as f:
        return list(csv.DictReader(f))

def table(n, *cols):
    return {tuple(r[c] for c in cols): r for r in read(n)}

def number(x, n=2, sign=False):
    return (f"{x:+.{n}f}" if sign else f"{x:.{n}f}").replace("-", "−")

def delta(x, n=2):
    return number(x, n, True)

def extent(x, n=2, signed=False):
    return number(min(x), n, signed) + " to " + number(max(x), n, signed)

def text(f, x, y, s, size=11, c=INK, bold=False, ha="left", **kw):
    return f.text(x, y, s, size=size, color=c, weight="bold" if bold else "normal",
                  va="center", ha=ha, linespacing=1.3, **kw)

def rule(f, x, y, w, color=HAIR, lw=.8):
    f.add_artist(Line2D([x,x+w],[y,y],color=color,lw=lw,zorder=1))

def box(f, x, y, w, h, c, **kw):
    f.add_artist(Rectangle((x,y),w,h,facecolor=c,edgecolor="none",transform=f.transFigure,zorder=0,**kw))

def page(i, title, intro, note):
    f = plt.figure(figsize=(14.6, 8.1))
    box(f, .048, .920, .0115, .021, TEAL)
    text(f, .070, .930, "SOFTWHERE    /    52       " + CHAPTERS[i-1][1].upper(), 10.8, TEAL, True)
    text(f, .952, .930, f"ADE20K    •    TPU v6e    /    B1        {i:02}   /   {len(CHAPTERS):02}",
         10.2, GRAY, True, "right")
    text(f, .046, .847, title, 21.2, NAVY, True)
    text(f, .048, .782, intro, 12.1, GRAY)
    rule(f, .048, .135, .904, lw=1.1)
    text(f, .048, .080, note, 10.7, INK)
    return f

def save(f, pdf, i):
    name = f"{i:02}-" + CHAPTERS[i-1][0] + ".png"
    f.savefig(P/name, dpi=128, facecolor="white")
    pdf.savefig(f)
    plt.close(f)

def axis(f, bounds):
    a = f.add_axes(bounds)
    a.set_axisbelow(True)
    a.grid(axis="x", color=HAIR, lw=.65)
    a.xaxis.set_major_locator(MaxNLocator(5))
    a.tick_params(axis="both",labelsize=10)
    return a

def header(f, y, labels, xs, start=.048, end=.952):
    for j, (x, name) in enumerate(zip(xs, labels, strict=True)):
        text(f,x,y,name,10.3,GRAY,True,"left" if not j else "right")
    rule(f,start,y-.029,end-start)

def row(f, y, i, label, cols, xs, *, size=11.5, mark=None, start=.048, end=.952, step=.054):
    if i % 2 == 0:
        box(f,start-.004,y-step*.48,end-start+.01,step*.96,LIGHT)
    text(f,xs[0],y,label,size,NAVY,True)
    for j, (x, s) in enumerate(zip(xs[1:],cols,strict=True)):
        active = mark is not None and j in mark
        text(f,x,y,s,size,TEAL if active else INK,active,"right")

def screening(pdf):
    d = json.loads((P/"study.json").read_text())["diagnostics"]
    def value(run,key):
        return d[run]["measures"][key]
    f = page(2, "The fastest synthetic mask changed real pixels",
        "Screen time covers mask generation and a synchronized host return. The real-image check decided eligibility.",
        "Real-input check    •    28 disjoint warmup images × eight policies per seed. Every candidate retained the ordered IDs and features.\nThe selected path keeps all 150 classes in one FP32 bilinear resize and returns a checked uint8 mask. No timing scene was used for selection.")
    names = ["reference", "eager_checked", "eager_bounded", "eager_tiled",
             "compiled_checked", "compiled_bounded", "compiled_tiled"]
    labels = ["Original", "Full check", "Bounded", "Three tiles", "Full check", "Bounded", "Three tiles"]
    text(f,.049,.690,"Implementation",10.7,GRAY,True)
    text(f,.307,.690,"Synthetic endpoint time  ·  ms",10.7,GRAY,True)
    text(f,.665,.690,"Changed pixels",10.7,GRAY,True)
    text(f,.877,.690,"Outcome",10.7,GRAY,True)
    rule(f,.048,.657,.904)
    for i, (n, label) in enumerate(zip(names, labels)):
        y=.606-i*.064
        t=value("screen1",n+"/median_ms")
        bad=n.startswith("compiled")
        selected=n=="eager_bounded"
        col=RUST if bad else TEAL if selected else GRAY
        if selected:
            box(f,.044,y-.029,.917,.058,TINT)
        text(f,.049,y,("Baseline" if i==0 else "Compiled" if bad else "Eager"),10.4,col,True)
        text(f,.159,y,label,11.2,NAVY,True)
        box(f,.307,y-.0105,t*.049,.021,col)
        text(f,.307+t*.049+.009,y,f"{t:.3f}",10.9,col,True)
        counts="Reference" if i==0 else "  /  ".join(str(value("diag"+s,n+"/pixels")) for s in ("42","43"))
        text(f,.723,y,counts,11.1,col,True,"center")
        text(f,.877,y,"Control" if i==0 else "Reject" if bad else "Fastest exact" if selected else "Exact",10.6,col,True)
    text(f,.307,.177,"Median of four chip medians, 56 timed synthetic calls per chip",10.2,GRAY)
    text(f,.723,.177,"42  /  43",10.1,GRAY,True,"center")
    save(f,pdf,2)

    raw = json.loads((P/"study.json").read_text())["raw_supplement"]
    total = sum(job["metrics"]["raw/scalars"] for job in raw)
    diff = sum(v for job in raw for k,v in job["metrics"].items() if k.endswith("/scalar_changes"))
    f = page(3, "Project only the selected image patches",
        "Preserve the original position lookup, all five prefix tokens and the frozen BF16 weight values.",
        "WHC256 packs width, height and channel. The padded weights add 5.25 MiB. Work counts omit gathering and padding.\n"
        f"Separate real-image audit across seeds and layouts, before normalization and position lookup, found {diff:,} of {total:,} BF16 values changed.")
    xx=[.049,.352,.503,.652,.800,.950]
    header(f,.686,["Projection","Sites","Products / site¹","Logical MACs","K64 tokens","K72 tokens"],xx)
    for i,(desc,s,c,k6,k7) in enumerate([("Original",1369,588,"69","77"),("WHC256, K64",64,3584,"69","—"),
                                          ("WHC256, K72",72,3584,"—","77")]):
        row(f,.606-.065*i,i,desc,[f"{s:,}",f"{c:,}",f"{s*c*768/1.e6:.2f} M",k6,k7],xx,step=.065,mark=[2] if i else [])
    text(f,.049,.412,"¹ Per output channel. Each of 14 columns has 42 real products and 214 zeros.",10.3,GRAY)
    rule(f,.048,.374,.904)
    text(f,.049,.329,"Precision check",13.4,NAVY,True)
    text(f,.049,.252,"Changed BF16 scalars on 192 synthetic inputs per width\ncompared with the full convolution.",10.9,INK)
    for j,k in enumerate([64,72]):
        x=.592+j*.205
        a=value("packed2",f"diff{k}/raw_packed")
        b=value("packed2",f"diff{k}/raw_cast_input")
        text(f,x,.331,f"K{k}   /   {k*768*192:,} scalars",10.0,GRAY,True)
        text(f,x,.266,f"{a}   early cast",11.1,RUST,True)
        text(f,x,.211,f"{b}   pack in FP32",11.1,TEAL,True)
    save(f,pdf,3)


def quality(pdf):
    q = table("quality", "seed", "method")
    f = page(4, "The optimized paths preserve the reference results",
        "All 129,216 output checks passed on 2,019 training-calibration images per seed. Each row holds for all four implementations.",
        "Crowded recall uses 8,489 components across 810 images. Dense mIoU pools class intersections and unions over 2,019 complete masks.\nThese results use frozen heads and previously seen development data. Official validation and independent confirmation are still sealed.")
    x=[.049,.311,.425,.581,.698,.829,.95]
    header(f,.691,["Policy","Hits 42","Hits 43","Recall 42","Recall 43","mIoU 42","mIoU 43"],x)
    def at(m,field):
        return [q[s,m][field] for s in ("42","43")]
    for i,m in enumerate(ARMS):
        vals = [f"{int(h):,}" for h in at(m,"hits")]+[f"{float(z):.2f}%" for z in at(m,"recall_pct")+at(m,"miou_pct")]
        row(f,.622-i*.054,i,NAME[m],vals,x,mark=([2,3] if m==M else [4,5] if m==G else []))
    text(f,.049,.175,"Verified ordered patch IDs, normalized features, full mask bytes including ignored pixels, and per-image counts.",10.9,TEAL,True)
    save(f,pdf,4)

def read_times():
    global Q, RATIO, A, PAIRED, DIRECT, DELTA, B, SCR, ROB, INTER
    Q = table("latency","session","panel","variant","method")
    PAIRED = table("paired","session","panel","candidate","reference")
    SCR = table("screen","panel","method")
    ROB = table("robustness","session","panel","method")
    INTER = table("interaction","session","method")
    def vector(path, which):
        return np.array([float(path(s)[which]) for s in S])
    def bench(panel, m, variant=None, p=50):
        return vector(lambda s:Q[s,panel,variant or panel,m],f"p{p}_ms")
    A = bench
    B = lambda p,m,q=50: bench(p,m,"base",q)
    DIRECT = lambda p,m,field,ref=None: vector(lambda s:PAIRED[s,p,m,ref or m],field)
    RATIO = lambda p,m,ref=None: DIRECT(p,m,"pooled_ratio",ref)
    DELTA = lambda p,m: 100*(1-RATIO(p,m))

def absolute(pdf):
    f=page(5,"How long does a complete segmentation take?",
        "Milliseconds from decoded RGB to host output. Each range spans four sessions. Read each pair as reference → change.",
        "Each panel has its own live reference. Times include selection, transfers, projection, transformer, interpolation, resizing and mask return.\nEach arm uses 1,024 calls per session. JPEG decode, warmup, output hashes, block handoffs and XProf stay outside the timer.")
    for i,p in enumerate(PANELS):
        x=.047+i*.311
        text(f,x,.701,LABEL[p],12.7,COL[p],True)
        text(f,x,.652,"Range across sessions, ms",10.3,GRAY)
        rule(f,x,.622,.283)
        for j,m in enumerate(ARMS):
            y=.585-.050*j
            if j%2==0:
                box(f,x-.002,y-.022,.288,.044,LIGHT)
            def band(v):
                return f"{min(v):.1f}–{max(v):.1f}"
            text(f,x+.003,y,NAME[m],10.4,NAVY,True)
            text(f,x+.284,y,band(B(p,m))+"   →   "+band(A(p,m)),10.35,COL[p],True,"right")
    text(f,.049,.172,"Ranges span 42A, 42B, 43B and 43A. The next three pages keep each session separate.",10.4,GRAY)
    save(f,pdf,5)

def forest(pdf, i, p):
    # Each point is a paired block median. The dark bar under it is the pooled p50.
    qualified=sum(int(SCR[p,m]["qualified"]) for m in ARMS)
    f=page(i,f"{LABEL[p]} qualifies on {qualified} of 8 policies",
        "Dots show median paired block savings with 95% intervals. Vertical marks show savings at the pooled p50.",
        "Above zero favors the change. The dashed line marks 5% lower latency. Numbers give strict wins out of 32 paired blocks.\nEach session must reach both 5% pooled savings and 25 wins. Intervals use 20,000 matched block draws. Repeated sessions share images.")
    scale=np.concatenate([100*(1-DIRECT(p,m,k)) for m in ARMS for k in ("ratio_lo","ratio_hi","pooled_ratio")])
    lo,hi=min(-1,min(scale)),max(6,max(scale))
    pad=(hi-lo)*.08
    for j,s in enumerate(S):
        left=.154+.204*j
        a=axis(f,[left,.208,.155,.444])
        a.set_ylim(7.5,-.5)
        a.set_xlim(lo-pad,hi+pad)
        a.axvline(0,lw=1,c=GRAY,zorder=1)
        a.axvline(5,lw=1.1,c=TEAL,ls=(0,(3,3)))
        a.grid(axis="x",alpha=.55)
        a.set_yticks([])
        a.xaxis.set_major_locator(MaxNLocator(4))
        a.set_title("Seed "+s[:2]+"  /  "+s[-1],loc="left",fontsize=11.5,color=NAVY,fontweight="bold",pad=9)
        text(f,left+.18,.682,"Wins",9.7,GRAY,True,"center")
        for j2,m in enumerate(ARMS):
            y=.652-(j2+.5)*.444/8
            t=PAIRED[s,p,m,m]
            if j==0:
                text(f,.048,y,NAME[m],10.9,NAVY,True)
            def val(k):
                return 100*(1-float(t[k]))
            color=TEAL if int(t["screen"]) else (RUST if val("pooled_ratio")<0 else BLUE)
            a.plot([val("ratio_hi"),val("ratio_lo")],[j2,j2],color=color,lw=2.0,solid_capstyle="round")
            a.scatter(val("median_block_ratio"),j2,c=color,s=46,zorder=4,edgecolors="white",lw=.8)
            a.scatter(val("pooled_ratio"),j2,c=NAVY,s=119,zorder=5,marker="|",lw=1.4)
            text(f,left+.18,y,t["wins"],10.45,color,True,"center")
    text(f,.049,.166,"Savings (%)",10,GRAY,True)
    save(f,pdf,i)


def decision(pdf):
    counts=[sum(int(SCR[p,m]["qualified"]) for m in ARMS) for p in PANELS]
    if max(counts)==8:
        head="All eight policies qualify with " + ("at least one shared change" if counts.count(8)>1 else
               {"mask":"the bounded mask","project":"sparse projection","both":"both changes together"}[PANELS[counts.index(8)]])
    elif max(counts)==0:
        head="Exact outputs, with no consistent 5% gain"
    else:
        head="The speedup depends on the selection policy"
    f=page(1,head,"Three changes, two seeds and four timing sessions. Each column compares against a fresh live reference.",
        "A policy qualifies with ≥5% lower pooled median latency and ≥25 of 32 strict block wins in every session.\nEach range covers the four observed p50 savings. Negative values mean slower calls. A shared kernel improvement also benefits the controls.")
    text(f,.048,.692,"Latency savings",11,GRAY,True)
    for i,p in enumerate(PANELS):
        x=.232+i*.244
        text(f,x,.692,LABEL[p],12.6,NAVY,True)
        text(f,x+.212,.692,f"{counts[i]}/8 pass",10.7,COL[p],True,"right")
    rule(f,.048,.656,.904)
    for j,m in enumerate(ARMS):
        y=.611-j*.053
        text(f,.049,y,NAME[m],11.2,NAVY,j<4)
        for i,p in enumerate(PANELS):
            x=.232+i*.244
            v=DELTA(p,m)
            q=int(SCR[p,m]["qualified"])
            allpass=str(SCR[p,m]["passed_sessions"])
            box(f,x-.005,y-.024,.224,.048,TINT if q else SALMON if max(v)<0 else LIGHT)
            text(f,x+.005,y,extent(v,2,True)+"%",10.65,TEAL if q else RUST if max(v)<0 else NAVY,q)
            text(f,x+.203,y,allpass+"/4",10,TEAL if q else GRAY,True,"right")
    text(f,.049,.173,"129,216 parity checks     /     196,608 unprofiled requests     /     64 isolated profiles     /     0 training updates",10.6,TEAL,True)
    save(f,pdf,1)

def tails(pdf):
    f=page(9,"Do improvements persist at the slow end?",
      "Changes in p95 latency versus the live reference. Each line spans the four sessions. The dot is their median.",
      "The right column shows the widest within-session spread of reference p50 across the three panels, relative to their minimum.\nThis is a descriptive drift check. Primary comparisons always use the baseline from the corresponding panel and session.")
    series={(p,m):100*(1-A(p,m,p=95)/B(p,m,95)) for p in PANELS for m in ARMS}
    spread={m:100*np.ptp([B(p,m) for p in PANELS],axis=0)/np.min([B(p,m) for p in PANELS],axis=0) for m in ARMS}
    limits=np.concatenate(list(series.values()))
    lo,hi=min(limits.min(),0),max(limits.max(),0)
    for i,p in enumerate(PANELS):
        x=.183+.207*i
        a=axis(f,[x,.224,.178,.418])
        a.axvline(0,color=GRAY,lw=1)
        a.set_xlim(lo-.1*(hi-lo),hi+.1*(hi-lo))
        a.set_ylim(7.5,-.5)
        a.set_yticks([])
        a.xaxis.set_major_locator(MaxNLocator(4))
        text(f,x,.697,LABEL[p],12,COL[p],True)
        text(f,x,.165,"p95 savings (%)",10,GRAY)
        for j,m in enumerate(ARMS):
            y=.642-(j+.5)*.418/8
            if i==0:
                text(f,.049,y,NAME[m],11,NAVY,j<4)
                text(f,.939,y,f"{max(spread[m]):.2f}%",11,NAVY,True,"right")
            vals=series[p,m]
            a.plot([min(vals),max(vals)],[j,j],lw=2.5,color=COL[p],solid_capstyle="round")
            a.scatter(np.median(vals),j,s=52,color=COL[p],edgecolors="white",lw=.75,zorder=5)
    text(f,.941,.697,"Drift",11,GRAY,True,"right")
    save(f,pdf,9)

def interactions(pdf):
    f=page(10,"Does combining the changes save extra time?",
        "Positive values mean the combination saved more than the sum of the two separate effects.",
        "Each effect is the median paired block saving in milliseconds. We reuse the same 20,000 block draws across all three panels.\nThe intervals are descriptive. Differences in the timing of panel execution can also affect the apparent interaction.")
    xs = [float(d[k]) for d in INTER.values() for k in ("lo_ms","hi_ms","extra_savings_ms")]
    vlim=max(abs(min(xs)),abs(max(xs)))*1.13
    for i,s in enumerate(S):
        left=.176+.198*i
        a=axis(f,[left,.216,.175,.433])
        a.set_xlim(-vlim,vlim)
        a.set_ylim(7.5,-.5)
        a.set_yticks([])
        a.xaxis.set_major_locator(MaxNLocator(4))
        a.axvline(0,c=GRAY,lw=1)
        text(f,left,.688,"Seed "+s[:2]+"  /  "+s[2],11.6,NAVY,True)
        text(f,left,.162,"Extra saving (ms)",10,GRAY)
        for j,m in enumerate(ARMS):
            if not i:
                text(f,.049,.649-(j+.5)*.433/8,NAME[m],10.9,NAVY,j<4)
            v,lo,hi=[float(INTER[s,m][k]) for k in ("extra_savings_ms","lo_ms","hi_ms")]
            col=TEAL if lo>0 else RUST if hi<0 else GRAY
            a.plot([lo,hi],[j,j],color=col,lw=2.2)
            a.scatter(v,j,color=col,edgecolors="white",lw=1,s=64,zorder=5)
    save(f,pdf,10)

def controls(pdf):
    f=page(11,"Does SoftWhere beat equally optimized controls?",
      "Each cell gives the median percentage difference in p50 across four sessions. Here, positive means SoftWhere is faster.",
      "Scores compare equally optimized methods on the same 1,024 scenes. Bold marks a pass in all four sessions.\nThe matched baseline uses LookWhere with distance-two suppression. A fixed grid can cache geometry. See paired.csv for all 192 comparisons.")
    for i,p in enumerate(PANELS):
        x=.049+i*.313
        text(f,x,.689,LABEL[p],12.6,COL[p],True)
        text(f,x,.627,"SoftWhere",9.75,GRAY,True)
        cols=[x+.088+.055*v for v in range(4)]
        for pos,n in zip(cols,("M72","M64","G72","G64")):
            text(f,pos,.627,n,10.0,GRAY,True,"center")
        rule(f,x,.595,.276)
        passed=0
        for j,m in enumerate(SOFT):
            y=.548-.071*j
            text(f,x,y,NAME[m],9.95,NAVY,True)
            for pos,c in zip(cols,CONTROLS):
                dif=100*(1-np.median(RATIO(p,m,c)))
                ok=np.all(DIRECT(p,m,"screen",c)==1)
                passed+=int(ok)
                box(f,pos-.026,y-.030,.052,.06,TINT if dif>0 else SALMON if dif<0 else LIGHT)
                text(f,pos,y,delta(dif,1),10,TEAL if dif>0 else RUST,bool(ok),"center")
        text(f,x,.247,f"{passed} of 16 pairs pass in all sessions",10.2,INK,True)
    text(f,.049,.179,"M = matched LookWhere     /     G = uniform grid     /     64 and 72 are physical patch counts",10.5,GRAY)
    save(f,pdf,11)

def sensitivity(pdf):
    f=page(12,"How sensitive is the decision to order and chip assignment?",
      "Each row summarizes 32 policy × session comparisons. The threshold stays fixed at a 5% median gain and 25 block wins.",
      "The position check removes both observations when either ran first, leaving 896 pairs. The chip check omits eight blocks for one rank.\nThese checks explore heterogeneity. Only the original four-session criterion determines qualification.")
    x=[.049,.345,.505,.662,.804,.95]
    header(f,.688,["Change","Passes","Lost¹","Gained¹","Fragile²","Strong blocks³"],x)
    for i,p in enumerate(PANELS):
        rows=[PAIRED[s,p,m,m] for s in S for m in ARMS]
        orig=np.array([int(r["screen"]) for r in rows],bool)
        new=np.array([float(r["restricted_ratio"])<=.95 and int(r["restricted_wins"])>=25 for r in rows])
        robust=[ROB[s,p,m] for s in S for m in ARMS]
        fragile=np.array([max(float(r[f"omit_rank_{j}"]) for j in range(4))>.95 for r in robust])
        num=np.median([int(r["blocks_at_5pct"]) for r in robust])
        vals=[f"{orig.sum()} / 32",str((orig&~new).sum()),str((new&~orig).sum()),str((orig&fragile).sum()),f"{num:g} / 32"]
        row(f,.61-i*.065,i,LABEL[p],vals,x,step=.065)
    notes=[
        ("¹ First position", "Lost and gained count individual session passes that change after excluding the first call in each image."),
        ("² Remove one chip", "Among original passes, count those with a median block ratio above 0.95 after omitting any one chip."),
        ("³ Practical margin", "Median count of blocks where the optimized median reaches at least 5% savings. Strict wins need only be faster.")]
    for i,(k,v) in enumerate(notes):
        text(f,.049,.368-i*.075,k,10.9,NAVY,True)
        text(f,.246,.368-i*.075,v,10.65,INK)
    save(f,pdf,12)


def sensors(pdf):
    timeline = read("activity")
    meta = {r["group"]:r for r in read("telemetry")}
    order = ("a42","b42","b43","a43")
    f=page(13,"One active request at a time on four chips",
        "Each point averages a panel window on a display channel. Rows span whole sessions, including switches between chip owners.",
        "The observer sampled tpu-top separately, trimmed 0.75 s at each window edge and sorted by time. Color identifies a display channel.\nThe right-hand bars average the busiest display at each sample. Use PCI receipts for owner identity and isolated profiles for comparisons.")
    for j,c in enumerate(PAL):
        text(f,.053+.099*j,.692,"●",12,c,True)
        text(f,.071+.099*j,.692,f"TPU {j}",10,INK)
    text(f,.527,.692,"Duty by panel (%)",10.6,GRAY,True,"right")
    text(f,.695,.692,"Busiest display (%)",10.6,GRAY,True)
    for i,tag in enumerate(order):
        y=.55-.117*i
        a=f.add_axes([.119,y,.520,.095])
        a.set_ylim(0,100)
        a.set_yticks([0,50,100])
        a.tick_params(axis="both",labelsize=8.7)
        a.grid(axis="y",color=HAIR,lw=.6)
        if i<3: a.set_xticks([])
        a.spines["bottom"].set_visible(False)
        text(f,.049,y+.051,S[i],11.1,NAVY,True)
        for j,col in enumerate(PAL):
            rows=sorted((r for r in timeline if r["group"]==tag and int(r["display"])==j),key=lambda r:float(r["start_s"]))
            x=np.array([float(r["start_s"])+float(r["stop_s"]) for r in rows])/120
            a.plot(x,[float(r["duty_mean"]) for r in rows],lw=1.18,c=col)
        a.margins(x=.012)
        x=.696
        for n,(key,col,label) in enumerate([("mean_max_duty",TEAL,"Duty"),("mean_max_tensor",BLUE,"TensorCore")]):
            val=float(meta[tag][key])
            ypos=y+.076-.045*n
            text(f,x,ypos,label,9.6,GRAY)
            box(f,x+.084,ypos-.009,.123,.018,LIGHT)
            box(f,x+.084,ypos-.009,.123*val*.01,.018,col)
            text(f,.952,ypos,f"{val:.1f}",10.7,col,True,"right")
    text(f,.112,.157,"Elapsed minutes from first panel",9.8,GRAY)
    peaks=[float(meta[k]["max_hbm"]) for k in order]
    text(f,.949,.166,"Maximum sampled HBM   "+f"{max(peaks):.1f}%",10.6,NAVY,True,"right")
    save(f,pdf,13)

def profiles(pdf):
    jobs=table("profiles","seed","variant","method")
    def a(v,key):
        return np.array([[float(jobs[s,v,m][key]) for m in ARMS] for s in ("42","43")])
    f=page(14,"What the device did during isolated inference",
        "Each entry summarizes 16 separate captures, one for each policy and seed. Cells show median and full range.",
        "One chip at a time, three warmups and five active steps per capture. XProf uses its own clock and adds instrumentation overhead.\nThe allocator may retain allocations across calls. Compare ordinary request latency to decide whether a change is faster.")
    x=[.049,.470,.628,.787,.947]
    header(f,.694,["XProf metric",*map(LABEL.get,V)],x)
    fields=[("duty_cycle_pct","Device duty (%)",1),("compute_efficiency_pct","Compute efficiency (%)",2),
            ("roofline_efficiency_pct","Roofline efficiency (%)",1),("hbm_bw_gibs","HBM bandwidth (GiB/s)",1),
            ("peak_hbm_gib","Allocator peak (GiB)",3),("hbm_util_pct","Peak / capacity (%)",2)]
    for i,(key,label,digits) in enumerate(fields):
        y=.615-.071*i
        vals=[a(v,key) for v in V]
        row(f,y,i,label,[f"{np.median(z):.{digits}f}   ({min(z.flat):.{digits}f}–{max(z.flat):.{digits}f})" for z in vals],
            x,size=10.9 if digits<3 else 10.5,step=.071)
    text(f,.049,.179,"16 launches    /    64 individual XPlanes    /    320 active steps    /    512 warmup and active requests checked",10.9,TEAL,True)
    save(f,pdf,14)

    cap=a("base","peak_gflops")
    bw=a("base","peak_hbm_bw_gibs")
    assert all(np.allclose(a(v,"peak_gflops"),cap[0,0]) and np.allclose(a(v,"peak_hbm_bw_gibs"),bw[0,0]) for v in V)
    slope=bw[0,0]*2**30/1e12
    limit=cap[0,0]/1e3
    ridge=limit/slope
    f=page(15,"Compute intensity and the memory ceiling",
       "Each marker represents a five-step XProf capture. The ceiling uses the hardware limits recorded in the same traces.",
       "The log scales separate measured throughput from the hardware ceiling. Points can overlap at similar operating intensities.\nA memory-bound roofline classification alone cannot establish bandwidth saturation or explain host stalls.")
    ax=axis(f,[.115,.249,.47,.418])
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.grid(which="major",axis="y",color=HAIR,lw=.75)
    ax.set_xlabel("Operational intensity (FLOPs / byte)",labelpad=5,fontsize=10.1)
    ax.set_ylabel("Measured TFLOPs / second",labelpad=8,fontsize=10.1)
    minx=min(np.min(a(v,"operational_intensity")) for v in V)
    maxx=max(np.max(a(v,"operational_intensity")) for v in V)
    x=np.geomspace(minx*.62,max(ridge*2,maxx*1.5),360)
    ax.plot(x,np.minimum(limit,x*slope),lw=2,color=GRAY)
    ax.axvline(ridge,ls=":",lw=1.0,c=GRAY)
    ax.set_xlim(x[0],x[-1])
    for i,v in enumerate(V):
        xs,ys=a(v,"operational_intensity"),a(v,"measured_gflops")/1e3
        bound=sum(jobs[s,v,m]["bound_by"]=="HBM" for s in ("42","43") for m in ARMS)
        ax.scatter(xs.ravel(),ys.ravel(),color=COL[v],s=55,marker=["o","^","D","s"][i],
                   alpha=.75,edgecolors="white",lw=.4,zorder=4)
        y=.634-i*.107
        text(f,.636,y,LABEL[v],11.4,COL[v],True)
        text(f,.636,y-.041,f"{np.median(ys):.2f} TFLOPs/s median     •     {bound}/16 HBM-bound",10.45,INK)
    text(f,.635,.185,f"Hardware ridge at {ridge:.1f} FLOPs / byte",10.4,NAVY,True)
    save(f,pdf,15)



def operators(pdf):
    f=page(16,"Where device time changed",
        "Reported framework self time per active call, in µs. Values are medians across 16 captures per implementation.",
        "XProf sums all matching device operations across the whole model, including work outside the changed modules. Each capture has five calls.\nA zero denotes no reported time in that group. The last column is a median paired difference across the 16 policy and seed combinations.")
    groups=[("argmax","Argmax"),("bilinear","Bilinear resize"),("checks","Abs, EQ, NE, LE, all"),
            ("masking","Masked fill"),("conv","Convolution"),("linear","Linear"),
            ("cast","Dtype / copy"),("index","Gather, index, padding")]
    x=[.049,.347,.481,.618,.740,.947]
    header(f,.695,["Operation group","Reference","Mask","Projection","Both","Both − reference"],x)
    jobs=table("profiles","seed","variant","method")
    for i,(key,label) in enumerate(groups):
        col=f"fw_{key}_us"
        a=np.array([[float(jobs[s,v,m][col])/5 for m in ARMS for s in ("42","43")] for v in V])
        change=np.median(a[3]-a[0])
        y=.621-i*.055
        row(f,y,i,label,[*[number(r,1) for r in np.median(a,axis=1)],delta(change,1)],x,step=.055)
    allocs=read("profiles")
    fp=[int(r["resize_f32_max_bytes"]) for r in allocs if int(r["resize_f32_count"])]
    pred=[r for r in allocs if int(r["resize_pred_count"])]
    flagged=sum(r["variant"] in ("base","project") for r in pred)
    text(f,.049,.17,f"Full pixel FP32 buffer in {len(fp)}/64 captures (max {max(fp)/2**20:.2f} MiB). Full predicate in {flagged}/32 original and {len(pred)-flagged}/32 bounded returns.",10.55,NAVY,True)
    save(f,pdf,16)


def memory(pdf):
    f=page(17,"HBM occupancy across the four chip displays",
        "The line shows median HBM occupancy in each timed panel window. The pale band extends to that window’s sampled peak.",
        "Each panel uses one tpu-top display row throughout the session. Windows trim 0.75 seconds on each side of every panel.\nRead the traces as samples of retained and transient allocations. The peaks can miss individual calls and do not estimate HBM bandwidth.")
    rows=read("activity")
    order=("a42","b42","b43","a43")
    highest=max(float(r["hbm_max"]) for r in rows if r["group"] in order)
    cap=max(5,min(100,5*np.ceil(highest/5)))
    for j,tag in enumerate(order):
        text(f,.204+.209*j,.697,S[j],11.5,NAVY,True,"center")
    for i,col in enumerate(PAL):
        text(f,.049,.609-.116*i,f"TPU {i}",10.5,col,True)
        for j,tag in enumerate(order):
            b=sorted((r for r in rows if r["group"]==tag and int(r["display"])==i),key=lambda r:float(r["start_s"]))
            assert len(b)==96
            x=np.array([float(r["start_s"])+float(r["stop_s"]) for r in b])/120
            med=np.array([float(r["hbm_median"]) for r in b])
            top=np.array([float(r["hbm_max"]) for r in b])
            assert np.all(top>=med)
            a=f.add_axes([.118+.209*j,.558-.116*i,.177,.099])
            a.set_ylim(0,cap)
            a.set_xlim(0,x.max()*1.025)
            a.fill_between(x,med,top,alpha=.26,color=col,lw=0)
            a.plot(x,med,lw=1.0,c=col)
            a.set_yticks([0,cap],labels=[0,f"{cap:.0f}%"] if j==0 else ["",""])
            a.tick_params(labelsize=8.1,pad=3)
            a.set_facecolor(LIGHT)
            a.xaxis.set_major_locator(MaxNLocator(nbins=4,integer=True))
            if i<3: a.set_xticks([])
            a.spines["bottom"].set_visible(False)
    text(f,.950,.161,"Elapsed minutes from first panel",9.5,GRAY,False,"right")
    text(f,.049,.161,f"Highest timed sample across four displays   {highest:.1f}%",10.4,NAVY,True)
    save(f,pdf,17)


def conclusion(pdf):
    study=json.loads((P/"study.json").read_bytes())
    jobs=study["stages"]
    assert [j["seed"] for j in jobs]==[42,43]
    assert all(j["inputs"]==28 for j in jobs)
    f=page(18,"Where time goes in native SoftWhere at K72",
        "Median stage time in milliseconds, seed 42 / seed 43. Each device stage ends with a synchronization.",
        "These 28 warmup images per seed diagnose individual stages. Fences change overlap and add waiting. Do not sum these medians.\nProjection includes positions and prefix work. Mask includes the guard, resize, argmax and host return. See study.json for all stages and policies.")
    x=[.049,.449,.612,.775,.947]
    header(f,.695,["Stage","Reference","Mask only","Projection only","Combined"],x)
    groups=[("selector","Selector forward"),("nms","Sequential suppression"),
            ("projection_total","Projection through prefix"),("vit","Sparse transformer"),
            ("neighbors","Five-neighbor plan"),("guard","Finite check and masking"),
            ("argmax","Class argmax"),("mask_total","Mask through host return")]
    for i,(key,label) in enumerate(groups):
        cols=[" / ".join(number(j["median_us"][v+"__soft_native72"][key]/1000,3) for j in jobs) for v in V]
        row(f,.624-i*.053,i,label,cols,x,step=.053,size=11)
    eligible=sum(int(z["qualified"]) for z in SCR.values())
    text(f,.049,.195,f"Ordinary latency    /    {eligible} of 24 qualified",11.1,TEAL,True)
    text(f,.049,.158,"On calibration images, Grid K72 leads dense mIoU and matched LookWhere K72 leads crowded recall. Keep the reference.",10.5,NAVY,True)
    save(f,pdf,18)


def render():
    import pymupdf
    from reportlab.pdfgen.canvas import Canvas
    from reportlab.lib.colors import HexColor
    study=json.loads((P/"study.json").read_text())
    assert study["accepted"]["parity"]==129216 and study["accepted"]["timed"]==196608
    read_times()
    buf=BytesIO()
    with PdfPages(buf,metadata={"Title":"SoftWhere | Exact masks and selected-patch projection",
        "Author":"SoftWhere research","Subject":"PR 52 · Four-chip replay and batch-one inference"}) as pdf:
        decision(pdf)
        screening(pdf)
        quality(pdf)
        absolute(pdf)
        for i,p in enumerate(PANELS,6):
            forest(pdf,i,p)
        tails(pdf)
        interactions(pdf)
        controls(pdf)
        sensitivity(pdf)
        sensors(pdf)
        profiles(pdf)
        operators(pdf)
        memory(pdf)
        conclusion(pdf)
    with pymupdf.open(stream=buf.getvalue(),filetype="pdf") as doc:
        assert len(doc)==len(CHAPTERS)==18
        doc.set_toc([[1,name,i+1] for i,(_,name) in enumerate(CHAPTERS)])
        w,h=doc[0].rect.width,doc[0].rect.height
        stream=BytesIO()
        nav=Canvas(stream,pagesize=(w,h))
        nav.setFont("Helvetica-Bold",8.6)
        nav.setFillColor(HexColor(TEAL))
        nav.drawRightString(w*.952,9.3,"OPEN PR 52    /    DATA AND PROFILES")
        nav.showPage()
        nav.save()
        with pymupdf.open(stream=stream.getvalue(),filetype="pdf") as link:
            for p in doc:
                p.show_pdf_page(p.rect,link,0)
                p.insert_link({"kind":pymupdf.LINK_URI,"from":pymupdf.Rect(w*.77,h-21,w*.955,h-5),
                               "uri":"https://github.com/engichang1467/softwhere/pull/52"})
        path=P/"softwhere-pr52.pdf"
        path.write_bytes(doc.tobytes(garbage=4,deflate=True))
    print("Generated",len(CHAPTERS),"figures and",path.name)


if __name__=="__main__":
    render()
