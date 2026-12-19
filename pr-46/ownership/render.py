"""PR 46 · recreate the report from the anonymous files alongside this script."""

import csv
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, FuncFormatter
import numpy as np

ROOT=Path(__file__).resolve().parent
def read(name): return json.loads((ROOT / (name+".json")).read_bytes())
def rows(name):
    with (ROOT/(name+".csv")).open(newline="") as f:
        return list(csv.DictReader(f))

Q=read("quality")
PIX=read("shape_pixels")
G=read("independent")
M=read("measurements")
T=read("telemetry")
SEEDS=Q["seeds"]
S=("42","43")
TAGS={v["alias"]:k for k,v in M.items()}
METHODS=M[TAGS["score42"]]["config"]["methods"]
KEYS=["soft_native", "soft_gap4", "soft_gap8", "soft_rand4","soft_rand8", "matched_native",
      "matched_gap4","matched_gap8","matched_rand4","matched_rand8","grid","random_d2"]
NAMES=["SoftWhere", "SW + 4 gaps", "SW + 8 gaps", "SW + 4 random", "SW + 8 random", "LookWhere + NMS",
      "LW + 4 gaps","LW + 8 gaps","LW + 4 random","LW + 8 random","Uniform grid","Random D2"]
name=dict(zip(KEYS,NAMES))
name.update(soft_mild="SW mild move",matched_mild="LW mild move")
A="soft_gap8"
COMP=["matched_native","matched_gap8","grid"]
BASE=["soft_native", "soft_rand8","random_d2"]
F=["soft_gap8","matched_gap8","matched_native","grid"]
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
    fig.text(.047, .928, "SOFTWHERE    /    PR 46     •     " + topic.upper(),
             color=TEAL, weight="bold", size=10.5)
    fig.text(.953, .928, f"ADE20K   /   K = 72   /   D = 2       {num:02}   /   15",
             ha="right", size=10.5, color=MUTED, weight="bold")
    fig.text(.046, .848, title, size=21, weight="bold")
    fig.text(.047, .791, subtitle, size=12.6, color=MUTED)
    fig.add_artist(Line2D([.047,.952], [.134,.134], color=GRID, lw=1.2))
    fig.text(.047, .075, foot, va="center", size=10.9, linespacing=1.56, color=MUTED)
    return fig


def fmt(x, n=3):
    return f"{x:+.{n}f}".replace("-", "−")


def interval(ax, y, val, color, *, marker="o", label=True):
    x, l, h = val
    ax.plot([l,h], [y,y], color=color, lw=2.3, solid_capstyle="round")
    ax.scatter([l,h], [y,y], s=45, marker="|", c=color, lw=1.5, zorder=3)
    ax.scatter(x, y, s=94, c=color, edgecolor="white", lw=1.3, marker=marker, zorder=4)
    if label:
        ax.annotate(fmt(x), (x,y), xytext=(0,10), textcoords="offset points", ha="center",
                    color=color, weight="bold", size=10.9)


def save(fig, pdf, name):
    fig.savefig(ROOT / (name + ".png"), dpi=128, facecolor="white")
    pdf.savefig(fig)
    plt.close(fig)



ORANGE="#B55826"
INK="#526C7C"
VIOLET="#77538B"
COLORS=[TEAL,BLUE]
CHIPS=[TEAL,BLUE,ORANGE,VIOLET]
def pct(x): return f"{x:.2f}"
def nice(x,n=2): return fmt(x,n)
def legend(fig, labels=None, x=.05, y=.702, gap=.115):
    for j,(label,col) in enumerate(labels or [("Seed 42",TEAL),("Seed 43",BLUE)]):
        fig.text(x+gap*j,y,"●",color=col,size=13,va="center")
        fig.text(x+.016+gap*j,y,label,color=NAVY,size=10.6,va="center")
def norm(ax,title):
    ax.set_axisbelow(True)
    ax.grid(axis="y",lw=.7,color=GRID)
    ax.set_title(title,loc="left",fontsize=12.4,pad=13,weight="bold")
    ax.tick_params(axis="both",pad=6,labelsize=10)
def lab(v,pp=2):
    return f"{nice(v[0],pp)}   [{nice(v[1],pp)}, {nice(v[2],pp)}]"
def forest(fig,pos,labels,pairs,title,*,threshold=None,zero=True,digits=2,show_text=True):
    n=len(labels)
    ax=fig.add_axes(pos)
    v=np.array(pairs)
    guide=np.atleast_1d(threshold) if threshold is not None else []
    vr=np.r_[v[:,:,1:].ravel(),[0] if zero else [],guide]
    span=np.ptp(vr) or 1.
    ax.set_xlim(vr.min()-.065*span,vr.max()+.065*span)
    ax.set_ylim(n-.55,-.51)
    ax.set_yticks(range(n),labels,size=10.5)
    ax.grid(axis="x",lw=.65,color=GRID,zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y",pad=11)
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.tick_params(axis="x",labelsize=9.5,pad=5)
    ax.set_title(title,loc="left",fontsize=12,pad=13,weight="bold")
    if zero: ax.axvline(0,color=INK,lw=1.2,ls="--",zorder=0)
    for i in range(n):
        if len(guide):
            th=guide[i%len(guide)]
            ax.vlines(th,i-.42,i+.42,colors=RUST,lw=2,linestyle=":",zorder=1)
        for j,col in enumerate(COLORS):
            yy=i+(-.15 if not j else .15)
            interval(ax,yy,v[i,j],col,marker="o" if not j else "D",label=False)
            if show_text:
                ax.text(1.035,yy,lab(v[i,j],digits),ha="left",va="center",color=col,
                        fontsize=10.3,transform=ax.get_yaxis_transform(),fontfamily="DejaVu Sans Mono")
        if i: ax.axhline(i-.5,color=PALE,lw=1,zorder=0)
    return ax

PAIR=[("42","same"),("42","rotate"),("43","same"),("43","rotate")]
SHORT=["42 A","42 B","43 A","43 B"]
def series(func):
    return [func(SEEDS[s]) for s in S]
def pair(func):
    return [func(SEEDS[s][r]) for s,r in PAIR]
def group(m):
    return "SoftWhere" if m.startswith("soft") else "LookWhere"
def pretty(m):
    return group(m)+(" gap-8" if "gap8" in m else " native")
def vals(row):
    return "   /   ".join(f"{x:.2f}" for x in row)
def frame(fig,headers,lines,align,*,title="Measure",left=.052,top=.684,bottom=.167,fs=11,
          body=None,highlight=()):
    h=(top-bottom)/(len(lines)+.36)
    body=body or fs
    fig.text(left,top,title,weight="bold",size=fs)
    for x,label in zip(align,headers,strict=True):
        fig.text(x,top,label,weight="bold",size=fs,ha="right")
    for i,(label,fields) in enumerate(lines):
        y=top-(i+1)*h
        if i in highlight or i%2==0:
            color="#E4F4F0" if i in highlight else "#F3F7FA"
            fig.add_artist(plt.Rectangle((.046,y-h*.31),.906,h*.95,facecolor=color,zorder=-2))
        ink=TEAL if i in highlight else NAVY
        fig.text(left,y,label,size=body,weight="bold" if i in highlight else "normal",color=ink)
        for x,t in zip(align,fields,strict=True):
            fig.text(x,y,t,ha="right",size=body-.35,fontfamily="DejaVu Sans Mono",color=ink)
def intervals(fig,labels,estimates,title,*,threshold=None,digits=2):
    legend(fig,x=.675,y=.701)
    forest(fig,[.226,.204,.474,.439],labels,estimates,title,digits=digits,threshold=threshold)
def contrast_pair(source,key):
    return series(lambda a:a["score"][source]["delta_pp"][key])

def comparisons(pdf):
    f=page(1,"Main result","Gap filling helps on borrowed layouts too",
           "Each change compares eight gap fills with the native layout of the same selector. Higher pooled pixel mIoU is better.",
           "The ownership effect on the gain is the own gain minus the donor gain. The last row subtracts LookWhere's effect from SoftWhere's.\nAll four required lower bounds fell below zero. Nominal 95% intervals use 20,000 draws over 1,000 linked groups per seed.")
    contrasts=["soft_own_gain","soft_donor_gain","matched_own_gain","matched_donor_gain",
               "soft_interaction","matched_interaction","differential"]
    labels=["SoftWhere · own","SoftWhere · donor","LookWhere · own","LookWhere · donor",
            "SoftWhere · interaction","LookWhere · interaction","Difference in interactions"]
    intervals(f,labels,[contrast_pair("shared",m) for m in contrasts],"Balanced readout, batch eight  ·  mIoU points")
    save(f,pdf,"01-completion")

    f=page(2,"Absolute scores","Image-specific placement still improves segmentation",
           "Paired values show seed 42 / seed 43. Both probes see identical sparse features. Each row covers all 2,019 recipients.",
           "For a donor row we keep the recipient's image, prefix, labels and readout, replacing only the ordered layout. LookWhere uses matched NMS.\nScores use 488,668,796 labeled pixels. B8 and B1 refer to the number of images in each model call.")
    lines=[]
    for m in METHODS:
        label=pretty(m)+("  ·  own" if m.endswith("_own") else "  ·  donor")
        lines.append((label,[vals(series(lambda d:d[r][p]["percent"][m][0])) for r,p in
                             (("score","shared"),("score","dense"),("single","shared"),("single","dense"))]))
    frame(f,["B8 balanced","B8 dense","B1 balanced","B1 dense"],lines,[.448,.614,.782,.945],
          title="Layout source",highlight=(2,6),body=11)
    save(f,pdf,"02-masks")

    f=page(3,"Layout ownership","Own layouts help before and after gap filling",
           "The comparison here is own minus donor with the same completion rule. Only patch coordinates come from the donor.",
           "Each donor transfers the complete 72-site array. The comparison includes the 64 protected anchors as well as the eight fills.\nThe balanced and dense-trained readouts are frozen. Intervals condition on this calibration split and these donor assignments.")
    names=["soft_native","soft_gap8","matched_native","matched_gap8"]
    intervals(f,[pretty(m)+" · "+p for p in ("bal.","dense") for m in names],
              [contrast_pair(p,k+"_ownership") for p in ("shared","dense") for k in names],
              "B8 ownership advantage  ·  mIoU points")
    save(f,pdf,"03-ownership")

    f=page(4,"Coverage","Higher mIoU came with lower small-component recall",
           "Gap-8 minus native on the image’s own layout. The dotted line marks the −0.50 point guardrail for SoftWhere one-hit recall.",
           "Eligible images have at least three connected components of 3–25 cells. Crowded images have at least six. They form a subset.\nRecall weights components equally. All images remain in the paired sampling frame, including those with no eligible components.")
    combos=[(scope,method,h) for h in ("any_hit","two_hits") for method in ("soft","matched") for scope in ("eligible","crowded")]
    labels=[("SW" if m=="soft" else "LW")+" · "+c+(" · 1+" if h=="any_hit" else " · 2+") for c,m,h in combos]
    pairs=[series(lambda d:d["score"]["components"][c][h]["delta_pp"][m+"_own_gain"]) for c,m,h in combos]
    intervals(f,labels,pairs,"B8 component recall  ·  points")
    ax=f.axes[0]
    ax.vlines(-.5,-.46,1.46,color=RUST,ls=":",lw=2.1)
    save(f,pdf,"04-recall")

    f=page(5,"Crowded scenes","The effect on recall depends on whose layout is used",
           "Crowded one-hit recall on 8,489 small components in 810 ADE20K training images. Each gap fill replaces a late native selection.",
           "This secondary diagnostic tracks whether a component contains at least one selected patch. It does not measure pixel-level segmentation.\nRead the own and donor gains separately before interpreting the difference. A donor can start from much lower coverage.")
    estimates=[series(lambda d:d["score"]["components"]["crowded"]["any_hit"]["delta_pp"][k]) for k in contrasts]
    intervals(f,["SoftWhere · own","SoftWhere · donor","LookWhere · own","LookWhere · donor",
                 "SoftWhere · interaction","LookWhere · interaction","Difference in interactions"],
              estimates,"B8 gap filling effect  ·  recall points")
    save(f,pdf,"05-crowding")

    f=page(6,"Sensitivity","Changing the readout or batch size leaves the decision unchanged",
           "For each condition, the first line is SoftWhere’s interaction. The second subtracts the matched LookWhere interaction.",
           "Only the B8 balanced readout was primary. The other conditions use the same images, so they cannot serve as independent replications.\nA negative value on a SoftWhere row means the gain was larger on the donor layout.")
    conditions=[(role,p,k) for role in ("score","single") for p in ("shared","dense") for k in ("soft_interaction","differential")]
    labels=[("B8" if r=="score" else "B1")+(" bal." if p=="shared" else " dense")+(" · SW" if k.startswith("soft") else " · SW − LW") for r,p,k in conditions]
    intervals(f,labels,[series(lambda d:d[r][p]["delta_pp"][k]) for r,p,k in conditions],
              "Change in completion gain  ·  mIoU points")
    save(f,pdf,"06-sensitivity")

    f=page(7,"Geometry check","Borrowing moves the sites by different amounts",
           "For each layout we compare the recipient’s own sites with its assigned donor. Bars span the 10th to 90th percentiles. Points are means.",
           "A smaller nearest-site distance can coexist with fewer exact matches. Splitting the analysis by seed preserves the distinct donor assignments.\nThe complete ordered layouts cancel within every linked group, so ownership cannot change their marginal geometry.")
    legend(f,x=.681,y=.714)
    for j,(key,title) in enumerate([("shared","Exact overlap  ·  sites out of 72"),("distance","Symmetric nearest distance  ·  grid cells")]):
        ax=f.add_axes([.192+.402*j,.215,.347,.414])
        ax.set_ylim(3.5,-.55)
        ax.set_yticks(range(4),[pretty(k) for k in names] if not j else [""]*4)
        ax.tick_params(axis="y",pad=10)
        ax.grid(axis="x",color=GRID,lw=.7)
        ax.set_axisbelow(True)
        ax.set_title(title,loc="left",pad=12,weight="bold",size=11.7)
        for i,m in enumerate(names):
            for z,s in enumerate(S):
                a=SEEDS[s]["score"]["geometry"][m]
                q=a[key+"_p10_p50_p90"]
                interval(ax,i+(-.13 if z==0 else .13),[a[key],q[0],q[2]],COLORS[z],
                         marker="o" if z==0 else "D",label=False)
    save(f,pdf,"07-displacement")

def timing_graphics(pdf):
    f=page(8,"Numerical audit","Single-image repeatability and batch shape are different tests",
           "Each entry shows seed 42 / seed 43. The top table uses the four own-image methods in the factorial replay.",
           "One changed pixel anywhere, even in a void region, counts as a full-mask mismatch. The pixel fraction uses only labeled locations.\nPixel changes use the archived PR 45 comparison after matching both endpoints to this study. B1 repeats use the new timed sessions.")
    names=["soft_native","soft_gap8","matched_native","matched_gap8"]
    def per(fun):return " / ".join(str(fun(s)) for s in S)
    lines=[]
    for m in names:
        lines.append((pretty(m),[
            per(lambda s: SEEDS[s]["shape"][m+"_own"]["layouts"]),
            per(lambda s: SEEDS[s]["shape"][m+"_own"]["masks"]),
            per(lambda s: f'{PIX[s][m]["valid_fraction_pct"]:.3f}'),
            per(lambda s: f'{PIX[s][m]["p95_pct"]:.3f}')]))
    frame(f,["Site order Δ","Masks Δ","Pixels Δ (%)","Image p95 (%)"],lines,[.368,.557,.743,.941],
          title="B8 vs B1",bottom=.445,body=11)
    b1=[]
    for s in S:
        st=SEEDS[s]
        diffs=[sum(v[k] for v in st["repeat"].values()) for k in ("sites","stamps","counts")]
        mismatch=sum(v[k] for t in ("same","rotate") for v in st[t]["timing"].values()
                     for k in ("site_changes","mask_changes","count_changes"))
        b1.append(("Seed "+s,["12,288",str(st["rotated_blocks"])+"/32",str(mismatch),
                            " / ".join(str(x) for x in diffs)]))
    frame(f,["Paired calls","Blocks moved","Ref. errors","Sites / masks / counts Δ"],b1,
          [.321,.475,.641,.942],title="B1 vs B1 · 12 methods",top=.357,bottom=.199)
    save(f,pdf,"08-fidelity")

    f=page(9,"Inference latency","End-to-end latency for all 12 live policies",
           "Median / p95 in milliseconds per image. A uses the original chip assignments. B rotates every block to the next chip.",
           "Each session includes 1,024 scenes per policy after warmup. Measurement runs from decoded host RGB through a synchronized host mask.\nOrder was A then B in seed 42 and B then A in seed 43. Median and p95 keep every stall. Donor assignment is outside deployment.")
    lines=[]
    for k in KEYS:
        a=pair(lambda d:d["timing"][k])
        lines.append((name[k],[f'{v["p50_ms"]:.2f} / {v["p95_ms"]:.2f}' for v in a]))
    frame(f,["Seed "+label for label in SHORT],lines,[.427,.597,.766,.947],title="Policy",body=10.95,
          highlight=[KEYS.index(x) for x in (A,"grid")])
    save(f,pdf,"09-latency")

    f=page(10,"Paired latency","How often does SoftWhere gap-8 finish first?",
           "Each mark compares block medians. The bar spans a nominal paired 95% block interval. A ratio below one favors SoftWhere.",
           "The label beside each interval gives the median paired ratio and strict block wins out of 32. The vertical rule marks equal latency.\nChip and session change together. The same 1,024 scenes supply all four timing windows, so do not pool the windows as independent data.")
    rows0=[]
    for method in ("grid","soft_native","matched_native","matched_gap8"):
        rows0.append(pair(lambda d:d["latency"][A+"-"+method]))
    xx=np.array([z["block_ci"] for v in rows0 for z in v])
    lo=min(.97,float(xx.min())-.03)
    hi=max(1.02,float(xx.max())+.03)
    for p,(method,values) in enumerate(zip(("Grid","SoftWhere native","Matched NMS","Matched gap-8"),rows0)):
        i,j=divmod(p,2)
        a=f.add_axes([.116+.45*j,.475-.264*i,.249,.158])
        a.set_xlim(lo,hi)
        a.set_ylim(3.5,-.5)
        a.set_yticks(range(4),SHORT,size=9.4)
        a.tick_params(axis="y",pad=7)
        a.tick_params(axis="x",labelsize=9,pad=4)
        a.set_title("Relative to "+method,loc="left",size=11,weight="bold",pad=7)
        a.axvline(1,color=INK,lw=1.05,ls="--")
        a.xaxis.set_major_locator(MaxNLocator(4))
        for x,v in enumerate(values):
            c=COLORS[x//2]
            interval(a,x,[v["median_block_ratio"],*v["block_ci"]],c,label=False,marker="o" if x%2==0 else "D")
            a.text(1.04,x,f'{v["median_block_ratio"]:.3f}×   {v["wins"]:2d}/32',ha="left",va="center",
                   color=c,fontsize=9.6,transform=a.get_yaxis_transform(),fontfamily="DejaVu Sans Mono")
    save(f,pdf,"10-paired")

    f=page(11,"Rotation diagnostics","Repeated blocks on four physical chips",
           "SoftWhere gap-8 divided by uniform grid, in original scene-block order. The two markers at each position are the same 32 scenes.",
           "The denominator is the uniform-grid median within the same block and session. All warm requests remain in the calculation.\nEach scene moves to another chip. Rank assignment is verified from PCI and VFIO records. Differences cannot be attributed to chip alone.")
    legend(f,[("Session A",TEAL),("Session B",BLUE)],y=.7,x=.68,gap=.133)
    lookup={(a["seed"],a["session"],int(a["block"]),a["policy"]):float(a["p50"]) for a in rows("blocks")}
    series0=[]
    for s,t in PAIR:
        series0.append([lookup[s,t,i,A]/lookup[s,t,i,"grid"] for i in range(32)])
    for j,s in enumerate(S):
        ax=f.add_axes([.107+.454*j,.22,.385,.41])
        norm(ax,"Seed "+s+"  ·  latency ratio")
        ax.set_xlim(.25,32.75)
        ax.set_ylim(min(.98,np.min(series0))-.025,max(1.02,np.max(series0))+.025)
        ax.axhline(1,lw=1.2,ls="--",color=INK)
        ax.set_xticks([1,4,8,12,16,20,24,28,32])
        ax.set_xlabel("Scene block")
        for i,c in enumerate(COLORS):
            ax.plot(range(1,33),series0[2*j+i],c=c,marker="o" if not i else "D",ms=4,alpha=.88,lw=1.1)
    save(f,pdf,"11-rotation")


def performance(pdf):
    batches=[TAGS[role+s] for s in S for role in ("score","single")]
    cols=[TEAL,BLUE]
    def label(tag):
        z=M[tag]
        return str(z["seed"])+"  /  "+("B8" if z["role"]=="score" else "B1")
    def rate(tag):
        return M[tag]["metrics"]["score/recipients_per_s"]
    def array(tag,k):
        return np.asarray([v[k] for v in T[tag]["batches"]])
    f=page(12,"Replay throughput","Scoring eight images at once improves replay throughput",
           "Every recipient passes through eight layouts and two readouts. Ray receives the same transport batch in both runs.",
           "Replay throughput uses the full scoring span. Each dot in the middle and right panels represents a rank. Steps exclude the first batch.\nWait is the input blocking time over the full rank span. These concurrent four-rank measurements do not establish single-request latency.")
    legend(f,[("Eight per chip",TEAL),("One per chip",BLUE)],x=.635,y=.706,gap=.16)
    labels=[label(t) for t in batches]
    for i,metric in enumerate(["Recipients / second","Median step  ·  seconds","Input wait  ·  % of span"]):
        ax=f.add_axes([[.127,.43,.726][i],.223,.22,.409])
        vals=[np.array([rate(t)]) if i==0 else array(t,"median") if i==1 else
              100*array(t,"input_wait")/array(t,"elapsed") for t in batches]
        top=max(a.max() for a in vals)
        scale=max(top,.01)
        ax.set_axisbelow(True)
        ax.set_title(metric,loc="left",fontsize=12.1,pad=14,weight="bold")
        ax.set_xlim(0,scale*1.39)
        ax.set_yticks(range(4),labels if i==0 else [""]*4)
        ax.set_ylim(3.6,-.6)
        ax.xaxis.set_major_locator(MaxNLocator(4,min_n_ticks=3))
        ax.grid(axis="x",lw=.75,color=GRID)
        ax.tick_params(axis="both",labelsize=10,pad=7)
        for j,x in enumerate(vals):
            c=cols[j%2]
            y=np.median(x)
            ax.barh(j,y,height=.53,color=c,alpha=.98 if i==0 else .18)
            if i:
                ax.scatter(x,j+np.linspace(-.17,.17,4),s=36,color=c,edgecolor="white",lw=.7,zorder=2)
            ax.text(x.max()+.038*scale,j,f"{y:.2f}" if i!=2 or y>=1 else f"{y:.3f}",
                    fontsize=10.4,weight="bold",color=c,va="center")
    save(f,pdf,"12-throughput")

    f=page(13,"Device sampling","HBM occupancy and activity across the four chips",
           "Time since the first tpu-top sample, in seconds. Each panel shows one complete job. Shading marks the measurement period.",
           "Scoring uses four chips. Timed requests use one chip at a time. Display rows are not mapped to process ranks. Short peaks can be missed.\nHBM shows sampled allocation. XProf measures a separate short interval. The public telemetry contains all eight full jobs and four preflights.")
    legend(f,[("Row "+str(i),c) for i,c in enumerate(CHIPS)],x=.508,y=.718,gap=.107)
    for j,(al,title) in enumerate([("score42","42   /   scoring, B8"),("single43","43   /   scoring, B1"),
                                   ("same42","42   /   timing, A"),("rotate43","43   /   timing, B")]):
        t=T[TAGS[al]]
        samples=t["series"]
        seconds=np.asarray([x[0] for x in samples])
        assert (np.diff(seconds)>=0).all()
        active=seconds[np.array([x[2]>0 for x in samples])]
        for i,(label0,idx) in enumerate([("HBM (%)",3),("Duty (%)",4)]):
            y=np.asarray([x[idx] for x in samples])
            ax=f.add_axes([.087+.224*j,.463-.257*i,.193,.171])
            ax.set_xlim(0,seconds[-1])
            ticks=[0,15,30] if i==0 else [0,50,100]
            assert y.min()>=0 and y.max()<=ticks[-1]
            ax.set_ylim(-.03*ticks[-1],1.03*ticks[-1])
            ax.set_yticks(ticks,[str(u) for u in ticks] if j==0 else [""]*3)
            ax.xaxis.set_major_locator(MaxNLocator(4,min_n_ticks=3))
            ax.axvspan(active.min(),active.max(),color="#E9F1F5")
            ax.grid(axis="y",lw=.6,color=GRID,zorder=0)
            ax.tick_params(axis="both",pad=5,labelsize=9.4)
            if i==0: ax.set_title(title,fontsize=11.3,pad=13,weight="bold")
            if j==0: ax.set_ylabel(label0,fontsize=10.6)
            for k,c in enumerate(CHIPS):
                ax.plot(seconds,y[:,k],lw=.9,c=c,alpha=.78)
    save(f,pdf,"13-telemetry")

    f=page(14,"Separate XProf captures","Where single-image work falls on the roofline",
           "Each point is a five-step trace after three warmups. The table reports medians across eight full-job traces per method.",
           "All four ranks profile concurrently after scoring or timing. Methods rotate across ranks. This diagnostic includes the host and device context.\nThe dashed envelope uses XProf hardware limits for a single chip. Observed efficiency is relative to the limiting resource at that intensity.")
    methods=["soft_native","soft_gap8","matched_native","matched_gap8"]
    ref=[p for v in M.values() if v["status"]=="full" for p in v["profiles"]]
    assert len(ref)==32
    data={k:[p["stats"] for p in ref if p["method"]==k] for k in methods}
    assert all(len(v)==8 for v in data.values())
    def med(k,key):
        return np.median([x[key] for x in data[k]])
    xs=np.logspace(0,3.32,200)
    peak=med(methods[0],"peak_gflops")/1000
    bw=med(methods[0],"peak_hbm_bw_gibs")*2**30/1e12
    ax=f.add_axes([.098,.239,.345,.417])
    ax.plot(xs,np.minimum(peak,xs*bw),lw=1.7,color=INK,ls="--")
    ax.set_yscale("log")
    ax.set_xscale("log")
    ax.set_xlim(xs.min(),xs.max())
    ax.set_ylim(min(.55,.8*min(p["stats"]["measured_gflops"]/1000 for p in ref)),peak*1.8)
    ax.set_ylabel("Measured TFLOP/s",fontsize=10.6)
    ax.set_xlabel("Operations per HBM byte",fontsize=10.6)
    ax.tick_params(axis="both",which="both",labelsize=9.8,pad=6)
    ax.grid(True,which="major",lw=.6,c=GRID)
    for m,c,shape in zip(methods,CHIPS,["o","D","s","^"]):
        ax.scatter([x["operational_intensity"] for x in data[m]],[x["measured_gflops"]/1000 for x in data[m]],
                   marker=shape,s=56,alpha=.83,c=c,edgecolor="white",linewidths=.6,label=name[m],zorder=4)
    ax.legend(loc="upper left",frameon=False,fontsize=8.9,labelspacing=.44)
    for x,tx in zip([.485,.688,.767,.862,.947],["Method","TFLOP/s","Duty","Peak GiB","Eff."]):
        f.text(x,.642,tx,size=11.2,weight="bold",ha="left" if x<.6 else "right")
    for i,(m,c) in enumerate(zip(methods,CHIPS)):
        y=.578-.073*i
        f.text(.485,y,name[m],size=10.5,weight="bold",color=c)
        for x,tx in zip([.688,.767,.862,.947],[f'{med(m,"measured_gflops")/1000:.2f}',f'{med(m,"duty_cycle_pct"):.1f}%',f'{med(m,"peak_hbm_gib"):.2f}',
                                         f'{med(m,"roofline_efficiency_pct"):.1f}%']):
            f.text(x,y,tx,size=10.8,ha="right",fontfamily="DejaVu Sans Mono")
    summary=sum(v["stats"]["bound_by"]=="HBM" for v in ref)
    f.text(.487,.269,f"XProf labeled {summary} of 32 traces HBM-bound.",size=11.4,color=MUTED)
    f.text(.487,.224,"Peak GiB refers to the profiled steps only.",size=10.7,color=MUTED)
    save(f,pdf,"14-roofline")


def location_panel(pdf):
    counts=read("location")
    f=page(15,"Exploratory check","The new sites land on the border more often",
           "Each map counts selections at each of the 37 × 37 positions across 2,019 images. Percentages give the share on the outermost ring.",
           "There are 16,152 selections per panel. Within each method, own and donor maps match exactly in aggregate. The heatmaps use B8.\nThis descriptive check was added after scoring. It cannot show whether moving sites toward the edge caused the change in mIoU or recall.")
    palette=mpl.colors.LinearSegmentedColormap.from_list("sites",["#F2F6F8","#87C6C1","#127974","#0C445E","#132741"])
    for j,(selector,s) in enumerate([("soft","42"),("soft","43"),("matched","42"),("matched","43")]):
        x=.145+j*.176
        f.text(x+.058,.682,group(selector)+"  ·  "+s,size=11.3,weight="bold",ha="center")
        for i,(role,label) in enumerate([("removed","Removed"),("added","Inserted")]):
            row=counts["score"+s][selector+"_"+role]
            y=.457-i*.254
            ax=f.add_axes([x,y,.116,.203])
            if j==0:
                f.text(.048,y+.095,label,weight="bold",size=11.1,va="center")
            z=np.asarray(row["counts"],dtype=int)
            assert z.shape==(37,37) and z.sum()==16152 and z.max()<=200
            im=ax.imshow(z,cmap=palette,norm=mpl.colors.PowerNorm(.5,0,200),interpolation="nearest")
            ax.set_axis_off()
            f.text(x+.058,y-.026,f'{row["border_pct"]:.1f}% on border',size=10.4,ha="center",weight="bold" if i else "normal",color=TEAL if i else INK)
    cb=f.colorbar(im,cax=f.add_axes([.867,.264,.017,.337]),ticks=[0,5,20,50,100,150,200])
    cb.outline.set_visible(False)
    cb.ax.tick_params(pad=6,labelsize=9.7)
    f.text(.875,.641,"Selections",size=10.1,ha="center",weight="bold")
    f.text(.881,.209,"√ scale",size=9.5,color=MUTED,ha="center")
    save(f,pdf,"15-locations")

if __name__=="__main__":
    with PdfPages(ROOT/"softwhere-pr46.pdf",metadata={"Title":"Whose layout helps?  |  SoftWhere PR 46",
                   "Author":"SoftWhere","CreationDate":None,"ModDate":None}) as pdf:
        comparisons(pdf)
        timing_graphics(pdf)
        performance(pdf)
        location_panel(pdf)
