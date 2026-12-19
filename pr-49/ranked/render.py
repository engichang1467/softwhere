"""Rebuild the SoftWhere PR 49 report from the aggregate files in this directory."""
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
C=read("choices")
R=read("host")
M=read("measurements")
T=read("telemetry")
SEEDS=Q["seeds"]
S=("42","43")
TAGS=read("groups")
KEYS=["soft_native","soft_gap8","soft_cap8","matched_native","matched_gap8","matched_cap8","grid","random_d2",
      "soft_rank8","soft_sham8","matched_rank8","matched_sham8"]
NAMES=["SoftWhere native","SoftWhere gap","SoftWhere cap","LookWhere NMS","LookWhere gap","LookWhere cap","Uniform grid","Random D2",
       "SoftWhere score","SoftWhere shuffle","LookWhere score","LookWhere shuffle"]
assert M[TAGS["score42"]]["config"]["methods"]==KEYS
name=dict(zip(KEYS,NAMES))
A="soft_rank8"
B="matched_rank8"
COMP=["matched_native","matched_gap8","matched_cap8",B,"grid"]
ORDER=[KEYS[i] for i in (0,1,2,9,8,3,4,5,11,10,6,7)]
F=[A,"soft_cap8",B,"grid"]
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
    fig.text(.047, .928, "SOFTWHERE    /    PR 49     •     " + topic.upper(),
             color=TEAL, weight="bold", size=10.5)
    fig.text(.953, .928, f"ADE20K   /   K = 72   /   D = 2       {num:02}   /   16",
             ha="right", size=10.5, color=MUTED, weight="bold")
    fig.text(.046, .848, title, size=20.6, weight="bold")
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
    vr=vr[np.isfinite(vr)]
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
            if np.isfinite(th): ax.vlines(th,i-.42,i+.42,colors=RUST,lw=2,linestyle=":",zorder=1)
        for j,col in enumerate(COLORS):
            yy=i+(-.186 if not j else .186)
            interval(ax,yy,v[i,j],col,marker="o" if not j else "D",label=False)
            if show_text:
                ax.text(1.030,yy,lab(v[i,j],digits),ha="left",va="center",color=col,
                        fontsize=10.3,transform=ax.get_yaxis_transform(),fontfamily="DejaVu Sans Mono")
        if i: ax.axhline(i-.5,color=PALE,lw=1,zorder=0)
    return ax

PAIR=[("42","same"),("42","rotate"),("43","rotate"),("43","same")]
SHORT=["42 A","42 B","43 B","43 A"]
def series(func):
    return [func(SEEDS[s]) for s in S]
def pair(func):
    return [func(SEEDS[s][r]) for s,r in PAIR]
def group(m):
    return "SoftWhere" if m.startswith("soft") else "LookWhere"
def pretty(m):
    return name[m]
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
def mval(s,k,probe="shared",role="score"):
    return SEEDS[s][role][probe]["percent"][k][0]
def delta(s,m,probe="shared",mode="score"):
    return SEEDS[s][mode][probe]["delta_pp"][m]
def recall(s,scope="crowded",hit="any_hit",role="score"):
    return SEEDS[s][role]["components"][scope][hit]
def metric(s,k):
    return recall(s)["percent"][k][0]
def timing(s,r,k):
    return SEEDS[s][r]["timing"][k]
def latency(s,r,k):
    return SEEDS[s][r]["latency"][A+"-"+k]

def turnover(s,kind="rank8",ctrl="cap8",prefix="soft"):
    r=SEEDS[s]["score"]["components"]["crowded"]["recovery"]
    return r[f"{prefix}_{kind}-{prefix}_{ctrl}"]


def overview(pdf):
    f=page(1,"K72   /   Study verdict","Scores improve crowded recall over capped geometry but lower pixel mIoU",
        "We replaced eight patches and held 64 fixed. Both seeds show the same trade-off against capped geometry.",
        "Four TPU v6e chips    /    ADE20K development split    /    2,019 images in 2,010 scenes    /    Frozen DINOv2 ViT-B/14\nOfficial validation and COCO-Stuff remain sealed. Effects use paired scene resampling on reused calibration data.")
    rows0=[
        ("Crowded recall", "pp", [recall(s)["delta_pp"][A+"-soft_cap8"][0] for s in S],
         "8,489 small components", "Gains vs capped placement"),
        ("Pixel mIoU","pp",[delta(s,A+"-soft_cap8")[0] for s in S],
         "488.7 million labeled pixels","Change vs capped placement"),
        ("Batch-one latency","ms",[np.median([timing(s,r,A)["p50_ms"] for r in ("same","rotate")]) for s in S],
         "Mean of two session medians","Decoded RGB to host mask")]
    for i,(heading,unit,values,caption,detail) in enumerate(rows0):
        x=.047+i*.307
        f.add_artist(plt.Rectangle((x,.437),.29,.269,facecolor=PALE,zorder=-1))
        f.text(x+.016,.655,heading,size=14,weight="bold")
        f.text(x+.016,.614,detail,color=MUTED,size=10.5)
        for j,v in enumerate(values):
            f.text(x+.016+j*.139,.562,"SEED "+S[j],color=MUTED,size=9.1,weight="bold")
            f.text(x+.016+j*.139,.512,(fmt(v,2) if i<2 else f"{v:.2f}")+" "+unit,
                   size=16.6,color=(RUST if i==1 else COLORS[j]),weight="bold")
        f.text(x+.016,.463,caption,size=10.1,color=MUTED)
    for i,(left,right) in enumerate([
        ("What worked","True scores beat both capped geometry and shuffled scores on crowded recall in each seed."),
        ("What was recovered","Only 21 of 308 and 14 of 316 native hits lost to the cap returned. Most gained hits came from other components."),
        ("Decision","Keep current defaults. Native SoftWhere still covers more, and matched LookWhere gains more from scores.")]):
        y=.35-i*.074
        f.text(.049,y,left,weight="bold",size=11.5,color=TEAL)
        f.text(.260,y,right,size=10.8)
    save(f,pdf,"01-decision")

    f=page(2,"Crowded and eligible components","Scores recover part of the coverage lost to gap filling",
           "Differences in one-hit recall, in percentage points. A hit means at least one of the 72 sites touches a component of 3 to 25 cells.",
           "The first two rows use 98.75% intervals adjusted across four primary tests. Other intervals are nominal 95%. Dotted marks show the native −0.50 pp floor.\n20,000 paired scene resamples retain empty scenes. Crowded images contain at least six components, eligible images at least three.")
    contrast=[("crowded","soft_cap8"),("crowded","soft_sham8"),("crowded","soft_native"),
              ("eligible","soft_cap8"),("eligible","soft_sham8"),("eligible","soft_native")]
    est=[[recall(s,g)["adjusted_pp" if j<2 else "delta_pp"][A+"-"+ctrl] for s in S] for j,(g,ctrl) in enumerate(contrast)]
    labels=[g.capitalize()+"  /  "+c for g in ("crowded","eligible") for c in ("cap","shuffle","native")]
    intervals(f,labels,est,"SoftWhere score minus the named control  ·  pp",threshold=[np.nan,np.nan,-.5]*2)
    save(f,pdf,"02-coverage")


def changes(pdf):
    ceilings=read("shared")["last_slot"]
    assert [ceilings[s]["soft"]["crowded"]["oracle_net_upper"] for s in S]==[2,5]
    f=page(3,"Component turnover","Most new hits fall outside native coverage",
           "Each bar compares a replacement rule with capped geometry. Gains split into restored native hits and components both controls missed.",
           "Capped geometry missed 308 and 316 native hits. The complete score rule added 86 and 98 net hits relative to that cap.\nIn a follow-up, fixing seven picks and matching depth and distance on the eighth allowed only 2 and 5 net gains, even with labels.")
    legend(f,[("Sacrificed",RUST),("Native restored",TEAL),("Other gains",BLUE)],x=.194,y=.693,gap=.173)
    ax=f.add_axes([.189,.226,.62,.398])
    cases=[(s,k) for s in S for k in ("rank8","sham8")]
    ax.set_yticks(range(4),["Seed "+s+"   /   "+("score" if k=="rank8" else "shuffle") for s,k in cases],size=11)
    ax.set_ylim(3.54,-.62)
    ax.set_xlim(-125,180)
    ax.grid(axis="x",color=GRID,lw=.72)
    ax.set_axisbelow(True)
    ax.axvline(0,c=NAVY,lw=.9)
    ax.tick_params(axis="both",pad=8)
    ax.set_xlabel("Change in covered components  /  8,489 crowded components",size=10.5,labelpad=8)
    for j,(s,k) in enumerate(cases):
        r=turnover(s,k)
        values=[-r["sacrificed"],r["restored"],r["other_gains"]]
        for i,(v,offset,col) in enumerate(zip(values,[0,0,values[1]],[RUST,TEAL,BLUE])):
            ax.barh(j,v,left=offset,height=.50,color=col)
            small=0<v<16
            ax.text(offset+v/2,j-.36 if small else j,str(v).replace("-","−"),ha="center",va="center",
                    color=col if small else "white",weight="bold",size=10.8)
        ax.text(1.04,j,f"{sum(values):+d} net",weight="bold",size=11.4,va="center",transform=ax.get_yaxis_transform())
    save(f,pdf,"03-component-turnover")

    f=page(4,"Selector comparison","Matched LookWhere gains more from unshuffled scores",
           "Compare each selector with its own control, then subtract the LookWhere gain from the SoftWhere gain. Negative interactions favor LookWhere.",
           "Nominal 95% intervals use the same 20,000 scene draws. LookWhere produced identical native, capped and scored sites across seeds.\nThe ring shuffle preserves initial depth distributions and disrupts spatial correlation. It cannot isolate learned score quality on its own.")
    tests=[]
    for k in ("cap8","sham8"):
        tests.extend([A+"-soft_"+k,B+"-matched_"+k,"interaction_"+k])
    intervals(f,["SoftWhere  /  cap","LookWhere  /  cap","Interaction  /  cap","SoftWhere  /  shuffle",
                 "LookWhere  /  shuffle","Interaction  /  shuffle"],
              [[recall(s)["delta_pp"][k] for s in S] for k in tests],"Crowded one-hit recall  ·  paired change in pp")
    save(f,pdf,"04-matched")

    f=page(5,"Balanced sparse readout","Pixel mIoU rises over native SoftWhere but falls below the cap",
        "Pooled pixel mIoU across 150 ADE20K classes. Each comparison subtracts the indicated control from score-aware SoftWhere.",
        "Dots and diamonds show point estimates with paired 95% intervals. The dotted marks show the required lower bounds.\nThe lower bound must exceed +0.50 pp against each external control and stay at or above −0.50 pp against the two gap controls.")
    keys=["soft_native","random_d2","soft_gap8","soft_cap8","soft_sham8",*COMP]
    legend(f,x=.685,y=.708)
    forest(f,[.23,.203,.456,.464],[name[k] for k in keys],[[delta(s,A+"-"+k) for s in S] for k in keys],
           "Paired pixel mIoU differences  ·  pp",threshold=[0,0,-.5,-.5,np.nan]+[.5]*5)
    save(f,pdf,"05-miou")


def composition(pdf):
    f=page(6,"How placements change","Scores trade geometric spacing for higher-ranked sites",
        "Each policy makes eight sequential choices. The reported score percentile always uses the original map, including for shuffled decisions.",
        "Means cover 16,152 choices per policy and seed. Each pick uses the current legal set. A capped pick always reaches the maximum distance.\nTied ranks can have a percentile below 100. These descriptive comparisons cannot establish why pixel mIoU changed.")
    def get(s,k,col):
        return C[s]["winners"][k][col]["mean"]
    panels=[("original_score_pctl","Original score percentile",25,100),
            ("distance","Nearest site at insertion  /  cells",5,9),
            ("attains_max_distance","Reaches maximum distance  /  %",0,100)]
    methods=["soft_cap8",A,"soft_sham8","matched_cap8",B,"matched_sham8"]
    for j,(col,title,lo,hi) in enumerate(panels):
        ax=f.add_axes([.197+j*.264,.225,.216,.397])
        ax.set_yticks(range(6),[name[k] for k in methods] if j==0 else [""]*6)
        ax.tick_params(axis="y",pad=9,labelsize=10.8)
        ax.set_ylim(5.47,-.65)
        ax.set_xlim(lo-.045*(hi-lo),hi+.06*(hi-lo))
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.grid(axis="x",color=GRID,lw=.8)
        ax.axhspan(2.5,5.47,color=PALE,zorder=-3)
        ax.set_title(title,loc="left",size=10.6,weight="bold",pad=12)
        for y,m in enumerate(methods):
            for i,s in enumerate(S):
                x=get(s,m,col)*(100 if col.startswith('attains') else 1.)
                pos=y-.156+i*.312
                ax.scatter(x,pos,s=47,marker="o" if not i else "D",c=COLORS[i],lw=.9,edgecolor="white",zorder=4)
                right=x>(lo+hi)/2
                ax.annotate(f"{x:.2f}",(x,pos),xytext=(-8 if right else 8,0),textcoords="offset points",
                            color=COLORS[i],va="center",ha="right" if right else "left",fontsize=9.2)
    legend(f,x=.068,y=.735)
    save(f,pdf,"06-scores")

    f=page(7,"Where patches land","True scores place more SoftWhere replacements near the edge",
        "Each map counts the new sites selected from 2,019 images. One square is one of the 37 × 37 possible patch locations in the crop.",
        "Each panel totals 16,152 inserted sites. A shared square-root color scale reveals low counts without clipping high counts. Anchors are excluded.\nBorder depth and the legal set constrain every choice. Shuffling preserves the initial score vectors within each ring.")
    cols=["soft_cap8",A,"soft_sham8"]
    top=max(max(max(y) for y in C[s]["winners"][k]["heat"]) for s in S for k in cols)
    norm0=mpl.colors.PowerNorm(.5,vmin=0,vmax=top)
    for i,s in enumerate(S):
        for j,m in enumerate(cols):
            ax=f.add_axes([.097+j*.246,.443-i*.255,.207,.223])
            z=C[s]["winners"][m]["heat"]
            img=ax.imshow(z,cmap="viridis",norm=norm0,interpolation="nearest")
            ax.axis("off")
            if not i:ax.set_title(["Capped geometry","True scores","Ring shuffle"][j],size=11.7,weight="bold",pad=10)
            if j==0: f.text(.048,.554-i*.255,"Seed "+s,va="center",size=11.8,weight="bold")
            levels=geomraw(s,"soft","capped") if j==0 else SEEDS[s]["score"]["geometry"]["replacements"][m]
            ax.text(1.095,.57,f"{levels['cumulative_pct'][0]:.1f}%",weight="bold",color=TEAL,transform=ax.transAxes,size=11.7)
            ax.text(1.095,.42,"on edge",transform=ax.transAxes,size=9.9,color=MUTED)
    cbar=f.colorbar(img,cax=f.add_axes([.874,.214,.013,.412]))
    cbar.set_label("Insertions per cell",labelpad=11,size=10.6)
    cbar.ax.tick_params(pad=6,labelsize=10)
    save(f,pdf,"07-sampling")


def geomraw(s,key,rule):
    return SEEDS[s]["score"]["geometry"]["replacements"][key][rule]


def controls(pdf):
    assert [max(ORDER,key=lambda k: mval(s,k)) for s in S]==["soft_cap8","grid"]
    assert all(max(ORDER,key=lambda k: recall(s)["percent"][k][0])=="matched_rank8" for s in S)
    f=page(8,"All twelve policies","The mIoU leader changes by seed. Scored LookWhere leads crowded recall.",
        "Every row uses 72 sites per image and the same frozen readout within a seed. Each entry gives seed 42 followed by seed 43, in percent.",
        "Capped SoftWhere leads pixel mIoU in seed 42 and grid leads in seed 43. Recall uses 10,615 eligible and 8,489 crowded components.\nThe final column requires two sites on the same crowded component. All LookWhere rows start with matched distance-two suppression.")
    report=[]
    for m in ORDER:
        report.append((name[m],[vals([mval(s,m) for s in S]),vals([recall(s,"eligible")["percent"][m][0] for s in S]),
                      vals([metric(s,m) for s in S]),vals([recall(s,"crowded","two_hits")["percent"][m][0] for s in S])]))
    frame(f,["Pixel mIoU","Eligible","Crowded","Crowded, two hits"],report,[.406,.588,.767,.941],
          title="Layout policy",fs=10.9,body=10.3,highlight=(4,9))
    save(f,pdf,"08-controls")

    f=page(9,"Sensitivity","Shape changes can alter a mask without changing the layout",
           "Independent B1 and B8 scoring. The first two columns count images with any ordered-site or mask difference, out of 2,019 per seed.",
           "A different mask digest can reflect a one-pixel change. Comparing exact hashes cannot estimate how many pixels changed.\nThe dense-trained readout provides a separate sensitivity check. Every timed request uses the matching B1 reference.")
    report=[]
    for m in ORDER:
        d=[SEEDS[s]["shape"][m] for s in S]
        report.append((name[m],[" / ".join(str(x['layouts']) for x in d)," / ".join(f"{x['masks']:,}" for x in d),
                         " / ".join(fmt(mval(s,m,role="single")-mval(s,m),5) for s in S),
                         vals([mval(s,m,"dense") for s in S])]))
    frame(f,["Layouts","Masks","B1 − B8 mIoU, pp","Dense B8 mIoU, %"],report,[.351,.536,.752,.943],
          title="Policy     /     42 then 43",fs=10.6,body=10.2,highlight=(4,9))
    save(f,pdf,"09-shapes")


def serving(pdf):
    f=page(10,"End-to-end inference time","Batch-one latency across the twelve policies",
        "Each cell reports median / 95th percentile in milliseconds over 1,024 requests. B moves each intact block to the next physical chip.",
        "Timed from decoded RGB to a synchronized 518 × 518 host mask. Includes resize, transfers, selection, extraction and readout.\nJPEG decoding, Ray producers, warmups and profiling are outside the timer. All measured stalls are retained. Columns follow execution order.")
    report=[(name[m],[" / ".join(f"{timing(s,r,m)[key]:.2f}" for key in ("p50_ms","p95_ms")) for s,r in PAIR]) for m in ORDER]
    frame(f,SHORT,report,[.387,.565,.755,.942],title="Policy    /    p50 and p95",fs=11.1,body=10.4,highlight=(4,9))
    save(f,pdf,"10-latency")

    cells=[latency(s,role,k) for s,role in PAIR for k in COMP]
    successes=sum(row["screen"] for row in cells)
    f=page(11,"Speed criterion",f"Score-aware SoftWhere clears {successes} of 20 external latency comparisons",
           "Each cell shows the pooled median ratio and strict block wins out of 32. A smaller ratio favors SoftWhere. All 20 checks must pass.",
           "The rule requires a ratio ≤ 0.95 and at least 25 wins in each session. A win means a faster block median for SoftWhere.\nThe paired intervals in ratios.csv describe a different statistic, the median of the 32 within-block ratios resampled 20,000 times.")
    labels=COMP+["soft_native","soft_cap8","soft_sham8"]
    for j,lab0 in enumerate(SHORT):
        f.text(.354+.165*j,.67,lab0,ha="center",size=11,weight="bold")
    f.text(.054,.67,"Control",weight="bold",size=11)
    for i,k in enumerate(labels):
        y=.615-i*.055-(.029 if i>=5 else 0)
        f.text(.054,y,name[k],size=11.1,va="center")
        for j,(s,r) in enumerate(PAIR):
            cell=latency(s,r,k)
            fill=("#DDF2E9" if cell["screen"] else "#F8E8E0") if i<5 else PALE
            x=.354+.165*j
            f.add_artist(plt.Rectangle((x-.078,y-.024),.156,.048,facecolor=fill,zorder=-1))
            f.text(x,y,f'{cell["pooled_median_ratio"]:.3f}×  /  {cell["wins"]:2d}',size=10.6,
                   ha="center",va="center",fontfamily="DejaVu Sans Mono")
    f.add_artist(Line2D([.05,.935],[.361,.361],color=GRID,lw=1.0))
    f.text(.054,.16,"Green passes both conditions. Orange fails one or both. Gray rows are internal comparisons.",size=10.3,color=MUTED)
    save(f,pdf,"11-paired")

    f=page(12,"Paired host diagnostic","How much host time does score ranking add?",
           "Replaying the completion step on the same TPU host isolates the work after native site selection. The clock excludes all device operations.",
           "2,019 paired B1 inputs per selector and seed after 60 warmups, with 673 placements per arm in each position. The median delta is paired by image.\nThis separate diagnostic cannot attribute the full latency difference. Each seed ran SoftWhere before LookWhere.")
    seq=[("42","soft"),("43","soft"),("42","matched"),("43","matched")]
    for j,(metric,title) in enumerate([("p50_ms","Median completion time  /  ms"),("p95_ms","95th percentile  /  ms")]):
        ax=f.add_axes([.088+j*.465,.303,.383,.304])
        norm(ax,title)
        ax.set_xticks(np.arange(4),["Soft 42","Soft 43","Look 42","Look 43"])
        for i,(k,col) in enumerate(zip(["cap8","rank8","sham8"],[INK,TEAL,BLUE])):
            values=[R[s+"_"+family]["summary"][k][metric] for s,family in seq]
            bars=ax.bar(np.arange(4)+(i-1)*.238,values,width=.208,color=col,zorder=2)
            ax.bar_label(bars,fmt="%.2f",color=col,size=8.75,padding=3)
        ax.set_ylim(0,ax.get_ylim()[1]*1.16)
    legend(f,[("Capped",INK),("Score",TEAL),("Shuffle",BLUE)],x=.082,y=.705,gap=.12)
    paired=[R[s+"_"+family]["summary"]["rank8-cap8"]["p50_ms"] for s,family in seq]
    f.text(.058,.182,"Paired median change, score minus cap",size=11.2,color=NAVY,weight="bold")
    for i,((s,m),val) in enumerate(zip(seq,paired)):
        label=("Soft" if m=="soft" else "Look")+" "+s+"   "+fmt(val,2)+" ms"
        f.text(.343+.156*i,.182,label,size=10.1,color=TEAL,weight="bold")
    save(f,pdf,"12-completion")


def hardware(pdf):
    labels=[("score42","42  /  B8 replay"),("single42","42  /  B1 replay"),("same42","42  /  live A"),("rotate42","42  /  live B"),
            ("score43","43  /  B8 replay"),("single43","43  /  B1 replay"),("rotate43","43  /  live B"),("same43","43  /  live A")]
    data=[T[TAGS[k]] for k,_ in labels]
    peak=max(max(x["all_run_sampled_peak_hbm_pct"]) for x in data)
    high=max(10,5*np.ceil(peak/5))
    f=page(13,"TPU telemetry","Batched replay and serial timing exercise different resources",
         "Each sparkline spans launch to exit. Top lines show four HBM readings. Bottom fills show mean duty across the four visible devices.",
         f"Peak sampled HBM allocation across these runs was {peak:.1f}%. Darker shading marks the window from first to last measured block or replay batch.\n"
         "Each column has its own clock in seconds. Duty includes idle peers during serial timing. Display order cannot identify a physical PCI device.")
    for j,((key,title),t) in enumerate(zip(labels,data)):
        active=[r[0] for r in t["series"] if r[2]>0]
        samples=t["series"]
        elapsed=np.array([r[0] for r in samples])
        assert np.all(np.diff(elapsed)>=0)
        left=.072+.226*(j%4)
        base=.47-.285*(j//4)
        f.text(left,base+.203,title,size=10.9,color=NAVY,weight="bold")
        f.text(left+.186,base+.203,f'{elapsed[-1]:.0f} s',size=9.2,color=MUTED,ha="right")
        for h,x in enumerate([3,4]):
            ax=f.add_axes([left,base+.1*(1-h),.186,.089])
            ax.set_xlim(0,elapsed[-1])
            top=high if h==0 else 100
            ax.set_ylim(-.03*top,1.035*top)
            ax.axvspan(min(active),max(active),color="#E0EAF2")
            ax.set_facecolor("#F4F7FA")
            ax.set_xticks([])
            ax.set_yticks([top*.5],["HBM" if h==0 else "Duty"] if j%4==0 else [""])
            ax.tick_params(axis="y",pad=6,labelsize=9.1)
            val=np.array([r[x] for r in samples])
            if h==0:
                for k,col in enumerate(CHIPS):
                    ax.plot(elapsed,val[:,k],color=col,lw=.82,alpha=.85)
            else:
                ax.fill_between(elapsed,0,val.mean(1),color=TEAL,alpha=.75,lw=0)
    f.text(.055,.730,f"HBM scale  0–{high:.0f}%      /      Duty scale  0–100%      /      Ordered by device observer timestamp",size=10.1,color=MUTED)
    save(f,pdf,"13-telemetry")
    f=page(14,"Separate XProf captures","Where single-image work falls on the roofline",
           "Each point is a five-step trace after three warmups. The table reports medians across four full-job traces per method.",
           "The same points appear in both panels. The middle panel offsets points for visibility. All four ranks profile concurrently after scoring or timing.\nThe dashed envelope uses XProf hardware limits for a single chip. Observed efficiency is relative to the limiting resource at that intensity.")
    methods=F
    ref=[p for v in M.values() if v["status"]=="full" for p in v["profiles"]]
    assert len(ref)==32
    data={k:[p["stats"] for p in ref if p["method"]==k] for k in methods}
    assert all(len(v)==4 for v in data.values())
    def med(k,key):
        return np.median([x[key] for x in data[k]])
    xs=np.logspace(0,3.32,200)
    peak=med(methods[0],"peak_gflops")/1000
    bw=med(methods[0],"peak_hbm_bw_gibs")*2**30/1e12
    ax=f.add_axes([.083,.247,.246,.378])
    ax.set_title("XProf roofline",size=11.2,weight="bold",pad=14)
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
    ax.tick_params(axis="both",which="minor",length=0)
    detail=f.add_axes([.398,.247,.211,.378])
    detail.set_title("Measured TFLOP/s",size=11.2,weight="bold",pad=14)
    detail.set_xticks(range(4),["Soft\nscore","Soft\ncap","Look\nscore","Grid"])
    detail.set_xlim(-.45,3.45)
    detail.set_ylim(1.70,2.75)
    detail.set_yticks([1.8,2.,2.2,2.4,2.6])
    detail.tick_params(axis="both",pad=7,labelsize=9)
    detail.grid(axis="y",color=GRID,linewidth=.7)
    for j,(k,c,marker) in enumerate(zip(methods,CHIPS,["o","D","s","^"])):
        ys=[u["measured_gflops"]/1000 for u in data[k]]
        assert 1.71<min(ys)<=max(ys)<2.74
        detail.scatter(j+np.linspace(-.245,.245,4),ys,marker=marker,s=42,color=c,edgecolor="white",linewidths=.6,zorder=3)
    for x,tx in zip([.651,.802,.887,.956],["Method","Duty","Peak GiB","Eff."]):
        f.text(x,.644,tx,size=10.2,weight="bold",ha="left" if x<.7 else "right")
    for i,(m,c) in enumerate(zip(methods,CHIPS)):
        y=.578-.073*i
        f.text(.651,y,name[m],size=9.6,weight="bold",color=c)
        for x,tx in zip([.802,.887,.956],[f'{med(m,"duty_cycle_pct"):.1f}%',f'{med(m,"peak_hbm_gib"):.2f}',
                                         f'{med(m,"roofline_efficiency_pct"):.1f}%']):
            f.text(x,y,tx,size=10.0,ha="right",fontfamily="DejaVu Sans Mono")
    summary=sum(v["stats"]["bound_by"]=="HBM" for v in ref)
    f.text(.651,.287,f"XProf labels {summary} of 32 traces HBM-bound.",size=10,color=MUTED)

    # No claim of measured bandwidth saturation.
    f.text(.651,.248,f'Largest observed peak    {max(p["stats"]["peak_hbm_gib"] for p in ref):.2f} GiB',size=10,color=MUTED)
    f.text(.651,.209,"HBM-bound does not imply saturated bandwidth.",size=9.5,color=MUTED)
    save(f,pdf,"14-roofline")




def stability(pdf):
    f=page(15,"Timing stability","Speed comparisons across all 128 measurement blocks",
           "The colored lines compare the median SoftWhere score time with the corresponding control in each executed block. Below 1.00 is faster.",
           "The vertical axis uses a common scale. Each dot summarizes 32 separate requests. Timing B rotates each intact block by one chip.\nBlock order follows execution, so block 0 in A appears in slot 1 in B. Raw nanoseconds and within-request order are included in the release.")
    methods=["soft_cap8","matched_native",B,"grid"]
    legend(f,[(name[k],col) for k,col in zip(methods,CHIPS)],x=.09,y=.702,gap=.212)
    lines=rows("blocks")
    table={(r["seed"],r["session"],r["policy"],int(r["execution_slot"])):float(r["p50"]) for r in lines}
    series0=[]
    for s,r in PAIR:
        series0.append(np.array([[table[s,r,A,j]/table[s,r,k,j] for j in range(32)] for k in methods]))
    low=min(.95,float(np.min(series0)))
    high=max(1.0,float(np.max(series0)))
    for j,(data,title) in enumerate(zip(series0,SHORT)):
        a=f.add_axes([.090+.222*j,.232,.19,.372])
        a.set_xlim(-.8,31.8)
        a.set_ylim(low-.075*(high-low),high+.075*(high-low))
        a.set_title(title,size=12,weight="bold",pad=11)
        a.set_xticks([0,8,16,24,31])
        a.grid(axis="y",color=GRID,lw=.65)
        a.axhline(1.,color=NAVY,lw=1,ls="--")
        a.set_yticks(np.arange(.96,1.161,.04))
        a.yaxis.set_major_formatter(FuncFormatter(lambda y,_,show=(j==0): f"{y:.2f}×" if show else ""))
        a.tick_params(axis="both",pad=8,labelsize=9.2)
        for y,c in zip(data,CHIPS):
            a.plot(y,marker="o",lw=1.0,color=c,ms=2.9,alpha=.91)
        a.set_xlabel("Execution slot",fontsize=10.3)
    save(f,pdf,"15-blocks")


def decision(pdf):
    f=page(16,"Acceptance audit","Crowded recall improves. The case for adoption falls short.",
           "The same candidate must meet every requirement in each seed. The first two rows are separate diagnostics.",
           "Preregistered requirements apply to this development split. Promotion would still require independent validation on untouched data.\nRuntime "+Q["commit"][:12]+"    /    49,152 timed calls    /    48 accepted XProf traces    /    One failed scoring attempt archived separately.")
    tests=[
        ("Crowded recall, adjusted",["adjusted_mechanism"],"Both adjusted lower bounds > 0"),
        ("SoftWhere specificity",["specific"],"Shuffle interaction lower bound > 0"),
        ("mIoU vs native and random",["improves_native","improves_random"],"Lower bound > 0 pp"),
        ("mIoU vs gap and cap",["retains_gap","retains_cap"],"Lower bound ≥ −0.50 pp"),
        ("mIoU vs external controls",["quality_"+k for k in COMP],"Lower bound > +0.50 pp"),
        ("One hit vs native",[g+"_native" for g in ("eligible","crowded")],"Lower bound ≥ −0.50 pp"),
        ("One hit vs cap and shuffle",[g+"_"+k for g in ("eligible","crowded") for k in ("cap","sham")],"Lower bound > 0 pp"),
        ("Live inference   /   A",["same_"+k for k in COMP],"p50 ratio ≤ 0.95 and ≥ 25 wins"),
        ("Live inference   /   B",["rotate_"+k for k in COMP],"p50 ratio ≤ 0.95 and ≥ 25 wins"),
        ("B1 exact replication",["b1_exact"],"No site, count or mask changes"),
        ("Joint requirements",["all_pass"],"Every deployment check passes")]
    report=[]
    for label,flags,criterion in tests:
        results=[]
        for s in S:
            passed=sum(SEEDS[s]["checks"][k] for k in flags)
            results.append(f"{passed} of {len(flags)}" if len(flags)>1 else "Pass" if passed else "Fail")
        report.append((label,[criterion,*results]))
    for s in S:
        assert set(SEEDS[s]["checks"])=={k for _,flags,_ in tests for k in flags}|{"mechanism"}
        assert SEEDS[s]["checks"]["mechanism"] and SEEDS[s]["checks"]["adjusted_mechanism"]
        assert not SEEDS[s]["checks"]["all_pass"]
    frame(f,["Required threshold","Seed 42","Seed 43"],report,[.69,.813,.935],
          title="Score-aware SoftWhere",fs=11.2,highlight=(0,10))
    save(f,pdf,"16-decision-audit")

def write_report():
    from io import BytesIO
    import pymupdf
    from reportlab.pdfgen.canvas import Canvas
    from reportlab.lib.colors import HexColor

    report=BytesIO()
    with PdfPages(report,metadata={"Title":"SoftWhere | Do selector scores help fill gaps?",
                                  "Author":"SoftWhere research","Subject":"PR 49 · Two-seed calibration and inference"}) as pdf:
        overview(pdf)
        changes(pdf)
        composition(pdf)
        controls(pdf)
        serving(pdf)
        hardware(pdf)
        stability(pdf)
        decision(pdf)
    toc=["Decision","Crowded recall","Hit turnover","Matched selector","Pixel mIoU","Score and spacing",
         "Insertion maps","All controls","Shape and readout","Batch-one latency","Paired speed test",
         "Host overhead","HBM and duty","XProf roofline","Block stability","Acceptance audit"]
    with pymupdf.open(stream=report.getvalue(),filetype="pdf") as doc:
        assert len(toc)==len(doc)==16
        doc.set_toc([[1,title,i+1] for i,title in enumerate(toc)])
        # Accessible text links in the PDF footer, outside the evidence panels.
        w,h=doc[0].rect.width,doc[0].rect.height
        stream=BytesIO()
        footer=Canvas(stream,pagesize=(w,h))
        footer.setFont("Helvetica-Bold",8.3)
        footer.setFillColor(HexColor(TEAL))
        footer.drawRightString(w*.952,8.5,"OPEN PR 49    /    RESULTS AND PROFILES")
        footer.showPage()
        footer.save()
        with pymupdf.open(stream=stream.getvalue(),filetype="pdf") as nav:
            for p in doc:
                p.show_pdf_page(p.rect,nav,0)
                p.insert_link({"kind":pymupdf.LINK_URI,"from":pymupdf.Rect(w*.77,h-20,w*.955,h-5),
                               "uri":"https://github.com/engichang1467/softwhere/pull/49"})
        output=ROOT/"softwhere-pr49.pdf"
        output.write_bytes(doc.tobytes(garbage=4,deflate=True))
    print("Saved",len(toc),"figures and",output.name)


if __name__=="__main__":
    write_report()
