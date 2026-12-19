"""PR 45 · recreate the report from the anonymous files alongside this script."""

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
G=read("independent")
M=read("measurements")
T=read("telemetry")
SEEDS=Q["seeds"]
S=("42","43")
TAGS={v["alias"]:k for k,v in M.items()}
METHODS=M[TAGS["s42"]]["config"]["methods"]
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
    fig.text(.047, .928, "SOFTWHERE    /    PR 45     •     " + topic.upper(),
             color=TEAL, weight="bold", size=10.5)
    fig.text(.953, .928, f"ADE20K   /   K = 72   /   D = 2       {num:02}   /   15",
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
def diff(s,other,item="shared",src=A):
    return SEEDS[s][item]["delta_pp"][src+"-"+other]
def rec(s,scope="crowded",h="any_hit"):
    return SEEDS[s]["components"][scope][h]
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
def focus(k):
    return TEAL if k==A else BLUE if k=="grid" else RUST if k=="matched_gap8" else NAVY
def summary_table(fig,methods,titles,series,positions=None):
    pos=positions or np.linspace(.268,.946,len(titles))
    y=.692
    h=.505/len(methods)
    fig.text(.052,y,"Policy",fontsize=11.5,weight="bold")
    for x,label in zip(pos,titles):
        fig.text(x,y,label,fontsize=10.8,ha="right",weight="bold")
    for i,k in enumerate(methods):
        yc=y-(i+.84)*h
        if k in (A,"grid","matched_gap8"):
            fig.add_artist(plt.Rectangle((.046,yc-.31*h),.908,h*.94,color={"grid":"#EFF3FC",A:"#E2F2EE","matched_gap8":"#FAF1EC"}[k],zorder=-1))
        elif i%2==1:
            fig.add_artist(plt.Rectangle((.046,yc-.31*h),.908,h*.94,color="#F6F9FA",zorder=-1))
        fig.text(.053,yc,name[k],color=focus(k),weight="bold" if k in (A,"grid","matched_gap8") else "normal",fontsize=11)
        for x,formatter in zip(pos,series):
            fig.text(x,yc,formatter(k),fontsize=10.8,ha="right",color=focus(k),fontfamily="DejaVu Sans Mono")


def policy_pairs(key,values,precision=2):
    return " / ".join(f"{values(s,key):.{precision}f}" for s in S)

def summary(pdf):
    fig=page(1,"Selector decision","Gap filling improves SoftWhere, but the grid remains competitive",
          "K = 72  ·  Eight replacements  ·  ADE20K training calibration  ·  Frozen ViT-B/14  ·  Two checkpoint seeds",
          "The grid comparison required a lower endpoint above +0.50 mIoU points for each seed. The two probes reuse the same scenes.\n"
          "No training updates. All speed measurements are diagnostic because standalone and batched predictions did not match exactly.")
    legend(fig,x=.05,y=.711)
    for j,(ref,caption) in enumerate([("soft_native","Native SoftWhere"),("matched_gap8","LookWhere with gap filling"),("grid","Uniform 8 × 9 grid")]):
        x=.05+j*.309
        fig.text(x,.627,caption,fontsize=13.5,weight="bold")
        fig.text(x,.581,"SoftWhere gap-8 minus control, mIoU points",size=9.8,color=MUTED)
        for i,s in enumerate(S):
            vec=diff(s,ref)
            y=.494-.163*i
            fig.text(x,y,nice(vec[0],3),color=COLORS[i],size=28,weight="bold")
            fig.text(x,y-.046,f"Seed {s}     95% CI  [{nice(vec[1],3)}, {nice(vec[2],3)}]",size=10.3,color=COLORS[i])
        fig.add_artist(Line2D([x,x+.275],[.235,.235],color=GRID,lw=1.1))
        fig.text(x,.186,"Required lower bound   > "+("+0.50" if ref in COMP else "0.00"),fontsize=10.4,color=RUST,weight="bold")
    save(fig,pdf,"01-decision")
    fig=page(2,"Accuracy","Where each selector lands on the same 2,019 images",
             "Each cell gives seed 42 / seed 43, in percent. SW denotes SoftWhere and LW denotes matched LookWhere with NMS.",
             "mIoU is computed from pooled pixel intersections and unions over 150 classes. The balanced sparse probe is primary.\n"
             "Recall counts small components touched by at least one selected patch. Eligible images have ≥3 such components and crowded images have ≥6.")
    def a(method,head):
        return policy_pairs(method,lambda s,k:SEEDS[s][head]["percent"][k][0])
    def c(method,scope):
        return policy_pairs(method,lambda s,k:rec(s,scope)["percent"][k][0])
    summary_table(fig,KEYS,["Balanced mIoU","Dense probe mIoU","Eligible recall","Crowded recall"],
                  [lambda k:a(k,"shared"),lambda k:a(k,"dense"),lambda k:c(k,"eligible"),lambda k:c(k,"crowded")],
                  positions=[.352,.553,.746,.942])
    save(fig,pdf,"02-quality")

def contrasts(pdf):
    fig=page(3,"Paired evidence","How much does SoftWhere gain from eight replacements?",
             "Effects are paired over 2,010 whole scenes. The dotted marks give the minimum required lower bound for each comparison.",
             "Nominal 95% percentile intervals use 20,000 paired whole-scene resamples. Each draw recomputes pooled class IoUs.\n"
             "All conditions must hold for both seeds. The four-replacement comparison is a sensitivity check and cannot override a failure.")
    legend(fig)
    refs=COMP+BASE
    forest(fig,[.228,.211,.438,.402],[name[r] for r in refs],
           [[diff(s,r) for s in S] for r in refs],"Gap-8 minus control   /   mIoU points",threshold=[.5]*3+[0]*3)
    fig.text(.685,.638,"Effect and 95% interval",fontsize=11.8,weight="bold")
    save(fig,pdf,"03-quality-intervals")

    fig=page(4,"Coverage","How does filling gaps affect small-region recall?",
             "SoftWhere gap-8 compared with each selector. A negative value means a smaller share reached the hit threshold.",
             "Eligible scenes contribute 10,615 components across 1,356 images. Crowded scenes contribute 8,489 across 810 images.\n"
             "Components contain 3–25 four-connected nonvoid cells. The −0.50 point limit applies to one-hit recall versus native SoftWhere.")
    legend(fig)
    for j,scope in enumerate(["eligible","crowded"]):
        data=[[rec(s,scope,h)["delta_pp"][A+"-"+ref] for s in S] for h in ("any_hit","two_hits") for ref in ("soft_native","matched_native","matched_gap8")]
        labels=[a+"  /  "+b for a in ("≥1","≥2") for b in ("SW","LW","LW + 8")]
        pos=[.151+.467*j,.215,.286,.401]
        ax=forest(fig,pos,labels,data,scope.capitalize()+" images   /   recall points",show_text=False)
        ax.axhline(2.5,color=GRID,lw=1.35)
        ax.vlines(-.5,-.38,.38,color=RUST,ls=":",lw=2)
        for i,v in enumerate(data):
            for n,vec in enumerate(v):
                ax.text(1.032,i+(n-.5)*.3,nice(vec[0]),transform=ax.get_yaxis_transform(),va="center",fontsize=9.4,color=COLORS[n])
    save(fig,pdf,"04-coverage")

    fig=page(5,"Mechanism","Is the improvement specific to the learned selector?",
             "The interaction subtracts LookWhere’s gain from SoftWhere’s gain. Both methods retain the same number of protected sites.",
             "Rows 1–2 compare four or eight fills versus the respective native policies. Rows 3–4 compare gap fills to legal random fills.\n"
             "The last two rows compare with the earlier PR 44 displacement, pooling its two repeats within each image.")
    legend(fig)
    entries=["interaction4","interaction8","soft_gap8-soft_rand8","matched_gap8-matched_rand8",
             "soft_gap8-soft_mild","matched_gap8-matched_mild"]
    labs=["SW − LW, 4 fills","SW − LW, 8 fills","SW vs random","LW vs random","SW vs PR 44","LW vs PR 44"]
    for i,head in enumerate(("shared","dense")):
        pairs=[[SEEDS[s][head]["delta_pp"][e] for s in S] for e in entries]
        ax=forest(fig,[.158+i*.466,.215,.27,.402],labs,pairs,
                  ("Balanced" if i==0 else "Dense-trained")+" probe  /  mIoU points",show_text=False)
        for k,pair in enumerate(pairs):
            for j,triplet in enumerate(pair):
                ax.text(1.03,k+(j-.5)*.3,nice(triplet[0]),transform=ax.get_yaxis_transform(),va="center",fontsize=9.3,color=COLORS[j])
    save(fig,pdf,"05-mechanism")

def geometry(pdf):
    fig=page(6,"Spatial distribution","Where do the completed layouts place their patches?",
             "Cell color shows how often that location survives in the 72-site selection. Average of the two seeds over 2,019 images each.",
             "The upper left cell is patch ID 0. Lighter colors indicate higher marginal selection frequency. The color scale saturates at 20%.\n"
             "Below each map, d₁ and d₅ give mean distances in patch units to the nearest and fifth-nearest selected sites across the full lattice.")
    layouts=["soft_native","soft_gap8","soft_rand8","matched_native","matched_gap8","matched_rand8","grid","random_d2"]
    for idx,k in enumerate(layouts):
        x=.055+.218*(idx%4)
        y=.469-.287*(idx//4)
        ax=fig.add_axes([x,y,.159,.209])
        geom=[SEEDS[s]["geometry"][k] for s in S]
        counts=np.mean([np.array(v["counts"]) for v in geom],axis=0)/2019
        im=ax.imshow(counts.reshape(37,37)*100,vmin=0,vmax=20,cmap="viridis",interpolation="none")
        ax.set_title(name[k],fontsize=10.7,pad=6,color=focus(k),weight="bold")
        ax.set_xticks([])
        ax.set_yticks([])
        dn,df=[np.mean([v[p] for v in geom]) for p in ("nearest","fifth")]
        ax.set_xlabel(f"d₁  {dn:.2f}      d₅  {df:.2f}",fontsize=9.1,labelpad=4)
    cb=fig.colorbar(im,cax=fig.add_axes([.908,.238,.013,.403]),ticks=[0,5,10,15,20])
    cb.ax.tick_params(labelsize=10)
    cb.ax.set_title("%",size=11)
    save(fig,pdf,"06-layouts")
    fig=page(7,"Accuracy and coverage","The operating point depends on what we measure",
             "Each point pairs pooled segmentation quality with one-hit recall in images containing at least six eligible components.",
             "Within each selector family, solid segments run from native through four to eight gap fills. A cross indicates a random replacement.\n"
             "The grid, random D2 and both learned-control families use the same 72-patch budget. Horizontal axes use balanced-probe mIoU.")
    legend(fig,[("SoftWhere",TEAL),("LookWhere + NMS",RUST),("Uniform grid",BLUE),("Random D2",INK)],gap=.18)
    def xy(s,k):
        return SEEDS[s]["shared"]["percent"][k][0],rec(s)["percent"][k][0]
    xs,ys=zip(*(xy(s,k) for k in KEYS for s in S))
    for i,s in enumerate(S):
        ax=fig.add_axes([.108+i*.464,.232,.364,.365])
        norm(ax,"Seed "+s)
        ax.set_xlim(min(xs)-.23,max(xs)+.22)
        ax.set_ylim(min(ys)-2,max(ys)+2)
        ax.set_xlabel("Pixel mIoU (%)")
        if not i: ax.set_ylabel("Crowded recall (%)",labelpad=7)
        for src,color in [("soft",TEAL),("matched",RUST)]:
            line=[xy(s,src+"_"+suf) for suf in ("native","gap4","gap8")]
            ax.plot(*zip(*line),color=color,lw=1.35)
            for j,pt in enumerate(line):
                ax.scatter(*pt,s=68 if j<2 else 105,color=color,marker=["o","^","D"][j],edgecolor="white",lw=1,zorder=3)
            for j in ("4","8"):
                ax.scatter(*xy(s,src+"_rand"+j),marker="x",s=42,c=color)
        for k,c in [("grid",BLUE),("random_d2",INK)]:
            ax.scatter(*xy(s,k),s=87,marker="s",c=c,edgecolor="white")
        ax.xaxis.set_major_locator(MaxNLocator(5))
    save(fig,pdf,"07-tradeoff")

def latency(pdf):
    fig=page(8,"Synchronized requests","Latency from decoded RGB to a complete host mask",
             "Milliseconds per single-image request, with ranks taking turns. Each cell gives seed 42 / seed 43. Lower is faster.",
             "Each seed includes all 12,288 requests on 1,024 distinct scenes after warmup. The grid precomputes only constant geometry.\n"
             "The first-call column gives the median of four warmup starts. Shared kernels mean that it is not a pure compilation measurement.")
    def latency_pair(k,field):
        return policy_pairs(k,lambda s,k:np.median(SEEDS[s]["timing"][k][field]))
    summary_table(fig,KEYS,["Median","p90","p95","First call"],
                  [lambda k,f=f:latency_pair(k,f) for f in ["p50_ms","p90_ms","p95_ms","first_ms"]],
                  [.353,.546,.741,.943])
    save(fig,pdf,"08-latency")
    fig=page(9,"Paired blocks","Does the hybrid consistently reduce latency?",
             "Each point divides the gap-8 SoftWhere median by the control median for that block. Ratios below 1 favor SoftWhere.",
             "The screen requires a pooled median ratio ≤0.95 and at least 25 of 32 strict wins against each external control in both seeds.\n"
             "Each confidence interval covers the median of block ratios. The pooled ratio is a separate statistic. All block times are unprofiled.")
    block=rows("blocks")
    def med(s,method):
        return np.array([float(r["median_ms"]) for r in block if r["policy"]==method and r["seed"]==s])
    legend(fig,[(f"Chip {i}",c) for i,c in enumerate(CHIPS)],gap=.083,x=.053,y=.723)
    for j,k in enumerate(COMP):
        x=.092+.296*j
        for i,s in enumerate(S):
            y=.485-.286*i
            ax=fig.add_axes([x,y,.243,.16])
            series=med(s,A)/med(s,k)
            ax.axhline(1,c=INK,ls="--",lw=1.1)
            ax.axhline(.95,c=RUST,ls=":",lw=1)
            ax.plot(np.arange(1,33),series,lw=.85,c="#B7C9D4")
            ax.scatter(np.arange(1,33),series,c=CHIPS*8,s=24,zorder=3)
            ax.set_yticks([.95,1,1.1,1.2])
            ax.set_ylim(min(.925,series.min()-.02),max(1.18,series.max()+.02))
            ax.set_xticks([1,8,16,24,32])
            ax.set_xlim(0,33)
            ax.tick_params(labelsize=8.4,pad=4)
            ax.spines["bottom"].set_color(GRID)
            if not j:
                ax.set_ylabel(f"Seed {s}",size=11,weight="bold")
            stat=SEEDS[s]["latency"][A+"-"+k]
            if not i:
                ax.set_title("vs "+name[k],pad=10,loc="left",fontsize=11.3,weight="bold")
            l,h=stat["block_ci"]
            ax.text(0,-.335,f"Pooled {stat['pooled_median_ratio']:.3f}   ·   {stat['wins']}/32 wins   ·   CI [{l:.3f}, {h:.3f}]",
                    transform=ax.transAxes,fontsize=8.85,color=NAVY)
    save(fig,pdf,"09-paired-blocks")
    fig=page(10,"Measurement audit","How stable are the timings within the session?",
             "Each request is normalized by that policy’s median in its own block. The left panels show order effects in the 12-request sequence.",
             "Each position and each ordered pair of distinct policies occurs 85 or 86 times per seed. All stalls remain in the measured sample.\n"
             "Chip medians use eight blocks and 256 recipients per chip. No two chips execute a timed request at once. Order effects are descriptive.")
    cols=[TEAL,RUST,INK,BLUE]
    legend(fig,[(name[k],c) for k,c in zip(F,cols)],x=.058,gap=.178,y=.714)
    order=rows("order")
    for i,s in enumerate(S):
        y=.478-.267*i
        ax=fig.add_axes([.103,y,.436,.17])
        ax2=fig.add_axes([.637,y,.291,.17])
        for j,(k,col) in enumerate(zip(F,cols)):
            vals=[float(r["normalized"]) for r in order if r["seed"]==s and r["policy"]==k and r["factor"]=="position"]
            ax.plot(range(1,13),100*(np.array(vals)-1),c=col,marker=["o","D","s","^"][j],ms=4.5,lw=1.2)
            ax2.plot(range(4),SEEDS[s]["timing"][k]["rank_p50_ms"],marker=["o","D","s","^"][j],ms=5,lw=1.2,c=col)
        ax.axhline(0,ls="--",c=MUTED,lw=1)
        ax.set_xticks(range(1,13))
        ax.set_ylabel("Seed "+s,size=10.5,weight="bold")
        ax2.set_xticks(range(4),[f"Chip {i}" for i in range(4)])
        for x in (ax,ax2):
            x.yaxis.set_major_locator(MaxNLocator(4))
            x.grid(axis="y",lw=.75,color=GRID)
            x.tick_params(labelsize=9.5,pad=4)
        if not i:
            ax.set_title("Median deviation by request position (%)",fontsize=11.5,loc="left",weight="bold",pad=10)
            ax2.set_title("Median latency (ms)",fontsize=11.5,loc="left",weight="bold",pad=10)
    save(fig,pdf,"10-order-chips")

def numerics(pdf):
    def met(s,k,field):
        return G[s]["numerical"]["metrics"][k+"/"+field]
    exact=all(G[s]["numerical"]["metrics"]["audit/endpoints_exact"] for s in S)
    note=("The separate replay reproduces both original endpoints. Different batch sizes can still give different masks." if exact
          else "The diagnostic differs from at least one endpoint. Its batch comparison does not fully explain the original mismatch.")
    fig=page(11,"Numerical agreement","An unequal mask can differ in just a few pixels",
             "Each cell gives seed 42 / seed 43. Timed counts use 1,024 scenes. The two right columns use the 2,019-image follow-up.",
             "Sites and masks count recipients with any change. The pixel rate excludes void labels. Δ mIoU compares batch one with eight per rank.\n"+note)
    def timed(k,f):
        return " / ".join(str(SEEDS[s]["timing"][k][f]) for s in S)
    def delta(k):
        return " / ".join(nice(G[s]["numerical"]["shape"][k]["b1_minus_b8"][0],3) for s in S)
    summary_table(fig,KEYS,["Site changes","Mask changes","Changed pixels (%)","Δ mIoU (points)"],
                  [lambda k:timed(k,"site_changes"),lambda k:timed(k,"mask_changes"),
                   lambda k:policy_pairs(k,lambda s,m:met(s,m,"valid_delta_pct"),3),delta],[.329,.523,.727,.942])
    save(fig,pdf,"11-mask-agreement")
    fig=page(12,"Stage checks","Where do the single-image and batched paths diverge?",
             "For each of 253 focal recipients per seed, switch one stage at a time from eight images per chip to one. The denominator excludes void.",
             "The labels show the largest change across four policies. Adjacent changes can cancel. The prefix step holds sites fixed.\n"+note)
    legend(fig,[(name[k],c) for k,c in zip(F,[TEAL,RUST,INK,BLUE])],gap=.178,x=.05,y=.707)
    stages=["readout","extractor","prefix","selection"]
    for j,s in enumerate(S):
        ax=fig.add_axes([.11+j*.459,.23,.357,.365])
        data=np.array([[met(s,k,stage+"_pct") for k in F] for stage in stages])
        for i,(k,col) in enumerate(zip(F,[TEAL,RUST,INK,BLUE])):
            ax.bar(np.arange(4)+.18*(i-1.5),data[:,i],width=.162,color=col)
        ax.set_xticks(np.arange(4),["Readout","Extractor","Prefix","Selection"])
        ax.set_ylim(0,1.21*max(data.max(),.005))
        ax.yaxis.set_major_locator(MaxNLocator(5))
        norm(ax,"Seed "+s+"   /   changed valid pixels (%)")
        for n,row in enumerate(data):
            ax.text(n,max(row)+max(.005,data.max())*.05,f"{max(row):.3f}%",fontsize=9.6,color=NAVY,ha="center")
    save(fig,pdf,"12-stage-checks")

def performance(pdf):
    fig=page(13,"TPU telemetry","Four-chip replay and batch-one inference have different workloads",
             "The curves show tpu-top samples from the measured windows. Blank gaps mark inactive chips or time outside the assigned block.",
             "Scoring includes both probes and all 12 layouts in parallel batches. Timing deliberately uses one active owner at a time.\n"
             "Time is relative to the first active sample. Sampled memory is distinct from XProf peak allocation. Idle peers are omitted from timing.")
    legend(fig,[(f"Chip {j}",c) for j,c in enumerate(CHIPS)],gap=.094,x=.05,y=.718)
    for j,(s,role) in enumerate([("42","s"),("43","s"),("42","t"),("43","t")]):
        x=.097+.222*j
        data=T[TAGS[role+s]]["series"]
        active=np.array([[bool(v[2] & (1<<r)) for r in range(4)] for v in data])
        t=np.array([v[0] for v in data])
        t-=t[active.any(1)].min()
        tmax=t[active.any(1)].max()
        for i,label in enumerate(["HBM (%)","Duty (%)","TensorCore (%)"]):
            ax=fig.add_axes([x,.523-.166*i,.18,.124])
            samp=np.array([v[3+i] for v in data])
            for r,col in enumerate(CHIPS):
                ax.plot(t,np.where(active[:,r],samp[:,r],np.nan),c=col,lw=.95,alpha=.9)
            ax.set_xlim(0,tmax)
            ax.set_ylim(-.5,max([32,100,15][i],samp[active].max()*1.04))
            ax.grid(axis="y",color=GRID,lw=.6)
            ax.tick_params(axis="both",labelsize=8.7,pad=4)
            ax.xaxis.set_major_locator(MaxNLocator(4))
            ax.yaxis.set_major_locator(MaxNLocator(3))
            if i==0:
                ax.set_title(("Replay" if role=="s" else "Single request")+f"   /   {s}",loc="left",fontsize=10.9,pad=11,weight="bold")
            if i==2:
                ax.set_xlabel("Elapsed seconds",fontsize=9)
            else:
                ax.tick_params(labelbottom=False)
            if j==0: ax.set_ylabel(label,fontsize=10.7,labelpad=9)
    save(fig,pdf,"13-telemetry")
    fig=page(14,"XProf","Hardware counters from the separate five-step captures",
             "The four ranks profile different policy paths at the same time. The panels summarize the 16 original full-run traces.",
             "Each profile follows three warmups. Seed, chip, host contention and path can all affect these counters. Comparisons are descriptive.\n"
             "Peak GiB is allocated memory in the profiled window. Duty cycle is the fraction of captured time classified as active by XProf.")
    legend(fig,y=.708)
    vals={}
    for s in S:
        for k in ("s","t"):
            for r in M[TAGS[k+s]]["profiles"]:
                vals.setdefault(r["method"],{})[s]=r
    keys=list(vals)
    for i,(field,label) in enumerate([("duty_cycle_pct","Duty (%)"),("peak_hbm_gib","Peak HBM (GiB)"),("compute_efficiency_pct","Compute (%)"),("roofline_efficiency_pct","Roofline (%)")]):
        mat=np.array([[vals[k][s]["stats"].get(field,np.nan) for s in S] for k in keys])
        ax=fig.add_axes([.218+.194*i,.204,.148,.403])
        for j,col in enumerate(COLORS):
            for n,x in enumerate(mat[:,j]):
                y=n+(j-.5)*.35
                if np.isfinite(x):
                    ax.barh(y,x,height=.31,color=col,alpha=.9)
                    ax.text(x+.02*np.nanmax(mat),y,f"{x:.2f}",fontsize=8,ha="left",va="center",color=col)
        ax.set_ylim(7.55,-.58)
        ax.set_xlim(0,np.nanmax(mat)*1.33)
        ax.set_title(label,loc="left",pad=15,weight="bold",fontsize=11.3)
        labels=[name[k]+"  ·  "+str(vals[k]["42"]["rank"]) for k in keys]
        ax.set_yticks(range(8),labels if i==0 else [""]*8,fontsize=10.3)
        ax.set_xticks([])
        ax.axhline(3.5,color=GRID,lw=1)
    fig.text(.047,.634,"Policy  ·  chip",weight="bold",size=11.3)
    save(fig,pdf,"14-xprof")

def roofline(pdf):
    fig=page(15,"XProf roofline","How much compute and HBM bandwidth did the profiles use?",
             "Green rows show scoring profiles. Blue rows show timing profiles. Measurements come from separate five-step captures.",
             "The sloped line converts GiB/s to bytes/s. The flat limit is XProf’s reported peak compute rate. These points alone cannot identify a bottleneck.\n"
             "The hybrid fell short of the required quality and speed on ADE20K training calibration. Keep the current defaults and reserve independent data.")
    series = [(role, r["rank"], r["method"], r["stats"]) for role in ("s","t")
              for r in M[TAGS[role+"42"]]["profiles"]]
    ax=fig.add_axes([.10,.235,.29,.398])
    point=series[0][3]
    x=np.geomspace(2,2048,1000)
    y=np.minimum(point["peak_gflops"],point["peak_hbm_bw_gibs"]*2**30/1e9*x)
    ax.loglog(x,y/1000,c=INK,lw=1.7)
    for s in S:
        for role,clr in zip(("s","t"),COLORS):
            for tr in M[TAGS[role+s]]["profiles"]:
                p=tr["stats"]
                ax.scatter(p["operational_intensity"],p["measured_gflops"]/1000,s=63,alpha=.75,
                           color=clr,marker="o" if role=="s" else "D",edgecolor="white",linewidth=.65)
    ax.annotate("16 overlapping profiles",xy=(23,2.4),xytext=(39,6.8),fontsize=10.4,
                arrowprops=dict(arrowstyle="->",color=INK,lw=1),color=INK)
    ax.set_xlim(2,2048)
    ax.set_ylim(0.88,point["peak_gflops"]*.00185)
    ax.set_xlabel("Operational intensity (FLOP/byte)",fontsize=10.4)
    ax.set_ylabel("Achieved TFLOP/s",labelpad=7)
    for axis_ in [ax.xaxis,ax.yaxis]:
        axis_.set_major_formatter(FuncFormatter(lambda v,pos:f"{v:g}"))
    norm(ax,"Device ceiling and all 16 profiles")
    ax.grid(which="major",axis="x",lw=.65,color=GRID)
    ax.tick_params(which="minor",length=0)
    fig.text(.456,.675,"XProf program totals    /    seed 42 and seed 43",size=12.2,weight="bold")
    for pos,l,align in [(.456,"Path  ·  chip","left"),(.782,"TFLOP/s","right"),(.948,"HBM (GiB/s)","right")]:
        fig.text(pos,.617,l,ha=align,fontsize=10.9,color=MUTED,weight="bold")
    for i,(role,rank,key,_) in enumerate(series):
        y=.565-i*.048
        c=TEAL if role=="s" else BLUE
        if i==4:
            fig.add_artist(Line2D([.454,.948],[y+.037,y+.037],color=GRID,lw=.8))
        fig.text(.456,y,name[key]+"  ·  "+str(rank),color=c,size=10.3,weight="bold" if key==A else "normal")
        for field,divisor,pos in [("measured_gflops",1000,.782),("hbm_bw_gibs",1,.948)]:
            pair=[M[TAGS[role+s]]["profiles"][rank] for s in S]
            assert all(row["method"]==key for row in pair)
            value=" / ".join(f"{row['stats'][field]/divisor:.2f}" for row in pair)
            fig.text(pos,y,value,color=c,ha="right",size=10.2,fontfamily="DejaVu Sans Mono")
    save(fig,pdf,"15-roofline")


if __name__=="__main__":
    with PdfPages(ROOT/"softwhere-pr45.pdf",metadata=dict(Title="SoftWhere · Protected anchors at 72 patches",
                 Subject="ADE20K training calibration and batch-one latency",Author="SoftWhere")) as out:
        for section in (summary,contrasts,geometry,latency,numerics,performance,roofline):
            section(out)
        if out.get_pagecount()!=15:
            raise ValueError("Incomplete figure report")
    print("Verified 15 rendered pages")
