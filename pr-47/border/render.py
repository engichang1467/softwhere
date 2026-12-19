"""PR 47 · recreate the report from the anonymous files alongside this script."""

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
SP=read("spatial")
G=read("independent")
M=read("measurements")
T=read("telemetry")
SEEDS=Q["seeds"]
S=("42","43")
TAGS={v["alias"]:k for k,v in M.items()}
METHODS=M[TAGS["score42"]]["config"]["methods"]
KEYS=["soft_native","soft_gap8","soft_cap8","matched_native","matched_gap8","matched_cap8","grid","random_d2"]
NAMES=["SoftWhere native","SoftWhere gap-8","SoftWhere capped","LookWhere + NMS",
       "LookWhere gap-8","LookWhere capped","Grid","Random D2"]
assert METHODS == KEYS
name=dict(zip(KEYS,NAMES))
A="soft_cap8"
COMP=["matched_native","matched_gap8","matched_cap8","grid"]
F=["soft_gap8","soft_cap8","matched_gap8","matched_cap8"]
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
    fig.text(.047, .928, "SOFTWHERE    /    PR 47     •     " + topic.upper(),
             color=TEAL, weight="bold", size=10.5)
    fig.text(.953, .928, f"ADE20K   /   K = 72   /   D = 2       {num:02}   /   16",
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

PAIR=[("42","same"),("42","rotate"),("43","same"),("43","rotate")]
SHORT=["42 A","42 B","43 A","43 B"]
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
def contrast_pair(source,key):
    return series(lambda a:a["score"][source]["delta_pp"][key])


def mval(s,k,probe="shared",role="score"):
    return SEEDS[s][role][probe]["percent"][k][0]
def delta(s,m,probe="shared",mode="score"):
    return SEEDS[s][mode][probe]["delta_pp"][m]
def recall(s,scope="crowded",hit="any_hit",role="score"):
    return SEEDS[s][role]["components"][scope][hit]
def avg(s,k):
    return SEEDS[s]["score"]["geometry"]["all"][k]
def geom(s,key="soft"):
    return SEEDS[s]["score"]["geometry"]["replacements"][key]
def cum(s,m,r):
    return avg(s,m)["cumulative_pct"][r]
def point(row):
    return f"{row[0]:.2f}"
def explain(fig,lines):
    for x,y,t,c in lines:
        fig.text(x,y,t,color=c,size=10.6,va="center")


X=read("feasibility")
def crowd(s,k="soft"):
    return SP[s][k]["components"]["crowded"]["all"]
def metric(s,k):
    return recall(s)["percent"][k][0]
def timing(s,r,k):
    return SEEDS[s][r]["timing"][k]
def latency(s,r,k):
    return SEEDS[s][r]["latency"][A+"-"+k]
def joint(metricname,ref):
    scope,endpoint=metricname.split()
    return [recall(s,scope,endpoint)["delta_pp"][A+"-"+ref] for s in S]


def overview(pdf):
    f=page(1,"Decision  /  frozen selectors","The border cap improves mIoU but fails to recover lost hits",
           "We retained 64 anchors and refilled eight slots. The cap limits outer-ring additions to the number removed from each image.",
           "Both heads use the same 2,019 ADE20K calibration images. We kept the serving default unchanged. The required coverage and grid margins failed.\nThe recovery count is a post hoc intersection of three layouts. The paired estimates and live latency tests follow on pages 2–16.")
    # Three measurements use different units. Keep labels on the actual values.
    for i,(label,code,desc) in enumerate([
        ("Mask mIoU","miou","Balanced sparse probe   /   B8"),
        ("Crowded one-hit recall","hits","8,489 small components   /   B8"),
        ("Lost hits restored","lost","Native hits missed by gap-8")]):
        x=.047+i*.309
        f.text(x,.691,label,size=14,weight="bold")
        f.text(x,.644,desc,size=10.5,color=MUTED)
        f.add_artist(Line2D([x,x+.281],[.61,.61],color=GRID,lw=1))
        for j,s in enumerate(S):
            col=COLORS[j]
            c=crowd(s)
            y=.565-j*.199
            f.text(x,y,"SEED "+s,size=9.8,weight="bold",color=col)
            if code=="lost":
                note=f'{c["cap_gained"]} new hits and {c["cap_lost"]} losses vs gap-8'
                value=f'{c["restored"]} of {c["lost_from_native"]}'
            else:
                v=mval if i==0 else metric
                a,b=v(s,"soft_gap8"),v(s,A)
                value=f"{a:.2f} → {b:.2f}%"
                note=f"{fmt(b-a)} pp vs gap-8"
            f.text(x,y-.077,value,size=18.5,weight="bold",color=NAVY)
            f.text(x,y-.131,note,size=10.5,color=MUTED)
    f.text(.047,.167,"The grid ranks below capped SoftWhere for seed 42 and above it for seed 43. Neither seed clears the grid superiority threshold.",
           size=11,color=TEAL,weight="bold")
    save(f,pdf,"01-decision")


def comparisons(pdf):
    f=page(2,"Pooled pixel mIoU","The gain over gap-8 is small and also appears in LookWhere",
           "Balanced sparse readout at eight images per chip. The interaction subtracts the matched LookWhere gain from the SoftWhere gain.",
           "Whiskers give nominal 95% intervals from 20,000 paired scene bootstraps. No multiplicity adjustment. Dotted marks denote decision margins.\nThe registered gap-8 comparison required retention within 0.50 pp. Superiority over each external control required a lower bound above +0.50 pp.")
    refs=["soft_native","random_d2","soft_gap8","matched_native","matched_gap8","matched_cap8","grid"]
    labels=[name[r] for r in refs]+["Interaction"]
    pairs=[contrast_pair("shared",A+"-"+r) for r in refs]+[contrast_pair("shared","interaction")]
    intervals(f,labels,pairs,"Capped SoftWhere minus comparator  /  pp",digits=3,
              threshold=[0,0,-.50,.5,.5,.5,.5,float("nan")])
    save(f,pdf,"02-miou")

    f=page(3,"Component recall","The dropped tail costs more hits than the cap adds",
           "One hit means at least one selected patch touches a component. Two hits require distinct patches. The native reference uses all 72 original sites.",
           "Rows show paired change from each reference. Primary one-hit lower bounds must reach −0.50 pp vs native and exceed zero vs gap-8 in both groups.\nEligible images have at least three components of 3–25 cells. Crowded images have at least six. Two-hit outcomes are descriptive.")
    labs=[]
    estimates=[]
    for hit in ("any_hit","two_hits"):
        for scope in ("eligible","crowded"):
            for other in ("native","gap8"):
                labs.append(scope.title()+"  /  "+("1" if hit=="any_hit" else "2")+"  /  "+("native" if other=="native" else "gap-8"))
                estimates.append(joint(scope+" "+hit,"soft_"+other))
    intervals(f,labs,estimates,"Capped SoftWhere change  /  pp",digits=3,
              threshold=[-.50,0,-.50,0]+[float("nan")]*4)
    save(f,pdf,"03-coverage")


def layout(pdf):
    f=page(4,"Eight slots per image","The cap moves selections just inside the crop boundary",
           "Each map counts the fraction of 2,019 images selecting a cell in the eight slots. The 64 fixed anchors are excluded.",
           "Each cell measures selection frequency on the transformed 37 × 37 crop. All six maps share a square-root color scale to expose infrequent sites.\nThe cap is a ceiling. It can change later greedy choices, including sites away from the edge.")
    cols=["Removed native sites","Unrestricted gap-8","Capped gap-8"]
    arms=["removed","gap8","cap8"]
    heat={(s,k):100*np.asarray(SP[s]["soft"]["heat"][k])/2019 for s in S for k in arms}
    hi=max(a.max() for a in heat.values())
    cmap=mpl.colors.LinearSegmentedColormap.from_list("frequency",["#f2f7fa","#91d4c9","#008379","#00455c","#10233e"])
    for i,s in enumerate(S):
        y=.468-.291*i
        f.text(.106,y+.119,"Seed "+s,ha="right",size=12,weight="bold",color=COLORS[i])
        for j,k in enumerate(arms):
            x=.145+j*.231
            ax=f.add_axes([x,y,.143,.257])
            im=ax.imshow(heat[s,k],cmap=cmap,norm=mpl.colors.PowerNorm(.5,vmin=0,vmax=hi),interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.spines["bottom"].set_visible(False)
            if not i: ax.set_title(cols[j],size=11.1,weight="bold",pad=10)
    cax=f.add_axes([.818,.221,.014,.449])
    cb=f.colorbar(im,cax=cax)
    cb.outline.set_visible(False)
    ticks=np.array([0,.2,.5,.75,1.])**2*hi
    cb.set_ticks(ticks,labels=[f"{x:.1f}%" for x in ticks])
    cb.ax.tick_params(labelsize=10,pad=7)
    cb.set_label("Image frequency",fontsize=10.7,labelpad=5)
    save(f,pdf,"04-cell-frequency")

    f=page(5,"Spatial redistribution","Two thirds of the newly admitted sites land in ring one",
           "Depth zero is the outermost ring. Each new site is present under the cap and absent from unrestricted gap-8. Removed sites reverse that test.",
           "The left panel pools counts within each seed. A change in one greedy choice can redirect later picks. Added and removed sites have no one-to-one pairing.\nThe right panel includes all 72 patches, including anchors. The cap reduces outer-edge occupancy more than occupancy across the first two rings.")
    legend(f,x=.216,y=.704)
    ax=f.add_axes([.094,.237,.386,.395])
    groups=[(0,1),(1,2),(2,3),(3,6),(6,19)]
    for j,s in enumerate(S):
        g=geom(s)
        for side,direction in (("admitted",1),("displaced",-1)):
            counts=[direction*sum(g[side+"_rings"][u:v]) for u,v in groups]
            xx=np.arange(len(groups))+(j-.5)*.37
            ax.bar(xx,counts,.34,color=COLORS[j],alpha=1 if direction==1 else .55,zorder=3)
        pct1=100*g["admitted_rings"][1]/g["changed_sites"]
        ax.text(1+(j-.5)*.66,g["admitted_rings"][1]+170,f"{pct1:.1f}%",ha="center",fontsize=9,weight="bold",color=COLORS[j])
    norm(ax,"Sites added (+) or removed (−)")
    ax.axhline(0,color=NAVY,lw=.8)
    ax.set_ylim(-2800,2750)
    ax.set_xticks(range(5),["0","1","2","3–5","6–18"])
    ax.set_xlabel("Ring depth in patch cells",labelpad=7,size=10.4)
    ax=f.add_axes([.566,.237,.378,.395])
    for j,s in enumerate(S):
        for sty,m,shape in [("--","soft_gap8","o"),("-","soft_cap8","D")]:
            ax.plot(range(3),[cum(s,m,i) for i in range(3)],c=COLORS[j],ls=sty,marker=shape,
                    markersize=6,lw=1.7,mec="white",mew=.8)
    norm(ax,"Cumulative share of 72 sites (%)")
    ax.set_xlim(-.12,2.12)
    ax.set_ylim(28,40)
    ax.set_xticks(range(3),["0","0–1","0–2"])
    ax.set_xlabel("Rings included",labelpad=7,size=10.4)
    f.text(.645,.704,"•  Dashed   gap-8      ◆  Solid   capped",size=10.6,color=MUTED,va="center")
    save(f,pdf,"05-rings")


def components(pdf):
    f=page(6,"Crowded images  /  post hoc","Both caps gain hits, but only LookWhere restores any",
           "We tracked each small component through the native, unrestricted and capped layouts. The same 810 images contribute to each column.",
           "Lost counts are gross losses. An unrelated new hit can offset a loss in overall recall. Only hits on exactly the previously missed component count as restored.\nMatched LookWhere has the same geometry in both seeds. Its two columns are a consistency check. Segmentation probes can still vary by seed.")
    cc=[crowd(s,k) for k in ["soft","matched"] for s in S]
    labels=[("Hits from the 64 anchors","anchors"),("Extra hits from the native eight","native_added"),
            ("Extra hits from unrestricted gap-8","gap8_added"),("Extra hits from the capped eight","cap8_added"),
            ("Native hits lost under gap-8","lost_from_native"),("Of those, restored by the cap","restored"),
            ("Other gains from the cap","new_gain"),("Gap-8 hits lost under the cap","cap_lost"),
            ("Total hits after capping","cap8")]
    frame(f,["SoftWhere 42","SoftWhere 43","LookWhere 42","LookWhere 43"],
          [(t,[f"{record[k]:,}" for record in cc]) for t,k in labels],[.49,.64,.79,.941],
          title="One-hit counts out of 8,489",highlight=(5,8),body=11.3)
    save(f,pdf,"06-restoration")

    f=page(7,"Geometric feasibility  /  post hoc","Most missed components still had a legal site on the final pick",
           "We tracked legal cells for every lost native hit through all eight capped choices. Right columns show misses still reachable on pick eight.",
           "For SoftWhere, 4 and 2 missed crowded components ever tied the winning distance in seeds 42 and 43. Only the audit uses the component labels.\nSites can compete. Individual feasibility does not imply that one layout can hit them all. Changing an early choice may change later rankings.")
    labs=["Blocked from start","Closed before pick 8","Restored","Still legal and missed"]
    keys=["unavailable","closed_early","restored","open_last"]
    colors=[INK,ORANGE,VIOLET,TEAL]
    legend(f,list(zip(labs,colors)),x=.063,y=.708,gap=.222)
    data=[X[s][k][scope] for k in ("soft","matched") for scope in ("crowded","eligible") for s in S]
    # Both matched seeds have identical geometries. Use a single row per scope.
    assert data[4]==data[5] and data[6]==data[7]
    indices=[0,1,2,3,4,6]
    labels=["Crowded   /   SW 42","Crowded   /   SW 43","Eligible   /   SW 42","Eligible   /   SW 43",
            "Crowded   /   LW","Eligible   /   LW"]
    ax=f.add_axes([.215,.212,.369,.411])
    f.text(.67,.648,"All losses",size=10.5,weight="bold",ha="center")
    f.text(.852,.648,"Cap changed layout",size=10.5,weight="bold",ha="center")
    for j,i in enumerate(indices):
        row=data[i]
        count=row["all_losses"]
        start=0
        for k,c in zip(keys,colors):
            val=100*row["steps"][k]/count
            if val:
                ax.barh(j,val,left=start,height=.61,color=c,edgecolor="white",linewidth=.6)
            if val>=7:
                ax.text(start+val/2,j,str(row["steps"][k]),ha="center",va="center",color="white",size=10.5,weight="bold")
            start+=val
        for x,k,n in ((123,"open_last",count),(173,"open_last_binding",row["binding_losses"])):
            opened=row["steps"][k]
            ax.text(x,j,f"{opened:>3}/{n} ({100*opened/n:.1f}%)",ha="center",
                    family="DejaVu Sans Mono",va="center",size=10.3,color=TEAL,weight="bold")
    ax.set_xlim(0,100)
    ax.set_ylim(len(indices)-.55,-.45)
    ax.set_yticks(range(len(indices)),labels,size=10.6)
    ax.set_xticks([0,25,50,75,100],["0","25","50","75","100%"])
    ax.set_axisbelow(True)
    ax.grid(axis="x",color=GRID,lw=.7)
    ax.tick_params(axis="both",labelsize=10.4,pad=7)
    save(f,pdf,"07-feasibility")


def absolutes(pdf):
    f=page(8,"Frozen controls","A regular grid and the learned layouts favor different metrics",
           "Columns show seed 42 / seed 43. Each layout uses 72 sites at the same spatial resolution and the same balanced sparse readout.",
           "Mean distances to neighbors 1 and 5 average over all 1,369 crop cells, in grid units. Small-component recall counts at least one selected patch.\nSW uses four maps. LookWhere is matched for D2 suppression. The grid uses 8 × 9 sites. Identical layouts can give different mIoU with different readouts.")
    lines=[]
    for m in KEYS:
        values=[[mval(s,m) for s in S],[recall(s,"eligible")["percent"][m][0] for s in S],
                [metric(s,m) for s in S],[avg(s,m)["nearest"] for s in S],[avg(s,m)["fifth"] for s in S]]
        lines.append((name[m],[f"{x:.2f} / {y:.2f}" for x,y in values]))
    frame(f,["mIoU (%)","Eligible (%)","Crowded (%)","Nearest","Fifth"],lines,
          [.368,.517,.669,.808,.942],title="B8   /   policy",highlight=(2,5,6),body=10.7)
    save(f,pdf,"08-controls")

    f=page(9,"Shape sensitivity","Batch-one evaluation needs its own mask reference",
           "Balanced probe at both shapes, plus the separate dense-trained probe at B8. The last columns count images with any change between B8 and B1.",
           "The live comparator uses an independently scored B1 reference for each seed. We compare ordered sites and mask digests including void positions.\nDifferences between shapes preclude a claim of exact cross-shape inference. Only the balanced B8 result is primary.")
    lines=[]
    for m in KEYS:
        vals0=[]
        for probe,shape in [("shared","score"),("shared","single"),("dense","score")]:
            vals0.append(" / ".join(f"{mval(s,m,probe,shape):.3f}" for s in S))
        for k in ("layouts","masks"):
            vals0.append(" / ".join(f"{SEEDS[s]['shape'][m][k]:,}" for s in S))
        lines.append((name[m],vals0))
    frame(f,["B8 mIoU (%)","B1 mIoU (%)","Dense B8 (%)","Layouts","Masks"],lines,
          [.367,.53,.694,.803,.944],title="Policy   /   42 then 43",highlight=(2,5,6),body=10.2)
    save(f,pdf,"09-shapes")


def timing_graphics(pdf):
    f=page(10,"Inference latency","End-to-end latency for all eight live policies",
           "Median / p95 in milliseconds per image. A uses the original chip assignments. B rotates every block to the next chip.",
           "Each session includes 1,024 scenes per policy after warmup. Measurement runs from decoded host RGB through a synchronized host mask.\nOrder was A then B in seed 42 and B then A in seed 43. Every stall stays in the data. One chip served each block.")
    lines=[]
    for k in KEYS:
        a=pair(lambda d:d["timing"][k])
        lines.append((name[k],[f'{v["p50_ms"]:.2f} / {v["p95_ms"]:.2f}' for v in a]))
    frame(f,["Seed "+label for label in SHORT],lines,[.427,.597,.766,.947],title="Policy",body=10.95,
          highlight=[KEYS.index(x) for x in (A,"grid")])
    save(f,pdf,"10-latency")

    f=page(11,"Paired latency","How often does capped SoftWhere finish first?",
           "Each mark compares block medians. The bar spans a nominal paired 95% block interval. A ratio below one favors SoftWhere.",
           "The label beside each interval gives the median paired ratio and strict block wins out of 32. The vertical rule marks equal latency.\nChip and session change together. The same 1,024 scenes supply all four timing windows, so do not pool the windows as independent data.")
    rows0=[]
    for method in COMP:
        rows0.append(pair(lambda d:d["latency"][A+"-"+method]))
    xx=np.array([z["block_ci"] for v in rows0 for z in v])
    lo=min(.97,float(xx.min())-.03)
    hi=max(1.02,float(xx.max())+.03)
    for p,(method,values) in enumerate(zip([name[k] for k in COMP],rows0)):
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
    save(f,pdf,"11-paired")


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
           "Scoring uses four chips. Timed requests use one chip at a time. Display rows are not mapped to process ranks. Short peaks can be missed.\nHBM shows sampled allocation. XProf samples separate steps. The public telemetry contains all eight full jobs and four preflights.")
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
            ax.set_ylim(-.03*ticks[-1],ticks[-1]*1.03)
            ax.set_yticks(ticks,[str(v) for v in ticks] if j==0 else [""]*3)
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
           "All four ranks profile concurrently after scoring or timing. Methods rotate across ranks. This diagnostic covers different work than timed requests.\nThe dashed envelope uses XProf hardware limits for a single chip. Observed efficiency is relative to the limiting resource at that intensity.")
    methods=F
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
    for x,tx in zip([.487,.765,.865,.944],["Method","Duty","Peak GiB","Eff."]):
        f.text(x,.642,tx,size=11.2,weight="bold",ha="left" if x<.6 else "right")
    for i,(m,c) in enumerate(zip(methods,CHIPS)):
        y=.578-.073*i
        f.text(.487,y,name[m],size=10.7,weight="bold",color=c)
        for x,tx in zip([.765,.865,.944],[f'{med(m,"duty_cycle_pct"):.1f}%',f'{med(m,"peak_hbm_gib"):.2f}',
                                         f'{med(m,"roofline_efficiency_pct"):.1f}%']):
            f.text(x,y,tx,size=10.8,ha="right",fontfamily="DejaVu Sans Mono")
    summary=sum(v["stats"]["bound_by"]=="HBM" for v in ref)
    f.text(.487,.269,f"XProf labeled {summary} of 32 traces HBM-bound.",size=11.4,color=MUTED)
    f.text(.487,.224,f'Peak over all B1 traces  {max(p["stats"]["peak_hbm_gib"] for p in ref):.2f} GiB.',size=10.7,color=MUTED)
    save(f,pdf,"14-roofline")


def audit(pdf):
    f=page(15,"Timing stability","Latency across matched blocks and rotated assignments",
           "Each point is the median of 32 consecutive requests for one policy in a block. Both runs use the same scenes at each horizontal position.",
           "The horizontal axis identifies the original block, regardless of assignment. B advances the block to the next physical chip. Sessions share scenes.\nLines organize block pairs. They do not describe a continuous time series. The tables and published CSVs retain stalls and raw tail summaries.")
    blocks=rows("blocks")
    legend(f,[("Capped SW",TEAL),("Capped LW",BLUE),("Grid",ORANGE)],x=.515,y=.723,gap=.144)
    subset=[A,"matched_cap8","grid"]
    ri=[float(b["p50"]) for b in blocks if b["policy"] in subset]
    pad=max(1,.18*np.ptp(ri))
    for j,(s,r) in enumerate(PAIR):
        ax=f.add_axes([.107+.448*(j%2),.482-.271*(j//2),.387,.165])
        for k,c,style in zip(subset,CHIPS,["o","D","s"]):
            v={int(b["block"])+1:float(b["p50"]) for b in blocks
               if b["seed"]==s and b["session"]==r and b["policy"]==k}
            assert len(v)==32
            x=sorted(v)
            ax.plot(x,[v[a] for a in x],c=c,lw=1.05,marker=style,markersize=3.7,
                    markeredgewidth=.4,markeredgecolor="white")
        ax.set_xlim(.55,32.45)
        ax.set_xticks([1,8,16,24,32])
        ax.set_ylim(min(ri)-pad,max(ri)+pad)
        ax.set_title("Seed "+SHORT[j],weight="bold",fontsize=11.5,pad=7,loc="left")
        ax.tick_params(axis="both",labelsize=9.5,pad=5)
        ax.grid(axis="y",color=GRID,lw=.7)
        ax.yaxis.set_major_locator(MaxNLocator(4))
        if not (j%2): ax.set_ylabel("Latency (ms)",fontsize=10.3)
    save(f,pdf,"15-blocks")

    f=page(16,"Acceptance audit","The registered decision keeps the existing selector",
           "Every required comparison must pass for both seeds. Counts below show how many checks passed in each group.",
           "Test whether ranking the legal sites by both selector score and distance improves coverage. Use label-free inputs and keep confirmation data sealed.\nTested commit "+Q["commit"][:12]+"   /   4 × TPU v6e   /   32,768 timed requests   /   48 separate XProf traces including preflight.")
    sets=[
        ("mIoU vs native and random",["improves_native","improves_random"],"Lower bound > 0 pp"),
        ("mIoU vs gap-8",["retains_gap"],"Lower bound ≥ −0.50 pp"),
        ("mIoU vs external controls",["quality_"+k for k in COMP],"Lower bound > +0.50 pp"),
        ("One hit vs native",[g+"_native" for g in ("eligible","crowded")],"Lower bound ≥ −0.50 pp"),
        ("One hit vs gap-8",[g+"_recovery" for g in ("eligible","crowded")],"Lower bound > 0 pp"),
        ("Live inference   /   A",["same_"+k for k in COMP],"p50 ≤ 0.95× and ≥ 25 wins"),
        ("Live inference   /   B",["rotate_"+k for k in COMP],"p50 ≤ 0.95× and ≥ 25 wins"),
        ("Single-image repeatability",["b1_exact"],"No differences"),
        ("Joint requirements",["all_pass"],"Every check passes")]
    result=[]
    for label,flags,criterion in sets:
        values=[]
        for s in S:
            flags0=SEEDS[s]["checks"]
            count=sum(flags0[k] for k in flags)
            values.append(f"{count} of {len(flags)}" if len(flags)>1 else "Pass" if count else "Fail")
        result.append((label,[criterion,*values]))
    for s in S:
        assert set(SEEDS[s]["checks"])=={k for _,flags,_ in sets for k in flags}
    assert not Q["both_seeds_pass"]
    frame(f,["Required threshold","Seed 42","Seed 43"],result,[.647,.795,.94],
          title="Capped SoftWhere",highlight=(8,),body=11.2)
    save(f,pdf,"16-decision-audit")


def write_report():
    from io import BytesIO
    import pymupdf
    from reportlab.pdfgen.canvas import Canvas
    from reportlab.lib.colors import HexColor

    report=BytesIO()
    with PdfPages(report,metadata={"Title":"SoftWhere | Does a border cap recover crowded hits?",
                                  "Author":"SoftWhere research","Subject":"PR 47 · Two-seed calibration and inference"}) as pdf:
        overview(pdf)
        comparisons(pdf)
        layout(pdf)
        components(pdf)
        absolutes(pdf)
        timing_graphics(pdf)
        performance(pdf)
        audit(pdf)
    toc=["Decision","mIoU","Component recall","Cell frequency","Ring depth","Lost and recovered hits",
         "Feasibility","Controls","Batch shape","Live latency","Block ratios","Replay throughput",
         "HBM and duty","XProf roofline","Timing stability","Acceptance audit"]
    with pymupdf.open(stream=report.getvalue(),filetype="pdf") as doc:
        assert len(toc)==len(doc)==16
        doc.set_toc([[1,title,i+1] for i,title in enumerate(toc)])
        # Accessible text links in the PDF footer, outside the evidence panels.
        w,h=doc[0].rect.width,doc[0].rect.height
        stream=BytesIO()
        footer=Canvas(stream,pagesize=(w,h))
        footer.setFont("Helvetica-Bold",8.3)
        footer.setFillColor(HexColor(TEAL))
        footer.drawRightString(w*.952,8.5,"OPEN PR 47    /    RESULTS AND PROFILES")
        footer.showPage()
        footer.save()
        with pymupdf.open(stream=stream.getvalue(),filetype="pdf") as nav:
            for p in doc:
                p.show_pdf_page(p.rect,nav,0)
                p.insert_link({"kind":pymupdf.LINK_URI,"from":pymupdf.Rect(w*.77,h-20,w*.955,h-5),
                               "uri":"https://github.com/engichang1467/softwhere/pull/47"})
        output=ROOT/"softwhere-pr47.pdf"
        output.write_bytes(doc.tobytes(garbage=4,deflate=True))
    print("Saved",len(toc),"figures and",output.name)


if __name__=="__main__":
    write_report()
