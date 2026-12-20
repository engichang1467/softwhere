"""Rebuild the PR50 report from its aggregate files using the locked analysis environment."""
import json
from io import BytesIO
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from matplotlib.patches import FancyBboxPatch
import numpy as np

ROOT = Path(__file__).resolve().parent


def read(key):
    return json.loads((ROOT / (key+".json")).read_bytes())


S = ("42","43")
Q = {s:read("coverage-"+s) for s in S}
T = read("timing")
J = T["sessions"]
O = T["order"]
M = read("measurements")
G = read("telemetry")
P = read("latency")
W = read("witness-audit")["checks"]
R = read("order")
TAGS = ["a42","b42","b43","a43"]
A, B, C, D = "soft_rank8","grid","cached_sites","cached_plan"
ARMS = [A,C,D,B]
LABELS = ["Live SoftWhere","Sites supplied","Sites + plan supplied","Uniform grid"]
NAMES = ["01-decision","02-hit-accounting","03-prefixes","04-recovery","05-uncertainty","06-controls","07-last-slot","08-latency","09-where-time-goes","10-paired-speed","11-order","12-stages","13-telemetry","14-xprof","15-previous","16-next-test"]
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
    fig.text(.047, .928, "SOFTWHERE    /    PR 50     •     " + topic.upper(),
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

INKS=[RUST, BLUE, VIOLET, TEAL]


def finish(fig, pdf, i):
    save(fig,pdf,NAMES[i-1])


def cr(s, scope="crowded", method="soft", restricted=False):
    a=Q[s][method]
    return (a["native_only"] if restricted else a)[scope]


def heading(fig,x,y,title):
    fig.text(x,y,title,size=12.3,weight="bold",va="center")


def line(fig,x0,x1,y):
    fig.add_artist(Line2D([x0,x1],[y,y],color=GRID,lw=1))


def methods():
    yield "SoftWhere   /   42", "42","soft"
    yield "SoftWhere   /   43", "43","soft"
    yield "LookWhere + NMS", "42","matched"


def coverage(pdf):
    fig = page(1, "Decision", "Most lost hits are recoverable. The score rule finds few.",
        "Frozen ADE20K calibration   /   2,019 images   /   2,010 scenes   /   Two SoftWhere heads   /   TPU v6e, physical batch one",
        "The geometric test uses labels after inference. The speed test uses decoded RGB through the synchronized 518 × 518 mask.\nKeep the current defaults. Neither the official validation split nor the independent COCO-Stuff sample entered this study.")
    for x,title in [(.05,"01     Can the lost components be recovered?"),(.533,"02     Can selection alone deliver a 5% lead?")]:
        heading(fig,x,.686,title)
    for x,num,caption,detail,col in [
        (.05,"94.9–96.6%","of lost hits are geometrically recoverable",
         "Computed with the native-only objective.\nThe score-aware rule recovers 8.2% and 5.9%.",TEAL),
        (.533,"0 of 4","sessions meet the speed target",
         "Supplying both sites and interpolation plans\ngets within 0.4% of grid in every session.",RUST)]:
        fig.text(x,.532,num,weight="bold",size=35,color=col)
        fig.text(x,.469,caption,weight="bold",size=13)
        fig.text(x,.36,detail,size=12.3,color=MUTED,linespacing=1.63)
    line(fig,.05,.95,.295)
    fig.text(.05,.228,"What to test next",size=11.6,weight="bold",color=BLUE)
    fig.text(.225,.226,"Time the existing 64 anchors at their true sequence length against matched controls.",size=12.0,weight="bold")
    fig.text(.225,.177,"Check the shared extractor and readout before spending more trials on the ranking rule.",size=11.4,color=MUTED)
    finish(fig,pdf,1)

    fig=page(2,"Restoration and substitution","New hits account for most of the apparent recovery",
        "Crowded subset   /   810 images   /   8,489 components   /   Changes relative to the original 72 sites",
        "A restoration returns to a component the original selector hit. A new hit reaches a different component. The two categories are disjoint.\nThe matched LookWhere control is identical across seeds. Reported totals count components, so images with more targets carry more weight.")
    for i,(label,s,m) in enumerate(methods()):
        data=cr(s,method=m)
        end=data["rank8"][-1]
        lost=data["lost_on_removal"]
        rest=end["restored"]
        new=end["new"]
        ax=fig.add_axes([.085+i*.302,.276,.249,.355])
        norm(ax,label)
        base=[0,-lost,-lost+rest,0]
        values=[-lost,rest,new,end["hits"]-data["native"]]
        ax.axhline(0,lw=1.1,color=MUTED)
        for j,v in enumerate(values):
            col=[RUST,TEAL,BLUE,NAVY][j]
            ax.bar(j,v,.69,bottom=base[j],color=col,zorder=2)
            if j<3:
                ax.plot([j+.344,j+.656],[base[j]+v]*2,lw=1,color=MUTED,ls="--")
            y=base[j]+v
            ax.text(j,y+(12 if v>0 else -14),fmt(v,0),ha="center",va="bottom" if v>0 else "top",
                    weight="bold",color=col,fontsize=11.3)
        ax.set_xticks(range(4),["Lost","Back","New","Net"])
        ax.set_ylim(-415,100)
        ax.set_yticks([-300,-200,-100,0])
        ax.set_xlim(-.68,3.6)
        fig.text(.086+i*.302,.185,f'Native  {data["native"]:,}      Final  {end["hits"]:,}',fontsize=11.6,weight="bold",color=INK)
    finish(fig,pdf,2)

    fig=page(3,"Joint completions","Every committed replacement reduces the best possible finish",
        "Number of crowded components reached after locking 0 to 8 score-aware choices and optimizing all remaining slots together",
        "The unrestricted maximum credits any component. The restoration maximum counts only components initially reached by the native 72.\nBoth maxima are computed with labels. The 64 anchors stay fixed, and all 72 original patch IDs are excluded from the eight replacements.")
    for i,(name,color) in enumerate([("Best total",TEAL),("Best original hits",VIOLET),("Actual total",BLUE),("Actual original hits",RUST)]):
        x=.05+.217*i
        fig.text(x,.703,"●",color=color,va="center",size=13)
        fig.text(x+.017,.703,name,size=10.9,va="center")
    for i,s in enumerate(S):
        a,b=cr(s),cr(s,restricted=True)
        ax=fig.add_axes([.094+.456*i,.23,.376,.384])
        norm(ax,"SoftWhere   /   "+s)
        for points,k,col,style in [(a,"max_hits",TEAL,"-"),(b,"max_hits",VIOLET,"--"),(a,"hits",BLUE,"-"),(b,"hits",RUST,":")]:
            ax.plot(range(9),[p[k] for p in points["rank8"]],c=col,lw=2.45,ls=style,marker="o",ms=4.5)
        ax.set_ylim(4550,7950)
        ax.set_yticks([4800,5400,6000,6600,7200,7800])
        ax.set_xticks(range(9))
        ax.set_xlabel("Score-aware choices already fixed",labelpad=8,size=10.5)
        ax.set_xlim(-.2,8.2)
    finish(fig,pdf,3)

    fig=page(4,"Exploratory native-only check","The last choice still has room to restore original hits",
        "Only components hit before removing the eight sites count here. Lines show the maximum restorable hits as commitments accumulate.",
        "The dotted lines show what each insertion rule actually recovers. Native sites cannot be reinserted in this calculation.\nThis objective was added after seeing the unrestricted counts. It has no role in the registered feasibility decision.")
    legend(fig,[("Score-aware",TEAL),("Capped geometry",RUST)],y=.704,gap=.215)
    fig.text(.558,.704,"Solid   /   best remaining completion       Dotted   /   realized so far",va="center",size=10.3,color=MUTED)
    for i,s in enumerate(S):
        obj=cr(s,restricted=True)
        ax=fig.add_axes([.094+.456*i,.232,.375,.385])
        norm(ax,f'Seed {s}    /    {obj["lost_on_removal"]} original hits lost')
        for name,col in [("cap8",RUST),("rank8",TEAL)]:
            stats=obj[name]
            ax.plot(range(9),[v["max_hits"]-obj["anchors"] for v in stats],c=col,lw=2.1,marker="o",ms=5)
            ax.plot(range(9),[v["restored"] for v in stats],c=col,lw=2.1,ls=":",marker="s",ms=4)
        ax.set_xticks(range(9))
        ax.set_xlabel("Replacement choices already fixed",labelpad=8,size=10.5)
        ax.set_ylim(-16,350)
        ax.set_xlim(-.25,8.28)
        ax.set_yticks([0,75,150,225,300])
    finish(fig,pdf,4)

    fig=page(5,"Whole-scene uncertainty","The score-aware rule still falls below native recall",
        "Changes in crowded recall, percentage points relative to the original 72 sites. Intervals resample all 2,010 scenes together.",
        "The registered joint test requires a nominal 95% lower bound of at least −0.50 pp in each seed. It passes for the label-assisted ceiling.\nThe 97.5% intervals account for the two primary seeds. Other rows are exploratory. Each interval uses 20,000 paired scene resamples.")
    lines=[]
    for label,kind in [("Best total","joint"),("Best original hits","native"),("Score-aware","rank8"),("Capped geometry","cap8"),("64 anchors","anchors")]:
        for s in S:
            a,b=cr(s),cr(s,restricted=True)
            if kind in ("joint","native"):
                vals=(b if kind=="native" else a)["rank8"][0]["ceiling_pp"]
            else:
                vals=a["rank8" if kind=="anchors" else kind][0 if kind=="anchors" else -1]["actual_pp"]
            lines.append((label+"   /   "+s,[fmt(vals[0]),f"[{fmt(vals[1])}, {fmt(vals[2])}]",
                                            f"[{fmt(vals[3])}, {fmt(vals[4])}]"]))
    frame(fig,["Change (pp)","95% interval","97.5% interval"],lines,[.459,.70,.945],
          title="Compared with native",highlight=[0,1],top=.707,bottom=.162,body=11)
    finish(fig,pdf,5)

    fig=page(6,"Matched control","Matched LookWhere reaches more components in both groups",
        "Absolute counts using the same 37 × 37 grid, two-cell separation and cap on newly chosen border cells",
        "Crowded images contain at least six eligible components. The broader group contains at least three and includes the crowded subset.\nLookWhere + NMS uses one map, so its first 64 sites are fixed. SoftWhere keeps the first 16 from each of four maps.")
    for j,(pop,name) in enumerate([("crowded","Crowded     /    810 images     /    8,489 components"),("eligible","Broader group     /    1,356 images     /    10,615 components")]):
        heading(fig,.05,.712-j*.286,name)
        lines=[]
        for label,s,m in methods():
            a=cr(s,pop,m)
            b=cr(s,pop,m,True)
            lines.append((label,[f"{v:,}" for v in [a["native"],a["anchors"],a["cap8"][-1]["hits"],a["rank8"][-1]["hits"],
                                                       b["rank8"][0]["max_hits"],a["rank8"][0]["max_hits"]]]))
        frame(fig,["Native","Anchors","Cap","Score","Best original","Best total"],lines,[.343,.45,.552,.652,.812,.944],
              title="Selector",top=.644-j*.286,bottom=.455-j*.286,highlight=[2],fs=10.7)
    finish(fig,pdf,6)

    fig=page(7,"Reconciling PR 49","The exact matching rule left almost no choice at slot eight",
        "Using seven capped choices, compare the best eighth selection with the completed capped rule on the same 810 crowded images.",
        "PR 49 held squared distance to the nearest selected site and border depth fixed. PR 50 keeps D2, the border allowance and ID exclusions.\nNew and restored hits can substitute for one another. The 728 and 723 are potential net gains under a label-assisted decision.")
    heading(fig,.05,.703,"Maximum extra hits above the capped result")
    lines=[]
    for i,s in enumerate(S):
        a=cr(s)["cap8"]
        b=cr(s,restricted=True)["cap8"]
        lines.append(("SoftWhere   /   "+s,[str((2,5)[i]),str(a[7]["max_hits"]-a[8]["hits"]),str((1,0)[i]),
                                         str(b[7]["max_hits"]-b[8]["hits"])]))
    frame(fig,["Exact · total","Legal · total","Exact · originals","Legal · originals"],lines,[.4,.568,.763,.943],
          title="Final slot",top=.62,bottom=.438,fs=10.8)
    for j,(title,desc) in enumerate([("Exact match","Alternative sites existed in only 173 and 165\ncrowded images for the two heads."),
                                    ("Any legal site","Only the final site is free. This change also\nrelaxes the fixed distance and border depth.")]):
        x=.05+.46*j
        fig.text(x,.343,title,size=13,color=(BLUE,TEAL)[j],weight="bold")
        fig.text(x,.214,desc,size=12.1,linespacing=1.55)
    finish(fig,pdf,7)

def speed(pdf):
    fig=page(8,"Physical batch one","Even a free layout and plan only bring SoftWhere to grid speed",
        "Each marker is a pooled median in milliseconds. Horizontal lines reach the 95th percentile. Lower is faster.",
        "1,024 scenes per session, 32 blocks of 32. A and B move the same blocks across chips. The first request uses decoded RGB.\nSupplied sites and plans omit live work. Every path recomputes the prefix, features, projection and 518 × 518 output mask.")
    for i,(name,col) in enumerate(zip(LABELS,INKS)):
        x=[.05,.255,.455,.712][i]
        fig.text(x,.7,"●",color=col,va="center",size=13)
        fig.text(x+.017,.7,name,va="center",size=10.7)
    for i,s in enumerate(J):
        ax=fig.add_axes([.052+.231*i,.234,.198,.366])
        ax.set_title("Seed "+O[i][:2]+"   /   "+O[i][-1],loc="left",weight="bold",size=12.3,pad=12)
        x=s["comparisons"][A]["target_p50_ms"]
        ax.axvline(x,color=MUTED,ls=(0,(2,3)),lw=1.2)
        for j,m in enumerate(ARMS):
            r=s["summary"][m]
            p,q=r["p50_ms"],r["p95_ms"]
            c=INKS[j]
            ax.plot([p,q],[3-j]*2,lw=2.4,alpha=.62,color=c)
            ax.scatter([p],[3-j],color=c,edgecolor="white",lw=1,s=85,zorder=3)
            ax.scatter([q],[3-j],color=c,marker="|",s=70)
            ax.text(p+.1,3.22-j,f"{p:.2f}",size=10.1,weight="bold",color=c)
        ax.set_ylim(-.6,3.75)
        ax.set_xlim(26,42)
        ax.set_xticks([27,31,35,39])
        ax.tick_params(axis="x",pad=6,labelsize=10)
        ax.set_yticks([])
        fig.text(.052+.231*i,.165,f"Dashed target  {x:.2f} ms",size=10.7,color=MUTED)
    finish(fig,pdf,8)
    fig=page(9,"Paired changes","Providing the sites removes about three milliseconds",
        "Median of 32 paired differences between within-block medians. Horizontal bars show nominal 95% block bootstrap intervals.",
        "The complete static path skips geometry construction, masking and some dispatch. Grid reuses one plan across images.\nEach chip stores 284 image-specific entries, 22.41 MiB in total. All paths run with the cache resident. Setup takes 396–410 ms per chip on average.")
    defs=[(A,C,"Live minus supplied sites"),(C,D,"Sites minus sites + plan"),(D,B,"Sites + plan minus grid")]
    for k,(a,b,name) in enumerate(defs):
        ax=fig.add_axes([.093+.305*k,.257,.229,.373])
        item=[s["deltas"][a+"_minus_"+b] for s in J]
        for i,row in enumerate(item):
            interval(ax,3-i,[row["median_ms"],*row["ci_ms"]],INKS[k],label=False)
            sign=fmt(row["median_ms"],3)
            ax.annotate(sign,(row["median_ms"],3-i),xytext=(0,11),ha="center",size=10.7,
                        weight="bold",color=INKS[k],textcoords="offset points")
        ax.set_xlim([(2.7,3.4),(.8,1.45),(-.32,.32)][k])
        ax.set_ylim(-.42,3.68)
        ax.set_yticks(range(4),O[::-1])
        ax.set_title(name,loc="left",size=11.5,pad=12,weight="bold")
        ax.tick_params(axis="both",pad=6,labelsize=10)
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.set_axisbelow(True)
        ax.grid(axis="x",lw=.6,color=GRID)
        if k==2:
            ax.axvline(0,ls="--",lw=1.1,color=MUTED)
        ax.set_xlabel("Paired change (ms)",size=10.4,labelpad=8)
    finish(fig,pdf,9)
    fig=page(10,"Speed decision","No path clears both speed criteria in a single session",
        "Each session must reach a pooled median ratio ≤ 0.95 and at least 25 strict wins in 32 paired blocks against grid.",
        "The interval describes the median of paired block ratios. The gate uses the pooled median ratio shown separately.\nShift is the smallest uniform reduction in candidate time needed to pass both gates with grid unchanged. It is a sensitivity calculation.")
    lines=[]
    for j,m in enumerate(ARMS[:3]):
        for label,s in zip(O,J):
            v=s["comparisons"][m]
            ratios=v["block_ci"]
            lines.append((LABELS[j]+"   /   "+label,[f'{v["pooled_median_ratio"]:.4f}',
                 f'{v["median_block_ratio"]:.4f}   [{ratios[0]:.4f}, {ratios[1]:.4f}]',
                 f'{v["wins"]} / 32',f'{v["joint_required_ms"]:.3f} ms']))
    frame(fig,["Pooled","Block ratio   [95% interval]","Wins","Shift"],lines,[.421,.699,.81,.939],
          title="Path and session",top=.719,bottom=.161,body=10.6,fs=11.0)
    finish(fig,pdf,10)
    fig=page(11,"Order sensitivity","Removing block starts leaves the speed decision unchanged",
        "Exploratory checks use the same calls as the primary test. All 16,384 ordinary requests, including stalls, remain in the decision.",
        "Follow-on calls sometimes repeat the previous policy. The comparison is confounded with odd versus even recipient position.\nB shifts every intact block by one physical chip and one time slot. A wraparound moves block 31 to slot 0. Session drift remains possible.")
    heading(fig,.05,.705,"Repeat versus switch at the next recipient")
    fig.text(.05,.647,"First call only. Change in relative time after adjusting for each block and policy. 512 repeated and 480 switched per session.",size=11.0,color=MUTED)
    lines=[]
    for name in O:
        d=R[name]
        full=d["boundary"]["all"]["pct"]
        alt=d["excluding_first"]
        lines.append((name,[fmt(full[0],2)+"%",f"[{fmt(full[1],2)}, {fmt(full[2],2)}]%",
                     f'{alt[A]["pooled_ratio"]:.4f}',f'{alt[D]["pooled_ratio"]:.4f}',f'{alt[D]["wins"]} / 32']))
    frame(fig,["Repeat effect","95% interval","Live ratio*","Plan ratio*","Plan wins*"],lines,
          [.315,.503,.649,.799,.941],title="Session",top=.552,bottom=.287,fs=11.2)
    fig.text(.05,.204,"* After omitting the first recipient in each block. Ratios compare the remaining pooled medians with grid.",size=11.2,color=MUTED)
    finish(fig,pdf,11)
    fig=page(12,"Separate stage timings","Extraction and preparation dominate the measured stages",
        "Median stage times in milliseconds. Points mark the median of four session medians. Whiskers span their range.",
        "Extra barriers change the workload. Median ratios to ordinary calls span 1.040–1.080× for live SoftWhere and 1.049–1.102× for grid.\nThe diagnostic repeats the first four recipients per block, 1,024 calls total. Timed stages overlap differently without barriers. Do not add medians.")
    names=["RGB preparation","Upload input","Prefix and scores","Download scores","NMS","Rank replacements","Upload sites","Extract features","Project and interpolate","Resize and argmax","Return mask"]
    keys=M["a42"]["config"]["fence_stages"]
    ax=fig.add_axes([.259,.219,.566,.453])
    for m,c,off in ((A,RUST,.135),(B,TEAL,-.135)):
        for i,key in enumerate(keys):
            values=[s["metrics"]["stage_"+m+"/"+key+"_ms"] for s in J]
            if max(values)==0:
                continue
            y=10-i+off
            center=np.median(values)
            ax.plot([min(values),max(values)],[y,y],color=c,lw=1.65,zorder=3)
            ax.scatter(center,y,color=c,s=50,edgecolor="white",lw=.7,zorder=4)
    for i in [0,2,4,6,8,10]:
        ax.axhspan(i-.49,i+.49,facecolor="#F4F8FA",zorder=-2)
    ax.set_yticks(range(11),names[::-1])
    ax.set_xticks(range(0,13,2))
    ax.set_xlim(-.18,12.3)
    ax.set_ylim(-.52,10.52)
    ax.tick_params(axis="both",labelsize=10.5,pad=6)
    ax.grid(axis="x",lw=.55,color=GRID)
    legend(fig,[("Live SoftWhere",RUST),("Uniform grid",TEAL)],x=.257,y=.717,gap=.184)
    for j,m in enumerate([A,B]):
        x=.878+j*.066
        fig.text(x,.695,["Live","Grid"][j],ha="right",size=10.4,color=(RUST,TEAL)[j],weight="bold")
        for i,key in enumerate(keys):
            value=np.median([s["metrics"]["stage_"+m+"/"+key+"_ms"] for s in J])
            y=.219+.453*(10-i+.52)/11.04
            fig.text(x,y,f"{value:.2f}" if value else "–",ha="right",va="center",size=10.2,
                     fontfamily="DejaVu Sans Mono",color=(RUST,TEAL)[j])
    finish(fig,pdf,12)

def profiles(pdf):
    fig=page(13,"Four-chip observer","The serialized timing run leaves most HBM available",
        "Display rows sampled every 0.52 s. Shading spans the ordinary block window. Left and right include setup and profiling.",
        "All four devices stay provisioned. Only one rank owns each ordinary timing block. Display order does not certify rank identity.\nPeak sampled HBM is 4.1%. The traces show memory occupancy, not memory bandwidth. Sampling can miss short spikes.")
    for n,c in enumerate(CHIPS):
        x=.05+n*.142
        fig.text(x,.715,"●",size=12,color=c,va="center")
        fig.text(x+.016,.715,"Display "+str(n),size=10.1,va="center")
    fig.text(.707,.715,"Horizontal axis  /  session seconds",va="center",size=10.5,color=MUTED)
    for i,tag in enumerate(TAGS):
        t=G[tag]["telemetry"]
        series=t["series"]
        x=np.array([r[0] for r in series])
        use=np.array([r[1]>=0 for r in series])
        for j,(idx,name,limit) in enumerate([(3,"HBM in use (%)",4.8),(4,"Duty cycle (%)",50)]):
            ax=fig.add_axes([.128+i*.213,.456-j*.252,.187,.177])
            if not j:
                ax.set_title(O[i],size=11.5,loc="left",weight="bold",pad=6)
            ax.axvspan(x[use].min(),x[use].max(),color=PALE,zorder=0)
            for k,c in enumerate(CHIPS):
                ax.plot(x,[r[idx][k] for r in series],color=c,alpha=.84 if not j else .57,lw=.86)
            ax.set_xlim(0,265)
            ax.set_xticks([0,60,120,180,240])
            if not j:
                ax.set_xticklabels([])
            ax.set_ylim(-limit*.027,limit)
            ax.set_yticks([0,2,4] if j==0 else [0,20,40])
            if i==0:
                ax.set_ylabel(name,size=10.4,labelpad=8)
            else:
                ax.set_yticklabels([])
            ax.tick_params(axis="both",labelsize=9,pad=4)
            ax.grid(axis="y",color=GRID,lw=.55)
    finish(fig,pdf,13)

    fig=page(14,"XProf   /   simultaneous captures","The profiles show low activity and ample memory headroom",
        "Each method runs once on every rank over the four full sessions. Each window contains three warmups and five labeled steps.",
        "Peak HBM spans 1.280–1.292 GiB on a 31.24 GiB device. HBM bounds the modeled roofline at about 23 FLOP/byte, well below the ridge.\nThe captures run concurrently after ordinary timing. Roofline efficiency and duty cycle are different metrics. These windows cannot establish latency.")
    stats=[("duty_cycle_pct","Device duty (%)",(17.8,23.4)),("hbm_bw_gibs","HBM bandwidth (GiB/s)",(86,113)),
           ("roofline_efficiency_pct","Roofline efficiency (%)",(5.55,7.45))]
    for i,(field,title,limits) in enumerate(stats):
        ax=fig.add_axes([.245+.235*i,.25,.209,.377])
        ax.set_title(title,size=11.2,weight="bold",loc="left",pad=16)
        ax.set_axisbelow(True)
        ax.grid(axis="x",color=GRID,lw=.7)
        for j,(name,col) in enumerate(zip(ARMS,INKS)):
            vals=np.array([next(p for p in M[t]["profiles"] if p["method"]==name)["stats"][field] for t in TAGS])
            ax.plot([vals.min(),vals.max()],[3-j]*2,color=col,alpha=.3,lw=1.7)
            ax.scatter(vals,3-j+np.linspace(-.1,.1,4),s=28,alpha=.88,color=col,edgecolor="white",lw=.5)
            ax.text(np.median(vals),3.26-j,f"{np.median(vals):.2f}",size=10.7,weight="bold",color=col,ha="center")
        ax.set_ylim(-.48,3.67)
        ax.set_yticks(range(4),LABELS[::-1] if i==0 else [])
        ax.tick_params(labelsize=10,pad=5)
        ax.set_xlim(limits)
        ax.xaxis.set_major_locator(MaxNLocator(4))
    fig.text(.245,.169,"Each dot represents one captured profile. Numbers above the dots are medians across sessions.",color=MUTED,size=10.6)
    finish(fig,pdf,14)


def closeout(pdf):
    fig=page(15,"Historical check","The live gap to grid persists in a smaller comparison",
        "Pooled medians in ms. PR 49 timed 12 methods per recipient. PR 50 timed four, including two optimistic diagnostics.",
        "These are separate workloads. Differences between runs cannot establish a code speedup. Each comparison uses its own grid timing.\nThe PR 49 check includes 49,152 ordinary calls and 48 accepted XPlanes. Four traces from a failed teardown stay excluded.")
    lines=[]
    for j,(study,groups) in enumerate([("PR 49",["a42","r42","r43","a43"]),("PR 50",TAGS)]):
        for i,tag in enumerate(groups):
            if not j:
                row=P["timing"]["sessions"][tag]
                stat=row["percentiles"]
                info=row["comparisons"]["soft_rank8-grid"]
            else:
                stat=J[i]["summary"]
                info=J[i]["comparisons"][A]
            lines.append((study+"   /   "+O[i],[f'{stat[A]["p50_ms"]:.3f}', f'{stat[B]["p50_ms"]:.3f}',
                         f'{info["pooled_median_ratio"]:.4f}',f'{info["wins"]} / 32',f'{info["joint_required_ms"]:.3f}']))
    frame(fig,["Live","Grid","Ratio","Wins","Shift needed (ms)"],lines,[.346,.469,.608,.735,.944],
          title="Study and assignment",top=.688,bottom=.163,fs=11,body=11.5)
    finish(fig,pdf,15)

    fig=page(16,"Decision and next experiment","Measure the physical cost of 64 sites before training more heads",
        "Proposed follow-up   /   No new workloads launched   /   Existing weights and independent evaluation data remain unchanged",
        "Study runtime  2ce84bb82b82     •     0 optimization steps     •     20 checked XPlanes including preflight     •     20,000 paired draws per test\nThe calibration data have been reused. Any eventual superiority claim needs a new decision rule and independent confirmation.")
    cards=[
        ("01","Keep the current defaults","The live selector misses 107 and 112 crowded hits relative to native. Even free geometry\nleaves a further 1.36–1.54 ms gap to the speed threshold.",RUST),
        ("02","Change the actual extractor shape","Use the 64 anchors from the original 72-site ordering. Compare live K72, matched\nLookWhere K64 and optimized 8 × 8 and 8 × 9 grids on the same decoded inputs.",BLUE),
        ("03","Separate engineering from promotion","Measure synchronized end-to-end time, extraction and dense mask cost. Advance only\nwith credible speed headroom, then test quality against matched and larger budgets.",TEAL)]
    for i,(n,title,body,color) in enumerate(cards):
        y=.69-.187*i
        fig.text(.053,y-.036,n,size=21.6,weight="bold",color=color)
        fig.text(.137,y,title,size=13.3,weight="bold")
        fig.text(.137,y-.102,body,size=11.8,color=MUTED,linespacing=1.48)
        if i<2:line(fig,.136,.95,y-.141)
    finish(fig,pdf,16)


def write_report():
    import pymupdf
    from reportlab.pdfgen.canvas import Canvas
    from reportlab.lib.colors import HexColor

    report=BytesIO()
    with PdfPages(report,metadata={"Title":"SoftWhere | What limits eight-site replacement?",
                                  "Author":"SoftWhere research","Subject":"PR 50 · Coverage feasibility and physical batch-one cost"}) as pdf:
        coverage(pdf)
        speed(pdf)
        profiles(pdf)
        closeout(pdf)
    toc=["Decision","Restorations and new hits","Joint completions","Original-hit recovery",
         "Paired scene intervals","Matched control","Last-slot reconciliation","Inference latency",
         "Paired changes","Speed decisions","Order sensitivity","Fenced stages","HBM and duty",
         "XProf profiles","Earlier sessions","Next test"]
    with pymupdf.open(stream=report.getvalue(),filetype="pdf") as doc:
        assert len(toc)==len(doc)==16
        doc.set_toc([[1,title,i+1] for i,title in enumerate(toc)])
        # Accessible text links in the PDF footer, outside the evidence panels.
        w,h=doc[0].rect.width,doc[0].rect.height
        stream=BytesIO()
        footer=Canvas(stream,pagesize=(w,h))
        footer.setFont("Helvetica-Bold",8.3)
        footer.setFillColor(HexColor(TEAL))
        footer.drawRightString(w*.952,8.5,"OPEN PR 50    /    RESULTS AND PROFILES")
        footer.showPage()
        footer.save()
        with pymupdf.open(stream=stream.getvalue(),filetype="pdf") as nav:
            for p in doc:
                p.show_pdf_page(p.rect,nav,0)
                p.insert_link({"kind":pymupdf.LINK_URI,"from":pymupdf.Rect(w*.77,h-20,w*.955,h-5),
                               "uri":"https://github.com/engichang1467/softwhere/pull/50"})
        output=ROOT/"softwhere-pr50.pdf"
        output.write_bytes(doc.tobytes(garbage=4,deflate=True))
    print("Saved",len(toc),"figures and",output.name)


if __name__=="__main__":
    write_report()
