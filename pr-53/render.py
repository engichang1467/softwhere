"""Reproduce the thirteen public research figures from aggregate tables."""

import json
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
import numpy as np

from check import P, ORDER, K, SEEDS, PATHS, PROBES, read, index, audit

NAMES = ["01-decision","02-quality","03-coverage","04-controls","05-latency","06-comparisons","07-latency-check","08-replay","09-eligibility","10-loss","11-bursts","12-profile","13-batch-audit"]
if len(sys.argv) != 2:
    raise SystemExit("Supply one new output directory")
D = Path(sys.argv[1]).resolve()
if P == D:
    raise ValueError("Preserve the original media")
D.mkdir(exist_ok=False, parents=True)
leaders, mechanism = audit()
study = json.loads((P/"study.json").read_text())
Q = index("quality", "seed method metric", 192)
QC = index("quality-contrasts", "seed candidate reference metric", 888)
L = index("latency", "seed session method", 64)
C = index("timing-contrasts", "seed session candidate reference", 296)
V = index("effects", "seed method metric", 14*29)
A = index("decisions", "seed method", 14)
B = index("burst", "seed method", 32)
X = index("profiles", "seed method", 32)
G = index("gates", "method", 5)
INK, MUTED, HAIR, WHITE = "#102C40", "#435E71", "#D9E3E9", "#FFFFFF"
TEAL, RUST, BLUE, MAUVE = "#027264", "#AE4722", "#215EAC", "#80508A"
LIGHT, STRIPE = "#F0F5F8", "#F7FAFB"
FAMILY = [("soft", "SoftWhere", TEAL, "o"), ("matched", "LookWhere D2", BLUE, "s"),
          ("grid", "Fixed grid", RUST, "^")]
COLOR = {m: (MAUVE if m=="skip64" else next(c for f,_,c,_ in FAMILY if m.startswith(f))) for m in PATHS}
SNAME = {"42": "Seed 42", "43": "Seed 43"}
SC = {"42": BLUE, "43": TEAL}
TITLE = {"soft":"SoftWhere", "matched":"LookWhere D2", "grid":"Grid"}
mpl.rcParams.update({"font.family":"DejaVu Sans", "pdf.fonttype":42, "font.size":10,
                     "axes.edgecolor":HAIR, "text.color":INK, "xtick.color":MUTED,
                     "ytick.color":MUTED, "axes.labelcolor":MUTED, "axes.titlelocation":"left",
                     "xtick.major.size":0,"ytick.major.size":0, "axes.unicode_minus":True})
pdf = PdfPages(D/"physical-budget-replay.pdf", metadata={"Title":"Physical budgets and NMS replay",
               "Author":"SoftWhere", "CreationDate":None, "ModDate":None})


def val(record, key="estimate"):
    return float(record[key]) if record.get(key) else np.nan


def label(m):
    if m=="skip64":
        return "Anchored 64"
    i = next(i for i,c in enumerate(m) if c.isdigit())
    return TITLE[m[:i]]+" "+m[i:]


def put(x,y,msg,size=11,*,c=INK,bold=False,align="left",font=None):
    return fig.text(x,y,msg,ha=align,va="center",fontsize=size,color=c,weight="bold" if bold else "normal",
                    fontfamily=font or "DejaVu Sans")


def box(x,y,w,h,color):
    fig.add_artist(Rectangle((x,y),w,h,linewidth=0,transform=fig.transFigure,facecolor=color,zorder=-2))


def page(i,section,title,subtitle):
    global fig, current
    current = i
    fig = plt.figure(figsize=(14,8.6), dpi=110, facecolor=WHITE)
    box(.038,.925,.008,.039,TEAL)
    put(.058,.943,"SOFTWHERE    /    PR #53     ·     "+section.upper(),10,c=TEAL,bold=True)
    put(.964,.943,f"{i:02d}   /   {len(NAMES)}",10,c=MUTED,bold=True,align="right")
    put(.038,.876,title,22,bold=True)
    put(.038,.821,subtitle,12,c=MUTED)
    box(.038,.786,.926,.0018,HAIR)


def finish(note):
    box(.038,.099,.926,.0018,HAIR)
    put(.038,.068,note,10,c=MUTED)
    put(.038,.030,"ADE20K training calibration   /   2,019 images   ·   2,010 scenes   ·   frozen heads   ·   four TPU v6e chips",9.2,c=MUTED)
    measured = study["batch_audit"] if current==13 else study
    put(.964,.030,"Measurement  "+measured["commit"][:10],9.2,c=MUTED,align="right")
    fig.canvas.draw()
    for a in fig.texts:
        if a.get_visible() and a.get_text() and a.get_figure() is fig:
            rect=a.get_window_extent(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted())
            assert -.001<=rect.x0<=rect.x1<=1.001 and -.001<=rect.y0<=rect.y1<=1.001,(current,a.get_text(),rect)
    fig.savefig(D/(NAMES[current-1]+".png"),dpi=175,facecolor=WHITE)
    pdf.savefig(fig)
    plt.close(fig)
    print("Rendered",NAMES[current-1],flush=True)


def panel(bounds,title,*,grid="y"):
    ax = fig.add_axes(bounds)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    if grid:
        ax.grid(True, axis=grid, color=HAIR, linewidth=.8)
    ax.set_title(title,fontsize=12,weight="bold",pad=9)
    ax.tick_params(labelsize=9.6,pad=6)
    if grid=="x":
        ax.xaxis.set_major_locator(MaxNLocator(6))
    else:
        ax.yaxis.set_major_locator(MaxNLocator(5))
    return ax


def width_axis(ax):
    ax.set_xlim(12,76)
    ax.set_xticks(K)
    ax.tick_params(axis="x", labelsize=9.3)


def key(x,y,items,step=.21):
    for i,(word,col,style) in enumerate(items):
        at=x+i*step
        fig.add_artist(Line2D([at],[y],color=col,marker=style,markersize=7,transform=fig.transFigure))
        put(at+.012,y,word,10,c=col,bold=True)


def method_key():
    key(.075,.751,[(name,c,marker) for _,name,c,marker in FAMILY]+[("Anchored K64",MAUVE,"D")],.188)
    put(.956,.751,"Horizontal axis  ·  physical K",9.5,c=MUTED,align="right")


def seed_key():
    key(.079,.751,[("Seed 42",BLUE,"o"),("Seed 43",TEAL,"s")],.14)


def family_curves(ax,fn):
    width_axis(ax)
    for kind,name,color,marker in FAMILY:
        y=[fn(kind+str(k)) for k in K]
        ax.plot(K,y,color=color,lw=2.15,marker=marker,ms=5.5,zorder=3)
    ax.scatter([64],[fn("skip64")],marker="D",s=46,c=MAUVE,edgecolors=WHITE,linewidth=.8,zorder=5)
    ax.margins(y=.13)


def whisker(ax,y,r,color,fields=("lower","estimate","upper"),mul=1,marker="o"):
    lo,v,hi = [mul*val(r,key) for key in fields]
    if not np.isfinite(v):
        return
    ax.plot([lo,hi],[y,y],color=color,lw=1.8,solid_capstyle="round",zorder=3)
    ax.scatter([v],[y],s=34,c=color,marker=marker,edgecolors=WHITE,lw=.65,zorder=5)


def headline():
    eng = [C[t[:2],t[2],"soft16",b] for t in ORDER for b in ("grid72","matched72")]
    rate = [V[s,"soft72","confirmed_pct"] for s in SEEDS]
    total = sum(r["screen"]=="True" for r in eng)
    short = [k for k in leaders if k<72]
    p = all(mechanism.values())
    title = ("A shorter physical sequence clears both requirements" if short else
             "No smaller width clears the joint accuracy and speed test")
    page(1,"Decision",title,"A frozen inference test and a separate intervention on one earlier selection. Each seed must pass independently.")
    cards = [
        (f"{total}/8","K16 speed wins","Two K72 controls across four sessions"),
        (f"{len(short)}/4","Smaller widths passing","Speed, dense mIoU and crowded coverage"),
        ("Pass" if p else "Below target","K72 replay signal","95% lower bound above 1% in both seeds")]
    for j,(n,sub,note) in enumerate(cards):
        x=.038+.313*j
        box(x,.566,.298,.187,LIGHT)
        put(x+.016,.707,sub,11.5,bold=True)
        put(x+.016,.646,n,22,c=TEAL if j!=2 or p else RUST,bold=True)
        put(x+.016,.596,note,9.2,c=MUTED)
    ax=panel([.115,.214,.355,.262],"K16 request time  /  K72 control",grid="x")
    ax.axvline(.95,color=TEAL,ls="--",lw=1.3)
    for i,t in enumerate(ORDER):
        for delta,ref,color,sym in ((.12,"grid72",RUST,"^"),(-.12,"matched72",BLUE,"s")):
            v=val(C[t[:2],t[2],"soft16",ref],"pooled_median_ratio")
            ax.scatter([v],[3-i+delta],c=color,marker=sym,s=42,zorder=4)
    ax.set_yticks(range(4),ORDER[::-1])
    ax.set_ylim(-.55,3.55)
    ax.margins(x=.13)
    key(.117,.139,[("Grid 72",RUST,"^"),("LookWhere D2 72",BLUE,"s")],.14)
    ax=panel([.616,.214,.328,.262],"Confirmed K72 reversals  /  all attempts (%)",grid="x")
    ax.axvline(1,color=TEAL,ls="--",lw=1.3)
    for i,r in enumerate(rate):
        whisker(ax,1-i,r,SC[SEEDS[i]])
    ax.set_yticks([0,1],["Seed 43","Seed 42"])
    ax.set_ylim(-.48,1.48)
    ax.set_xlim(left=0,right=max(1.15,1.15*max(val(r,"upper") for r in rate)))
    put(.616,.139,"Points and paired 95% scene intervals",10,c=MUTED)
    finish("Left dashed line marks 0.95× latency. Each speed win also requires 25/32 faster blocks. Right dashed line marks the 1% pilot threshold.")


def quality():
    page(2,"Quality","Grid leads dense mIoU and LookWhere D2 leads crowded recall",
         "All 16 paths share the same frozen readout within a seed. Anchored K64 retains the suppression history from K72.")
    method_key()
    for i,s in enumerate(SEEDS):
        for j,(metric,sub) in enumerate((("miou","Dense mIoU (%)"),("crowded","Crowded recall (%)"))):
            ax=panel([.09+i*.47,.447-j*.306,.384,.220],f"{SNAME[s]}   ·   {sub}")
            family_curves(ax,lambda m: val(Q[s,m,metric]))
            all_y = [val(Q[z,m,metric]) for z in SEEDS for m in PATHS]
            ax.set_ylim(np.floor(min(all_y)/5)*5-1,np.ceil(max(all_y)/5)*5+1)
            if j==0:
                ax.tick_params(axis="x",labelbottom=False)
    finish("Dense mIoU pools 150-class pixel counts. Crowded recall measures at least one selected site on each of 8,489 components in 810 images.")


def coverage():
    page(3,"Crowded recall","Even at K64, lost component hits outnumber new hits",
         "Each contrast uses the same native SoftWhere K72 reference. A single component can count at most once per layout.")
    seed_key()
    put(.955,.751,"Anchored 64 retains 16 picks per map from the K72 history.",9.8,c=MUTED,align="right")
    names=PATHS[:4]+["skip64"]
    ax=panel([.14,.183,.35,.475],"Recall change against native K72 (pp)",grid="x")
    bx=panel([.607,.183,.335,.475],"Components gained or lost",grid="x")
    for sub in [ax,bx]:
        sub.set_yticks(range(5),[label(m) for m in names[::-1]])
        sub.set_ylim(-.5,4.5)
        sub.axvline(0,lw=1,color=MUTED)
    bx.set_yticklabels(["Anchor","K64","K48","K32","K16"])
    ax.axvline(-.5,color=RUST,lw=1.3,ls="--")
    for i,m in enumerate(names):
        for j,s in enumerate(SEEDS):
            y=4-i+(.13 if j==0 else -.13)
            r=QC[s,m,"soft72","crowded"]
            if m!="skip64":
                ax.plot([val(r,"lower_adjusted"),val(r,"upper_adjusted")],[y,y],
                        color=SC[s],alpha=.28,lw=6,zorder=2)
            whisker(ax,y,r,SC[s],marker="os"[j])
            for count,alpha in (("gained",1.),("lost",.53)):
                bx.barh(y,val(r,count)*(1 if count=="gained" else -1),height=.205,color=SC[s],alpha=alpha)
    put(.14,.136,"Thin 95% interval     ·     Wide 99.375% band",9.6,c=MUTED)
    put(.607,.136,"Negative shows losses. Positive shows gains.",9.6,c=MUTED)
    finish("Dashed line marks the −0.50 pp floor on the 95% lower bound. The wider intervals cover the eight fresh contrasts across both seeds.")


def controls():
    page(4,"Matched controls","No width reaches the required mIoU lead on both seeds",
         "SoftWhere minus its control in percentage points. The dashed requirement is a +0.50 pp lead on each seed.")
    seed_key()
    put(.955,.751,"20,000 whole-scene bootstrap draws   /   nominal 95% intervals",9.8,c=MUTED,align="right")
    for i,(family,title) in enumerate([("grid","Fixed grid"),("matched","LookWhere D2")]):
        for j,(fixed,target) in enumerate([(False,"same K"),(True,"K72")]):
            ax=panel([.092+.469*i,.463-.316*j,.38,.216],title+"   ·   "+target,grid="x")
            ax.axvline(0,color=MUTED,lw=.8)
            ax.axvline(.5,color=RUST,lw=1.5,ls="--")
            for pos,k in enumerate(K):
                for z,s in enumerate(SEEDS):
                    r=QC[s,"soft"+str(k),family+str(72 if fixed else k),"miou"]
                    whisker(ax,4-pos+(.16 if z==0 else -.16),r,SC[s],marker="os"[z])
            ax.set_yticks(range(5),["K"+str(k) for k in K[::-1]])
            ax.set_ylim(-.45,4.45)
            ax.margins(x=.07)
    finish("Each panel uses its own horizontal scale. Only the marked threshold and paired differences are comparable across the four panels.")


def latency():
    page(5,"Batch-one latency","Going from K72 to K16 saves at most 0.102 ms in median latency",
         "Decoded RGB to host mask. The title compares medians against SoftWhere K72. Solid lines show p50 and dashed lines show p95.")
    method_key()
    times=[val(r,k) for r in L.values() for k in ("p50_ms","p95_ms")]
    lo,hi=min(times),max(times)
    pad=(hi-lo)*.11
    for i,t in enumerate(ORDER):
        s,r=t[:2],t[-1]
        ax=panel([.087+(i%2)*.468,.452-(i//2)*.31,.39,.214],f"{SNAME[s]}   ·   rotation {r}   (ms)")
        family_curves(ax,lambda m:val(L[s,r,m],"p50_ms"))
        for f,_,clr,_ in FAMILY:
            ax.plot(K,[val(L[s,r,f+str(k)],"p95_ms") for k in K],color=clr,ls="--",lw=1.2,alpha=.85)
        ax.scatter([64],[val(L[s,r,"skip64"],"p95_ms")],marker="D",s=27,facecolors=WHITE,edgecolors=MAUVE,zorder=4)
        ax.set_ylim(lo-pad,hi+pad)
        if i<2:
            ax.tick_params(axis="x",labelbottom=False)
    finish("65,536 serial B1 calls. Includes preparation and transfers. JPEG decoding, verification, profiling and 7,168 warmup requests sit outside the clock.")


def comparisons():
    page(6,"Latency screen","No width clears the speed test against either control",
         "Each cell shows SoftWhere p50 divided by the control p50, followed by strict wins out of 32 paired blocks.")
    key(.065,.748,[("Pass both",TEAL,"s"),("Lower p50, short of goal",BLUE,"s"),("No median lead",RUST,"s")],.216)
    put(.958,.748,"≤0.95×  and  ≥25 wins",10,c=MUTED,bold=True,align="right")
    for i,(family,name) in enumerate((("grid","Fixed grid"),("matched","LookWhere D2"))):
        for j,fixed in enumerate((True,False)):
            x=.042+.467*i
            y=.662-.295*j
            put(x,y,name+("   /   K72" if fixed else "   /   same K"),11.4,bold=True)
            for n,k in enumerate(K):
                py=y-.076-.038*n
                put(x,py,"K"+str(k),9.4,bold=True)
                for z,t in enumerate(ORDER):
                    px=x+.095+.096*z
                    if n==0:
                        put(px,y-.034,t,9.5,c=MUTED,bold=True,align="center")
                    v=C[t[:2],t[-1],"soft"+str(k),family+str(72 if fixed else k)]
                    ratio=val(v,"pooled_median_ratio")
                    passed=v["screen"]=="True"
                    clr=TEAL if passed else BLUE if ratio<1 else RUST
                    bg="#D9F1E9" if passed else "#EEF3FC" if ratio<1 else "#F9EDE7"
                    box(px-.046,py-.0165,.092,.033,bg)
                    put(px,py,f"{ratio:.3f}   {int(v['wins']):02d}",9.6,c=clr,bold=passed,align="center",
                        font="DejaVu Sans Mono")
    finish("The primary test uses K16 against both K72 controls. The K72 rows coincide by construction. A and B rotate the same scenes across chips.")


def timing_check():
    page(7,"Sensitivity","How stable is the smallest-width comparison?",
         "K16 versus K72 controls. Below one favors SoftWhere. Nominal 95% intervals use 20,000 paired draws of 32 whole blocks.")
    key(.085,.748,[("All pairs",BLUE,"o"),("Pairs excluding first position",TEAL,"s")],.185)
    put(.954,.748,"Text column  ·  additional uniform saving required",9.8,c=MUTED,align="right")
    for j,(ref,title) in enumerate((("grid72","Fixed grid K72"),("matched72","LookWhere D2 K72"))):
        x=.092+.469*j
        ax=panel([x,.225,.297,.429],title+"   /   median of block ratios",grid="x")
        ax.axvline(1,color=MUTED,ls="--",lw=1.1)
        for i,t in enumerate(ORDER):
            r=C[t[:2],t[-1],"soft16",ref]
            for u,prefix in enumerate(("","drop_first_")):
                fields=tuple(prefix+k for k in ("block_ci_lo","median_block_ratio","block_ci_hi"))
                whisker(ax,3-i+(.125 if u==0 else -.125),r,(BLUE,TEAL)[u],fields,marker="os"[u])
            put(x+.318,.225+.429*(3.5-i)/4,f"{val(r,'joint_required_ms'):.2f} ms",10,bold=True)
        ax.set_yticks(range(4),ORDER[::-1])
        ax.set_ylim(-.5,3.5)
        ax.margins(x=.11)
    put(.09,.148,"Dropping first position leaves 896 paired requests. The registered speed decision still uses all 1,024 pairs and the pooled median.",10.4,c=MUTED)
    finish("The estimated saving holds the control fixed and subtracts the same time from every K16 call.")


def replay():
    page(8,"Decision replay","Can later suppression change which choice looks better?",
         "A reversal changes the sign of the pixel-loss preference. Each rate uses all 2,019 attempts, including rejected exchanges.")
    seed_key()
    put(.954,.748,"Primary test   /   SoftWhere K72",10.2,c=TEAL,bold=True,align="right")
    names=PROBES
    for col,(metric,title) in enumerate((("reversed_pct","Opposite signs after tie exclusion (%)"),
                                          ("confirmed_pct","Robust and FP64-confirmed (%)"))):
        ax=panel([.157+.463*col,.184,.311,.483],title,grid="x")
        ax.axhspan(1.55,2.45,color="#EBF2F6",zorder=0)
        if col==1:
            ax.axvline(1,color=RUST,ls="--",lw=1.35)
        for i,m in enumerate(names):
            for j,s in enumerate(SEEDS):
                whisker(ax,6-i+(.139 if j==0 else -.139),V[s,m,metric],SC[s],marker="os"[j])
        ax.set_yticks(range(7),[label(m) for m in names[::-1]])
        ax.set_ylim(-.45,6.45)
        ax.set_xlim(left=0,right=1.09*max(1,max(val(V[s,m,metric],"upper") for s in SEEDS for m in names)))
    put(.156,.135,"Robust events change the later set and both gains exceed 0.0001 nats in magnitude. FP64 must preserve their direction and margins.",9.8,c=MUTED)
    finish("K72 requires the 95% lower bound above 1% in each seed. K219 is a sensitivity test. LookWhere D2 tests how specific reversals are to SoftWhere.")


def eligibility():
    page(9,"Intervention accounting","Direct exchange can conflict with later picks",
         "One neighbor per image. If the unchanged suffix blocks it, both arms are excluded. The experiment never draws an easier replacement.")
    header=["Path","Tried","Conflict","Other","Legal","Set Δ","Ties","Accepted","E only","R only","Robust","FP64"]
    widths=[.157,.067,.090,.063,.073,.071,.052,.085,.069,.067,.066,.062]
    loc=np.cumsum(widths)+.025
    for i,col in enumerate(header):
        put(.049 if not i else loc[i],.735,col,10.2,c=MUTED,bold=True,align="left" if not i else "right")
    for j,s in enumerate(SEEDS):
        for i,m in enumerate(PROBES):
            y=.686-.274*j-.034*i
            r=A[s,m]
            other=sum(int(r[k]) for k in ("no_neighbor","fallback"))
            values=[s+"   "+label(m),r["attempts"],r["suffix_conflicts"],other,r["legal"],r["changed_sets"],
                    r["ties"],r["accepted"],r["exchange_only"],r["replay_only"],r["robust"],r["confirmed"]]
            hi=m=="soft72"
            if hi or i%2==0:
                box(.038,y-.016,.926,.032,"#DFF0E9" if hi else LIGHT)
            for z,value in enumerate(values):
                put(loc[z] if z else .049,y,str(value),10,c=TEAL if hi else INK,bold=hi,align="right" if z else "left")
    put(.049,.138,"Other includes no eligible neighbor and fallback. Set Δ counts changed downstream sets. Accepted omits void targets and ties.",9.8,c=MUTED)
    finish("E only and R only count sign reversals favoring the replacement under exchange or replay alone. FP64 shows confirmed robust reversals.")


def magnitude():
    page(10,"Pixel loss","How large are the differences in valid-pixel loss?",
         "Within each image the two interventions force the same alternative. The exchange arm freezes every later pick. Replay rebuilds them.")
    seed_key()
    put(.956,.748,"All axes use millinats per valid pixel",10,c=MUTED,align="right")
    values=[("exchange_minus_replay","Exchange CE minus replay CE"),
            ("abs_replay_gain_confirmed","Severity per confirmed event"),
            ("abs_replay_gain_confirmed_per_attempt","Contribution per attempt")]
    for j,(metric,title) in enumerate(values):
        ax=panel([.151+j*.281,.196,.246,.470],title,grid="x")
        ax.axvline(0,color=MUTED,lw=.9)
        for i,m in enumerate(PROBES):
            for n,s in enumerate(SEEDS):
                whisker(ax,6-i+(.14 if n==0 else -.14),V[s,m,metric],SC[s],mul=1000,marker="os"[n])
        ax.set_yticks(range(7),[label(m) for m in PROBES[::-1]] if not j else [""]*7)
        ax.set_ylim(-.5,6.5)
        ax.margins(x=.09)
        if j:
            ax.set_xlim(left=0)
    put(.151,.142,"In the first panel, positive values favor replay. The other two show absolute changes on confirmed reversals.",10,c=MUTED)
    finish("95% scene intervals. Severity is undefined without a confirmed event. Contributions count exclusions as zero. These are frozen counterfactuals.")


def batch():
    page(11,"Four-chip throughput","How many images can four chips process together?",
         "Eight images per chip, two global batches per window. The last chip to finish determines the elapsed time.")
    method_key()
    for j,s in enumerate(SEEDS):
        ax=panel([.095+.465*j,.460,.377,.208],SNAME[s]+"   ·   measured images per second")
        family_curves(ax,lambda m:val(B[s,m],"images_per_s"))
        rates=[val(r,"images_per_s") for r in B.values()]
        pad=max(.5,(max(rates)-min(rates))*.11)
        ax.set_ylim(min(rates)-pad,max(rates)+pad)
        ax=panel([.095+.465*j,.151,.377,.208],SNAME[s]+"   ·   masks identical to B1, out of 1,024")
        family_curves(ax,lambda m:1024-val(B[s,m],"b1_changed_masks"))
        ax.set_ylim(-.3,1.10*max(1024-val(r,"b1_changed_masks") for r in B.values()))
        ax.yaxis.set_major_locator(MaxNLocator(5, integer=True))
    finish("All B8 predictions repeated exactly at B8. A single pixel breaks agreement with B1. Page 13 measures the size of those changes.")


def profile():
    page(12,"Isolated profiles","Device activity varies across the 32 isolated traces",
         "32 separate XProf captures across two seeds and 16 methods. Each trace covers five active steps after three warmups.")
    seed_key()
    put(.956,.748,"Diagnostic snapshots   /   one chip per path and seed",10,c=MUTED,align="right")
    for j,(metric,title,unit) in enumerate([("duty_cycle_pct","Duty cycle","%"),("peak_hbm_gib","Peak HBM","GiB"),
                                           ("compute_efficiency_pct","Compute","%"),("roofline_efficiency_pct","Roofline","%")]):
        x=.181+j*.202
        ax=panel([x,.158,.166,.524],f"{title} ({unit})",grid="x")
        ax.xaxis.set_major_locator(MaxNLocator(4))
        for i,m in enumerate(PATHS):
            if i%2==0:
                ax.axhspan(14.5-i,15.5-i,color=STRIPE,zorder=-5)
            v=[val(X[s,m],metric) for s in SEEDS]
            ax.plot(v,[15.11-i,14.89-i],color=HAIR,lw=1.3,zorder=2)
            for n,s in enumerate(SEEDS):
                ax.scatter([v[n]],[15.11-i if not n else 14.89-i],marker="os"[n],c=SC[s],s=19,zorder=3)
        ax.set_yticks(range(16),[label(m) for m in PATHS[::-1]] if not j else [""]*16)
        ax.tick_params(axis="y",labelsize=9.8)
        ax.set_ylim(-.5,15.5)
        ax.margins(x=.16)
    finish("The horizontal scales differ. Profiler overhead can change the ordering. Only the unprofiled sessions decide the latency comparison.")


def drift():
    data = {(r["seed"],r["method"]):r for r in read("batch-drift") if r["scope"]=="all"}
    page(13,"Exploratory batch audit","How much of each mask changes with batch size?",
         "Same 1,024 recipients per seed. Both paths reproduce their own archived sites and complete masks. Positive metric changes favor batch eight.")
    seed_key()
    put(.956,.748,"B8 per chip versus B1   /   separate untimed follow-up",10,c=MUTED,align="right")
    cols = [("valid_pct","Non-void pixels changed (%)"),("miou_delta_pp","Dense mIoU change (pp)"),
            ("pixel_delta_pp","Pixel accuracy change (pp)")]
    for j,(metric,title) in enumerate(cols):
        x=.174+j*.266
        ax=panel([x,.158,.228,.524],title,grid="x")
        ax.xaxis.set_major_locator(MaxNLocator(4))
        if j:
            ax.axvline(0,c=MUTED,lw=1.25,ls="--",zorder=1)
        for i,m in enumerate(PATHS):
            if i%2==0:
                ax.axhspan(14.5-i,15.5-i,color=STRIPE,zorder=-5)
            v=[val(data[s,m],metric) for s in SEEDS]
            ax.plot(v,[15.11-i,14.89-i],color=HAIR,lw=1.3,zorder=2)
            for n,s in enumerate(SEEDS):
                ax.scatter([v[n]],[15.11-i if not n else 14.89-i],marker="os"[n],c=SC[s],s=21,zorder=3)
        ax.set_yticks(range(16),[label(m) for m in PATHS[::-1]] if not j else [""]*16)
        ax.tick_params(axis="y",labelsize=9.8)
        ax.set_ylim(-.5,15.5)
        ax.margins(x=.13)
    finish("Differences exclude target 255. These paired descriptive measurements use the warm throughput subset. Only B1 enters the primary decision.")


for fn in (headline,quality,coverage,controls,latency,comparisons,timing_check,replay,eligibility,magnitude,batch,profile,drift):
    fn()
pdf.close()
