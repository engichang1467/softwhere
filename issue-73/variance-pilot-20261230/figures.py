"""Make the six aggregate figures using the supplied public JSON files."""
from pathlib import Path
import json
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, PercentFormatter
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D

root = Path(__file__).resolve().parent
q=json.loads((root/"cohort.json").read_text())
s=json.loads((root/"coverage.json").read_text())
ink, accent, sea = "#112D44", "#1558A0", "#007768"
orange, sand, light, gray = "#B44720", "#F3B875", "#E2EAF0", "#485F73"
mpl.rcParams.update({"text.parse_math":False, "font.family":"DejaVu Sans", "font.size":12,
 "axes.spines.top":False, "axes.spines.right":False, "axes.edgecolor":light,
 "axes.labelcolor":ink,"xtick.color":gray,"ytick.color":gray,"text.color":ink,"axes.titlecolor":ink})


def start(i, tag, title, subtitle):
    f=plt.figure(figsize=(13,7.5),facecolor="white")
    f.patches.append(Rectangle((.048,.933),.022,.012,transform=f.transFigure,color=sea))
    f.text(.08,.931,"SOFTWHERE     /     PR 101     /     "+tag,fontsize=11,weight="bold",color=sea)
    f.text(.948,.931,f"{i:02d}   /   06",ha="right",weight="bold",fontsize=11,color=gray)
    f.text(.048,.851,title,fontsize=23,weight="bold")
    f.text(.048,.794,subtitle,fontsize=12.3,color=gray)
    return f


def end(f, path, footer):
    f.text(.048,.042,footer,fontsize=10.7,color=gray)
    f.savefig(root/(path+".png"),dpi=136)
    plt.close(f)


def graph(ax, xmax, xlabel, horizontal=True):
    ax.set_ylim(0,1.01)
    ax.set_xlim(0,xmax)
    ax.yaxis.set_major_formatter(PercentFormatter(1,0))
    ax.set_yticks(np.arange(0,1.01,.2))
    ax.tick_params(length=0,pad=7,labelsize=11)
    ax.grid(axis="y",color=light,lw=.8)
    ax.set_axisbelow(True)
    ax.set_xlabel(xlabel,fontsize=11,labelpad=9)
    if horizontal:
        ax.axhline(.8,ls=(0,(4,3)),c=gray,lw=1)



def tab(x):
    return f"{x:.2%}"
def groups(report):
    return [(tag, name, report["scales"][r][e]) for tag,r in (("B42","42-B"),("B43","43-B"))
            for name,e in (("Patch content","content"),("Four additions","additions"))]

def block(f, x, y, w, h, color):
    f.patches.append(Rectangle((x,y),w,h,color=color,lw=0,transform=f.transFigure,zorder=0))
def label(f, x, y, string, size=12, color=ink, weight="normal", align="left"):
    f.text(x,y,string,fontsize=size,color=color,weight=weight,ha=align,va="center")
badge="#ECF3F8"
green="#E4F4F0"
blush="#FFF1E8"

# Counts use photos throughout the partition. The intact primary panel is separate.
assert q["eligible_singletons"]==2*q["exact_candidate_blocks"]+q["unmatched_photos"]==813
assert q["selected_photos"]==2*q["selected_blocks"]==q["unique_groups"]==400
assert q["geometry_pass"]==q["selected_blocks"]==200
assert q["expressions"]==800 and q["same_normalized_phrase_blocks"]==20
assert (q["unselected_paired_photos"],q["unmatched_photos"],q["intact_blocks_untouched"],q["protected_representatives_unused"])==(410,3,329,8780)
f=start(1,"SAMPLING","Which photographs entered the pilot?",
        "The draw used only primary singletons from Issue #80. Two independent reconstructions selected the same 200 pairs.")
for i,(n,cap,d) in enumerate([("813","eligible singletons","one surviving photo per original block"),
                              ("405","candidate pairs","same rounded letterbox geometry"),
                              ("200","selected pairs","fixed hash order, no replacement")]):
    x=.049+.308*i
    block(f,x,.53,.285,.184,green if i==2 else badge)
    label(f,x+.018,.666,n,21,sea if i==2 else accent,"bold")
    label(f,x+.018,.607,cap,14,ink,"bold")
    label(f,x+.018,.56,d,9.4,gray)
label(f,.049,.464,"Allocation of all 813 photographs",13,ink,"bold")
running=.049
for n,c in ((400,sea),(410,accent),(3,orange)):
    w=.9*n/813
    block(f,running,.355,w,.062,c)
    running+=w
label(f,.061,.386,"400  /  permanently reserved for variance only",11,"white","bold")
label(f,.509,.386,"410  /  paired but undrawn",11,"white","bold")
label(f,.948,.32,"3 unpaired photographs",10.6,orange,"bold","right")
label(f,.05,.247,"200 / 200",17,sea,"bold")
label(f,.176,.249,"Matched geometry, reciprocal assignment and valid patch support",12)
label(f,.05,.177,"20 / 200",17,orange,"bold")
label(f,.176,.179,"Shared at least one normalized phrase across photos. All stayed in the draw.",12)
end(f,"01-donors","Outside the draw    /    329 intact primary blocks, all reserves, Issue #76 and 8,780 protected representatives.")
# Diagram uses symbolic tokens. It contains no locations, prompts or outcomes.
f=start(2,"INTERVENTIONS","What changes when the reader sees 72 sites?",
        "Each expression stays fixed within a comparison. The four conditions keep the recipient preview and use greedy scalar decoding.")
for j,(h,info,shade,c) in enumerate([("Patch content","200 reciprocal block differences per reader",badge,accent),
                                      ("Four additions","400 paired photograph differences per reader",green,sea)]):
    x=.048+j*.461
    block(f,x,.208,.438,.505,shade)
    label(f,x+.02,.663,h,17,c,"bold")
    label(f,x+.02,.613,info,11.7,gray)
    for k,category in enumerate([["Recipient pixels at teacher sites","Donor pixels at exactly the same sites"],
                                 ["Teacher core + four box-guided sites","Same core + four uniform sites"]][j]):
        y=.504-k*.145
        label(f,x+.02,y+.022,category,12.4,ink,"bold")
        if j==0:
            block(f,x+.02,y-.055,.399,.047,[accent,orange][k])
            label(f,x+.217,y-.031,"72 ordered sites",10.8,"white","bold","center")
        else:
            block(f,x+.02,y-.055,.293,.047,sea)
            label(f,x+.166,y-.031,"68 common sites",10.8,"white","bold","center")
            for ix in range(4):
                block(f,x+.319+ix*.026,y-.055,.021,.047,[orange,accent][k])
    label(f,x+.02,.253,["Average over two photos and two expressions each.","Average over two expressions per photograph."][j],10.7,gray)
label(f,.048,.134,"400 photos   ×   2 expressions   ×   2 readers   ×   4 conditions   =   6,400 primary generations",14,ink,"bold")
end(f,"02-conditions","Symbolic widths. A parsed box needs IoU ≥ 0.50. Invalid predictions count as misses. Repeat anchors stay separate.")

# Synthetic checks only. Show the worst empirical coverage in each group.
rows=s["synthetic"]
assert len(rows)==48 and (s["draws"],s["seed"],s["target"])==(20_000,42,.9875)
assert sum(x["gaussian"]<s["target"] for x in rows)==36
assert all(x["bounded"]>=s["target"] for x in rows)
f=start(3,"CALIBRATION","Sparse changes break the Gaussian approximation",
        "Worst marginal coverage across jump sizes and directions, in 20,000 simulations per setting. The target is 98.75%.")
ax=f.add_axes([.319,.235,.612,.46])
labels=["Content   /   1%","Content   /   5%","Content   /   20%",
        "Additions, independent   /   1%","Additions, independent   /   5%","Additions, independent   /   20%",
        "Additions, linked   /   1%","Additions, linked   /   5%","Additions, linked   /   20%"]
ax.set_xlim(.495,1.025)
ax.xaxis.set_major_formatter(PercentFormatter(1,0))
ax.set_xticks(np.arange(.5,1.01,.1))
ax.set_ylim(8.55,-.65)
ax.set_yticks(range(9),labels)
ax.spines["left"].set_visible(False)
ax.tick_params(length=0,pad=8,labelsize=11.6)
ax.grid(axis="x",color=light,lw=.8)
ax.set_axisbelow(True)
ax.axvline(s["target"],ls=(0,(4,3)),c=ink,lw=1.15,zorder=2)
for j in [2.5,5.5]:ax.axhline(j,lw=.8,c=light)
for j,unit in enumerate(["content","photo","photo_perfect_dependence"]):
    for k,freq in enumerate([.01,.05,.20]):
        y=3*j+k
        group=[r for r in rows if r["unit"]==unit and r["frequency"]==freq]
        assert len(group)==4
        a,b=tuple(min(t[key] for t in group) for key in ("gaussian","bounded"))
        ax.plot([a,b],[y,y],c="#BFCDD8",lw=2,zorder=1)
        ax.scatter(a,y,s=64,c=orange,zorder=4)
        ax.scatter(b,y,s=66,c=sea,marker="D",zorder=4)
        ax.text(a-.012,y,f"{a:.1%}",ha="right",va="center",color=orange,fontsize=10,weight="bold")
ax.legend([Line2D([],[],marker="o",ls="",color=orange),Line2D([],[],marker="D",ls="",color=sea),
           Line2D([],[],ls="--",lw=1,color=ink)],["Gaussian limit","Bounded limit","Target"],frameon=False,
           loc="lower right",bbox_to_anchor=(1,.995),ncol=3,handlelength=1.4,fontsize=11)
label(f,.05,.115,"36 of 48 settings missed the target with the Gaussian limit. The bounded limit cleared all 48 on this grid.",12.5,ink,"bold")
end(f,"03-coverage","Rows show simulated rates of nonzero changes. Linked photos move together. All zero-change controls reached 100%.")

v=json.loads((root/"dispersion.json").read_text())
g=groups(v)
assert len(g)==4 and v['training'] is False and v['scientific_release'] is False
f=start(4,"DISPERSION","How variable were the paired comparisons?",
        "Teal segments mark 2 pp sample SD bands. Diamonds mark conservative planning limits rounded up to even points.")
ax=f.add_axes([.265,.265,.535,.435])
max_u=max(c["upper_pp"] for _,_,c in g)
scale=10*np.ceil(max_u/10)
ax.set_xlim(0,scale*1.055)
ax.set_ylim(3.53,-.5)
ax.set_yticks(range(4),[t+"   /   "+n for t,n,_ in g])
ax.set_xticks(np.arange(0,scale+1,5 if scale<=50 else 10))
ax.tick_params(length=0,pad=10,labelsize=11)
ax.set_xlabel("Standard deviation in percentage points (pp)",fontsize=11,labelpad=13)
ax.grid(axis="x",color=light,lw=.9)
ax.set_axisbelow(True)
ax.axhline(1.5,color=light,lw=1)
ax.spines["left"].set_visible(False)
label(f,.818,.73,"SD band",11,sea,"bold")
label(f,.934,.73,"Limit",11,orange,"bold","center")
for y,(r,n,c) in enumerate(g):
    sd,upper=c['sd_band_pp'],c['upper_pp']
    ax.hlines(y,0,upper,color=light,lw=1.5,zorder=1)
    if sd is not None:
        ax.hlines(y,*sd,linewidth=12,color=sea,zorder=3)
    ax.scatter(upper,y,c=orange,s=75,marker="D",zorder=4)
    yt=.265+.435*(3.53-y)/4.03
    label(f,.818,yt,f"[{sd[0]}, {sd[1]})" if sd is not None else "Hidden",11.7,sea,"bold")
    label(f,.934,yt,str(upper),12,orange,"bold","center")
label(f,.049,.123,"Units    /    200 reciprocal blocks for content and 400 photographs for additions. Both limits use 200 blocks.",11.9,ink,"bold")
end(f,"04-dispersion","[a, b) includes a and excludes b. The B43 additions band remains withheld under the disclosure rule.")

from statistics import NormalDist
from math import sqrt,fsum
norm=NormalDist()
def plan(units, limits):
    m=[norm.cdf(sqrt(units*k)/u - norm.inv_cdf(.95)) for u,k in zip(limits,[1,2,1,2])]
    return max(0,1-fsum(1-x for x in m))
limits=[c["upper_pp"] for _,_,c in g]
assert abs(plan(1600,limits)-v["floor"])<1e-12
f=start(5,"PLANNING","Could the pilot certify a one-point study?",
        "Joint power floor if the true change is +1 pp in each comparison. The reader effects themselves remain sealed.")
ax=f.add_axes([.106,.25,.49,.447])
counts=np.arange(100,8001,25)
graph(ax,8000,"Hypothetical independent blocks, two photos each",horizontal=True)
ax.set_ylim(-.035,1.045)
ax.set_xticks(np.arange(0,8001,1600))
ax.xaxis.set_major_formatter(FuncFormatter(lambda n,_:f"{int(n):,}"))
ax.axvline(1600,c=gray,lw=1.2,ls=":")
for vals,caption,c,pattern in [([18,20,18,20],"Most optimistic permitted limits",accent,"--"),
                              (limits,"Released limits",sea,"-")]:
    ax.plot(counts,[plan(n,vals) for n in counts],color=c,ls=pattern,label=caption,lw=2.6)
    ax.scatter([1600],[plan(1600,vals)],color=c,s=70,clip_on=False,zorder=5)
ax.legend(frameon=False,fontsize=10,loc="upper left",bbox_to_anchor=(-.02,1.17),ncol=2,columnspacing=1)
ax.text(7850,.805,"80% target",color=gray,va="bottom",ha="right",fontsize=10)
block(f,.632,.244,.315,.462,badge)
label(f,.652,.663,"AT 1,600 BLOCKS",11,gray,"bold")
for i,(t,p,c) in enumerate([("With released limits",v["floor"],sea),
                            ("Highest floor under the rules",plan(1600,[18,20]*2),accent),
                            ("Required for a design pass",.80,ink)]):
    y=.582-i*.128
    label(f,.652,y,tab(p),19,c,"bold")
    label(f,.652,y-.052,t,11.8,gray)
label(f,.049,.11,"The floor can reach zero even when true power is positive. Extra block counts are sensitivity checks only.",12,ink,"bold")
end(f,"05-planning","Planning assumes independent blocks and uses 3,200 photos for additions at the 1,600-block design. No new data were drawn.")
h=json.loads((root/"hardware.json").read_text())
f=start(6,"COMPUTE","What did the four chips use during inference?",
        "The monitor sampled all four chips together over the inference process. Startup and postflight are included.")
for j,(key,metric,kind,c) in enumerate([("hbm_pct","Peak sampled HBM","max_by_chip",accent),
                                      ("duty_pct","Mean duty cycle","mean_by_chip",sea),
                                      ("tensorcore_pct","Mean TensorCore use","mean_by_chip",orange)]):
    ax=f.add_axes([.091+j*.312,.257,.226,.414])
    vals=h[key][kind]
    ax.set_axisbelow(True)
    ax.set_ylim(0,105)
    ax.set_yticks([0,25,50,75,100],["0%","25%","50%","75%","100%"])
    ax.grid(axis="y",color=light,lw=.8)
    ax.spines["left"].set_visible(False)
    ax.tick_params(length=0,pad=8,labelsize=10)
    ax.set_xticks(range(4),["0","1","2","3"])
    ax.bar(range(4),vals,width=.63,color=c)
    ax.set_xlabel("TPU chip",fontsize=11,color=gray,labelpad=8)
    ax.set_title(metric,fontsize=13,pad=18,weight="bold")
    for i,val in enumerate(vals):
        ax.text(i,val+2.2,f"{val:.1f}%",ha="center",va="bottom",fontsize=10,weight="bold")
label(f,.048,.11,f"{h['observations']:,} complete snapshots    /    {h['interval_seconds_median']:.2f} s median interval    /    {h['instrumented_seconds']/60:.1f} minutes observed    /    0 optimizer updates",12.2,ink,"bold")
end(f,"06-hardware","Source    /    tpu-top readings. The largest observed sample can miss short peaks. Monitoring excludes any later receipt checks.")
