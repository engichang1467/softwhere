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
q=json.loads((root/"counts.json").read_text())
v=json.loads((root/"variance.json").read_text())
s=json.loads((root/"supply.json").read_text())
ink, accent, sea = "#112D44", "#1558A0", "#007768"
orange, sand, light, gray = "#B44720", "#F3B875", "#E2EAF0", "#485F73"
names = {"primary": "Primary survivors", "ceiling": "Including reserves", "planned": "Original design"}
colors = {"primary": orange, "ceiling": accent, "planned": sea}
mpl.rcParams.update({"text.parse_math":False, "font.family":"DejaVu Sans", "font.size":12,
 "axes.spines.top":False, "axes.spines.right":False, "axes.edgecolor":light,
 "axes.labelcolor":ink,"xtick.color":gray,"ytick.color":gray,"text.color":ink,"axes.titlecolor":ink})


def start(i, tag, title, subtitle):
    f=plt.figure(figsize=(13,7.5),facecolor="white")
    f.patches.append(Rectangle((.048,.933),.022,.012,transform=f.transFigure,color=sea))
    f.text(.08,.931,"SOFTWHERE     /     PR 99     /     "+tag,fontsize=11,weight="bold",color=sea)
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



def key(f,items,y=.71):
    handles=[Line2D([],[],color=c,lw=4,label=t) for c,t in items]
    f.legend(handles=handles,loc="center",bbox_to_anchor=(.50,y),frameon=False,ncol=len(handles),fontsize=11)


def clean(ax):
    for z in ax.spines.values():
        z.set_visible(False)
    ax.tick_params(length=0,pad=9)
    ax.set_axisbelow(True)


f=start(1,"DONOR CAPACITY","Matching recovers pairs, but the sample still falls short",
        "Only the blue portion is an original surviving block. The green portion shows what exact geometry could add.")
key(f,[(accent,"Original blocks"),(sea,"Additional blocks"),(light,"Unfilled target")])
for i,(issue,scope) in enumerate([("80","primary"),("80","ceiling"),("76","primary"),("76","ceiling")]):
    y=.582-i*.135
    data=q[issue][scope]
    target=1600 if issue=="80" else 128
    a=f.add_axes([.285,y-.028,.54,.065])
    f.text(.05,y,("#"+issue+"   Primary" if scope=="primary" else "#"+issue+"   With reserves"),va="center",fontsize=12,weight="bold")
    x=data["original"]; more=data["exact"]-x
    a.axis("off");a.set_xlim(0,target)
    for left,width,c,t in ((0,x,accent,f"{x:,}"),(x,more,sea,f"+{more:,}"),
                           (x+more,target-x-more,light,f"{target-x-more:,} short")):
        a.barh(0,width,left=left,height=.66,color=c)
        a.text(left+.5*width,0,t,ha="center",va="center",fontsize=11,weight="bold",
               color=ink if c==light else "white")
    f.text(.946,y,f"{x+more:,} / {target:,}",ha="right",va="center",fontsize=12,weight="bold")
end(f,"01-blocks","Each row uses its own study target. Primary and reserve photos never mix. No new donor links were saved or applied.")


f=start(2,"HISTORICAL EVIDENCE","How variable were the closest earlier comparisons?",
        "Standard deviations inferred from earlier interval widths, in percentage points (pp). Smaller means less variable.")
key(f,[(sea,"Historical proxy"),(accent,"PR #98 reference"),(orange,"Higher variability")])
for i,unit in enumerate(("block","photo")):
    ax=f.add_axes([.147+.463*i,.224,.30,.38])
    ordered=[a for a in v["intervals"] if a["unit"]==unit]
    ax.set_xlim(0,22);ax.set_ylim(-.55,3.55)
    ax.set_xticks([0,5,10,15,20]);ax.xaxis.grid(True,color=light);clean(ax)
    ax.set_yticks([3,2,1,0],["PR #"+x["source"].replace("-","  ") for x in ordered],fontsize=10)
    for label,col in [("reference",accent),("stress",orange)]:
        ax.axvline(v["scales"][label][i],color=col,ls="--",lw=2)
    for j,x in enumerate(ordered):
        value=x["equivalent_sd"]
        ax.plot([0,value],[3-j]*2,color=sea,lw=2)
        ax.scatter(value,3-j,color=sea,s=70,zorder=3)
        ax.text(value+.65,3-j,f"{value:.2f}",va="center",color=ink,weight="bold",fontsize=10.5,bbox=dict(facecolor="white",edgecolor="none",pad=.45))
    ax.set_title(("Donor block   /   769 units","Photo   /   1,538 units")[i],weight="bold",fontsize=13,pad=12)
    ax.set_xlabel("Equivalent SD (pp)",fontsize=11,labelpad=11)
end(f,"02-variance","These comparisons used RefCOCO. Changing the prefix, reader, decoder or addition rule can change the RefCLEF variance.")


f=start(3,"ISSUE 80   /   JOINT POWER","Chance of passing all four tests at a +1 pp effect",
        "The bounds allow unknown dependence between tests. A zero floor leaves the joint probability uncertain.")
key(f,[(accent,"Primary reconstruction"),(sea,"Reconstruction with reserves"),(orange,"80% target")])
ax=f.add_axes([.293,.192,.62,.46]);clean(ax)
ax.set_xlim(-.096,1.03);ax.set_ylim(-.53,4.57);ax.grid(axis="x",color=light)
ax.xaxis.set_major_formatter(PercentFormatter(1,0))
ax.axvline(.8,color=orange,ls="--",lw=1.65)
labels=[("proxy","Historical maximum"),("reference","Reference"),("proxy_1.5","Historical × 1.5"),
        ("stress","Higher variability"),("proxy_2","Historical × 2")]
ax.set_yticks([4,3,2,1,0],[f"{title}   ({v['scales'][k][0]:.1f} / {v['scales'][k][1]:.1f})"
                           for k,title in labels],fontsize=10.4)
for j,(k,_) in enumerate(labels):
    for scope,c,shift in [("primary",accent,.16),("ceiling",sea,-.16)]:
        a=v["gate80"][scope]["exact"]["scenarios"][k]["one"]
        l,r=a["floor"],a["ceiling"];y=4-j+shift
        ax.plot([l,r],[y,y],color=c,lw=2.8,marker="o",ms=5.4)
        ax.text(l-.014,y,f"{l:.1%}",va="center",ha="right",fontsize=9.7,color=c)
        ax.text(r+.014,y,f"{r:.1%}",va="center",weight="bold",fontsize=9.7,color=c,bbox=dict(facecolor="white",edgecolor="none",pad=.6))
end(f,"03-power-range","Parentheses give block / photo SD in pp. Both readers must pass both contrasts. These are model-based power bounds.")


f=start(4,"ISSUE 80   /   PRECISION","What gain would support an 80% joint-power floor?",
        "Common true gain required at each assumed variance. The +1 pp planning effect is shown by the dotted line.")
key(f,[(accent,"Primary reconstruction"),(sea,"Reconstruction with reserves")])
ax=f.add_axes([.246,.20,.68,.453]);clean(ax)
ax.set_xlim(0,2.73);ax.set_ylim(-.57,4.62);ax.set_xticks(np.arange(0,2.51,.5))
ax.xaxis.grid(True,color=light);ax.axvline(1,c=orange,ls=":",lw=2)
ax.set_yticks([4,3,2,1,0],[t for _,t in labels],fontsize=11)
for j,(k,_) in enumerate(labels):
    for scope,c,shift in [("primary",accent,.15),("ceiling",sea,-.15)]:
        z=v["gate80"][scope]["exact"]["scenarios"][k]["mde80"]
        ax.barh(4-j+shift,z,height=.255,color=c)
        ax.text(z+.025,4-j+shift,f"{z:.2f}",weight="bold",fontsize=10,va="center")
ax.set_xlabel("Common accuracy improvement (percentage points)",fontsize=11,labelpad=10)
end(f,"04-effect","For comparison, the original unreconstructed primary sample needed 1.94 pp in the reference case and 2.58 pp at higher variability.")


f=start(5,"DATASET EXPANSION","How many fresh candidate photos could fill both gaps?",
        "First 100-photo grid points reaching 95% estimated supply per study, with existing reserves counted as a ceiling.")
key(f,[(accent,"Issue #80"),(sea,"Issue #76"),(orange,"8,780 protected photos")])
policies=[("frozen","Frozen pairs"),("existing_only","Match existing only"),("attrition25","Match both, stress"),("fresh_exact","Match both")]
ax=f.add_axes([.242,.203,.662,.44]);clean(ax);ax.set_xlim(0,15400);ax.set_ylim(-.55,3.6)
ax.xaxis.grid(True,color=light);ax.axvline(8780,ls="--",lw=2,color=orange)
ax.set_yticks([3,2,1,0],[title for k,title in policies],fontsize=11)
ax.xaxis.set_major_formatter(FuncFormatter(lambda n,_:f"{n:,.0f}"))
for j,(k,_) in enumerate(policies):
    y=3-j
    x,z=[s[a]["ceiling"][k]["crossings"]["p95"]["current"]["photos"] for a in ("80","76")]
    ax.barh(y,x,color=accent,height=.52);ax.barh(y,z,left=x,color=sea,height=.52)
    ax.text(x/2,y,f"{x:,}",ha="center",va="center",color="white",weight="bold",fontsize=11)
    ax.text(x+z+160,y,f"{x+z:,}",va="center",fontsize=11,weight="bold",color=ink,
            bbox=dict(boxstyle="square,pad=0.05",facecolor="white",edgecolor="none"))
ax.set_xlabel("New candidate photos for disjoint cohorts",labelpad=10,fontsize=11)
end(f,"05-expansion","Stress removes each fresh singleton from matching with 25% probability. The protected pool is a reference size only.")


f=start(6,"SUPPLY SENSITIVITY","How quickly do extra photos raise the chance of filling a panel?",
        "Each point represents 20,000 simulated cohorts. Matches require identical rounded geometry.")
key(f,[(accent,"Primary only"),(sea,"Including reserves"),(orange,"Including reserves, stress")])
for i,issue in enumerate(("80","76")):
    ax=f.add_axes([.103+.465*i,.222,.354,.39])
    graph(ax,5100 if i==0 else 650,"Fresh candidate photos",False)
    ax.set_xlim((2600,5100) if i==0 else (100,650))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda n,_:f"{n:,.0f}"))
    ax.axhline(.95,color=gray,ls="--",lw=1.4)
    for scope,policy,col in [("primary","fresh_exact",accent),("ceiling","fresh_exact",sea),
                             ("ceiling","attrition25",orange)]:
        points=s[issue][scope][policy]["points"]
        ax.plot([z["photos"] for z in points],[z["prob"] for z in points],
                c=col,lw=2.4,marker="o",ms=3.0,clip_on=True)
    ax.set_title(f"Issue #{issue}   /   "+("1,600 blocks" if i==0 else "128 blocks"),
                 fontsize=13,weight="bold",pad=13)
end(f,"06-supply","Dashed line marks 95%. The simulation assumes the observed block mix and geometry distribution persist in the new population.")
