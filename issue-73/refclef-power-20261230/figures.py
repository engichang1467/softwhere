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
q = json.loads((root/"capacity.json").read_text())["panels"]
p = json.loads((root/"power.json").read_text())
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
    f.text(.08,.931,"SOFTWHERE     /     REFCLEF     /     "+tag,fontsize=11,weight="bold",color=sea)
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


def legend(f, keys=("primary","ceiling","planned")):
    handles=[Line2D([],[],color=colors[k],lw=3,label=names[k]) for k in keys]
    f.legend(handles=handles,loc="center",bbox_to_anchor=(.5,.716),frameon=False,ncol=len(handles),fontsize=11.5)


def sub(f,x,y,t):
    f.text(x,y,t,weight="bold",fontsize=13)


f=start(1,"OBSERVED COUNTS","How many photos kept their original donor?",
        "Each row shows a complete frozen roster. A photo requires both descriptions. A block requires both photos.")
roles=["80","80-alternates","76","76-alternates"]
labels=["#80   Primary","#80   Reserve","#76   Primary","#76   Reserve"]
for j,(z,name) in enumerate([("photo_bins","Qualifying expressions per photograph"),
                             ("block_bins","Qualifying photographs per donor block")]):
    left=.176+j*.402
    sub(f,left,.687,name)
    ax=f.add_axes([left,.205,.314,.441])
    ax.set(xlim=(0,1),ylim=(-.5,3.5))
    ax.axis("off")
    for i,role in enumerate(roles):
        values=q[role][z]
        y=3-i
        if j==0: ax.text(-.408,y,labels[i],va="center",weight="bold",fontsize=12)
        l=0
        for k,c in zip([2,1,0],[sea,sand,light]):
            w=values[k]/sum(values)
            ax.barh(y,w,left=l,color=c,height=.60,edgecolor="white")
            ax.text(l+w/2,y,f"{values[k]:,}",va="center",ha="center",fontsize=11,
                    color="white" if k==2 else ink,weight="bold")
            l+=w
        ax.text(1.025,y,f"{values[2]/sum(values):.1%}",va="center",fontsize=11,weight="bold",color=sea)
for i,(c,t) in enumerate(zip([sea,sand,light],["Both qualify","Only one qualifies","Neither qualifies"])):
    x=.19+i*.245
    f.patches.append(Rectangle((x,.119),.017,.02,transform=f.transFigure,color=c))
    f.text(x+.025,.12,t,fontsize=11)
end(f,"01-rosters","Bar labels are counts. Percentages at right are the share with both qualifying. No pair was repaired or reassigned.")


f=start(2,"OBSERVED COUNTS","One review, two different sample sizes",
        "Photo-only contrasts retain singletons. The original reciprocal contrast requires two surviving endpoints.")
for j,issue in enumerate(("80","76")):
    left=.052+j*.477
    base=q[issue]; extra=q[issue+"-alternates"]
    n=base["photos"]; blocks=base["blocks"]
    sub(f,left,.694,f"Issue #{issue}   /   {n:,} primary photographs")
    a=f.add_axes([left,.256,.408,.39])
    a.axis("off");a.set(xlim=(0,n),ylim=(-.30,2.9))
    for y,label,v,c in [(2,"Photo-only sample",base["photo_bins"][2],accent),
                         (1,"Photos in intact blocks",2*base["block_bins"][2],sea),
                         (0,"Qualified singletons",base["block_bins"][1],orange)]:
        a.text(0,y+.42,label,fontsize=11,va="bottom")
        a.text(n,y+.42,f"{v:,}   /   {v/n:.1%}",ha="right",fontsize=11,color=c,weight="bold")
        a.barh(y,n,height=.32,color=light);a.barh(y,v,height=.32,color=c)
    above=extra["block_bins"][2]+base["block_bins"][2]
    f.text(left,.175,f"{above:,} of {blocks:,} blocks with reserves",weight="bold",color=ink,fontsize=14)
    f.text(left,.121,f"Shortfall of {blocks-above:,} original blocks",fontsize=12,color=orange)
end(f,"02-denominators","The first count equals the next two combined. Reserve figures are capacity ceilings only. No reserve was activated.")


f=start(3,"ISSUE 80   /   PLANNING","Power to pass all four reader checks",
        "Bands span lower to upper bounds with unknown dependence. All four effects share the same assumed size.")
legend(f)
for j,idx in enumerate((0,1)):
    ax=f.add_axes([.103+.46*j,.20,.365,.38])
    graph(ax,3.5,"True improvement per contrast (pp)")
    ax.set_xticks([0,.5,1,1.5,2,2.5,3,3.5])
    ax.axvline(1,c=gray,lw=1.1,ls=":")
    for label in ("planned","ceiling","primary"):
        row=p["gate80"][label]["scenarios"][idx]
        x,low,upper=map(np.array,zip(*[(v["pp"],v["floor"],v["ceiling"]) for v in row["curve"]]))
        ax.fill_between(x,low,upper,color=colors[label],alpha=.14)
        ax.plot(x,low,c=colors[label],lw=2.3)
        ax.plot(x,upper,c=colors[label],lw=1.3,ls="--")
    ax.set_title("Block / photo SD   "+"/".join(map(str,row["sd"]))+" pp",fontsize=13,weight="bold",pad=14)
end(f,"03-joint-power","Solid lines are conservative floors. Dashed lines are ceilings. The guides mark +1 pp and 80% power. No reader was evaluated.")


f=start(4,"ISSUE 80   /   SENSITIVITY","How large must the common gain be?",
        "Minimum effect for an 80% lower bound on joint power. Units are percentage points of box success.")
a=f.add_axes([.255,.26,.65,.435])
a.set(xlim=(0,3.0),ylim=(-.55,2.7))
a.set_yticks([2,1,0],[names[k] for k in ("primary","ceiling","planned")])
a.tick_params(length=0,pad=11);a.xaxis.grid(True,color=light);a.set_axisbelow(True)
a.axvline(1,c=gray,ls=":",lw=1.3)
a.set_xlabel("Minimum common effect (pp)",labelpad=11)
for i,k in enumerate(("primary","ceiling","planned")):
    pair=p["gate80"][k]["scenarios"]
    for j,c in enumerate((sea,accent)):
        val=pair[j]["effect80_pp"];y=2-i+.17-.34*j
        a.barh(y,val,color=c,height=.251,label=("12 / 16 pp SD" if j==0 else "16 / 20 pp SD") if i==0 else None)
        a.text(val+.044,y,f"{val:.2f}",va="center",weight="bold",color=c)
a.legend(ncol=2,frameon=False,bbox_to_anchor=(.5,-.23),loc="upper center",fontsize=11)
end(f,"04-effect-size","SDs refer to donor blocks and photographs, respectively. The dotted line shows the +1 pp planning assumption.")


f=start(5,"ISSUE 76   /   FEASIBILITY","When does choosing separate layouts help?",
        "A conflict means each request has a successful option, but no layout succeeds for both. All ties are retained.")
legend(f)
a=f.add_axes([.104,.195,.462,.427]);graph(a,8,"Assumed probability of a conflict per photo (%)")
a.axvline(2,ls=":",c=gray,lw=1)
for k in names:
    points=p["gate76"][k]["shared"]["curve"]
    a.plot([v["rate"]*100 for v in points],[v["one"] for v in points],c=colors[k],lw=2.7)
    a.scatter(2,points[20]["one"],color=colors[k],s=46,zorder=4)
a.set_ylabel("One-reader pass probability",labelpad=8,fontsize=11)
sub(f,.62,.583,"At a 2% conflict rate")
for i,k in enumerate(names):
    z=p["gate76"][k];v=z["shared"]["curve"][20];y=.502-i*.106
    f.text(.62,y,f"{z['photos']:,} photos",fontsize=12,color=ink)
    f.text(.94,y,f"{v['one']:.1%}",fontsize=16,color=colors[k],ha="right",weight="bold")
f.text(.62,.165,"The other nine checks must also pass.",fontsize=11,color=gray)
end(f,"05-shared-layout","The curve integrates the 20,000-draw lower-bound decision over hypothetical panels and random resampling seeds.")


f=start(6,"SCENARIOS   /   NO NEW PHOTOS USED","What would closing the block gap take?",
        "Hypothetical new photos in fixed pairs for a 90% chance of filling each deficit after counting intact reserves.")
for j,issue in enumerate(("80","76")):
    rows=p["expansion"][issue]; left=.126+.462*j
    ax=f.add_axes([left,.22,.344,.402])
    x=[v["yield_assumption"]*100 for v in rows]
    y=[v["photos_for_90pct_chance"] for v in rows]
    ax.plot(x,y,color=accent,marker="o",ms=6,lw=2.4)
    ax.set_ylim(bottom=0);ax.set_xlim(13,52);ax.set_xticks([15,20,25,30,40,50])
    ax.set_xlabel("Assumed intact-block yield (%)",labelpad=9,fontsize=11)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x,_:f"{x:,.0f}"))
    ax.yaxis.grid(True,color=light);ax.set_axisbelow(True);ax.tick_params(length=0,pad=9)
    ax.set_title(f"Issue #{issue}    /    {rows[0]['missing_blocks']:,} blocks missing",fontsize=13,weight="bold",pad=15)
    ax.scatter(x[2],y[2],s=95,color=orange,zorder=6)
    ax.annotate(f"{y[2]:,} at {x[2]:.1f}%",xy=(x[2],y[2]),xytext=(17,10),textcoords="offset points",
                weight="bold",color=orange,fontsize=11)
    if j==0:
        ax.set_ylabel("Fresh candidate photos",fontsize=11,labelpad=8)
        ax.axhline(8780,ls="--",lw=1.2,color=gray)
        ax.text(51,9220,"8,780 protected",ha="right",color=gray,fontsize=10)
end(f,"06-capacity","Orange marks observed block yield across primary and reserve rosters. Independent new blocks and constant yield are assumptions.")
