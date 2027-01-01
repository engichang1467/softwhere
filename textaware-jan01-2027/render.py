"""Draw the three aggregate-only January diagnostics from the adjacent JSON files."""
from pathlib import Path
import json
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
ink, sub, teal, orange, blue, pale = "#152843","#45617A","#007A73","#AF5621","#4359AC","#DEE6ED"
mpl.rcParams.update({"font.family":"DejaVu Sans","text.color":ink,"axes.edgecolor":pale,
                     "axes.labelcolor":sub,"xtick.color":sub,"ytick.color":ink,
                     "axes.spines.top":False,"axes.spines.right":False,
                     "axes.spines.left":False,"axes.spines.bottom":False,
                     "axes.titleweight":"bold","axes.titlelocation":"left",
                     "font.size":11, "xtick.labelsize":10, "ytick.labelsize":11})

def read(name):
    return json.loads((ROOT/(name+".json")).read_text())

def figure(label, title, subtitle, note, widths=(1,1), left=.18):
    fig, (a,b) = plt.subplots(1,2,figsize=(12.4,5.6),gridspec_kw={"width_ratios":widths})
    fig.subplots_adjust(left=left,right=.953,bottom=.235,top=.655,wspace=.17)
    fig.text(.048,.91,"SOFTWHERE    /    TEXTAWARE                                      "+label,
             color=teal,weight="bold",size=11)
    fig.text(.048,.815,title,fontsize=19,weight="bold")
    fig.text(.048,.756,subtitle,fontsize=11.6,color=sub)
    fig.add_artist(plt.Line2D([.048,.957],[.137,.137],color=pale,lw=1,transform=fig.transFigure))
    fig.text(.048,.061,note,size=10.6,color=sub)
    for ax in (a,b):
        ax.set_axisbelow(True)
        ax.grid(axis="x",color=pale,linewidth=.8)
        ax.tick_params(axis="both",length=0,pad=7)
    return fig,a,b


def write(fig,name):
    fig.savefig(ROOT/(name+".png"),dpi=120,facecolor="white")
    plt.close(fig)


def source():
    data=read("supply")
    fig,a,b=figure("01    /    FLICKR30K ENTITIES",
        "How many two-photo blocks survive each filter?",
        "Training metadata only. Each row adds a filter and rebuilds the donor pairs. No block is cleared.",
        "The 200-block pilot is hypothetical. Stop counts use the optimistic total including unresolved cases.",
        widths=(1.38,1),left=.223)
    rows=["original","after_original_ids","lexical_sensitivity","four_sites","core_independent"]
    labels=["Historical screen","Exclude known IDs","Two lexical words","≥4 sites per target","≥72 sites per target"]
    blocks=[data["stages"][n]["blocks"] for n in rows]
    y=np.arange(len(rows))[::-1]
    a.barh(y,blocks,height=.53,color=[sub,teal,blue,blue,orange])
    for z,num in zip(y,blocks):
        a.text(num+120,z,f"{num:,}",ha="left",va="center",weight="bold",size=11)
    a.set(yticks=y,yticklabels=labels,xlim=(0,9750),xticks=[0,2000,4000,6000,8000],ylim=(-.5,4.5))
    a.set_title("Candidate blocks",size=12,pad=11)
    b.set(xlim=(0,1),ylim=(-.5,4.5),xticks=[],yticks=[])
    for x,t in zip([.13,.50,.875],["Stop ≤","Unclear","Pass ≥"]):
        b.text(x,1.05,t,transform=b.transAxes,ha="center",size=11.5,weight="bold")
    for r,z in zip(rows,y):
        s=data["planning"][r]
        lo,hi=s["maximum_for_stop"],s["minimum_successes"]
        if z%2==0:
            b.axhspan(z-.42,z+.42,color="#F0F5FA",zorder=-1)
        for x,t,c in zip([.13,.50,.875],[lo,f"{lo+1}–{(hi or 201)-1}",hi or "None"],[orange,sub,teal]):
            b.text(x,z,str(t),color=c,ha="center",va="center",size=12,weight="bold")
    write(fig,"supply")


def decoding():
    r=read("serialization")["conditions"]
    order=["original_marker","original_text","format_marker","format_text"]
    y=np.arange(4)[::-1]
    labels=["Original + marker","Original, plain","Explicit + marker","Explicit, plain"]
    fig,a,b=figure("02    /    QWEN3-4B     •     TEXT ONLY",
        "Better formatting did not resolve both questions",
        "Three pairs from one photo. Each condition reuses six expressions. No pixels entered the model.",
        "All 546 shared raw logit vectors matched. A single direction reached IoU ≥ 0.5 in each generation mode.",
        widths=(1.1,1),left=.196)
    a.set(yticks=y,yticklabels=labels,ylim=(-.48,3.48),xlim=(0,6.8),xticks=[0,2,4,6])
    b.set(yticks=[],ylim=(-.48,3.48),xlim=(0,3),xticks=range(4))
    a.set_title("Frame-valid boxes out of six",size=12,pad=11)
    b.set_title("Paired likelihood preferences out of three",size=12,pad=11)
    for key,z in zip(order,y):
        v=r[key]
        assert v["free24"]["valid"]==v["free48"]["valid"]
        for name,offset,color in [("free24",.161,blue),("grammar24",-.161,teal)]:
            n=v[name]["valid"]
            a.barh(z+offset,n,height=.255,color=color)
            a.text(n+.08,z+offset,n,va="center",size=10.4,color=color,weight="bold")
        switch=v["checks"]["preference_switches"]
        assert v["both_positive"]==0 and v["ties"]==0
        for left,n,col in [(0,3-switch,sub),(3-switch,switch,orange)]:
            if n:
                b.barh(z,n,left=left,height=.55,color=col)
                b.text(left+n/2,z,n,va="center",ha="center",size=11,weight="bold",color="white")
    for ax,series in [(a,[(blue,"Free 24 and 48"),(teal,"Grammar")]),
                      (b,[(sub,"Same choice"),(orange,"Both wrong")])]:
        ax.legend(handles=[mpl.patches.Patch(color=c,label=n) for c,n in series],
                  ncol=2,frameon=False,loc="upper left",bbox_to_anchor=(0,-.11),
                  fontsize=10,borderaxespad=0)
    write(fig,"serialization")


def geometry():
    data=read("geometry")
    v=data["by_size"]["all"]
    fig,a,b=figure("03    /    PREVIOUSLY USED ENGINEERING PHOTOS",
        "The common 68 patches left room for four more",
        "All 74 targets on 32 photos had at least four remaining sites with positive box overlap.",
        "Zero native boxes and one projected box fell below 9,216 px². This sample cannot resolve small-target coverage.",
        widths=(1.4,1),left=.198)
    y=np.arange(4)[::-1]
    metrics=["default_gain","random_gain","expected_random","oracle_gain"]
    a.set(yticks=y,yticklabels=["Default","Random, seed 42","Random, expected","Target oracle"],
          xlim=(0,3.42),xticks=[0,1,2,3],ylim=(-.48,3.48))
    a.set_title("Additional box area (percentage points)",size=12,pad=11)
    for z,name in zip(y,metrics):
        for mode,offset,color in [("object_mean",.161,blue),("photo_mean",-.161,teal)]:
            n=100*v[mode][name]
            a.barh(z+offset,n,height=.26,color=color)
            a.text(n+.035,z+offset,f"{n:.3f}",va="center",size=10,color=color,weight="bold")
    a.legend(handles=[mpl.patches.Patch(color=c,label=t) for c,t in [(blue,"Equal target"),(teal,"Equal photo")]],
             ncol=2,frameon=False,loc="upper left",bbox_to_anchor=(0,-.11),fontsize=10,borderaxespad=0)
    b.axis("off")
    b.set_title("Two separate questions",size=12,pad=11)
    b.text(0,.78,"70 / 74",fontsize=21,weight="bold",color=teal)
    b.text(0,.52,"Targets with at least 72 supported sites.\nAny 68-site core leaves four available.",size=11,linespacing=1.55)
    b.text(0,.29,"34 / 34",fontsize=21,weight="bold",color=blue)
    b.text(0,.02,"Zero-overlap pairs with distinct additions.\nReader accuracy was never measured.",size=11,linespacing=1.55)
    assert v["counts"]["independent_support"]==70 and data["pair_counts"]["zero_overlap_distinct"]==34
    write(fig,"geometry")


if __name__=="__main__":
    source()
    decoding()
    geometry()
