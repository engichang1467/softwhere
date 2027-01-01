"""Render the two matched sensitivity grids from the aggregate JSON."""
from pathlib import Path
import json
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

base=Path(__file__).resolve().parent
r=json.loads((base/"conditions.json").read_text())
assert (r["registration"],r["released"],r["photos_opened"])==("8277060288",0,0)
ink,sub,teal,orange="#152843","#426078","#00756B","#9D4618"
fig,axs=plt.subplots(1,2,figsize=(13.6,6.5))
fig.subplots_adjust(left=.091,right=.965,wspace=.22,top=.64,bottom=.268)
fig.text(.046,.92,"SOFTWHERE     /     ISSUE 129                             MATCHED METADATA SENSITIVITY",size=11,color=teal,weight="bold")
fig.text(.046,.833,"How much supply is lost by fixing the wording?",size=20,color=ink,weight="bold")
fig.text(.046,.766,"Each cell gives the number of two-photo blocks and the verified successes required in a 200-block pilot.",size=11.8,color=sub)
for ax,tag,label in zip(axs,["lexical","four_sites"],["Two-word rule on both phrases","Two-word rule + four sites per target"]):
    ax.set(xlim=(0,3),ylim=(0,3))
    ax.axis("off")
    ax.text(1.5,3.54,label,ha="center",va="center",color=ink,weight="bold",size=12.3)
    for i,title in enumerate(["Exact pair","Same entities","Any pair"]):
        ax.text(i+.5,3.12,title,ha="center",va="center",color=ink,size=11,weight="bold")
    for y,frac in zip((2,1,0),(0,10,20)):
        ax.text(-.047,y+.5,f"{frac}%",ha="right",va="center",color=sub,size=11.5)
        for x,key in enumerate(("fixed","same_entities","any_pair")):
            a=r["rows"][f"{tag}_{frac}"][key]
            n=a["blocks"]
            threshold=a["test"]["minimum_successes"]
            shade=["#FBF0E8","#E4EBF9","#E1F3F0"][x] if threshold else "#EEF0F2"
            ax.add_patch(mpl.patches.Rectangle((x+.015,y+.032),.97,.94,color=shade,lw=0))
            ax.text(x+.5,y+.625,f"{n:,}",ha="center",va="center",color=ink,size=16,weight="bold")
            ax.text(x+.5,y+.265,"Pass impossible" if not threshold else f"Need {threshold}/200",
                    ha="center",va="center",color=orange if not threshold or threshold==200 else sub,size=10.2)
fig.text(.046,.187,"Rows reserve 0%, 10% or 20% of photos before pairing. All scenarios use the same representatives and reservation order.",size=10.8,color=sub)
fig.text(.046,.123,"Same entities allows other annotated descriptions of the fixed objects. Any pair also allows different eligible objects.",size=10.8,color=sub)
fig.text(.046,.059,"These are structural upper bounds. No images were opened or assigned to a pilot. No independent panel was cleared.",size=10.8,color=sub)
fig.savefig(base/"conditions.png",dpi=113,facecolor="white")
