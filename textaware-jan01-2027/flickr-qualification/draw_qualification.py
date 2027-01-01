"""Draw only aggregate donor counts, given the audited offline JSON."""
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root=Path(__file__).resolve().parent
data=json.loads((root/"qualification.json").read_text())
assert not data["pilot_drawn"] and data["cleared_blocks"]==0
rows=[data["planning"][str(f)] for f in (0,10,20)]
base,grey,teal,orange,blue,grid="#152843","#45617A","#007A73","#A34A18","#4255AC","#DCE4EF"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10.5,"text.color":base,
                     "axes.edgecolor":"none","xtick.color":grey,"ytick.color":base})
fig,(a,b)=plt.subplots(1,2,figsize=(12.6,6.1),gridspec_kw={"width_ratios":[1.24,1]})
fig.subplots_adjust(left=.155,right=.96,top=.65,bottom=.32,wspace=.15)
fig.text(.045,.921,"SOFTWHERE    /    ISSUE 129                                     FLICKR30K ENTITIES",fontsize=11,color=teal,weight="bold")
fig.text(.045,.827,"Candidate capacity after reserving photos",fontsize=20,weight="bold")
fig.text(.045,.755,"Planning scenarios only. Each row rematches the remaining photos within identical layouts.",fontsize=12,color=grey)
y=np.arange(3)[::-1]
a.barh(y,[v["candidate_blocks"] for v in rows],color=[teal,blue,grey],height=.54)
a.set(yticks=y,yticklabels=["0% reserved","10% reserved","20% reserved"],ylim=(-.5,2.5),xlim=(0,9800),xticks=[0,2000,4000,6000,8000])
a.grid(axis="x",lw=.65,color=grid)
a.set_axisbelow(True)
a.set_title("Two-photo blocks",loc="left",fontsize=12,weight="bold",pad=10)
a.tick_params(length=0,pad=8)
b.set(yticks=[],xticks=[],ylim=(-.5,2.5),xlim=(0,1))
for x,label in zip((.13,.5,.84),("Stop ≤","Uncertain","Pass ≥")):
    b.text(x,1.08,label,transform=b.transAxes,ha="center",fontsize=12,weight="bold")
for v,i in zip(rows,y):
    a.text(v["candidate_blocks"]+130,i,f'{v["candidate_blocks"]:,}',va="center",weight="bold",fontsize=12)
    if i!=1:b.axhspan(i-.4,i+.4,color="#F0F5FA")
    lo=v["planning"]["maximum_for_stop"]
    hi=v["planning"]["minimum_successes"]
    for x,t,c in zip((.13,.5,.84),(lo,f"{lo+1}–{hi-1}",hi),(orange,grey,teal)):
        b.text(x,i,str(t),ha="center",va="center",weight="bold",color=c,fontsize=13)
fig.text(.045,.2,"What the thresholds mean",fontsize=11.5,weight="bold")
fig.text(.045,.128,"In a hypothetical 200-block pilot, pass uses verified successes and stop includes all unresolved cases.",fontsize=11.5,color=grey)
fig.text(.045,.064,"No pilot was drawn. No blocks have cleared independent review. The target remains 1,728 blocks after retirement.",fontsize=11,color=grey)
fig.savefig(root/"qualification.png",dpi=120,facecolor="white")
