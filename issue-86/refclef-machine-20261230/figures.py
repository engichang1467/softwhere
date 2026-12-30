"""Issue 86 public report. Consumes only the reconciled aggregate JSON."""
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter
import numpy as np
from pathlib import Path
import json,sys
from collections import Counter

dst=Path("public")
dst.mkdir(exist_ok=True)
q=json.loads((dst/"counts.json").read_text())
n=q["counts"]["luna_verify"]
r=q["routing"]["route"]
p=Counter(q["photo_passes"])
a=q["accepted"]
usd=q["settled_nano"]/1e9
k=q["finished"]
held=q["permanent_nano"]/1e9
refused=sum(q["refusals"].values())
lost=q["lost"]
assert q["replaced"]==lost and lost<=10
assert n==7776 and r==q["counts"].get("astra_verify",0) and k==3*(n+r)
assert a+q["withheld"]==n and sum(p.values())==n//2
ink="#122F43"; teal="#007B73"; blue="#3565BD"; red="#AA4720"; gray="#52697A"; light="#E5ECEF"
fmt=lambda z:f"{z:,}"
pct=lambda z,b:f"{100*z/b:.1f}%" if b else "n/a"
mpl.rcParams.update({"text.parse_math":False,"font.family":"DejaVu Sans","font.size":12,"text.color":ink,"axes.labelcolor":ink,"axes.titlecolor":ink,"xtick.color":gray,"ytick.color":ink,"axes.edgecolor":light,"axes.spines.top":False,"axes.spines.right":False})
def head(i,t,d):
    f=plt.figure(figsize=(13,7.8),facecolor="white")
    f.text(.048,.94,f"SOFTWHERE    /    TEXTAWARE       •       ISSUE 86      /      {i:02d}",color=teal,fontsize=11,fontweight="bold")
    f.text(.048,.87,t,fontsize=23,fontweight="bold")
    f.text(.048,.818,d,color=gray,fontsize=13)
    return f
def save(f,name,caption):
    f.text(.048,.047,caption,color=gray,fontsize=11)
    f.savefig(dst/(name+".png"),dpi=142,facecolor="white")
    plt.close(f)
def bars(ax,labels,values,base,colors):
    ys=np.arange(len(labels))[::-1];ax.set_yticks(ys,labels);ax.tick_params(length=0,pad=7)
    ax.set_xlim(0,base*1.43);ax.set_xticks([])
    for s in ax.spines.values():s.set_visible(False)
    ax.barh(ys,[base]*len(labels),color=light,height=.55)
    ax.barh(ys,values,color=colors,height=.55)
    for y,v in zip(ys,values):
        ax.text(base*1.04,y,fmt(v)+"   "+pct(v,base),va="center",fontsize=11,fontweight="bold")
def lab(f,x,y,title):
    f.text(x,y,title,fontsize=14,fontweight="bold")
f=head(1,"What qualified under the machine rule?",f"{n:,} expressions reviewed in pairs. Each photo requires two qualifying expressions.")
lab(f,.048,.73,"Expressions   /   7,776");lab(f,.535,.73,"Photographs   /   3,888")
bars(f.add_axes([.19,.29,.31,.395]),["Reviewed","Rechecked","Qualified","Withheld"],[n,r,a,n-a],n,[ink,blue,teal,red])
bars(f.add_axes([.665,.29,.30,.395]),["Reviewed","Two pass","One passes","Neither"],[n//2,p["2"],p["1"],p["0"]],n//2,[ink,teal,blue,red])
f.text(.05,.18,f"{k:,} review slots     •     {q['locked']:,} blind records before disclosure     •     {n+r:,} marked slots",fontsize=14,fontweight="bold")
save(f,"01-coverage","Rechecked is a subset of reviewed. No substitutions. Machine qualification cannot release either scientific panel.")

f=head(2,"Which expressions went to Astra?",f"Luna screened {n:,} descriptions. The union of four frozen flags sent {r:,} ({pct(r,n)}) to an isolated second review.")
lab(f,.048,.73,"Routing flags   /   overlap allowed");lab(f,.546,.73,"Qualification on routed cases")
cl=["Non-unique","Confidence < 0.80","Margin < 0.25","Clicks within 3%","Union"]
bars(f.add_axes([.205,.215,.313,.455]),cl,[q["routing"][j] for j in ("nonunique","low_confidence","low_margin","near","route")],n,[blue]*4+[ink])
pairs=Counter(q["paired"])
bars(f.add_axes([.674,.215,.305,.455]),["Both pass","Luna only","Astra only","Both held"],[pairs[j] for j in ("pass/pass","pass/hold","hold/pass","hold/hold")],max(1,r),[teal,red,blue,gray])
f.text(.05,.13,f"Routed eligibility agreement    {pct(q['agreement'].get('eligibility',0),r)}       •       Wording agreement    {pct(q['agreement'].get('describe',0),r)}",fontsize=13,fontweight="bold")
save(f,"02-routing","Rechecks target uncertainty. Agreement on this subset cannot measure the overall error rate or establish model superiority.")

f=head(3,"How did marked decisions relate to blind clicks?","Counts link each blind click to its own marked decision. Qualification requires an accepted on-target point.")
ys=["own","companion","neither","no_point"];xs=["accept","multiple","unidentifiable","mismatch","invalid","tie","withheld_refusal"]
cmap=LinearSegmentedColormap.from_list("hold",["#FAEFE9",red])
for i,(m,total) in enumerate([("luna",n),("astra",r)]):
    ax=f.add_axes([.146+.49*i,.33,.331,.34])
    mat=np.array([[q["transitions"][m].get(y+"/"+x,0) for x in xs] for y in ys])
    assert mat.sum()==total
    fractions=mat/np.maximum(mat.sum(1,keepdims=True),1)
    ax.imshow(fractions,aspect="auto",cmap=cmap,vmin=0,vmax=1)
    ax.add_patch(mpl.patches.Rectangle((-.5,-.5),1,1,facecolor=teal))
    ax.set_xticks(range(len(xs)),["Accept","Multiple","Unclear","Mismatch","Invalid","Tie","Refusal"],rotation=34,ha="right")
    ax.set_yticks(range(4),["Target","Companion","Neither","No point"]);ax.tick_params(length=0,labelsize=11)
    ax.set_title(f"{m.title()}    /    {total:,}",fontsize=15,pad=16,fontweight="bold",loc="left")
    for j,y in enumerate(ys):
        for l,x in enumerate(xs):
            ax.text(l,j,fmt(mat[j,l]),ha="center",va="center",fontsize=11,fontweight="bold",color="white" if fractions[j,l]>.55 or (j==0 and l==0) else ink)
    f.text(.05+.49*i,.146,f"{mat[1:,0].sum():,} marked accepts lacked a prior target hit.",color=red,fontsize=12,fontweight="bold")
save(f,"03-verification","Teal indicates the only potentially eligible cell. Rust shading is normalized within each row. This descriptive comparison cannot show causality.")

f=head(4,"Which descriptions did the rule withhold?", "Withheld share within each group. The two expressions on a photo are related observations.")
lab(f,.05,.728,"Luna wording category");lab(f,.54,.728,"Target-mask share of the photograph")
for x,d,keys,names in [(.17,q["words"],["neither","fine","location","both","tie"],["Neither","Fine detail","Location","Both","Tie"]),
                       (.648,q["sizes"],["under_1","1_to_10","10_plus"],["Below 1%","1 to <10%","10% or more"])]:
    ax=f.add_axes([x,.23,.345,.43])
    rows=[(label,u.get("hold",0),sum(u.values())) for key,label in zip(keys,names) if (u:=d.get(key))]
    y=np.arange(len(rows))[::-1]
    ax.set_yticks(y,[w[0] for w in rows]);ax.set_xlim(0,168);ax.tick_params(length=0)
    ax.barh(y,[100]*len(y),height=.46,color=light)
    ax.barh(y,[100*v/b for _,v,b in rows],height=.46,color=red)
    ax.set_xticks([0,50,100],["0%","50%","100%"])
    for j,(_,v,b) in zip(y,rows):ax.text(103,j,f"{pct(v,b)}\n{v:,} of {b:,}",va="center",fontsize=10.5)
    for s in ax.spines.values():s.set_visible(False)
save(f,"04-exceptions","All descriptions remain in the denominator. Area uses the full-resolution mask, including any holes. These groups are exploratory.")

f=head(5,"How much of the budget did the review use?",f"Settled estimate   ${usd:.4f}    •    Missing   {lost}    •    Refusals   {refused}    •    Holds   ${held:.6f}")
ax=f.add_axes([.1,.225,.555,.475]);curve=np.array([[0,0,0]]+q["curve"])
ax.plot(curve[:,0],curve[:,2]/1e9,color=red,label="Running peak with holds",linewidth=2.1)
ax.plot(curve[:,0],curve[:,1]/1e9,color=teal,label="Settled estimate",linewidth=2.3)
ax.set_xlim(0,k);ax.set_ylim(bottom=0);ax.yaxis.set_major_formatter(FuncFormatter(lambda x,p:"$"+format(x,".0f")))
ax.xaxis.set_major_formatter(FuncFormatter(lambda x,p:format(int(x),",")))
ax.set_xlabel("Terminal review slots",labelpad=10);ax.grid(axis="y",color=light);ax.legend(frameon=False,fontsize=10,loc="upper left")
for j,(title,value) in enumerate([("TOTAL CAP","$200.00"),("AFTER RESERVES",f"${200-usd-held:.2f}"),("PER 1,000 PHOTOS",f"${1000*usd/3888:.2f}")]):
    f.text(.71,.676-.181*j,title,color=gray,fontsize=10,fontweight="bold")
    f.text(.71,.61-.181*j,value,color=ink,fontsize=20,fontweight="bold")
save(f,"05-spend","Token accounting includes cache charges and reasoning once. Excludes hosting, taxes and credits. Uncertain charges remain reserved.")
