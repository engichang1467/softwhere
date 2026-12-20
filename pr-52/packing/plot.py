"""Rebuild the synthetic comparison from the two aggregate CSV files and checks."""
from pathlib import Path
import json
import sys
import hashlib
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D

P = Path(__file__).resolve().parent
def table(name):
    with (P / ("packing-"+name+".csv")).open() as f:
        return list(csv.DictReader(f))

# Optional comparison to the original primary archive supplied as a directory.
if len(sys.argv)>1:
    ref=Path(sys.argv[1])
    data=(ref/"SHA256SUMS").read_bytes()
    assert hashlib.sha256(data).hexdigest()=="8c720327ea3e83adb063d73f12ae9a388683bd1499b09cf2d5f75ab030e887b2"
    checks={row.split("  ")[1]:row.split("  ")[0] for row in data.decode().splitlines()}
    for name in ("runs.csv","study.json","profiles.csv","captures.csv"):
        assert hashlib.sha256((ref/name).read_bytes()).hexdigest()==checks[name]
    study=json.loads((ref/"study.json").read_bytes())
    with (ref/"runs.csv").open(newline="") as f:
        primary=list(csv.DictReader(f))
    assert len(primary)==len(study["measurements"])==22
    for x,y in zip(primary,study["measurements"],strict=True):
        assert x["commit"]==study["commit"]=="215fe2b3264f0a80b0f2140b8af7b47de0fe5f95"
        assert x["lock_sha256"]==study["sources"]["uv_lock_sha256"]
        assert (int(x["seed"]),x["role"],x["wandb_url"])==(y["seed"],y["role"],y["run"])
    print("Pinned primary run counts, revisions, lock and W&B IDs verified")
facts = json.loads((P/"packing-checks.json").read_bytes())
rows, blocks = table("cells"), table("blocks")
assert __debug__ and len(rows)==16 and len(blocks)==256
metrics = {x["seed"]: x["metrics"] for x in facts["jobs"]}
key = lambda r: (int(r["seed"]),int(r["k"]),int(r["rank"]))
assert list(map(key,rows))==[(s,k,i) for s in (42,43) for k in (64,72) for i in range(4)]
count=0
for r in rows:
    s,k,i = key(r)
    metric = metrics[s]
    b = [x for x in blocks if key(x)==key(r)]
    assert [int(x["block"]) for x in b] == list(range(1,17))
    val = lambda h: float(r[h+"_us"])
    assert all(abs(val(h)-metric[f"k{k}_r{i}/{h}_us"])<1e-7 for h in ("dense","eager","lookup"))
    for arm in ("dense","eager"):
        wins=sum(float(x["lookup_us"])<float(x[arm+"_us"]) for x in b)
        assert wins==int(r[arm+"_wins"])
        assert abs(float(r["vs_"+arm+"_pct"]) - 100*(1-val("lookup")/val(arm)))<1e-6
        ok=(wins>=13 and 20*val("lookup")<=19*val(arm)+1e-8)
        assert ok==bool(int(r[arm+"_pass"]))
        count+=ok
assert count==facts["pass_count"]
assert facts["certified"]==(count==32 and all(r["backend_proof"] for r in facts["jobs"]))
ink, muted, pale, hair="#112C45","#486477","#EFF4F6","#CFDCE2"
teal, rust, blue="#006959","#A34423","#225AA8"
matplotlib.rcParams.update({"font.family":"DejaVu Sans","pdf.fonttype":42})
fig=plt.figure(figsize=(14.6,10.6),facecolor="white")
def tx(x,y,txt,pt=11,cl=ink,b=False,h="left"):
    fig.text(x,y,txt,fontsize=pt,color=cl,weight="bold" if b else "normal",ha=h,va="center")
def bar(x,y,w,h,c):
    fig.add_artist(Rectangle((x,y),w,h,facecolor=c,edgecolor="none",transform=fig.transFigure,zorder=0))
def line(y):
    fig.add_artist(Line2D([.044,.954],[y,y],color=hair,lw=.8,transform=fig.transFigure))
bar(.044,.946,.010,.014,teal)
tx(.063,.953,"SOFTWHERE     /     52       EXPLORATORY  PROJECTION  TEST",10,teal,True)
tx(.952,.953,"SYNTHETIC    /    v6e-4    /    BATCH 1",10,muted,True,"right")
title=("Compiled packing cleared the component check" if facts["certified"]
       else "Compiled packing fell short of the component criterion")
tx(.043,.895,title,22,ink,True)
tx(.045,.85,"Inputs are already on device. Times cover projection, position and site selection through synchronization, before prefix tokens.",11.5,muted)
tx(.046,.796,"TPU assignment",10,muted,True)
tx(.410,.796,"Median time in µs",10,muted,True,"center")
tx(.645,.796,"Lookup vs dense",10,muted,True,"center")
tx(.858,.796,"Lookup vs eager",10,muted,True,"center")
xx=[.049,.131,.212,.31,.407,.507,.623,.717,.837,.931]
for i,label in enumerate(["Seed","K","Rank","Dense","Eager","Lookup","Saving","Wins","Saving","Wins"]):
    tx(xx[i],.761,label,10.7,ink,True,"left" if i==0 else "right")
line(.740)
for j,r in enumerate(rows):
    y=.717-j*.0315-(j//4)*.011
    if j%2==0:
        bar(.043,y-.0145,.91,.029,pale)
    if j%4==0 and j>0:
        line(y+.022)
    s,k,i = key(r)
    tx(xx[0],y,str(s) if i==0 else "",10.8,ink,True)
    tx(xx[1],y,str(k) if i==0 else "",10.8,ink,True,"right")
    tx(xx[2],y,str(i),10.8,muted,False,"right")
    for a,arm in enumerate(("dense","eager","lookup")):
        tx(xx[a+3],y,f"{float(r[arm+'_us']):,.1f}",10.8,blue if a==2 else ink,a==2,"right")
    for a,arm in enumerate(("dense","eager")):
        pct=float(r["vs_"+arm+"_pct"])
        wins=int(r[arm+"_wins"])
        good=int(r[arm+"_pass"])
        c=teal if good else (rust if pct<0 else ink)
        tx(xx[6+2*a],y,f"{pct:+.1f}%".replace("-","−"),10.6,c,good,"right")
        tx(xx[7+2*a],y,f"{wins}/16",10.6,c,good,"right")
line(.185)
tx(.046,.154,f"{count} of 32 comparisons met both speed thresholds.",12,teal,True)
backend = sum(r["backend_proof"] for r in facts["jobs"])
tx(.95,.154,f"Separate cold HLO audit passed for {backend} of 2 seeds",10.8,muted,True,"right")
tx(.046,.115,"Positive values favor lookup. Each comparison needs at least 5% lower p50 across 96 inputs and 13 strict wins in 16 matched blocks.",10.5)
tx(.046,.085,"Dense projects the full grid. Eager packs selected pixels in FP32. Lookup compiles the row lookup, gather and packing for each width.",10.5,muted)
tx(.046,.055,"All 32 comparisons must pass. These component times exclude selection scoring, the transformer and the mask. The primary decision is unchanged.",10.5,muted)
fig.savefig(P/"packing-components.png",dpi=158)
fig.savefig(P/"packing-components.pdf",metadata={"CreationDate":None,"ModDate":None})
plt.close(fig)
print("Checked all 16 cells and 256 matched blocks. Passing comparisons",count)
