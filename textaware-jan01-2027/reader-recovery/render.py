"""ReportLab source for the aggregate-only research brief. Requires no private records."""
import csv
import gzip
import json
import math
from pathlib import Path
from statistics import median

from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from reportlab.pdfbase.pdfmetrics import stringWidth

D=Path(__file__).resolve().parent
doc=json.loads((D/"summary.json").read_text())
M=[doc["seeds"][x] for x in ("42","43")]
records=list(csv.DictReader((D/"fit-metrics.csv").open()))
with gzip.open(D/"device-samples.csv.gz","rt") as f:
    samples=list(csv.DictReader(f))
N,T,V,O,gray,muted,pale,white="#172B45","#007267","#4255A4","#AC491E","#40566F","#526A7D","#DAE4E9","#FFFFFF"
lime="#DDF4EA"
W,H=960,590
c=Canvas(str(D/"TextAware-reader-recovery.pdf"),pagesize=(W,H),pageCompression=1,invariant=True)
c.setTitle("SoftWhere TextAware | Reader recovery and Flickr30k eligibility")
c.setAuthor("SoftWhere research team")
repo="https://github.com/engichang1467/softwhere"
reg=repo+"/issues/73#issuecomment-8275132746"
rev=repo+"/blob/"+doc["source_revision"]
B="Helvetica-Bold"
R="Helvetica"
C="Courier"

def rect(x,y,w,h,col):
    c.setFillColor(HexColor(col))
    c.rect(x,H-y-h,w,h,stroke=0,fill=1)


def rule(x,y,u,v,col=pale,w=1):
    c.setStrokeColor(HexColor(col))
    c.setLineWidth(w)
    c.line(x,H-y,u,H-v)


def label(x,y,s,size=13,col=N,font=R,align="left",span=None):
    s=str(s)
    length=stringWidth(s,font,size)
    if span is not None:
        assert length<=span+.1,(s,length,span)
    start=x-{"left":0,"center":length/2,"right":length}[align]
    assert start>=0 and start+length<=W and y<H
    c.setFillColor(HexColor(col));c.setFont(font,size)
    c.drawString(start,H-y,s)


def link(x,y,s,url,size=11):
    w=stringWidth(s,B,size)
    label(x,y,s,size,T,B)
    rule(x,y+2,x+w,y+2,T,.45)
    c.linkURL(url,(x,H-y-4,x+w,H-y+size+1),relative=0,thickness=0)


def head(num,topic,title,sub):
    rect(0,0,W,H,white)
    rect(0,0,W,6,T)
    label(42,37,"SOFTWHERE     /     TEXTAWARE",11.5,T,B)
    label(918,37,f"{topic.upper()}     /     0{num}",11.5,muted,B,"right")
    label(42,82,title,28,N,B,span=876)
    label(42,110,sub,14,gray,span=876)
    rule(42,131,918,131)


def end(num,links):
    rule(42,541,918,541)
    x=42
    for desc,url in links:
        link(x,565,desc,url,10.5);x+=stringWidth(desc,B,10.5)+22
    label(918,565,f"1 JAN 2027      /      {num} OF 5",10.5,muted,B,"right")
    c.showPage()


def note(y,tag,lines):
    rect(42,y,876,31+len(lines)*17,"#F0F5F9")
    rect(42,y,4,31+len(lines)*17,T)
    label(57,y+20,tag,12,T,B)
    for i,t in enumerate(lines):
        label(57,y+39+17*i,t,12.6,gray,span=842)


def table(x,y,widths,headers,rows,ht=29,fs=12.5):
    xs=[x+sum(widths[:i]) for i in range(len(widths))]
    for j,row in enumerate([headers]+rows):
        sy=y+j*ht
        rect(x,sy,sum(widths),ht,N if j==0 else ("#EFF4F8" if j%2 else white))
        for i,(a,w,v) in enumerate(zip(xs,widths,row,strict=True)):
            col=white if not j else (N if i==0 else gray)
            label(a+10 if i==0 else a+w-10,sy+ht*.655,v,fs-1 if not j else fs,
                  col,B if i==0 or not j else R,"left" if i==0 else "right",w-19)
    rule(x,y+ht*(len(rows)+1),x+sum(widths),y+ht*(len(rows)+1))


def legend(x,y,labels,cols,delta=85):
    for i,(s,col) in enumerate(zip(labels,cols)):
        rect(x+i*delta,y-8,16,4,col)
        label(x+i*delta+21,y,s,11,col,B)


def axis(x,y,w,h,title,xticks,yticks,xx,yy,datasets,base=None):
    label(x-3,y-23,title,14,N,B,span=w+13)
    for t,txt in yticks:
        p=y+h-h*yy(t)
        rule(x,p,x+w,p,pale,.7)
        label(x-8,p+3,txt,10,muted,R,"right")
    for t,txt in xticks:
        a=x+xx(t)*w
        label(a,y+h+18,txt,10,muted,R,"center")
    if base is not None:
        yp=y+h-h*yy(base)
        c.setDash(3,3);rule(x,yp,x+w,yp,O,1.1);c.setDash()
    for values,col,weight in datasets:
        trace=c.beginPath()
        for i,(u,v) in enumerate(values):
            assert -.0001<=xx(u)<=1.0001 and -.0001<=yy(v)<=1.0001,(title,u,v,xx(u),yy(v))
            (trace.moveTo if i==0 else trace.lineTo)(x+w*xx(u),H-y-h+h*yy(v))
        c.setLineWidth(weight);c.setStrokeColor(HexColor(col));c.drawPath(trace)


head(1,"Recovery verdict","Both frozen-selector readers passed recovery",
     "A four-chip check of Qwen3-4B-Instruct-2507 at K72. Reader fitting is complete. Selector updates remain at zero.")
for x,number,caption in [(42,"2 / 2","Final checkpoints reloaded"),(333,"128","Updates per reader"),(625,"32,768","Directed examples per reader")]:
    label(x,182,number,32,T,B)
    label(x,205,caption,13,muted)
label(42,244,"Exact replay and valid geometry are separate checks",16,N,B)
table(42,261,[210,163,155,185,163],["Checkpoint","B42 exact","B42 valid","B43 exact","B43 valid"],
      [[name,*[f'{m["checks"][i][field]}/6' for m in M for field in ("parity","valid")]]
       for i,name in enumerate(("Fresh initialization","Cold update 1","Cold update 128"))],32,13)
label(42,416,"Each check used the same six expressions on one engineering photo. Both readers went from zero to six valid boxes.",13,gray)
label(42,437,"Native generation, precomputed media and repeated replay agreed through generated IDs and raw token logits.",13,gray)
note(457,"What remains unknown",["A valid box can point to the wrong object. No target IoU, visual dependence or held-out gain was established.",
     "Keep Issues #80 and #76 on hold until a separate, independently eligible population is available."])
end(1,[("Research tracker",repo+"/issues/73"),("Registered design",reg),("Reader protocol",rev+"/docs/textaware-reader-only.md")])

head(2,"Training dynamics","Loss fell, and both readers clipped on 127 of 128 updates",
     "Only the projector, nine gated blocks and marker learned. Each run used 120 FP32 trainable tensors and BF16 compute.")
colors=[T,V]
data=[[v for v in records if v["seed"]==str(s)] for s in (42,43)]
def series(key):
    return [[(int(v["update"]),float(v[key])) for v in ds] for ds in data]
legend(755,155,["B42","B43"],colors)
xt=[(i,str(i)) for i in [1,32,64,96,128]]
xf=lambda i:(i-1)/127
def roll(ds):
    return [(i,sum(y for _,y in ds[max(0,i-8):i])/min(i,8)) for i,_ in ds]
yl=series("loss");yg=series("grad_norm")
ymax=max(3.2,math.ceil(max(t for a in yl for _,t in a)*10)/10+.05)
axis(76,195,376,164,"Answer loss in nats, trailing 8 updates",xt,[(x,str(x)) for x in (1,1.5,2,2.5,3)],xf,
     lambda v:(v-.9)/(ymax-.9),[(roll(t),color,2) for t,color in zip(yl,colors)])
axis(540,195,373,164,"Gradient norm before clipping, log scale",xt,[(x,str(x)) for x in (1,10,100,500)],xf,
     lambda v:(math.log10(v)+1)/(math.log10(500)+1),[(t,color,1.05) for t,color in zip(yg,colors)],base=1.)
for x in (264,728):label(x,394,"Optimizer update",11,muted,R,"center")
table(42,413,[161,172,170,194,179],["Reader","First 8 mean CE","Last 8 mean CE","Median norm","Maximum norm"],
      [[f"B{s}",f"{m['first8']:.4f}",f"{m['last8']:.4f}",f"{m['median_norm']:.2f}",f"{m['max_norm']:.2f}"] for s,m in zip((42,43),M)],24,12)
label(42,511,"The dashed line marks the clip threshold of 1.0. Both projector gradients began at zero and turned positive by update 2.",12.5,gray)
label(42,529,"The loss is measured on fit examples. Shared data, optimization and clipping preclude an independent accuracy comparison.",12.5,gray)
end(2,[("Code and tests",repo+"/pull/138"),("Answer-only objective",rev+"/tools/frozen_b.py"),("Initialization evidence",repo+"/issues/131#issuecomment-8277002598")])

head(3,"Time and memory","Device memory peaked below 28 GiB in the samples",
     "One four-chip v6e host ran the readers sequentially. Reported rates count directed training examples.")
legend(697,154,["TPU 0","TPU 1","TPU 2","TPU 3"],[T,V,O,muted],58)
for index,x in enumerate((76,540)):
    seed=str(42+index)
    group=[v for v in samples if v["seed"]==seed and v["start_update"]=="1"]
    tracks=[]
    for chip,col in enumerate([T,V,O,muted]):
        trace=sorted([(float(i["elapsed_s"])/60,float(i["HBM_GiB"])) for i in group if i["chip"]==str(chip)])
        tracks.append((trace,col,1))
    limit=85
    axis(x,194,375,144,f"B{seed}    /    sampled HBM in GiB",[(t,str(t)) for t in (0,20,40,60,80)],
         [(t,str(t)) for t in (0,8,16,24,32)],lambda v:v/limit,lambda v:v/32,tracks)
    label(x+187,377,"Minutes from resumed fit launch",11,muted,R,"center")
table(42,391,[124,125,146,140,156,185],
    ["Reader","Fit wall","Per update*","Examples/s*","Max HBM","Median duty by chip"],
    [[f"B{key}",f"{v['fit_wall_s']/60:.1f} min",f"{v['median_step_s']:.2f} s",
      f"{v['examples_per_s']:.2f}",f'{max(x["max_GiB"] for x in doc["samples"][key]):.2f} GiB',
      f'{min(x["median_duty"] for x in doc["samples"][key]):.1f} - {max(x["median_duty"] for x in doc["samples"][key]):.1f}%']
      for key,v in doc["seeds"].items()],24,12)
label(42,484,"* Median step time and rates from summed step durations exclude startup and checkpoint writes. Fit wall includes both fit jobs.",12,gray)
label(42,504,"The table uses both fit launches. Traces show only the resumed launch. Chip lines often overlap. Sampled peaks are lower bounds.",12,gray)
label(42,524,"Median TensorCore counters ranged from 1.53% to 1.65% across chips. Duty cycle and HBM occupancy measure different things.",12,gray)
end(3,[("Training schedule",rev+"/tools/frozen_b.py"),("Initial checkpoint test",repo+"/pull/138#issuecomment-8277242359")])

head(4,"Data decision","Changing only the wording recovered 912 candidate blocks",
     "Flickr30k Entities, training annotations only. The same objects can have several existing descriptions.")
data=json.loads((D/"conditions.json").read_text())
assert data["released"]==data["photos_opened"]==data["role_assignments"]==0
label(42,161,"Two lexical words per phrase and four overlapping sites per target",16,N,B)
label(42,186,"Each cell shows candidate blocks and the minimum verified successes needed in a hypothetical 200-block pilot.",13,gray)
def cell(a):
    need=a["test"]["minimum_successes"]
    return f'{a["blocks"]:,}  /  '+(f"{need} of 200" if need else "cannot pass")
table(42,206,[192,220,242,222],["Photo reservation","Exact pair & wording","Same objects, other wording","Any eligible pair"],
      [[str(r)+"%"]+[cell(data["rows"][f"four_sites_{r}"][k]) for k in ("fixed","same_entities","any_pair")]
       for r in (0,10,20)],34,13)
label(42,374,"With no simulated reserve, allowing alternative wording for the fixed objects increases supply from 1,962 to 2,874.",13,gray)
label(42,396,"Letting the objects change as well gives 4,807 candidates. This changes which objects are represented in the study.",13,gray)
label(42,418,"The target is 1,728 independent blocks after retiring 200. The one-sided 95% limits assume uniform sampling without replacement.",12.5,gray)
note(452,"Keep enrollment closed",["The release provides human boxes. The Flickr masks described in GLaMM were generated from boxes with HQ-SAM.",
    "Resolve image use, independent mask evidence, standalone meaning and connected duplicates before a real draw."])
end(4,[("Matched analysis",repo+"/pull/137#issuecomment-8277166812"),("Illinois distribution","https://shannon.cs.illinois.edu/DenotationGraph/data/"),("Flickr30k Entities","https://bryanplummer.com/Flickr30kEntities/"),("GLaMM method","https://arxiv.org/html/2311.03356v3")])

head(5,"Reproduction","What the two checkpoint hashes establish",
     "Both 128-update checkpoints were reloaded into fresh processes. Each corresponds to 8,192 microsteps.")
label(42,159,"Terminal SHA-256 commitments",15,N,B)
for j,m in enumerate(M):
    y=181+j*29
    rect(42,y-12,876,24,"#F0F5F9")
    label(52,y+4,"B"+str(j+42),12,T,B)
    label(105,y+4,m['checkpoint'],13,N,C)
label(42,266,"Model and data",14,T,B)
label(42,286,"Qwen3-4B-Instruct-2507, image-only B, 154 and 518 pixel views, four maps, K72, NMS distance 2.",13,gray)
label(42,306,"15,262 fit images, 108,472 expressions, 46,717 pairs. Both seeds passed 93,434 directed suffix checks.",13,gray)
label(42,333,"Optimization and recovery",14,T,B)
label(42,353,"AdamW, peak LR 0.0001, 3% warmup, cosine to 0.000001, no decay, clip 1.0, four ranks, 64 accumulated microbatches.",12.5,gray)
label(42,373,"FP32 master weights, optimizer moments, scheduler, source pins, selected sites and selector fingerprints were checked.",12.5,gray)
label(42,393,"Exact recovery does not establish equivalence to an uninterrupted training trajectory or success on independent data.",12.5,gray)
label(42,420,"Decision order",14,T,B)
label(42,440,"First test visual content dependence on a qualified panel. Require four positive lower bounds across the two readers.",12.5,gray)
label(42,460,"Then test question-specific headroom on a disjoint panel. Require all ten comparisons, including the best shared layout.",12.5,gray)
label(42,480,"Neither gate was scored. Leave learned selector optimization paused and require a separate decision before Issue #77.",12.5,gray)
label(42,516,"Tested revision    "+doc["source_revision"],11.5,muted,C)
end(5,[("Issue #73",repo+"/issues/73"),("Reader preparation",repo+"/pull/138"),("Visual gate",repo+"/issues/80"),("Menu gate",repo+"/issues/76"),("Base model","https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507")])
c.save()
