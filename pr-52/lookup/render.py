"""Reproduce the standalone pages from the verified aggregate export."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.backends.backend_pdf import PdfPages
from check import read, audit
import json
import sys

P=Path(__file__).resolve().parent
D=Path(sys.argv[1]).resolve()
D.mkdir(parents=True,exist_ok=True)
if P==D:
    raise RuntimeError("Render into another directory to preserve the original checksums")
audit()
study=json.loads((P/"study.json").read_text())
rows=read("timing");blocks=read("blocks");controls=read("controls");profiles=read("profiles")
sessions=study["settings"]["order"]
names=["soft_rank72","soft_full64","soft_skip64","soft_native72","matched64","matched72","grid64","grid72"]
labels=["Rank 72","Full 64","Skip 64","Native 72","Matched 64","Matched 72","Grid 64","Grid 72"]
data={(r["session"],r["method"]):r for r in rows}
ink, muted, pale, hair="#112C45","#486477","#EFF4F6","#CFDCE2"
teal, rust, blue="#006959","#A34423","#225AA8"
colors=("#19538B","#4075B3","#C3582F","#823C57")
matplotlib.rcParams.update({"font.family":"DejaVu Sans","pdf.fonttype":42,"axes.unicode_minus":True})
def text(x,y,t,sz=11,c=ink,b=False,ha="left"):
    fig.text(x,y,t,fontsize=sz,color=c,weight="bold" if b else "normal",ha=ha,va="center")
def box(x,y,w,h,c):
    fig.add_artist(Rectangle((x,y),w,h,facecolor=c,edgecolor="none",transform=fig.transFigure,zorder=0))
def line(x1,x2,y,c=hair,lw=.8):
    fig.add_artist(Line2D([x1,x2],[y,y],color=c,lw=lw,transform=fig.transFigure,zorder=1))
def dot(x,y,c,r=5):
    fig.add_artist(Line2D([x],[y],color=c,marker="o",ms=r,transform=fig.transFigure,zorder=2))
def signed(v,n=2):
    return f"{v:+.{n}f}".replace("-","−")
def page(n,title,sub):
    global fig
    fig=plt.figure(figsize=(15,10.35),facecolor="white")
    box(.045,.947,.009,.014,teal)
    text(.064,.954,"SOFTWHERE     /     52       COMPILED PATCH PACKING",10,teal,True)
    text(.954,.954,f"T P U    v 6 e    /    B A T C H    1         {n}  OF  5",9.4,muted,True,"right")
    text(.044,.898,title,22.5,ink,True)
    text(.045,.849,sub,12,muted)
    line(.045,.955,.815)
def finish(filename,lines):
    line(.045,.955,.145)
    for j,(t,c,b) in enumerate(lines):
        text(.045,.117-.032*j,t,11 if b else 10.7,c,b)
    pdf.savefig(fig)
    fig.savefig(D/(filename+".png"),dpi=158)
    plt.close(fig)
def median(x):
    return float(np.median(list(x)))
def color(t):
    return teal if t>0 else rust if t<0 else ink
pdf=PdfPages(D/"compiled-packing.pdf",metadata={"CreationDate":None,"ModDate":None,
       "Title":"SoftWhere 52 | Compiled packing on the batch-one mask path"})
q=study["passed_sessions"]
count=sum(v==4 for v in q.values());total=sum(q.values())
page(1,f"{count} of 8 policies cleared the incremental latency test",
     "Median time saved by compiled packing versus dense projection. Both paths use the bounded mask. Positive values favor lookup.")
text(.046,.765,"Selection policy",11,muted,True)
cols=[.32,.476,.632,.788]
for j,s in enumerate(sessions):text(cols[j],.765,s,12,ink,True,"center")
text(.949,.765,"Passes",11,muted,True,"right")
for i,m in enumerate(names):
    y=.697-.0705*i
    if i==4:line(.044,.954,y+.036)
    text(.046,y,labels[i],13,ink,i<4)
    for j,s in enumerate(sessions):
        r=data[s,m];v=float(r["saving_pct"]);met=int(r["met"]);wins=int(r["wins"])
        cell="#CEE9E2" if met else "#FBEADF" if v<0 else "#EDF2F7"
        box(cols[j]-.074,y-.032,.148,.063,cell)
        text(cols[j],y+.011,signed(v)+"%",12.5,teal if met else color(v),True,"center")
        text(cols[j],y-.013,f"{wins} / 16 wins",9,muted,False,"center")
    text(.949,y,str(q[m])+" / 4",12.3,teal if q[m]==4 else ink,True,"right")
finish("01-incremental",[
    (f"{total} of 32 cells reached both thresholds. Each policy needs four passes.",ink,True),
    ("Each pass requires ≥5% lower pooled p50 and ≥13 strictly faster block medians. Orange cells indicate a slower p50.",muted,False),
    ("Sessions reuse 256 calibration scenes and rotate blocks between chips. No official validation data entered this experiment.",muted,False)])
page(2,"How much time did packing save per mask?",
     "Median of 16 paired block differences in milliseconds. Thin lines show descriptive 95% bootstrap intervals. Right of zero favors lookup.")
deltas=[float(r[k]) for r in rows for k in ("lower_ms","upper_ms")]
limit=max(.1,max(abs(x) for x in deltas)*1.08)
def scale(x):return .586+x/limit*.356
for x in np.linspace(-limit,limit,5):
    u=scale(x)
    box(u,.173,.0012,.565,muted if abs(x)<1e-9 else hair)
    text(u,.757,(signed(x) if abs(x)>1.e-9 else "0")+" ms",10.3,muted,False,"center")
for j,s in enumerate(sessions):
    dot(.285+j*.165,.789,colors[j],6.5);text(.296+j*.165,.789,s,10.7,colors[j],True)
for i,m in enumerate(names):
    y=.697-.0692*i
    text(.046,y,labels[i],12,ink,i<4)
    if i:line(.045,.954,y+.0346)
    for j,s in enumerate(sessions):
        r=data[s,m];dy=y+.0165-.011*j
        a,x,z=[scale(float(r[k])) for k in ("lower_ms","block_delta_ms","upper_ms")]
        line(a,z,dy,colors[j],1.3);dot(x,dy,colors[j],4.7)
finish("02-intervals",[
    ("Each interval describes one session. Repeated scenes prevent treating the four sessions as independent.",ink,True),
    ("Each draw resamples 16 whole blocks with replacement within one session. We used 20,000 draws and seed 42. Intervals are unadjusted.",muted,False),
    ("The screen uses the pooled request p50 and the number of faster blocks. An interval above zero alone cannot qualify a path.",muted,False)])
page(3,"Tail latency and first-position sensitivity",
     "Ranges across the four sessions. Positive savings indicate that the compiled path was faster. The two p95 columns are absolute times.")
def span(records,k,sign=False,n=2):
    v=[float(r[k]) for r in records]
    f=lambda a:signed(a,n) if sign else f"{a:.{n}f}"
    return f(min(v)) if min(v)==max(v) else f(min(v))+" to "+f(max(v))
xpos=[.046,.295,.46,.628,.796,.95]
heads=[("Policy",""),("Dense p95","ms"),("Lookup p95","ms"),("p95 saving","%"),("p50 saving","drop first  ·  %"),("Wins","drop first  ·  /16")]
for i,(k,u) in enumerate(heads):
    h="right" if i else "left"
    text(xpos[i],.77,k,11.4,ink,True,h); text(xpos[i],.745,u,9.6,muted,False,h)
for i,m in enumerate(names):
    r=[data[s,m] for s in sessions]
    y=.69-.069*i
    if i%2==0:box(.041,y-.032,.918,.064,pale)
    text(xpos[0],y,labels[i],12,ink,i<4)
    for j,(k,flag,digits) in enumerate([("dense_p95_ms",0,2),("lookup_p95_ms",0,2),("tail_saving_pct",1,2),
                                        ("sensitivity_pct",1,2),("sensitivity_wins",0,0)],1):
        vs=[float(t[k]) for t in r];col=ink
        if flag:col=teal if min(vs)>0 else rust if max(vs)<0 else ink
        text(xpos[j],y,span(r,k,flag,digits),11.2,col,bool(flag),"right")
nslower=sum(float(r["tail_saving_pct"])<0 for r in rows)
signs=sum(float(r["saving_pct"])*float(r["sensitivity_pct"])<0 for r in rows)
finish("03-tail",[
    (f"Lookup had a slower p95 in {nslower} of 32 cells. Removing first positions changed the median direction in {signs}.",ink,True),
    ("For sensitivity, exclude both observations for each image where either member was first. Each block retains 14 paired images.",muted,False),
    ("Ranges use paired per-session savings. Differences between the endpoints of two separate ranges need not reproduce those savings.",muted,False)])
page(4,"Does the same code help a learned policy beat the controls?",
     "Additional milliseconds needed to be 5% faster at p50. Both the candidate and the control use the bounded mask and compiled lookup.")
by=[r for r in controls if r["projection"]=="lookup"]
text(.046,.767,"Candidate",11.5,ink,True)
cx=[.315,.498,.681,.864]
for j in range(4):text(cx[j],.767,labels[4+j],11.5,ink,True,"center")
for i,m in enumerate(names[:4]):
    y=.681-.111*i
    text(.046,y,labels[i],13,ink,True)
    for j,control in enumerate(names[4:]):
        r=[q for q in by if q["method"]==m and q["control"]==control]
        low=min(float(q["ms_to_95pct"]) for q in r);hi=max(float(q["ms_to_95pct"]) for q in r)
        box(cx[j]-.089,y-.049,.178,.098,"#E4F3EF" if hi<=0 else "#F8EBE5" if low>0 else pale)
        text(cx[j],y+.014,span(r,"ms_to_95pct",True),12,teal if hi<=0 else rust if low>0 else ink,True,"center")
        text(cx[j],y-.018,"Won "+span(r,"wins",False,0)+" of 16 blocks",9.4,muted,False,"center")
beat=sum(float(r["ratio"])<1 for r in by)
text(.046,.222,f"{beat} of 64",20,blue,True)
text(.225,.233,"comparisons had lower median latency than the control.",12.5,ink,True)
text(.225,.201,"The four policies, four controls and four repeated sessions form this descriptive comparison.",11,muted)
finish("04-headroom",[
    ("A positive gap means more time must be saved. A negative gap clears the p50 target in that session.",ink,True),
    ("Each range spans the four sessions. We subtract 95% of the control median from the candidate median within the same session.",muted,False),
    ("Matched uses LookWhere with distance-2 suppression. This panel is descriptive and does not replace the preregistered incremental test.",muted,False)])
page(5,"What the separate XProf captures measured",
     "Sixteen same-chip pairs. Each row is one policy and seed after three warmups. Values cover five active requests per capture.")
d0={(r["seed"],r["method"],r["variant"]):r for r in profiles}
axes=[("peak_hbm_gib","Peak allocator memory","GiB",3),("duty_cycle_pct","TPU duty cycle","%",1),
      ("roofline_efficiency_pct","Roofline efficiency","%",2),("hbm_bw_gibs","HBM bandwidth","GiB/s",1)]
for index,(key,title,unit,nd) in enumerate(axes):
    x=.045+(index%2)*.47;y=.766-(index//2)*.302
    text(x,y,title,13.3,ink,True)
    text(x+.432,y,unit,10.5,muted,False,"right")
    sets=[]
    for v in ("mask","both"):
        sets.append([float(d0[str(s),m,v][key]) for s in (42,43) for m in names])
    points=np.array(sets);mn=points.min();mx=points.max()
    if mx-mn<1e-5:mx=mn+.001
    dist=max(mx-mn,.001)
    def pos(z):return x+.012+.404*(z-mn)/dist
    for i,(a,b) in enumerate(zip(*sets)):
        yy=y-.056-.0062*i
        line(pos(a),pos(b),yy,"#B1C1CE",.85)
        dot(pos(a),yy,blue,3.7);dot(pos(b),yy,teal,3.7)
    line(x+.012,x+.416,y-.164)
    for v in [mn,(mn+mx)/2,mx]:
        text(pos(v),y-.182,f"{v:.{nd}f}",9.5,muted,False,"center")
    for j,(v,col,nm) in enumerate(zip(sets,[blue,teal],["Dense","Lookup"])):
        xx=x+.012+j*.208
        dot(xx,y-.228,col,6)
        text(xx+.012,y-.228,f"{nm} median  {np.median(v):.{nd}f}",10.6,col,True)
finish("05-device",[
    ("These diagnostics do not enter the timing decision. Horizontal scales differ between metrics.",ink,True),
    ("Lines connect the same chip, policy and seed. Rows follow page 1 from top to bottom for seed 42 and then seed 43.",muted,False),
    ("Order within each policy repeats across seeds, so drift may affect differences. We measured allocation and bandwidth separately.",muted,False)])
pdf.close()
