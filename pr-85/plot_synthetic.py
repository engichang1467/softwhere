"""Plot the public synthetic result. No model, annotations or images required."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
root=Path(__file__).parent
s=json.loads((root/'summary.json').read_text())
ink,grey,green,blue='#102940','#435d70','#116b63','#4d6789'
fig=plt.figure(figsize=(12.8,7.2),dpi=135,facecolor='#f8f9fa')
ax=fig.add_axes((0,0,1,1))
ax.axis("off")
ax.set(xlim=(0,1),ylim=(0,1))
def txt(x,y,t,n=12,c=ink,w="normal",a="left"):
    ax.text(x,y,t,fontsize=n,color=c,family='DejaVu Sans',fontweight=w,va="center",ha=a)
txt(.05,.93,'SOFTWHERE   /   TEXTAWARE      +      ISSUE 78     /     SYNTHETIC CPU DIAGNOSTIC',10,green,'bold')
txt(.05,.852,'One free patch limits a blind selector to 62.5% on four objects',21,ink,'bold')
txt(.05,.792,'71 fixed patches exclude every marker. The final site can reveal one balanced binary value.',13,grey)
for index,row in enumerate(s['cases']):
    x = (.05,.515)[index]
    n = row['requests']
    ax.add_patch(Rectangle((x-.012,.342),.45,.39,facecolor='white',edgecolor='#dce3e8'))
    txt(x+.005,.68,str(row['objects'])+' objects',15,ink,'bold')
    txt(x+.415,.68,f"{n} requests per policy",10.5,grey,"normal","right")
    for i,(name,key,color) in enumerate([('Request-blind','blind_correct',blue),('Request-aware oracle','oracle_correct',green)]):
        y=.602-i*.113
        rate=100*row[key]/n
        txt(x+.005,y,name,12,ink)
        txt(x+.415,y,f"{row[key]} / {n}    {rate:g}%",12,color,'bold','right')
        ax.add_patch(Rectangle((x+.005,y-.056),.41,.029,fc='#e7edf1',lw=0))
        ax.add_patch(Rectangle((x+.005,y-.056),.41*rate/100,.029,fc=color,lw=0))
    txt(x+.005,.391,f"Blind hits   {row['blind_hits']} / {n}      ·      Accuracy on misses   50%",10.5,grey)
txt(.05,.277,'Controlled checks',14,ink,'bold')
txt(.05,.218,'216 identical preview pairs     /     78 identical inputs on misses     /     6 of 6 injected faults detected',12,green,'bold')
txt(.05,.14,'The ceiling is exact for these balanced fixtures. The oracle reads the selected marker and guesses zero on a miss.',11,grey)
txt(.05,.089,'The experiment uses a synthetic projection and prefix. It supplies no accuracy estimate for a trained reader.',11,grey)
fig.canvas.draw()
bounds=[v.get_window_extent() for v in ax.texts]
assert all(b.x0>=0 and b.x1<=fig.bbox.x1 and b.y0>=0 and b.y1<=fig.bbox.y1 for b in bounds)
assert not any(a.overlaps(b) for i,a in enumerate(bounds) for b in bounds[:i])
fig.savefig(root/'blind-ceiling.png',dpi=135,metadata={'Software':'SoftWhere'})
