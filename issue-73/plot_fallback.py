"""Render aggregate counts only. No annotations or identifiers are loaded."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

root=Path(__file__).parent
summary=json.loads((root/"clef-v1.json").read_text())
v=summary["counts"]
dist={int(k):n for k,n in summary["max_abs_xywh_delta_pixels"].items()}
assert sum(dist.values())==v['target_records']
fig, ax=plt.subplots(figsize=(12.8,7.2),dpi=135)
fig.subplots_adjust(0,0,1,1)
fig.set_facecolor("#f8f9fa")
ax.set(xlim=(0,1),ylim=(0,1))
ax.axis('off')
ink,grey,blue,orange='#102940','#435d70','#126b75','#93432d'
def lab(x,y,s,n=12,c=ink,w='normal',a='left'):
    ax.text(x,y,s,ha=a,va="center",fontsize=n,color=c,weight=w,family='DejaVu Sans')
lab(.05,.933,'SOFTWHERE   /   TEXTAWARE      +      STUDY 73     /     FALLBACK SOURCE',10,blue,'bold')
lab(.05,.857,'RefCLEF has candidate pairs, pending verification',24,ink,'bold')
lab(.05,.785,'The training export matches the published totals. Its records lack a split identifier.',13,grey)
ax.add_patch(Rectangle((.039,.226),.535,.501,facecolor='white',edgecolor='#dce3e8'))
ax.add_patch(Rectangle((.592,.226),.369,.501,facecolor='white',edgecolor='#dce3e8'))
lab(.057,.677,'Photographs passing each screen',15,ink,'bold')
lab(.612,.677,'Box and mask checks',15,ink,'bold')
for i,(txt,key) in enumerate([('Training export','photo_count'),('At least two target records','multi_record_photos'),('Disjoint boxes and different descriptions','annotation_pair_photos'),('Both boxes match the mask bounds','matching_pair_photos'),('Each target has a unique description','distinct_normalized_text_pair_photos')]):
    y=.606-.077*i
    val=v[key]
    col=blue if i==4 else ink
    lab(.057,y,txt,11,col)
    lab(.553,y,f'{val:,}',12,col,'bold','right')
    ax.add_patch(Rectangle((.057,y-.036),.496,.011,fc='#e9eff3',lw=0))
    ax.add_patch(Rectangle((.057,y-.036),.496*val/v["photo_count"],.011,fc=blue if i==4 else '#627d91',lw=0))
lab(.613,.595,f"{v['box_mismatches']:,} of {v['target_records']:,} boxes differ",13,orange,'bold')
lab(.613,.539,f"Across {v['photos_with_mismatch']:,} photographs",11,grey)
lab(.613,.463,'Largest difference per box (pixels)',11,ink,'bold')
for i,(name, count) in enumerate([('1',dist[1]),('2 to 5',sum(dist[k] for k in range(2,6))),('6 or more',sum(n for k,n in dist.items() if k>=6))]):
    y=.409-i*.058
    lab(.614,y,name,11,ink)
    ax.add_patch(Rectangle((.70,y-.009),.19*count/v["box_mismatches"],.018,fc=orange,lw=0))
    lab(.937,y,f'{count:,}',11,ink,'bold','right')
lab(.05,.161,'Still required   /   Verify the UNC split, exclude duplicate photos and review target ambiguity.',13,ink,'bold')
lab(.05,.105,'Unique text means that the normalized description appears on only one target within the photograph.',11,grey)
lab(.05,.060,'Source   /   u-LLaVA training annotations. Differences compare x, y, width and height against mask-derived bounds.',10,grey)
fig.canvas.draw()
bounds=[x.get_window_extent() for x in ax.texts]
assert all(b.x0>=0 and b.x1<=fig.bbox.x1 and b.y0>=0 and b.y1<=fig.bbox.y1 for b in bounds)
assert not any(a.overlaps(b) for i,a in enumerate(bounds) for b in bounds[:i])
fig.savefig(root/'fallback.png',dpi=135,metadata={'Software':'SoftWhere'})
