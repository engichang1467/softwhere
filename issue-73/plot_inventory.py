"""Draw the aggregate identity and geometry audit without accessing examples."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
base = Path(__file__).parent
facts = json.loads((base / 'sources-v2.json').read_text())
p, s = facts['refcoco_plus'], facts['refcocos']
t = s['after_unc_exclusions']
ink, grey, blue, warm = '#102940','#435d70','#126b75','#93432d'
fig = plt.figure(figsize=(12.8, 7.6), dpi=135, facecolor='#f8f9fa')
ax = fig.add_axes((0,0,1,1))
ax.set_axis_off()
ax.set_xlim(0,1)
ax.set_ylim(0,1)
def label(x,y,txt,size=12,color=ink,weight='normal',align='left'):
    return ax.text(x,y,txt,ha=align,va='center',fontsize=size,weight=weight,color=color,
                   family='DejaVu Sans',transform=ax.transAxes)
label(.05,.933,'SOFTWHERE   /   TEXTAWARE      +      STUDY 73     /     TRAINING METADATA',10,blue,'bold')
label(.05,.862,'RefCOCO+ has no fresh photos for the 256-photo pilot',24,ink,'bold')
label(.05,.804,'Each bar counts distinct photographs. The two datasets have different denominators.',13,grey)
def group(x, title, sub, rows, denominator, accent):
    ax.add_patch(Rectangle((x-.018,.205),.444,.55,facecolor='white',edgecolor='#dce3e8'))
    label(x,.71,title,16,ink,'bold')
    label(x,.665,sub,10.5,grey)
    for i,(name,n,hi) in enumerate(rows):
        y=.605-.083*i
        label(x,y,name,11,accent if hi else ink,'bold' if hi else 'normal')
        label(x+.402,y,f'{n:,}',12,accent if hi else ink,'bold' if hi else 'normal','right')
        ax.add_patch(Rectangle((x,y-.033),.402,.012,color='#e9eff3',lw=0))
        ax.add_patch(Rectangle((x,y-.033),.402*n/denominator,.012,color=accent if hi else '#627d91',lw=0))
a=p['prior']
group(.05,'RefCOCO+   /   Primary',f"{p['all']['photos']:,} total. The first four rows partition the photos.",[
 ('Previously assigned to fitting',a['fit'],False),('Development reserve',a['development'],False),
 ('Engineering reserve',a['engineering'],False),('Quarantined duplicate',a['quarantine'],False),
 ('Available after exclusions',p['after_unc_exclusions']['photos'],True)],p['all']['photos'],warm)
group(.54,'RefCOCOs   /   Stress test','Each row is a subset of the one above.',[
 ('Training photographs',s['all']['photos'],False),('After prior UNC exclusions',t['photos'],False),
 ('Two or more distinct boxes',t['multi_box_photos'],False),
 ('Disjoint pair with distinct descriptions',t['nonoverlap_pair_photos'],True),
 ('Such a pair with both boxes below 96² px',t['two_smaller_box_pair_photos'],False)],s['all']['photos'],blue)
label(.05,.147,'Next step   /   Verify RefCLEF training eligibility before any model scoring.',14,ink,'bold')
label(.05,.096,'The stress-test count is a geometry screen. Protected splits, duplicate groups and human review still limit eligibility.',11,grey)
label(.05,.053,'Source   /   Pinned training annotations and the historical UNC assignment manifest. No predictions or held-out examples.',10,grey)
fig.canvas.draw()
bounds=[v.get_window_extent() for v in ax.texts]
assert all(b.x0 >= 0 and b.x1 <= fig.bbox.x1 and b.y0 >= 0 and b.y1 <= fig.bbox.y1 for b in bounds)
assert not any(a.overlaps(b) for i,a in enumerate(bounds) for b in bounds[:i])
fig.savefig(base/'inventory.png',dpi=135,metadata={'Software':'SoftWhere'})
