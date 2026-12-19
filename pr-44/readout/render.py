"""Regenerate the charts and PDF from the published aggregate files."""
import argparse
import json
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import FuncFormatter
import numpy as np

INK, GRAY, GRID, TEAL = '#162e45', '#415d71', '#dce4e7', '#007970'
BLUE, GOLD, RED, PLUM = '#275fa3', '#9f580c', '#b44232', '#745190'
LIGHT = '#9ab5c8'
COLS = [TEAL, BLUE, GOLD, PLUM, GRAY]
SEEDS = ['42','43']
REFS = ['lookwhere_nms','grid','lookthere_fixed','lookwhere']
LABELS = ['SoftWhere','LookWhere + NMS','Uniform grid','LookThere fixed','LookWhere']
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'figure.facecolor':'white',
                     'axes.labelcolor':GRAY,'xtick.color':GRAY,'ytick.color':GRAY,'text.color':INK,
                     'axes.edgecolor':GRID,'axes.spines.right':False,'axes.spines.left':False,
                     'axes.spines.top':False,'xtick.major.size':0,'ytick.major.size':0,'pdf.fonttype':42})
def read(path):
    return json.loads(path.read_bytes())

def canvas(number, section, title, caption, notes, *, widths=(1,1), height=7.7):
    fig, axes=plt.subplots(1,len(widths),figsize=(13.8,height),width_ratios=widths,squeeze=False)
    fig.subplots_adjust(left=.085,right=.949,top=.695,bottom=.218,wspace=.34)
    fig.text(.049,.934,'SOFTWHERE     /     ADE20K TRAINING     /     '+section.upper(),color=TEAL,size=10.4,weight='bold')
    fig.text(.954,.934,f'READOUT     /     K = 72      •      {number:02}   /   09',ha='right',color=GRAY,size=10.4)
    fig.text(.049,.851,title,weight='bold',size=21)
    fig.text(.049,.793,caption,color=GRAY,size=12)
    fig.add_artist(mpl.lines.Line2D([.049,.95],[.134,.134],color=GRID,linewidth=1.1))
    fig.text(.049,.076,notes,va='center',color=GRAY,size=10.4,linespacing=1.5)
    for ax in axes[0]:
        ax.set_axisbelow(True)
        ax.grid(axis='y',color=GRID,linewidth=.78)
        ax.tick_params(axis='both',pad=6)
    return fig,axes[0]

def head(ax,label):
    ax.set_title(label,weight='bold',size=12.4,color=INK,loc='left',pad=12)

def labelbars(ax,bars,fmt='.1f',suffix=''):
    for b in bars:
        ax.annotate(format(b.get_height(),fmt)+suffix,(b.get_x()+b.get_width()/2,b.get_height()),
                    xytext=(0,5),textcoords='offset points',ha='center',size=10,weight='bold')

def groups(ax,labels,rows,colors,fmt='.1f'):
    x=np.arange(len(labels))
    for j,row in enumerate(rows):
        bars=ax.bar(x+(j-(len(rows)-1)/2)*.36,row,width=.33,color=colors[j])
        labelbars(ax,bars,fmt)
    ax.set_xticks(x,labels)
    ax.set_ylim(0,np.max(rows)*1.22)

def primary(q):
    n=q["decision"]["positive"]
    title="Both seeds pass the readout test" if n==8 else "The full-grid fit did not establish a lead over matched NMS"
    fig,axes=canvas(1,"primary result",title,
        f"{n} of 8 required lower bounds exceed zero. Each dot shows a paired estimate with a nominal 95% interval.",
        "The gap is SoftWhere minus LookWhere with distance-two NMS. The interaction subtracts the shared gap from the dense-trained gap.\n"
        "20,000 paired draws within each seed. Both seeds score the same 2,019 images in 2,010 scenes. Intervals condition on the fitted weights.")
    fig.subplots_adjust(left=.115,right=.811,wspace=1.29)
    rows=[("shared","Shared fit",GRAY),("dense","Dense fit",TEAL),("interaction","Interaction",PLUM)]
    cases=[(s,q["seeds"][s]["contrasts_pp"][unit]["lookwhere_nms"]) for s in SEEDS for unit in ("image","scene")]
    limit=max(abs(c[k][b]) for _,c in cases for k,_,_ in rows for b in ("ci_low_pp","ci_high_pp"))
    limit=max(.1,np.ceil(limit*11)/10)
    for a,s in zip(axes,SEEDS):
        head(a,"Seed "+s+"   ·   gap in pixel mIoU points")
        a.grid(False)
        a.axvline(0,color=GRAY,lw=1,ls=(0,(3,3)))
        a.set_xlim(-limit,limit)
        a.set_ylim(-.65,6.9)
        a.set_yticks([5.5,4.5,3.5,1.5,.5,-.5],[v[1] for v in rows]*2)
        a.set_ylim(-1.22,7)
        a.axhline(2.6,color=GRID)
        a.set_xticks(np.linspace(-limit,limit,5))
        a.xaxis.set_major_formatter(FuncFormatter(lambda x,_:f'{x:+.2f}' if abs(x)>.001 else '0'))
        for unit,y0 in (("image",5.5),("scene",1.5)):
            a.text(-limit,y0+.82,unit.upper()+" RESAMPLING",color=GRAY,weight="bold",size=9)
            for j,(key,label,color) in enumerate(rows):
                z=q["seeds"][s]["contrasts_pp"][unit]["lookwhere_nms"][key]
                y=y0-j
                a.plot([z["ci_low_pp"],z["ci_high_pp"]],[y,y],lw=2,color=color)
                a.scatter(z["gain_pp"],y,c=color,s=50,zorder=4)
                a.text(1.04,y,f"{z['gain_pp']:+.3f}  [{z['ci_low_pp']:+.3f}, {z['ci_high_pp']:+.3f}]",
                       va='center',size=9,weight='bold' if key!="shared" else 'normal',color=color,transform=a.get_yaxis_transform())
    return fig


def focus(item):
    return [item["candidate"],*REFS]


def absolutes(q):
    fig,axes=canvas(2,"absolute quality","What each selector scores under the two readouts",
        "Pooled pixel mIoU (%) at 72 patches. Each row uses the exact same ordered patch IDs for both readouts.",
        "The shared head was fitted on one of 13 sparse assignments per image. The dense head was fitted on all 1,369 tokens per image.\n"
        "Both score sparse features with the same five-neighbor interpolation. The split is for development only.")
    fig.subplots_adjust(left=.175,right=.848,wspace=1.05)
    for ax,s in zip(axes,SEEDS):
        head(ax,"Seed "+s)
        it=q["seeds"][s]
        x=it["miou_pct"]
        for i,k in enumerate(focus(it)):
            y=4-i
            a,b=x[k]["shared"],x[k]["dense"]
            ax.plot([a,b],[y,y],c=LIGHT,lw=2)
            ax.scatter(a,y,color=BLUE,s=65,marker='o',label='Shared' if i==0 else None,zorder=3)
            ax.scatter(b,y,color=TEAL,s=65,marker='D',label='Dense' if i==0 else None,zorder=3)
            ax.text(1.04,y+.105,f'{a:.2f}  →  {b:.2f}',transform=ax.get_yaxis_transform(),va='center',size=10.3,weight='bold')
            ax.text(1.04,y-.17,f'{b-a:+.2f} pp',transform=ax.get_yaxis_transform(),va='center',size=10.1,color=GRAY)
        ax.set_yticks(range(4,-1,-1),LABELS,fontsize=10.5)
        ax.margins(x=.1)
        ax.set_ylim(-.55,4.93)
        ax.legend(loc='upper left',frameon=False,ncol=2,fontsize=10.5,borderaxespad=0)
        ax.set_xlabel("Pixel mIoU (%)")
    return fig


def secondary(q):
    fig,axes=canvas(3,"reference sensitivity","The comparison depends on the reference policy",
        "Each group shows SoftWhere minus a reference in pixel mIoU points. The purple mark measures the change in that gap.",
        "Image-paired nominal 95% intervals. The matched NMS comparison is primary. The grid comparison is exploratory.\n"
        "The accompanying contrasts.csv includes the same comparisons with scene resampling and unrounded numeric endpoints.")
    fig.subplots_adjust(left=.173,right=.941,wspace=.56)
    allvals=[v[n] for r in q["seeds"].values() for y in r['contrasts_pp']['image'].values()
             for v in y.values() for n in ('ci_low_pp','ci_high_pp')]
    for ax,s in zip(axes,SEEDS):
        head(ax,"Seed "+s)
        ax.axvline(0,c=GRAY,lw=1,ls="--")
        ax.set_xlim(min(0,*allvals)-.3,max(0,*allvals)+.75)
        for j,(arm,color,marker) in enumerate(zip(["shared","dense","interaction"],[GRAY,TEAL,PLUM],['s','o','D'])):
            for p,ref in enumerate(REFS):
                v=q["seeds"][s]["contrasts_pp"]["image"][ref][arm]
                y=3-p+.245*(1-j)
                ax.hlines(y,v["ci_low_pp"],v["ci_high_pp"],color=color,lw=1.9)
                ax.scatter(v["gain_pp"],y,color=color,s=42,marker=marker,label=arm.title() if p==0 else None)
                ax.text(v["ci_high_pp"]+.085,y,f'{v["gain_pp"]:+.2f}',size=9,color=color,va="center")
        ax.set_ylim(-.51,3.94)
        ax.set_yticks(range(3,-1,-1),LABELS[1:],size=10)
        ax.legend(frameon=False,fontsize=9.4,ncol=3,loc='upper left',borderaxespad=0,columnspacing=.85,handletextpad=.15)
        ax.set_xlabel("Difference (percentage points)")
        ax.grid(False)
    return fig
def field(q):
    fig,axes=canvas(4,"all 37 policies","Fitting on every patch lowered all 74 sparse scores",
        "Each bar is one policy. The change is dense-trained minus shared-trained pixel mIoU at the same sparse sites.",
        "Policies are sorted independently within each seed, from the largest loss to the smallest. Numbered bars identify the five main selectors.\n"
        "The 24 common and raw-score variants include reassigned controls. The full numeric table is in policies.csv.")
    fig.subplots_adjust(bottom=.29,wspace=.28)
    for ax,s in zip(axes,SEEDS):
        it=q["seeds"][s]
        tab=it['miou_pct']
        order=sorted(tab,key=lambda k:tab[k]['dense']-tab[k]['shared'])
        vals=np.array([tab[k]['dense']-tab[k]['shared'] for k in order])
        assert len(order)==37 and vals.max()<0
        head(ax,f"Seed {s}    ·    median {np.median(vals):+.2f} points")
        labels=focus(it)
        cols=[COLS[labels.index(k)] if k in labels else '#bcd0dc' for k in order]
        ax.bar(np.arange(1,38),vals,color=cols,width=.85)
        for n,k in enumerate(labels):
            j=order.index(k)
            ax.text(j+1, .15, str(n+1),color=cols[j],ha="center",weight="bold",size=9)
        ax.axhline(0,color=GRAY,lw=.8)
        ax.set_xlim(.15,37.85)
        ax.set_ylim(-4,.52)
        ax.set_xticks([1,10,20,30,37])
        ax.set_xlabel("Policies ordered by change")
        ax.set_ylabel("Change (percentage points)")
    fig.text(.5,.167,'        '.join(str(i+1)+'   '+x for i,x in enumerate(LABELS)),size=10.2,ha='center',weight='bold')
    return fig


def convergence(r):
    fig,axes=canvas(5,"learning dynamics","Training loss and gradients over one fit epoch",
        "Every curve covers 18,176 images in the same within-seed order. The vertical scales are logarithmic.",
        "A 15-update trailing mean smooths batch variation. Both arms use a frozen extractor, a 768 × 150 affine head and AdamW with LR 0.001.\n"
        "The optimizer sees globally normalized valid-pixel gradients. A lower fitting loss alone does not establish better sparse transfer.")
    for ax,metric,title in zip(axes,['probe/ce','probe/grad_norm'],['Valid-pixel cross-entropy','Global probe gradient norm']):
        head(ax,title)
        for arm,label,c in [('fast','Shared',BLUE),('dense','Dense',TEAL)]:
            for j,s in enumerate(SEEDS):
                vals=np.asarray([row[metric] for row in r[arm+s]['learning']])
                assert len(vals)==568 and vals.min()>0
                z=np.concatenate(([0],np.cumsum(vals)))
                ids=np.arange(1,len(vals)+1)
                ys=(z[ids]-z[np.maximum(0,ids-15)])/np.minimum(ids,15)
                ax.plot(ids,ys,lw=2 if j==0 else 1.55,linestyle=['-','--'][j],label=label+' '+s,color=c)
        ax.set_yscale('log')
        ax.yaxis.set_major_locator(mpl.ticker.LogLocator(base=10,subs=[1.,2.,5.]))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x,_:f'{x:g}'))
        ax.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
        ax.set_xlabel("Optimizer update")
        ax.set_xlim(0,575)
        ax.legend(frameon=False,fontsize=10,ncol=2,loc="upper right")
    return fig


def timings(r):
    fig,axes=canvas(6,"unprofiled performance","Fitting and scoring make different demands on the TPU",
        "Fit throughput includes compilation, data waits and checkpoint writes. Scoring time covers only the K=72 block.",
        "The shared fit computes multiple sparse rankings. The dense fit skips ranking and processes more tokens. Timing is descriptive.\n"
        "The shared controls scored five budgets, with K=72 second. Dense runs scored only K=72. These are not matched latency measurements.")
    for ax,mode,sub in zip(axes,['fit','score'],['Fitting throughput  ·  images/s, higher is better',
                                                  '37-policy scoring  ·  seconds, lower is better']):
        head(ax,sub)
        def value(key):
            m=r[key]
            return m['fit']['images_s'] if mode=='fit' else m['score']['72']['seconds']
        groups(ax,["Seed "+s for s in SEEDS],[[value(arm+s) for s in SEEDS] for arm in ('fast','dense')],[BLUE,TEAL])
        ax.legend(['Shared fit','Dense fit'],ncol=2,frameon=False,fontsize=10,bbox_to_anchor=(.5,-.075),loc='upper center')
    return fig

def memory(r,t):
    fig,axes=canvas(7,"HBM timeline","Memory use across all four TPU chips",
        "Each strip shows one chip during the dense-trained run. Rows start when all four ranks have entered a timed section.",
        "tpu-top samples are sorted by timestamp. The dashed break joins fit and scoring, omitting untimed gaps. The color scale is fixed across both runs.\n"
        "Snapshots can miss transient allocations. See separate XProf captures for peak memory during the fit.")
    fig.subplots_adjust(bottom=.3)
    for ax,s in zip(axes,SEEDS):
        k='dense'+s
        head(ax,"Seed "+s+"   ·   sampled occupancy")
        left=0
        ax.grid(False)
        xx=[]
        for key,name in (('fit','Fit'),('score72','K=72 scoring')):
            data=np.asarray(t["runs"][k][key])
            y=data[:,1:5]
            assert (np.diff(data[:,0])>=0).all()
            tx=data[:,0]-data[0,0]
            dt=np.median(np.diff(tx))
            edges=np.r_[0,.5*(tx[1:]+tx[:-1]),tx[-1]+dt/2]+left
            cc=ax.pcolormesh(edges, np.arange(5),y.T, vmin=0, vmax=35,cmap='viridis',rasterized=True)
            ax.text((edges[0]+edges[-1])/2,-.3,name,ha="center",size=10.3,color=GRAY)
            if left:ax.axvline(left,color="white",lw=2.1,linestyle="--")
            left=edges[-1]
        ax.set_yticks(np.arange(4)+.5,[f"TPU {i}" for i in range(4)])
        ax.set_ylim(4,-.64)
        ax.set_xlabel("Combined active sections (s)")
    cb=fig.colorbar(cc,cax=fig.add_axes([.302,.193,.405,.018]),orientation="horizontal",ticks=[0,5,10,15,20,25,30,35])
    cb.ax.xaxis.set_ticks_position("bottom")
    cb.ax.tick_params(labelsize=9)
    cb.ax.xaxis.set_major_formatter(FuncFormatter(lambda x,_:f"{x:g}%"))
    return fig


def activity(r):
    fig,axes=canvas(8,"device activity","Duty cycle and matrix activity tell different stories",
        "Each dot is the median sampled activity of one chip over the indicated unprofiled section. Each section uses all four chips.",
        "K=72 includes the complete 37-policy scoring loop. Device duty measures active time. TensorCore activity is a separate tpu-top signal.\n"
        "The stage summaries in performance.csv also report the median spread between the busiest and least busy chips.")
    fig.subplots_adjust(left=.192,wspace=.77)
    rows=[(arm+s,stage,s+'   '+name+'   '+label) for s in SEEDS for stage,label in [('fit','fit'),('score','score')]
          for arm,name in [('fast','Shared'),('dense','Dense')]]
    for ax,key,title in zip(axes,['duty','tensorcore'],['Duty cycle (%)','TensorCore activity (%)']):
        head(ax,title)
        for y,(k,stage,lab) in enumerate(rows):
            b=r[k]['fit'] if stage=='fit' else r[k]['score']['72']
            a=b[key]['p50']
            ax.hlines(y,min(a),max(a),lw=1.3,color=LIGHT)
            for j,z in enumerate(a):
                ax.scatter(z,y+(j-1.5)*.125,color=COLS[j],s=28,label=f'TPU {j}' if not y else None,zorder=4)
        ax.set_yticks(range(8),[x[2] for x in rows],size=9.7)
        ax.set_ylim(7.55,-1.4)
        ax.set_xlim(-3,103) if key=='duty' else ax.set_xlim(-.9,max(20,ax.get_xlim()[1]+1))
        ax.axhline(3.5,color=GRAY,lw=.7)
        ax.legend(frameon=False,ncol=4,loc='upper left',columnspacing=.85,handletextpad=.15,fontsize=9,borderaxespad=0)
    return fig


def traces(r):
    fig,axes=canvas(9,"XProf","Separate traces for training and sparse prediction",
        "XProf recorded five steps on each rank after three warmups. Blue shows the archived single-policy replay. Teal shows a new fit.",
        "The captures represent different phases and cannot establish an inference speedup. HBM measures peak allocation.\n"
        "Use xprof.csv and the per-run XProf dashboards for rank-level memory, operation counts and roofline diagnostics.")
    fig.subplots_adjust(left=.16,right=.965,wspace=.56)
    names=['Shared 42','Shared 43','Preflight','Dense 42','Dense 43']
    keys=['fast42','fast43','dpre','dense42','dense43']
    for ax,key,title in zip(axes,['peak_hbm_gib','duty_cycle_pct'],['Peak HBM per rank (GiB)','Duty cycle per rank (%)']):
        head(ax,title)
        ax.grid(False)
        for i,k in enumerate(keys):
            scores=np.array([z["summary"]["xprof/"+key] for z in r[k]["profile"]["ranks"]])
            col=BLUE if i<2 else GRAY if i==2 else TEAL
            ax.barh(4-i,scores.mean(),height=.57,color=col,alpha=.8)
            ax.scatter(scores,4-i+.11*(np.arange(4)-1.5),c=INK,s=9,zorder=3)
            ax.text(max(scores)+(.3 if key.startswith('peak') else 1.4),4-i,f"{scores.min():.2f}–{scores.max():.2f}",
                    va="center",size=10,color=INK)
        ax.set_yticks(range(4,-1,-1),names)
        ax.set_xlim(0,ax.get_xlim()[1]*1.36)
        ax.axhline(2.5,color=GRID,lw=1)
        ax.set_xlabel("Bar shows the mean. Labels show the full range.",fontsize=9.5)
    return fig


def render(folder):
    q=read(folder/"quality.json")
    r=read(folder/"measurements.json")
    t=read(folder/"telemetry.json")
    pages=[('primary',primary(q)),('scores',absolutes(q)),('comparisons',secondary(q)),('all-policies',field(q)),
           ('learning',convergence(r)),('timing',timings(r)),('hbm',memory(r,t)),('activity',activity(r)),('xprof',traces(r))]
    with PdfPages(folder/'readout-sensitivity.pdf',metadata={'Title':'SoftWhere · Does the readout change sparse rankings?',
                    'Author':'SoftWhere','CreationDate':None,'ModDate':None}) as pdf:
        for i,(name,fig) in enumerate(pages,1):
            fig.savefig(folder/f"{i:02}-{name}.png",dpi=150)
            pdf.savefig(fig)
            plt.close(fig)


if __name__=="__main__":
    render(Path(__file__).resolve().parent)
