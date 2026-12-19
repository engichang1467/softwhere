"""Render the API-verified aggregate tables as standalone figures and one PDF."""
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
KS = [16,72,128,136,219]
SEEDS = [42,43]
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
    fig.text(.049,.934,'SOFTWHERE     /     ADE20K     /     '+section.upper(),color=TEAL,size=10.4,weight='bold')
    fig.text(.954,.934,f'PR 44      •      {number:02}   /   12',ha='right',color=GRAY,size=10.4)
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

def pairplot(r):
    fig,axes=canvas(1,'Ray throughput','Faster fitting in all 12 paired windows',
        'Ray Core vs cached index with retained pixel activations  •  256 identical images per arm  •  global batch 32',
        'Each arm starts from matched readout and optimizer states. Execution order alternates within each seed. Dotted lines mark a 5% gain.\nRates use the slowest rank and include input wait. These windows measure readout fitting on a frozen backbone.')
    for ax,seed,key in zip(axes,SEEDS,['pair','pair43']):
        pairs=r[key]['result']['pairs']
        base,fast=np.array([[p[arm]['images_s'] for p in pairs] for arm in ['core','retained']])
        x=np.arange(1,7)
        head(ax,f'Seed {seed}    /    Images per second')
        ax.vlines(x,base,fast,color=LIGHT,lw=2.6)
        ax.plot(x,base*1.05,ls=':',color=GOLD,lw=1.6)
        for y,color,marker in ((base,BLUE,'o'),(fast,TEAL,'D')):
            ax.scatter(x,y,color=color,marker=marker,s=64,zorder=3)
        for i,(a,b) in enumerate(zip(base,fast),1):
            ax.text(i,b+6,f'+{(b/a-1)*100:.0f}%',ha='center',weight='bold',color=TEAL,size=10.2)
        ax.set(xlim=(.5,6.5),ylim=(52,223),xticks=x,xlabel='Paired window')
        ax.text(.02,.037,f'Core {np.median(base):.1f}    →    Cached {np.median(fast):.1f} median',transform=ax.transAxes,color=INK,weight='bold')
    return fig

def hbm(r):
    before,after=[r[n] for n in ('fitcore','fitfast')]
    fig,(a,b,c)=canvas(2,'Utilization','The cached fit used less peak memory per chip',
        'Separate K=72 fit traces  •  3 warmup steps and 5 captured steps  •  blue = Ray Core, green = cached and retained',
        'The continuous 32-step timers precede the traces. Peak allocation measures capacity use. Duty cycle and roofline efficiency measure different aspects of work.\nA larger grouped BF16 extractor previously changed masks. This study retains one policy per call.',widths=(1,1,1))
    for ax,key,title,limit in [(a,'peak_hbm_gib','Peak HBM  /  GiB',6),(b,'duty_cycle_pct','XProf duty cycle  /  %',34),
                              (c,'roofline_efficiency_pct','Roofline efficiency  /  %',12)]:
        head(ax,title)
        x=np.arange(4)
        for j,(run,color) in enumerate(zip([before,after],[BLUE,TEAL])):
            y=[t['summary']['xprof/'+key] for t in run['profile']['ranks']]
            ax.bar(x+(j-.5)*.38,y,.345,color=color)
            for i,v in enumerate(y):
                ax.text(i+(j-.5)*.38,v+.025*limit,f'{v:.1f}',ha='center',size=8.5,color=color,weight='bold')
        ax.set(xticks=x,ylim=(0,limit),xlabel='TPU chip')
    return fig

def transfer(r):
    fig,(a,b)=canvas(3,'Input pipeline','Caching cut input wait. Grouped transfers were mixed.',
        'Only the paired fit uses the six-window performance threshold. The scoring check contains 259 images and one padded tail.',
        'Per-step wait averages the four ranks within each arm before taking the median over windows. The scoring check compares windows of four transfers and one.\nAll 89 policy and budget combinations agreed on ordered sites, decoded masks and pixel counts. Full calibrations use one transfer at a time.')
    head(a,'Median fit input wait  /  ms per step')
    waits=[[np.median([p[arm]['wait_ms'] for p in r[k]['result']['pairs']]) for k in ('pair','pair43')] for arm in ('core','retained')]
    groups(a,['Seed 42','Seed 43'],waits,[BLUE,TEAL])
    a.legend(['Core','Cached + retained'],frameon=False,fontsize=9.7,ncols=2,loc='upper right')
    head(b,'Scoring throughput change  /  %')
    change=np.array([100*(r['tail']['score'][str(k)]['seconds']/r['window4']['score'][str(k)]['seconds']-1) for k in KS])
    b.axhline(0,color=INK,linewidth=1)
    b.bar(range(5),change,color=[RED if v<0 else TEAL for v in change],width=.59)
    for i,v in enumerate(change):
        b.text(i,v+(.55 if v>=0 else -.85),f'{v:+.1f}%',ha='center',weight='bold')
    b.set_xticks(range(5),KS)
    b.set_ylim(-11,6.5)
    b.set_xlabel('Patch budget')
    return fig


def hkey(arm,seed):
    return f'{arm}{seed}'

def full_fit(r):
    fig,(a,b)=canvas(4,'Full fit','Complete readout fits on the same 18,176 images',
        'Fresh initialization for each arm  •  568 AdamW updates  •  blue = Ray Core, green = cached and retained',
        'Seed 42 ran Core first. Seed 43 ran cached first. The fit window includes the first input, compilation within the window, and checkpoint writes.\nTorchrun time also includes startup, all five scoring passes, statistics, XProf and teardown. Each complete job is measured once.')
    for ax,title,key in [(a,'Fit throughput  /  images per second','fit'),(b,'Torchrun time  /  minutes','wall')]:
        head(ax,title)
        vals=[[r[hkey(arm,s)]['fit']['images_s'] if key=='fit' else r[hkey(arm,s)]['launcher_s']/60 for s in SEEDS] for arm in ['core','fast']]
        groups(ax,['Seed 42','Seed 43'],vals,[BLUE,TEAL])
    return fig

def score(r):
    fig,axes=canvas(5,'Scoring','Scoring cost varies with the number of policies',
        'Elapsed seconds for all 2,019 calibration images  •  blue = Ray Core, green = cached and retained',
        'Each pass uses 64 batches with one padded tail. K=72 runs 37 policies, including 24 allocation diagnostics. Each other budget runs 13.\nShared computation makes these multi-policy scoring times unsuitable for a single-request speed claim.')
    for seed,ax in zip(SEEDS,axes):
        head(ax,f'Seed {seed}    /    Scoring seconds')
        vals=[[r[hkey(arm,seed)]['score'][str(k)]['seconds'] for k in KS] for arm in ('core','fast')]
        groups(ax,KS,vals,[BLUE,TEAL],'.0f')
        ax.set_xlabel('Patch budget')
    return fig

def fit_curve(r):
    fig,(a,b)=canvas(6,'Optimization','Training trajectories and gradient checks',
        'Global batch 32  •  affine 768 → 150 readout  •  AdamW LR 0.001 and weight decay 0.01  •  one epoch',
        'Each point is a 15-update moving mean from W&B. One curve per seed. The maximum difference uses all 568 raw measurements.\nThe readout trains on a balanced mixture of 13 policies at K=72. The selector and feature extractor remain frozen.')
    for ax,field,title in ((a,'probe/ce','Dense pixel cross-entropy'),(b,'probe/grad_norm','Readout gradient norm')):
        head(ax,title)
        for color,seed in zip([TEAL,PLUM],SEEDS):
            v,u=[[p[field] for p in r[hkey(arm,seed)]['learning']] for arm in ['core','fast']]
            delta=float(np.max(np.abs(np.array(v)-np.array(u))))
            assert len(v)==len(u)==568 and delta==0
            smooth=np.convolve(v,np.ones(15)/15,'valid')
            ax.plot(range(15,len(v)+1),smooth,color=color,lw=2,label=f'Seed {seed}   •   max |Δ| = {delta:.0f}')
        ax.set_xlabel('Optimizer step')
        ax.legend(loc='upper right',frameon=False)
    return fig

def telemetry_plot(r,t):
    fig,axes=canvas(7,'On-device memory','Memory use across the full calibration',
        'Cached Ray runs  •  four TPU v6e chips per job  •  sampled HBM in percent of usable capacity',
        'Each point comes from a complete four-chip tpu-top sample, ordered by timestamp. Shading marks the measured fit and five scoring intervals.\nWhite space between intervals includes analysis, synchronization and I/O. Short allocation peaks can fall between samples.')
    for ax,s in zip(axes,SEEDS):
        key=hkey('fast',s)
        row=r[key]
        timeline=np.asarray(t[key])
        start=timeline[0,0]
        top=max(40, np.max(timeline[:,1:5])*1.25)
        for j in range(4):
            ax.scatter((timeline[:,0]-start)/60,timeline[:,j+1],color=COLS[j],s=4,lw=0,alpha=.75,label=f'Chip {j}')
        for j,(tag,interval) in enumerate([('Fit',row['fit'])]+[(str(k),row['score'][str(k)]) for k in KS]):
            left,right=(interval['common_start']-start)/60,(interval['common_end']-start)/60
            ax.axvspan(left,right,color=BLUE if j==0 else TEAL,alpha=.07,lw=0)
            ax.text((left+right)/2,top*.86,tag,ha='center',weight='bold',size=8.6)
        head(ax,f'Seed {s}    /    HBM (%)    •    {len(timeline):,} polls')
        ax.set_ylim(0,top)
        ax.set_xlim(0,(timeline[-1,0]-start)/60)
        ax.set_xlabel('Elapsed time from monitor start (min)')
    fig.legend(*axes[0].get_legend_handles_labels(),markerscale=3,loc='center',bbox_to_anchor=(.53,.762),ncol=4,frameon=False,fontsize=9)
    return fig

def chip_view(r):
    fig,(a,b)=canvas(8,'Compute','Chip activity during fitting and scoring',
        'Median per chip over each common time window  •  solid = cached and retained, hollow = Ray Core',
        'Each group contains all four chips. K=72 has 37 policies, including shared-quota diagnostics. The same monitor sampled both seeds.\nPolls can repeat the same displayed frame. Chips and successive samples are correlated. XProf and throughput measurements appear separately.')
    for ax,field,label in [(a,'duty','Duty cycle  /  %'),(b,'tensorcore','TensorCore utilization  /  %')]:
        head(ax,label)
        for j,(seed,color) in enumerate(zip(SEEDS,[TEAL,PLUM])):
            for i,stage in enumerate(['Fit']+KS):
                for z,arm in enumerate(['core','fast']):
                    row=r[hkey(arm,seed)]
                    section=row['fit'] if i==0 else row['score'][str(stage)]
                    y=section[field]['p50']
                    x=np.arange(4)*.037+i-.303+j*.34+z*.155
                    ax.scatter(x,y,s=24,marker='o',edgecolor=color,facecolor=color if z else 'white',lw=1.1,
                               label=f'Seed {seed}' if i==0 and z else None)
        ax.set_xticks(range(6),['Fit']+[str(k) for k in KS])
        ax.set_xlabel('Fit or scoring budget')
        if field=='duty':ax.set_ylim(0,107)
        else:ax.set_ylim(bottom=0)
        ax.legend(loc='lower right',ncol=2,framealpha=.9,fontsize=9)
    return fig

def quality_table(q):
    from matplotlib.colors import LinearSegmentedColormap
    fig,axes=canvas(9,'Dense segmentation','Dense pixel mIoU across five patch budgets',
        'Paired training-partition calibration  •  each number is pooled mIoU (%)  •  bold = largest shown per budget',
        'Each seed fits a shared probe. The SoftWhere row uses its seed-matched head. LookThere uses fixed counts. The full export contains all 178 cells.\nDarker green indicates higher mIoU. Small point differences require paired uncertainty checks. Official ADE20K validation remains sealed.')
    cmap=LinearSegmentedColormap.from_list('method',['#f1f7f6','#b2e2d8','#19766f','#004a45'])
    fig.subplots_adjust(left=.162,right=.96,wspace=.54)
    for s,ax in zip(SEEDS,axes):
        head(ax,f'Seed {s}    /    Dense mIoU (%)')
        scores=np.array([[q[str(s)][str(k)]['cells'][ref]['miou'] for k in KS]
                         for ref in [f't2{s}_d2']+REFS])
        ax.grid(False)
        ax.imshow(scores,vmin=16,vmax=40,cmap=cmap,aspect='auto')
        ax.set_xticks(range(5),KS)
        ax.set_yticks(range(5),LABELS,size=9.9)
        ax.set_xlabel('Patch budget')
        for j in range(len(KS)):
            for i,y in enumerate(scores[:,j]):
                ax.text(j,i,f'{y:.2f}',va='center',ha='center',color='white' if y>=29.7 else '#0a2032',
                        weight='bold' if round(y,2)==round(max(scores[:,j]),2) else 'normal',size=11.6)
    return fig

def delta(q):
    fig,axes=canvas(10,'Paired comparisons','How much does selection change dense mIoU?',
        'SoftWhere minus the named control in percentage points  •  green = seed 42, purple = seed 43',
        'Intervals use 20,000 paired whole-image resamples, seed 42. Vertical lines mark zero. Positive differences favor SoftWhere.\nK=72 is primary. Nominal 95% intervals are exploratory across budgets. See effects.csv for the 2,010-scene check and all comparators.',
        widths=(1,1,1))
    for ax,ref,title in zip(axes,REFS[:3],LABELS[1:4]):
        head(ax,'vs '+title)
        ax.grid(False)
        ax.grid(axis='x',color=GRID,lw=.75)
        ax.axhspan(2.55,3.45,color='#f0f5f7')
        ax.axvline(0,lw=1.2,color=INK)
        for s,of,color in zip(SEEDS,[.13,-.13],[TEAL,PLUM]):
            v=[q[str(s)][str(k)]['comparisons'][ref]['image'] for k in KS]
            lo,hi,point=np.array([[x[f] for x in v] for f in ('ci_low_pp','ci_high_pp','gain_pp')])
            y=np.arange(4,-1,-1)+of
            ax.hlines(y,lo,hi,color=color,linewidth=1.8)
            ax.scatter(point,y,s=37,color=color,zorder=3)
        ax.set_yticks(range(4,-1,-1),[f'K={k}' for k in KS],size=9.6)
        ax.set_ylim(-.6,4.6)
        ax.set_xlabel('Δ mIoU (pp)')
        ax.margins(x=.1)
    return fig

def crowded(q):
    from matplotlib.lines import Line2D
    fig,axes=canvas(11,'Object coverage','Coverage on crowded scenes depends on the hit rule',
        '8,489 components in 810 calibration images with at least six eligible regions  •  marks offset slightly to separate the two seeds',
        'Regions contain 3–25 four-connected nonvoid cells on a 37 × 37 grid. Each component has equal weight. Coverage is descriptive outside K=72.\nCircular markers represent seed 42 and crosses represent seed 43. Fixed selectors can produce identical results across readout seeds.')
    for ax,key,title in zip(axes,['crowded_recall_pct','crowded_two_site_recall_pct'],['At least one site  /  %','At least two sites  /  %']):
        head(ax,title)
        for j,(label,color) in enumerate(zip(LABELS,COLS)):
            for s,off,mark in zip(SEEDS,[-.038,.038],['o','x']):
                y=[]
                for k in KS:
                    v=q[str(s)][str(k)]
                    y.append(v['cells'][([v['head']]+REFS)[j]][key])
                ax.plot(np.arange(5)+off,y,marker=mark,ms=5.5,color=color,linewidth=1.7 if s==42 else 0,
                        ls='-' if s==42 else 'none',markeredgewidth=1.35)
        ax.set_xticks(range(5),KS)
        ax.set_ylim(-1.5,100)
        ax.set_xlabel('Patch budget')
    fig.legend([Line2D([],[],color=c,lw=3) for c in COLS],LABELS,ncol=5,
               loc='center',bbox_to_anchor=(.5,.763),frameon=False,fontsize=9.4)
    return fig

def reassignment(q):
    fig,axes=canvas(12,'K=72 diagnostics','Does spacing change the value of the image’s own map?',
        'Own-map gain = dense mIoU with the image’s map minus mIoU with its assigned donor’s map  •  interaction = D2 gain − D1 gain',
        'The points show the interaction in percentage points. Intervals use 20,000 paired draws of linked scenes and donors, with seed 42.\nGreen = readout seed 42, purple = 43. Both saved heads enter each panel. Three map sources and two score treatments make this exploratory.')
    fig.subplots_adjust(left=.154,right=.945,wspace=.47)
    for ax,key,title in zip(axes,['common','raw'],['Softmax, then maximum','Raw scores, then maximum']):
        head(ax,title)
        ax.grid(False)
        ax.grid(axis='x',color=GRID,lw=.8)
        ax.axvline(0,color=INK,lw=.75,alpha=.62)
        for s,offset,color in zip(SEEDS,[.12,-.12],[TEAL,PLUM]):
            for i,source in enumerate(['lookwhere','t242','t243']):
                z=q[str(s)]['72']['diagnostics'][key][source]['interaction']
                y=2-i+offset
                ax.hlines(y,z['ci_low_pp'],z['ci_high_pp'],color=color,lw=1.8)
                ax.scatter(z['gain_pp'],y,color=color,s=50,zorder=3)
                ax.text(z['gain_pp'],y+.06,f"{z['gain_pp']:+.2f}",color=color,ha='center',size=9,bbox={'facecolor':'white','edgecolor':'none','pad':.3})
        ax.set_yticks([2,1,0],['LookWhere','SoftWhere 42','SoftWhere 43'])
        ax.set_xlabel('D2 minus D1 interaction (pp)')
        ax.set_ylim(-.42,2.5)
        ax.margins(x=.09)
    return fig

PAGES=['paired-fit','fit-xprof','data-pipeline','complete-fit','scoring','training','hbm','chip-activity','dense-miou','paired-effects','crowded-recall','map-effects']

def render(folder):
    r=read(folder/'measurements.json')
    t=read(folder/'telemetry.json')
    q=read(folder/'quality.json')
    figs=[pairplot(r),hbm(r),transfer(r),full_fit(r),score(r),fit_curve(r),telemetry_plot(r,t),chip_view(r),
          quality_table(q),delta(q),crowded(q),reassignment(q)]
    with PdfPages(folder/'ade-calibration.pdf',metadata={'Title':'SoftWhere · ADE20K calibration on four TPU v6e chips',
                    'Author':'SoftWhere','CreationDate':None,'ModDate':None}) as pdf:
        for i,(key,fig) in enumerate(zip(PAGES,figs,strict=True),1):
            fig.savefig(folder/f'{i:02}-{key}.png',dpi=150)
            pdf.savefig(fig)
            plt.close(fig)

if __name__=='__main__':
    render(Path(__file__).resolve().parent)
