"""Generate the report from the public aggregate evidence alone."""

from pathlib import Path
import json

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
import numpy as np


ROOT = Path(__file__).resolve().parent
Q = json.loads((ROOT / "quality.json").read_bytes())
G = json.loads((ROOT / "spatial.json").read_bytes())
M = json.loads((ROOT / "measurements.json").read_bytes())
T = json.loads((ROOT / "telemetry.json").read_bytes())["runs"]
S = ("42","43")
SEEDS = Q["seeds"]
KEYS = [("42", "shared"), ("42", "dense"), ("43", "shared"), ("43", "dense")]
ROWS = ["42   ·   Sparse", "42   ·   Dense", "43   ·   Sparse", "43   ·   Dense"]
NAVY, TEAL, BLUE, RUST, MUTED = "#142E45", "#00746B", "#315FAA", "#9C491F", "#476173"
GRID, PALE = "#CFDCE3", "#EFF5F7"
mpl.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11.5, "text.color": NAVY,
    "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "figure.facecolor": "white",
    "xtick.color": MUTED, "ytick.color": NAVY, "xtick.major.size": 0, "ytick.major.size": 0,
    "axes.spines.top": False, "axes.spines.left": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "axes.unicode_minus": True,
})


def page(num, topic, title, subtitle, foot):
    fig = plt.figure(figsize=(14.2, 7.9))
    fig.text(.047, .928, "SOFTWHERE    /    PR 44     •     " + topic.upper(),
             color=TEAL, weight="bold", size=10.5)
    fig.text(.953, .928, f"ADE20K   /   K = 72   /   D = 2       {num:02}   /   12",
             ha="right", size=10.5, color=MUTED, weight="bold")
    fig.text(.046, .848, title, size=21, weight="bold")
    fig.text(.047, .791, subtitle, size=12.6, color=MUTED)
    fig.add_artist(Line2D([.047,.952], [.134,.134], color=GRID, lw=1.2))
    fig.text(.047, .075, foot, va="center", size=10.9, linespacing=1.56, color=MUTED)
    return fig


def axis(fig, region, title, limit, ticks, *, labels=None, n=4, zero=True):
    ax = fig.add_axes(region)
    ax.set_xlim(*limit)
    ax.set_xticks(ticks)
    ax.set_ylim(n-.48, -.55)
    ax.set_yticks(range(n), labels or [""]*n, fontsize=11.5)
    ax.tick_params(axis="y", pad=14)
    ax.tick_params(axis="x", pad=8, labelsize=10.8)
    ax.grid(axis="x", lw=.8, color=GRID, zorder=0)
    ax.set_axisbelow(True)
    if zero:
        ax.axvline(0, color="#7794A6", lw=1.45, ls=(0,(3,2)), zorder=1)
    ax.axhline(n/2-.5, color=GRID, lw=1)
    ax.set_title(title, loc="left", size=12.5, weight="bold", color=NAVY, pad=16)
    return ax


def fmt(x, n=3):
    return f"{x:+.{n}f}".replace("-", "−")


def interval(ax, y, val, color, *, marker="o", label=True):
    x, l, h = val
    ax.plot([l,h], [y,y], color=color, lw=2.3, solid_capstyle="round")
    ax.scatter([l,h], [y,y], s=45, marker="|", c=color, lw=1.5, zorder=3)
    ax.scatter(x, y, s=94, c=color, edgecolor="white", lw=1.3, marker=marker, zorder=4)
    if label:
        ax.annotate(fmt(x), (x,y), xytext=(0,10), textcoords="offset points", ha="center",
                    color=color, weight="bold", size=10.9)


def save(fig, pdf, name):
    fig.savefig(ROOT / (name + ".png"), dpi=136, facecolor="white")
    pdf.savefig(fig)
    plt.close(fig)


def pairs(arm, names):
    return [[SEEDS[s][h][arm][name] for s,h in KEYS] for name in names]


def forests(fig, data, titles, colors, labels=ROWS, key="SEED   /   READOUT"):
    regions = [(.176,.247,.221,.387),(.458,.247,.216,.387),(.738,.247,.214,.387)]
    from matplotlib.ticker import MaxNLocator
    for i,(series,title,region,color) in enumerate(zip(data,titles,regions,colors,strict=True)):
        span = np.r_[np.array(series).ravel(),0]
        a,b=min(span),max(span)
        span=max(b-a,.1)
        limits=(a-span*.17,b+span*.17)
        ax=axis(fig,region,title,limits,[],labels=labels if not i else None,n=len(series))
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
        for j,v in enumerate(series):
            interval(ax,j,v,color)
    fig.text(.047,.674,key,size=9.9,weight="bold",color=MUTED)
    fig.text(.176,.164,"Point estimate with nominal 95% interval      /      Percentage points      /      20,000 paired whole-scene draws",size=10.8,color=MUTED)


def negate(v):
    x,lo,hi=v
    return [-x,-hi,-lo]


def moved(pdf):
    fig = page(1, "Matched moves   /   Primary A", "Both selectors gain pixel mIoU after four-cell moves",
        "Change from native to moved sites on 2,019 calibration images. The extra gain for SoftWhere is uncertain.",
        "The test required 24 moves in at least 1,999 images per seed. Both seeds missed that threshold. Treat these results as diagnostic.\nSparse and dense refer to how the frozen readout was trained. Every evaluation here uses 72 sites and all non-void pixels.")
    vals = [[negate(v) for v in series] for series in pairs("delta_pp",
            ("soft_r4_loss","matched_r4_loss","r4_interaction"))]
    forests(fig, vals, ("SoftWhere gain","LookWhere + NMS gain","Difference in gains"), (TEAL,BLUE,RUST))
    save(fig,pdf,"01-moves")


def movement(pdf):
    fig = page(2,"Geometry   /   Realized dose","The four-cell test narrowly misses its 99% threshold",
        "Twenty-four moves were requested for each selector, six in each cardinal direction. Both repeats share the same fallback count.",
        "All recipients remain in the analysis. Moves retain D2 spacing and avoid the entire one-cell neighborhood of the native layout.\nRight panel pools both repetitions and only moved sites. The nearest original location can differ from the site that moved.")
    ax=fig.add_axes([.13,.232,.326,.409])
    labels=[]
    vals=[]
    actual=[]
    for kind in ("r4","r8"):
        for s in S:
            row=SEEDS[s]["moves"][kind]
            labels.append(f"{row['radius']} cells   ·   {s}")
            vals.append(int(row["counts"]["24"]))
            actual.append(row["new_to_old"])
    ax.set_xlim(98.35,100.14)
    ax.set_ylim(3.6,-.57)
    ax.set_xticks([98.5,99,99.5,100],["98.5%","99%","99.5%","100%"])
    ax.grid(axis="x",color=GRID)
    ax.set_axisbelow(True)
    ax.set_yticks(range(4),labels,fontsize=10.7)
    ax.tick_params(pad=8)
    ax.axvline(99,ls="--",lw=1.4,c=RUST,zorder=1)
    for i,n in enumerate(vals):
        x=n/2019*100
        c=TEAL if n>=1999 else RUST
        ax.plot(x,i,marker="o",ms=10,color=c)
        ax.annotate(f"{n:,}   ({x:.2f}%)",(x,i),xytext=(-11 if n>=1999 else 11,0),
                    textcoords="offset points",ha="right" if n>=1999 else "left",
                    va="center",size=10.8,weight="bold",color=c,
                    bbox=dict(facecolor="white",edgecolor="none",pad=.6))
    ax.set_title("Images at full strength",loc="left",color=NAVY,pad=18,weight="bold",size=12.5)
    ax=fig.add_axes([.58,.232,.348,.409])
    ax.set_yticks(range(4),labels,fontsize=10.7)
    ax.set_ylim(3.6,-.57)
    ax.set_xlim(0,4.32)
    ax.set_xticks(range(5))
    ax.grid(axis="x",color=GRID)
    ax.tick_params(pad=8)
    ax.set_axisbelow(True)
    for j,color in enumerate([TEAL,BLUE]):
        y=np.arange(4)+(j-.5)*.31
        xs=np.array(actual)[:,j]
        ax.barh(y,xs,height=.21,color=color)
        for a,b in zip(xs,y):
            ax.text(a+.065,b,f"{a:.2f}",va="center",fontsize=10.4,weight="bold",color=color)
    ax.set_title("Mean nearest original site distance",loc="left",pad=18,weight="bold",size=12.5,color=NAVY)
    fig.text(.13,.16,"Dashed line marks the full-strength threshold.",color=MUTED,size=10.2)
    fig.text(.58,.16,"SoftWhere",color=TEAL,weight="bold",size=10.2)
    fig.text(.665,.16,"LookWhere + NMS",color=BLUE,weight="bold",size=10.2)
    fig.text(.805,.16,"Chebyshev cells",color=MUTED,size=10.2)
    save(fig,pdf,"02-geometry")


def dose(pdf):
    fig=page(3,"Sensitivity   /   Secondary checks","Even moving eight SoftWhere sites improves pixel mIoU",
        "All images support the mild condition. The larger interventions also show gains, with a common dose reduction where required.",
        "Each panel compares moved with native SoftWhere. More movement also reduces component recall (page 7).\nThe eight-site control was added after the geometry precheck and before scoring. It cannot rescue the primary test.")
    vals = [[negate(v) for v in series] for series in pairs("delta_pp",
            ("soft_mild_loss","soft_r4_loss","soft_r8_loss"))]
    forests(fig,vals,("8 sites   ·   4 cells","Up to 24   ·   4 cells","Up to 24   ·   8 cells"),(TEAL,TEAL,TEAL))
    save(fig,pdf,"03-strength")


def correction(pdf):
    fig=page(4,"Position correction   /   Primary B","The shuffled penalty beats the intended correction",
        "Corrected SoftWhere minus each reference. Negative estimates favor the reference. All four comparisons with the shuffle are negative.",
        "The probability penalty uses 18,176 fit images, without labels. The shuffle uses the same penalty values in permuted cells.\nIntervals condition on a single permutation, the frozen readouts and two reused calibration runs. They are exploratory.")
    forests(fig,pairs("delta_pp",("soft_gain","soft_vs_sham","soft_vs_matched")),
            ("vs. native SoftWhere","vs. shuffled penalty","vs. LookWhere + NMS"),(TEAL,RUST,BLUE))
    save(fig,pdf,"04-correction")


def concentration(pdf):
    from matplotlib.colors import PowerNorm
    fig=page(5,"Position correction   /   Marginal support","Correction concentrates SoftWhere on fewer grid sites",
        "Each 37 × 37 map shows the share of calibration images selecting each cell. Effective site counts appear below each map.",
        "The effective count is the inverse sum of squared site probabilities. Every image still uses exactly 72 sites. Uniform coverage would give 1,369.\nMedian native sites retained after correction were 1 for SoftWhere and 34 for LookWhere + NMS. Colors use a square-root scale.")
    cols=("soft_native","soft_corrected","matched_native","matched_corrected","random_d2")
    title=("SoftWhere","Corrected SoftWhere","LookWhere + NMS","Corrected L + NMS","Random D2")
    for i,s in enumerate(S):
        y=.485-.292*i
        fig.text(.045,y+.078,"Seed "+s,fontsize=11,weight="bold",color=MUTED)
        for j,k in enumerate(cols):
            x=.099+.166*j
            d=SEEDS[s]["position"][k]
            ax=fig.add_axes([x,y,.143,.214])
            ax.set_axis_off()
            im=ax.imshow(np.asarray(d["counts"]).reshape(37,37)/2019,cmap="viridis",interpolation="nearest",
                         norm=PowerNorm(.5,vmin=0,vmax=1))
            if not i:
                ax.set_title(title[j],size=10.9,pad=9,color=NAVY,weight="bold")
            ax.text(.5,-.096,f"{d['effective']:,.1f} sites",ha="center",va="top",size=10.8,weight="bold",transform=ax.transAxes)
    color=fig.colorbar(im,cax=fig.add_axes([.911,.217,.013,.459]))
    color.set_ticks([0,.01,.05,.25,.5,1],labels=["0%","1%","5%","25%","50%","100%"])
    color.ax.tick_params(labelsize=10,pad=7)
    save(fig,pdf,"05-position")


def controls(pdf):
    fig=page(6,"Position correction   /   Related contrasts","The apparent relative gain comes from a weaker control",
        "Matched LookWhere loses mIoU with the correction. That makes SoftWhere’s relative change positive even as its own gain is uncertain.",
        "The interaction is the difference between the two correction effects. Its positive sign cannot establish a gain over native LookWhere.\nRolling the surface by (18,18) preserves its spatial autocorrelation on a periodic grid. The resulting boundary seam limits interpretation.")
    forests(fig,pairs("delta_pp",("matched_gain","correction_interaction","soft_vs_rolled")),
            ("LookWhere change","Soft minus LookWhere","Soft vs. rolled penalty"),(BLUE,TEAL,RUST))
    save(fig,pdf,"06-controls")


def coverage(pdf):
    fig=page(7,"Component coverage   /   Secondary outcomes","Higher pixel mIoU comes with fewer component hits",
        "Change in crowded-scene recall from each method’s native layout. More negative values mean more components missed.",
        "Recall counts any selected site within a 3–25-cell connected component. The crowded subset contains 8,489 such components in 810 images.\nSelection is identical across readouts. The two LookWhere native layouts are also identical across the two seeds.")
    labels=["42   ·   SoftWhere","42   ·   LookWhere","43   ·   SoftWhere","43   ·   LookWhere"]
    data=[]
    for key in ("mild_loss","r4_loss","gain"):
        series=[]
        for s in S:
            d=SEEDS[s]["components"]["crowded"]["any_hit"]["delta_pp"]
            for m in ("soft","matched"):
                v=d[m+"_"+key]
                series.append(v if key=="gain" else negate(v))
        data.append(series)
    forests(fig,data,("8 sites   ·   4 cells","Up to 24   ·   4 cells","Position correction"),(TEAL,RUST,BLUE),labels,"SEED   /   SELECTOR")
    save(fig,pdf,"07-coverage")



def tradeoff(pdf):
    fig=page(8,"Accuracy and coverage   /   Balanced readout","Moving more sites trades crowded recall for pixel mIoU",
        "Each line follows one frozen selector through native sites, eight moves, then up to 24 moves at radii four and eight. All use 72 sites.",
        "The lines connect evaluated settings. They do not interpolate performance between settings. Each panel reuses the same 2,019 images.\nThe independent correction is shown as a cross. Its position depends on both the selector and the readout.")
    for i,s in enumerate(S):
        ax=fig.add_axes([.105+.459*i,.256,.378,.409])
        ax.set_xlim(53,66.7)
        ax.set_ylim(28.85,32.02)
        ax.set_xticks(np.arange(54,67,2))
        ax.set_yticks([29,30,31,32])
        ax.set_xlabel("Crowded recall (%)",labelpad=7)
        if i==0:
            ax.set_ylabel("Pixel mIoU (%)",labelpad=9)
        ax.set_title("Seed "+s,loc="left",size=12.4,color=NAVY,weight="bold",pad=14)
        ax.grid(color=GRID,alpha=.8)
        v=SEEDS[s]
        for m,col in (("soft",TEAL),("matched",BLUE)):
            p=[m+"_"+a for a in ("native","mild","r4","r8","corrected")]
            x=[v["components"]["crowded"]["any_hit"]["percent"][e][0] for e in p]
            y=[v["shared"]["percent"][e][0] for e in p]
            ax.plot(x[:4],y[:4],lw=1.9,c=col)
            for j,marker in enumerate(["o","s","D","^","X"]):
                ax.scatter(x[j],y[j],color=col,marker=marker,s=100 if j!=4 else 128,
                           edgecolor="white",linewidths=1,zorder=4)
    keys=[Line2D([],[],c=TEAL,lw=2.9,label="SoftWhere"),Line2D([],[],c=BLUE,lw=2.9,label="LookWhere + NMS")]
    for label,m in zip(["Native","8 moves","Radius 4","Radius 8","Corrected"],["o","s","D","^","X"]):
        keys.append(Line2D([],[],marker=m,markersize=7.2,linestyle="",color=MUTED,label=label))
    fig.legend(handles=keys,bbox_to_anchor=(.5,.15),loc="lower center",ncol=7,frameon=False,
               fontsize=10.3,borderaxespad=0,handlelength=1.6,columnspacing=1.6)
    save(fig,pdf,"08-tradeoff")


def neighbors(pdf):
    fig=page(9,"Post hoc   /   Grid distances","Moves fill gaps between selected patches",
        "SoftWhere layouts, averaged over both seeds for display. The values summarize all 1,369 grid locations per image. Smaller is closer.",
        "Both seeds show a smaller mean nearest distance in all 2,019 images at radius four. The same trend appears in matched LookWhere averages.\nThe frozen readout uses five neighbors. A geometry change could affect interpolation. This association does not identify a causal mechanism.")
    labels=["Native","8 moves","Radius 4","Radius 8","Corrected","Shuffled"]
    keys=["native","mild","r4","r8","corrected","sham"]
    for i,(metric,title) in enumerate([("mean_first","Nearest site"),("p95_first","95th percentile"),("mean_fifth","Fifth nearest site")]):
        ax=fig.add_axes([.15+i*.29,.245,.215,.422])
        vals=np.array([[G[s]["soft"]["policies"][k]["average"][metric] for k in keys] for s in S]).mean(axis=0)
        colors=[MUTED,TEAL,TEAL,TEAL,RUST,BLUE]
        left=[2.39,5.65,6.4][i]
        right=[3.80,9.36,7.38][i]
        ax.set_xlim(left,right)
        ax.set_ylim(5.52,-.6)
        ax.set_yticks(range(6),labels if i==0 else [""]*6)
        ax.tick_params(axis="y",pad=11)
        ax.set_xticks([[2.5,3,3.5],[6,7,8,9],[6.5,6.75,7,7.25]][i])
        ax.grid(axis="x",color=GRID)
        ax.set_axisbelow(True)
        for j,(val,c) in enumerate(zip(vals,colors)):
            ax.plot([vals[0],val],[j,j],lw=2,color=GRID)
            ax.scatter(val,j,s=65,color=c,zorder=4)
            ax.annotate(f"{val:.2f}",(val,j),xytext=(10,0),textcoords="offset points",
                        ha="left",va="center",color=c,weight="bold",size=10.8,
                            bbox=dict(facecolor="white",edgecolor="none",pad=.45))
        ax.axvline(vals[0],c=MUTED,ls="--",lw=1.1)
        ax.set_title(title,loc="left",pad=12,fontsize=12,weight="bold",color=NAVY)
    fig.text(.15,.16,"Euclidean distance in grid cells. The middle panel averages the per-image 95th percentile of nearest-site distances.",color=MUTED,size=10.6)
    save(fig,pdf,"09-neighbors")


def rare(pdf):
    fig=page(10,"Post hoc   /   Occupancy","Two thirds of corrected sites were never selected during fitting",
        "Among 1,369 cells, 252 had zero native SoftWhere selections for seed 42 and 248 for seed 43. Those cells receive a large score bonus.",
        "For a zero-count cell the correction adds 3.43 standardized score units. The matched LookWhere fit visited all 1,369 cells.\nThe reversal suggests that the penalty overweights rare sites. It does not show that those sites lack semantic value.")
    for i,s in enumerate(S):
        ax=fig.add_axes([.163+i*.425,.229,.345,.434])
        vals=G[s]["soft"]["policies"]
        keys=["native","r4","corrected","sham","rolled"]
        colors=[MUTED,TEAL,RUST,BLUE,BLUE]
        shares=[vals[k]["never_selected_pct"] for k in keys]
        ax.barh(np.arange(len(keys)),shares,height=.52,color=colors)
        ax.set_ylim(4.6,-.6)
        ax.set_xlim(0,83)
        ax.set_xticks([0,20,40,60,80],["0%","20%","40%","60%","80%"])
        ax.set_yticks(np.arange(5),["Native","Radius 4","Corrected","Shuffled","Rolled"] if i==0 else [""]*5)
        ax.tick_params(pad=10)
        ax.set_axisbelow(True)
        ax.grid(axis="x",color=GRID)
        for j,t in enumerate(shares):
            ax.text(t+1.8,j,f"{t:.3f}%" if t<.1 else f"{t:.2f}%",ha="left",va="center",
                    weight="bold",color=colors[j],size=11)
        ax.set_title("Seed "+s,loc="left",weight="bold",size=12.5,color=NAVY,pad=12)
        ax.axvline(G[s]["soft"]["never_sites"]/1369*100,ls="--",lw=1.4,c=MUTED)
    fig.text(.164,.154,"Share of calibration selections on never-visited cells. Dashes mark those cells’ share of the grid.",size=10.6,color=MUTED)
    save(fig,pdf,"10-rare")


def machine(pdf):
    fig=page(11,"Replay throughput   /   Four-chip TPU v6e","Both runs scored about 22 images per second",
        "Each image entails 20 sparse extractions and 40 readout evaluations. Colored lines show separate chips during the common scoring window.",
        "Sampled tpu-top values every ~0.5 s. Timing spans use the earliest rank start and latest rank stop, including the padded tail.\nMedian duty uses the per-sample mean of four chips. The 9% TensorCore reading and HBM occupancy measure different resources.")
    palette=[TEAL,BLUE,"#B46C0E","#954D78"]
    for i,s in enumerate(S):
        left=.133+i*.44
        v=M[s]["phases"]["score"]
        ts=np.asarray(T[s]["score"])
        label=f"Seed {s}     {v['recipients_s']:.2f} images/s     {v['seconds']:.2f} s"
        fig.text(left,.704,label,weight="bold",size=12.3)
        for j,metric in enumerate(["HBM (%)","TensorCore\n(%)","Duty (%)"]):
            ax=fig.add_axes([left,.553-j*.159,.367,.113])
            for rank,c in enumerate(palette):
                ax.plot(ts[:,0],ts[:,1+4*j+rank],c=c,lw=.96,alpha=.74)
            ticks=([0,15,30],[0,5,10],[0,50,100])[j]
            ax.set_ylim(-ticks[-1]*.04,ticks[-1]*1.05)
            ax.set_yticks(ticks)
            ax.set_xlim(0,94)
            ax.set_xticks([0,15,30,45,60,75,90])
            if j!=2:
                ax.set_xticklabels([])
            ax.tick_params(labelsize=9.6,pad=6)
            ax.grid(color=GRID,alpha=.75,lw=.6)
            if not i:
                fig.text(.042,.61-j*.159,metric,va="center",weight="bold",size=9.7,color=MUTED)
    for j,c in enumerate(palette):
        fig.text(.133+.077*j,.155,f"Chip {j}",c=c,size=10.3,weight="bold")
    fig.text(.573,.155,"Seconds since the last rank began scoring",color=MUTED,size=10.6)
    save(fig,pdf,"11-utilization")


def profile(pdf):
    fig=page(12,"Isolated XProf   /   Single policy","The one-policy profile shows limited compute use",
        "Corrected SoftWhere with the balanced readout. Three warmup and five active steps per rank, captured separately after the full replay.",
        "XProf labels the aggregate regime HBM-bound. Occupancy is the fraction of memory allocated. Bandwidth is the rate of data movement.\nThese short, synchronized profiles differ from replay timing. Neither measurement demonstrates a deployment speedup.")
    fields=["peak_hbm_gib","hbm_bw_gibs","duty_cycle_pct","compute_efficiency_pct","roofline_efficiency_pct"]
    labels=["Peak HBM","Bandwidth","Duty cycle","Compute","Roofline"]
    units=["GiB","GiB/s","%","% of peak","% of bound"]
    xpos=np.array([.276,.431,.583,.73,.882])
    for x,label,u in zip(xpos,labels,units):
        fig.text(x,.684,label,ha="center",weight="bold",size=12.1)
        fig.text(x,.651,u,ha="center",size=10.1,color=MUTED)
    for i,s in enumerate(S):
        for k,t in enumerate(M[s]["profile"]["ranks"]):
            y=.6-(i*4+k)*.05-i*.029
            if k%2==0:
                fig.add_artist(mpl.patches.Rectangle((.045,y-.024),.907,.049,color=PALE,zorder=-1))
            if k==0:
                fig.text(.054,y,"Seed "+s,va="center",weight="bold",size=11.6,color=TEAL if i==0 else BLUE)
            fig.text(.141,y,"Rank "+str(k),va="center",size=10.7,color=MUTED)
            for x,field,precision in zip(xpos,fields,[3,1,1,3,2]):
                v=t["summary"]["xprof/"+field]
                fig.text(x,y,f"{v:.{precision}f}",va="center",ha="center",weight="bold" if field.startswith("compute") else "normal",
                         size=11.4,color=RUST if field.startswith("compute") else NAVY)
    fig.text(.052,.156,"Each chip has 31.24 GiB available. XProf measured a peak allocation of about 27.4% of that capacity.",color=MUTED,size=10.6)
    save(fig,pdf,"12-profile")


if __name__=="__main__":
    with PdfPages(ROOT / "spatial-replay.pdf",
                  metadata={"Title":"Spatial disruption and position correction at 72 patches",
                            "Author":"SoftWhere · PR 44","CreationDate":None,"ModDate":None}) as pdf:
        for chart in (moved,movement,dose,correction,concentration,controls,coverage,tradeoff,
                      neighbors,rare,machine,profile):
            chart(pdf)
