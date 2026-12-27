"""Release only verified, aggregate-only evidence for the complete #74 replay.

Run in a new CPU process after clean torchrun exit and the independent frozen
reporter. This file cannot score, resume, schedule or approve an experiment.
"""
from __future__ import annotations

import csv
import json
import math
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

from export74 import (BASE, REV, PIN, TAGS, INPUT, RESULT_ID, guard, digest, fp, metadata,
                        checked_json, session, start, artifact, readback)
from tools.report_refcoco_donor_sites import CELLS, METRICS

PRIMARY={k:"image_own" if k.endswith("B") else "interaction" for k in TAGS}
SEC=("recipient_site","donor_site","blank_site","image_own","image_paired","interaction",
     "recipient_minus_blank","recipient_order","interaction_order")


def verify_evidence(report,seal):
    guard(report["registration_sha256"]==seal["registration"]==PIN and
          fp(report["fingerprints"])==INPUT and report["seal_sha256"]==fp(seal) and
          report["status"]=="diagnostic" and report["smoke_overlap_verified"] is True and
          report["decoder"]=="unpadded_scalar_no_cache" and report["draws"]==20000 and
          report["bootstrap_seed"]==42 and report["adjusted_level"]==.9875 and
          report["historical_D_two_seed_gate_passed"] is False and
          report["category_control_complete"] is True and seal["smoke"] is False,
          "Only the sealed diagnostic is eligible")
    guard(set(report["fits"])==set(TAGS)==set(seal["cells"])==set(seal["overlap"]))
    for tag in TAGS:
        fit=report["fits"][tag]
        guard(seal["cells"][tag]["recipients"]==fit["recipients"]==10136 and fit["photos"]==1538 and
              seal["cells"][tag]["anchors"]==(0 if tag.endswith("B") else 64) and
              len(seal["overlap"][tag])==4 and set(fit["cells"])==set(CELLS),"Incomplete fit")
        info=fit["same_category"]
        guard(info["original_same_category_pairs"]==4889 and info["original_same_category_photos"]==1520)
        cells=fit["cells"]
        guard(cells["matched"]==cells["sham"],"Sham")
        if tag.endswith("B"):
            for suffix in ("","_raster"):
                for a,b in (("matched","swapped"),("wrong_image","wrong_swapped"),("blank","blank_swapped")):
                    guard(cells[a+suffix]==cells[b+suffix],"Image-only equality")
        for cell in cells.values():
            guard(set(cell)==set(METRICS)|{"correct","invalid"})
            guard(0<=cell["accuracy_pct"]<=100.000001 and 0<=cell["invalid_pct"]<=100.000001 and
                  0<=cell["iou"]<=1.000001 and 0<=cell["correct"]+cell["invalid"]<=10136)
        for control in SEC:
            c=fit["contrasts"][control]
            guard(c["clusters"]==(1538 if c["unit"]=="photo" else 769))
        p=fit["contrasts"][PRIMARY[tag]]
        guard(p["unit"]=="reciprocal_donor_pair" and p["clusters"]==769)
        rec=p["accuracy_pct"]
        y={k:z["accuracy_pct"] for k,z in cells.items()}
        effect=y["matched"]-y["wrong_image"]
        if tag.endswith("D"):
            effect-=y["swapped"]-y["wrong_swapped"]
        guard(abs(rec["estimate"]-effect)<1e-8)
        guard((rec["adj_lo"] is None and rec["adj_hi"] is None)
              or rec["adj_lo"]<=rec["lo95"]<=rec["hi95"]<=rec["adj_hi"])
    # Reporting schema carries numeric aggregate fields, categorical status,
    # protocol strings and digests only. Never accept row-level arrays.
    def inspect(node):
        if isinstance(node,dict):
            for k,v in node.items():
                guard(k not in {"rows","expressions","tokens","sites","prompts","image_id","ann_id","ticket",
                                "prompt","text","prediction","answer","image","private","prompt_ids","question"})
                inspect(v)
        elif isinstance(node,str):
            guard(len(node)<512 and not re.search(r"/home/|/dev/shm|\.env|https?://|WANDB_API",node))
        else:
            guard(node is None or type(node) in (int,float,bool) and math.isfinite(node))
    inspect(report)


def confirm(tag):
    guard(re.fullmatch(r"initial|resume-\d{8}T\d{6}Z",tag))
    root=BASE/"frozen"
    reg=metadata(root)
    guard(not any(root.glob("*/rank-*/conflict-*")))
    guard(len(list(root.glob("*/rank-*/batch-*.json")))==5072)
    rc,seconds=map(int,(BASE/(tag+".status")).read_text().split())
    guard(rc==0 and seconds>0,"Only a clean distributed exit is admissible")
    seal=checked_json(root/"complete.json")
    report=checked_json(BASE/"verified-aggregate.json")
    check_log=(BASE/(tag+".log")).read_text(errors="replace")
    guard("Registration SHA256 "+PIN in check_log and "Complete SHA256 "+fp(seal) in check_log)
    guard(seal["overlap"]==reg["smoke_overlap"])
    guard("Verified diagnostic "+fp(seal) in (BASE/"analysis.log").read_text())
    verify_evidence(report,seal)
    span=int((BASE/"verification.end").read_text())-int((BASE/"initial.start").read_text())
    guard(span>=seconds)
    return report,dict(commit=REV,registration=PIN,seal=fp(seal),last_launch_seconds=seconds,
                       total_elapsed_to_cpu_verification_s=span,recovery=tag!="initial",
                       receipts=5072,requests=40544,outcomes=527072,sample="historical UNC development",
                       training_updates=0,refclef_scored=False)


def write_csv(path,fields,rows):
    with path.open("x",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def table(rows):
    return "\n".join("| "+" | ".join(map(str,r))+" |" for r in rows)


def interval(c,adjust=True):
    a,b=("adj_lo","adj_hi") if adjust else ("lo95","hi95")
    return ("undefined" if c[a] is None else f'[{c[a]:+.3f}, {c[b]:+.3f}]')


def panels(folder,report,clock):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    import numpy as np
    from matplotlib.ticker import MaxNLocator
    colors=["#07665E","#3059A5","#546DB4","#268379"]
    ink="#102F45"
    plt.rcParams.update({"font.size":11,"axes.spines.right":False,"axes.spines.top":False,
                         "text.color":ink,"axes.labelcolor":ink,"axes.edgecolor":"#A4B7BF",
                         "ytick.color":ink,"xtick.color":ink,"font.family":"DejaVu Sans",
                         "pdf.fonttype":42,"figure.facecolor":"white"})
    fits=report["fits"]
    names=[t[-1]+t[:2] for t in TAGS]
    metrics={}
    primary=[]
    signal={}
    for tag,name in zip(TAGS,names):
        p=fits[tag]["contrasts"][PRIMARY[tag]]["accuracy_pct"]
        metrics["primary/"+name+"_pp"]=p["estimate"]
        for key in ("adj_lo","adj_hi"):
            if p[key] is not None:
                metrics["primary/"+name+"_"+key+"_pp"]=p[key]
        signal[name]=p["adj_lo"] is not None and p["adj_lo"]>0
        primary.append([name,"Image and prefix" if tag.endswith("B") else "Site interaction",
                      f'{p["estimate"]:+.3f}',interval(p),p["nonzero_clusters"]])
        for condition,value in fits[tag]["cells"].items():
            metrics["accuracy/"+name+"_"+condition+"_pct"]=value["accuracy_pct"]
            metrics["invalid/"+name+"_"+condition+"_pct"]=value["invalid_pct"]
    def save(fig,pdf,key,title,foot):
        fig.subplots_adjust(left=.205,right=.96,top=.79,bottom=.19,wspace=.27,hspace=.3)
        fig.text(.045,.93,"SOFTWHERE    /    HISTORICAL UNC    /    K72",fontsize=10,color=colors[0],weight="bold")
        fig.text(.045,.855,title,fontsize=19,weight="bold")
        fig.text(.045,.055,foot,fontsize=9.5,color="#42596B",wrap=True)
        fig.savefig(folder/(key+".png"),dpi=160)
        pdf.savefig(fig)
        plt.close(fig)
    def plot_ci(ax,items,labels,adjust):
        ax.axvline(0,color="#8DA5AE",lw=1)
        for i,entry in enumerate(items):
            y=len(labels)-i-1
            x=entry["estimate"]
            lo,hi=(entry["adj_lo"],entry["adj_hi"]) if adjust else (entry["lo95"],entry["hi95"])
            c=colors[i%4]
            if lo is not None:
                ax.hlines(y,lo,hi,lw=3,color=c)
                ax.vlines([lo,hi],y-.085,y+.085,color=c,lw=1.6)
            ax.scatter(x,y,s=61,color=c if lo is not None else "white",edgecolor=c,zorder=3)
        ax.set_yticks(range(len(labels)),labels[::-1])
        ax.set_ylim(-.55,len(labels)-.45)
        ax.xaxis.set_major_locator(MaxNLocator(6))
        ax.grid(axis="x",color="#EBF0F2")
        ax.set_axisbelow(True)
        ax.set_xlabel("Accuracy difference (percentage points)")
    with PdfPages(folder/"frozen-donor-report.pdf") as pdf:
        fig,axes=plt.subplots(1,2,figsize=(12,6))
        for ax,ids,title in zip(axes,((0,3),(1,2)),("B  |  Correct image and prefix minus donor","D  |  Recipient minus donor swap effect")):
            plot_ci(ax,[fits[TAGS[i]]["contrasts"][PRIMARY[TAGS[i]]]["accuracy_pct"] for i in ids],
                    [names[i] for i in ids],True)
            ax.set_title(title,fontsize=12,loc="left")
        save(fig,pdf,"primary","Does the reader use the image and the sites?",
             "98.75% Bonferroni intervals across four tests. Each estimate uses 769 reciprocal groups. Open symbols indicate undefined intervals.")
        fig,axes=plt.subplots(1,2,figsize=(13,7.2))
        for ax,metric,title in zip(axes,("accuracy_pct","invalid_pct"),("Box success at IoU ≥ 0.5 (%)","Invalid outputs (%)")):
            for i,tag in enumerate(TAGS):
                z=[fits[tag]["cells"][cell][metric] for cell in CELLS]
                ax.scatter(z,np.arange(len(CELLS))+(i-1.5)*.16,s=24,color=colors[i],label=names[i])
            ax.set_yticks(range(len(CELLS)),[x.replace("_"," ") for x in CELLS] if ax is axes[0] else [])
            ax.set_title(title,fontsize=12,loc="left")
            ax.grid(axis="both",color="#E3EBEE")
            ax.invert_yaxis()
            ax.set_axisbelow(True)
            ax.legend(loc="lower center",bbox_to_anchor=(.5,-.2),ncol=4,frameon=False,fontsize=9)
        save(fig,pdf,"cell-rates","Accuracy and invalid boxes across all 13 conditions",
             "Each of 1,538 photographs has equal weight. Invalid boxes count as misses. Raster repeats change only the presentation order.")
        fig,axes=plt.subplots(1,2,figsize=(13,6.8))
        for ax,tag in zip(axes,("42-D","43-D")):
            plot_ci(ax,[fits[tag]["contrasts"][key]["accuracy_pct"] for key in SEC],
                    [key.replace("_"," ") for key in SEC] if ax is axes[0] else [""]*len(SEC),False)
            ax.set_title("Question-conditioned reader   /   D"+tag[:2],loc="left",fontsize=12)
        save(fig,pdf,"controls","How site exchange depends on the image",
             "Nominal 95% paired intervals. Recipient contrasts use photographs and donor contrasts keep pairs intact. Open symbols indicate undefined intervals.")
    write_csv(folder/"cells.csv",["checkpoint","condition",*METRICS,"correct","invalid"],
              [dict(checkpoint=t,condition=k,**v) for t in TAGS for k,v in fits[t]["cells"].items()])
    comparisons=[]
    for tag in TAGS:
        for effect,c in fits[tag]["contrasts"].items():
            for metric in METRICS:
                comparisons.append(dict(checkpoint=tag,contrast=effect,metric=metric,unit=c["unit"],
                                    clusters=c["clusters"],**c[metric]))
    write_csv(folder/"contrasts.csv",["checkpoint","contrast","metric","unit","clusters","estimate",
               "nonzero_clusters","lo95","hi95","adj_lo","adj_hi"],comparisons)
    def state(prefix):
        return ("positive in both seeds" if all(signal[prefix+s] for s in ("42","43"))
                else "no two-seed positive finding at the adjusted level")
    text=("# Historical K72 frozen donor replay\n\n"
          "This is a diagnostic on previously examined photographs. No RefCLEF scores or training are included.\n\n"
          f"**B image and prefix contrast** — {state('B')}.\n\n"
          f"**D site interaction** — {state('D')}.\n\n"
          "A positive interaction means the matched-site effect is larger on the recipient than on the donor. "
          "This design cannot separate pixel and prefix utility or demonstrate useful acquisition of four added sites.\n\n"
          +table([["Fit","Primary comparison","Effect (pp)","98.75% interval","Active groups"],["---"]*5,*primary])+
          "\n\nFour two-sided Bonferroni tests. All 769 donor blocks remain intact. Undefined intervals have insufficient variation. "
          "The archive includes all 52 checkpoint-condition combinations and all estimates, secondary intervals, validity and same-category margins. "
          "The earlier #72 decision is unchanged. Both #80 and #76 remain separate prerequisites to training.\n\n"
          f"Time through verification was {clock['total_elapsed_to_cpu_verification_s']/3600:.3f} hours. "
          f"Reproduction uses [the frozen protocol](https://github.com/engichang1467/softwhere/blob/{REV}/docs/textaware-74-frozen-donor-sites.md).\n")
    (folder/"results.md").write_text(text)
    metrics.update({"final/receipts":5072,"final/outcomes":527072,"final/optimizer_updates":0,
                    "final/elapsed_seconds":clock["total_elapsed_to_cpu_verification_s"]})
    return metrics


def main():
    os.umask(0o077)
    os.environ["MPLCONFIGDIR"]=str(BASE/"plot-cache")
    report,clock=confirm(sys.argv[1])
    dest=BASE/"public"/"frozen-report"
    names=["report.json","provenance.json","results.md","cells.csv","contrasts.csv","primary.png",
           "cell-rates.png","controls.png","frozen-donor-report.pdf"]
    label="textaware-74-frozen-donor"
    resume=len(sys.argv)>2 and sys.argv[2]=="--verify-release"
    guard(len(sys.argv)==2 or (resume and len(sys.argv)==3))
    if resume:
        receipt=checked_json(BASE/"full-upload.json")
        guard(receipt["run_id"]==RESULT_ID and receipt["artifact"].split(":")[0]==label)
        guard(checked_json(dest/"report.json")==report and checked_json(dest/"provenance.json")==clock)
        guard(set(receipt["files"])==set(names) and all(digest(dest/n)==receipt["files"][n] for n in names))
    else:
        if dest.exists():
            guard(checked_json(dest/"report.json")==report and checked_json(dest/"provenance.json")==clock)
            saved=checked_json(BASE/"pending-results.json")
            guard(set(saved["files"])==set(names) and all(digest(dest/n)==saved["files"][n] for n in names))
            metrics=saved["metrics"]
        else:
            pending=BASE/"public"/"pending-report"
            pending.mkdir(mode=0o700,parents=True,exist_ok=False)
            for name,value in (("report.json",report),("provenance.json",clock)):
                (pending/name).write_text(json.dumps(value,allow_nan=False,indent=2,sort_keys=True)+"\n")
            metrics=panels(pending,report,clock)
            with (BASE/"pending-results.json").open("x") as f:
                json.dump(dict(metrics=metrics,files={n:digest(pending/n) for n in names}),f,
                          sort_keys=True,allow_nan=False)
            pending.rename(dest)
        guard(not (BASE/"full-upload.json").exists(),"Use --verify-release for an existing upload")
        # Avoid generating duplicate runs or changing a pre-existing remote artifact.
        with session(),start(RESULT_ID,"#74 · sealed frozen K72 results","frozen-evaluation",
                        config=dict(registration_sha256=PIN,committed=True,budget=72,
                                    draws=20000,bootstrap_seed=42,completion=clock["seal"])) as run:
            receipt=artifact(run,dest,names,label,"reported-aggregates",metrics,
                             "Complete historical panel with independent CPU verification")
        with (BASE/"full-upload.json").open("x") as f:
            json.dump(receipt,f,sort_keys=True)
    evidence=readback(receipt,tries=16)
    final=BASE/"full-verified.json"
    if final.exists():
        guard(checked_json(final)==evidence)
    else:
        with final.open("x") as f:
            json.dump(evidence,f,sort_keys=True)
    print("Verified",evidence["run"],evidence["artifact"])


if __name__=="__main__":
    main()
