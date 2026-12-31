"""Regenerate all three engineering figures from the adjacent aggregate JSON only."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np

BASE = Path(__file__).resolve().parent
ink, slate, teal, blue, pale = "#122F47","#496377","#007D73","#3862AD","#E9EFF4"
plt.rcParams.update({"font.family":"DejaVu Sans","text.color":ink,"xtick.color":slate,
                     "ytick.color":ink,"axes.labelcolor":ink,"font.size":11})


def data(name):
    return json.loads((BASE / name).read_text())


def frame(pr, title, subtitle, foot):
    f = plt.figure(figsize=(11.3, 6.2), facecolor="white")
    f.text(.052,.924,f"SOFTWHERE    /    TEXTAWARE      •      PR {pr}      /      SYNTHETIC CHECKS ONLY",
           fontsize=10,weight="bold",color=teal)
    f.text(.05,.835,title,weight="bold",fontsize=20)
    f.text(.052,.773,subtitle,fontsize=11,color=slate)
    f.text(.052,.048,foot,fontsize=10,color=slate)
    return f


def save(f, path):
    f.savefig(BASE / path, dpi=132, metadata={"Software":"SoftWhere"})
    plt.close(f)


def qualifiers():
    sets = data("pr-119/gates.json")["fixtures"]
    keys = ["positive","one_reader_failure","no_headroom"]
    cases = ["positive","one_failure","prefix_only"]
    scores = np.array([[sets[k]["joint_fixture"][c] for k in keys] for c in cases])
    f = frame(119, "Only one combination clears all 14 checks",
              "Issue 80 tests four reader bounds. Issue 76 adds ten menu bounds, including shared layouts.",
              "Invented outcomes   •   20,000 paired draws   •   No model weights, panel access or training clearance")
    a = f.add_axes([.315,.18,.625,.45])
    a.imshow(scores,cmap=ListedColormap([pale,teal]),interpolation="nearest",aspect="auto")
    a.set_xticks(range(3), [f"{t}\n{sets[k]['menu_checks']}/10" for t,k in zip(
        ["Positive menu","One reader fails","No headroom"],keys)])
    a.set_yticks(range(3), [f"{t}\n{sets['positive']['reader_checks'][c]}/4" for t,c in zip(
        ["Positive reader","One reader fails","Prefix only"],cases)])
    a.xaxis.tick_top()
    for i in (0.5,1.5):
        a.axvline(i,color="white",lw=4)
        a.axhline(i,color="white",lw=4)
    for i,j in np.ndindex(scores.shape):
        a.text(j,i,"All pass" if scores[i,j] else "Blocked",ha="center",va="center",weight="bold",
               color="white" if scores[i,j] else ink)
    a.spines[:].set_visible(False)
    a.tick_params(length=0,pad=7)
    save(f,"pr-119/gates.png")


def scorer():
    rows = data("pr-120/scorer.json")["checks"]
    f = frame(120, "Eight objectives at the same initial scores",
              "Gradient norm with respect to option scores. Each artificial table has 18 pairs and 36 requests.",
              "No model fitting   •   Both reader tables yield the same norms   •   Objective scales differ and do not rank accuracy")
    a = f.add_axes([.257,.185,.68,.53])
    labels = ["Ordinary H","Paired H − R","Half replay","Paired H only","Unpaired detail",
              "Random sign","Reference loss","Decoded reward"]
    keys = ["ordinary","paired","half","paired_h","unpaired_detail","random_sign","answer","reward"]
    for i,color in enumerate((teal,blue)):
        x = [rows[i]["objectives"][k]["score_gradient_norm"] for k in keys]
        a.barh(np.arange(8)+(-.18 if i==0 else .18),x,height=.32,color=color,
               label=f"Seed {rows[i]['scorer_seed']}")
    a.set_axisbelow(True)
    a.grid(axis="x",color=pale)
    a.set_xticks(np.arange(0,.14,.02))
    a.set_yticks(range(8), labels)
    a.invert_yaxis()
    a.set_xlim(0,.15)
    a.tick_params(length=0,pad=6)
    a.legend(frameon=False,loc="lower right",fontsize=10)
    a.spines[:].set_visible(False)
    a.set_xlabel("Score gradient norm",fontsize=10)
    save(f,"pr-120/scorer.png")


def confirm():
    cases = data("pr-121/confirmation.json")["cases"]
    names = ["positive","no_four_detail","zero_interaction","swap_damage","primary_failure"]
    cols = [("B42","six"),("B42","eight"),("B43","six"),("B43","eight")]
    z = np.array([[cases[key][reader][test] for reader,test in cols] for key in names])
    f = frame(121,"Why the primary and attribution tests differ",
              "Six contrasts test selection. Two more test whether the four added patches supply useful detail.",
              "Scripted rates   •   100 fictional photos per case   •   10,000 joint resamples   •   B43 cannot substitute for B42")
    a = f.add_axes([.306,.15,.64,.51])
    a.imshow(z,cmap=ListedColormap([pale,teal]),interpolation="nearest",aspect="auto")
    a.set_xticks(range(4),["B42 · 6","B42 · 8","B43 · 6","B43 · 8"])
    a.set_yticks(range(5),["Positive control","No four-patch effect","Zero interaction","Only swaps worsen","Primary reader fails"])
    a.xaxis.tick_top()
    for i in range(1,5):
        a.axhline(i-.5,color="white",lw=4)
        a.axvline(i-.5,color="white",lw=8 if i==2 else 4)
    for i,j in np.ndindex(z.shape):
        a.text(j,i,"Pass" if z[i,j] else "Hold",ha="center",va="center",weight="bold",
               color="white" if z[i,j] else ink)
    a.spines[:].set_visible(False)
    a.tick_params(length=0,pad=9)
    save(f,"pr-121/confirmation.png")


if __name__ == "__main__":
    qualifiers()
    scorer()
    confirm()
