"""Deterministic charts for the PR55 paired decision supplement. No raw data required."""

import argparse
import csv
import json
from pathlib import Path


from plates import (
    COLORS, INK, LIGHT, LINE, MUTED, NAVY, OCHRE, PAPER, PINE, RUST, VIOLET,
    Rectangle, document, legend, note, page, panel, rule, seed_title, signed,
)


SEEDS = ("42", "43")
MAIN = "live_replay-live_exchange"
FROZEN = "live_replay-frozen"
TITLES = {
    "frozen": "Initial head", "grid": "Grid", "lookwhere": "LookWhere D2",
    "control": "Task only", "exchange": "Frozen exchange", "replay": "Frozen replay",
    "live_exchange": "Live exchange", "live_replay": "Live replay",
}
SIZES = ("all", "3-5", "6-12", "13-25")
DOSSIER = "PR55   /   DECISION AUDIT"


def card(i, part, headline, sub, finding, *foot):
    return page(finding, headline, sub, part, i, 9, foot)


def box(f, left, bottom, width, height, color):
    f.add_artist(Rectangle((left, bottom), width, height, transform=f.transFigure,
                           facecolor=color, edgecolor="none", zorder=-1))


def breakdown(d):
    f = card(1, "Allocation", "Where the 72 selections went",
             "Each seed uses the same 810 crowded images. There are 58,320 selected sites per policy across those images.",
             "Live replay reduced repeat visits. More sites also fell outside eligible components, leaving fewer distinct hits.",
             "One first hit per distinct 3–25-cell component. Repeat counts include all later hits within that image.",
             "Other sites can still be useful for segmentation. These are development scenes.")
    legend(f, [("Distinct hits", PINE), ("Repeat visits", OCHRE), ("Other sites", MUTED)], spacing=.2)
    order = ("lookwhere", "frozen", "live_replay", "live_exchange", "replay", "exchange", "control", "grid")
    for j, seed in enumerate(SEEDS):
        base = .05 + .463*j
        note(f, base, .675, "Seed " + seed, 14, COLORS[j], True)
        for x, title in zip((.25, .336, .424), ("Distinct", "Repeats", "Other")):
            note(f, base+x, .675, title, 11.8, MUTED, True, "right")
        for index, arm in enumerate(order):
            row = d["results"][seed]["turnover"]["arms"][arm]["crowded"]
            y = .616 - .055*index
            if arm == "live_replay":
                box(f, base-.008, y-.024, .443, .052, "#E4F4F1")
            note(f, base, y, TITLES[arm], 11.8, INK, arm == "live_replay")
            for k, x, color in zip(("unique", "duplicates", "off_eligible"),
                                   (.25, .336, .424), (PINE, OCHRE, MUTED)):
                note(f, base+x, y, f"{row[k]:,}", 12.8, color, True, "right")
                if k == "unique":
                    rule(f, base+x-.063, base+x-.063+.063*row[k]/6000, y-.016, color, 1.6)
            if arm != "live_replay":
                rule(f, base, base+.422, y-.027, LIGHT, .9)
    return f


def ledger(d):
    f = card(2, "Turnover", "The net change hides which components moved",
             "Live replay versus each reference at 72 patches. A gain is a newly covered component. A loss is one no longer covered.",
             "Against the initial head, live replay gained 770 and 787 components but lost 1,025 and 1,016.",
             "Rows use the same 8,489 crowded components. Gains and losses count unique components within each image.",
             "The two seeds share scenes. Choosing an alternative can change which sites are available later.")
    legend(f, [("Lost", RUST), ("Gained", PINE), ("Net change in hits", INK)], spacing=.15)
    for j, seed in enumerate(SEEDS):
        ax = panel(f, .177+j*.425, .247, .335, .385)
        seed_title(ax, seed)
        order = ("grid", "lookwhere", "frozen", "control", "replay", "live_exchange")
        ax.set(xlim=(-3350, 5350), ylim=(5.6, -.6))
        ax.set_yticks(range(6), [TITLES[k] for k in order] if j == 0 else [], fontsize=11.5)
        ax.set_xticks([-2000, -1000, 0, 1000, 2000], ["2,000", "1,000", "0", "1,000", "2,000"])
        ax.spines["bottom"].set_visible(False)
        ax.grid(axis="x", linestyle=":")
        ax.axvline(0, c=MUTED, lw=1)
        for y, ref in enumerate(order):
            v = d["linked"]["live_replay-" + ref]
            a, b = v["gain"]["seed"+seed], v["loss"]["seed"+seed]
            ax.barh(y, -b, height=.44, color=RUST)
            ax.barh(y, a, height=.44, color=PINE)
            ax.text(-b-72, y, f"{b:,}", va="center", ha="right", fontsize=10.8, color=RUST)
            ax.text(a+72, y, f"{a:,}", va="center", ha="left", fontsize=10.8, color=PINE)
            ax.text(5320, y, signed(a-b, 0), va="center", ha="right", weight="bold", fontsize=12)
    return f


def overlap(d):
    f = card(3, "Paired identities", "Did both seeds change the same components?",
             "Rows give the outcome in seed 42. Columns give the outcome in seed 43. Each component appears once in each matrix.",
             "Both replay heads lost the same 888 components relative to initialization and gained the same 673.",
             "The live replay versus exchange contrast has 8 common gains and 5 common losses. Fourteen changes reversed sign.",
             "Unchanged means the component remained covered or remained missed in that seed. Repeated labels do not add new evidence.")
    for j, (key, label) in enumerate(((FROZEN, "Live replay vs initial head"), (MAIN, "Live replay vs live exchange"))):
        x = .06 + j*.466
        note(f, x, .709, label, 14.5, INK, True)
        mat = d["linked"][key]["table"]
        note(f, x, .624, "42  /  43", 10.8, MUTED, True)
        for r, name in enumerate(("Lost", "Unchanged", "Gained")):
            y = .536-.114*r
            note(f, x, y, name, 11, MUTED, True)
            note(f, x+.152+.108*r, .624, name, 11.1, MUTED, True, "center")
            for col, item in enumerate(mat[r]):
                same = r == col
                xx = x + .099 + .108*col
                color = ([RUST, INK, PINE][r] if same else LIGHT if 1 in (r, col) else "#F9ECCD")
                box(f, xx, y-.054, .105, .108, color)
                note(f, xx+.0525, y, f"{item:,}", 18.3, PAPER if same else INK, True, "center")
        lost, gained = mat[0][0], mat[2][2]
        note(f, x, .207, f"{lost+gained:,} changed in the same direction  ·  {mat[0][2]+mat[2][0]:,} in opposite directions",
             11, MUTED)
    return f


def by_size(d):
    f = card(4, "Component size", "The largest coverage losses occurred at 6–12 cells",
             "Crowded recall change in percentage points. Lines show nominal 95% intervals over 20,000 paired whole-scene resamples.",
             "Components with 6–12 cells contributed 155 of the 255 net losses in seed 42 and 139 of 229 in seed 43.",
             "Components are connected regions on the 37 × 37 patch-mode grid. Area is measured in patch cells.",
             "Resampling preserves 2,010 linked scenes. Both fitted seeds remain fixed. Size strata are exploratory.")
    legend(f, [("Seed 42", NAVY), ("Seed 43", PINE)], spacing=.14)
    for j, (key, title) in enumerate(((FROZEN, "Live replay vs initial head"), (MAIN, "Live replay vs live exchange"))):
        ax = panel(f, .18+.421*j, .249, .337, .38, title)
        ax.set(xlim=(-7.5, 2.5), ylim=(3.5, -.5))
        ax.set_xticks([-6, -4, -2, 0, 2])
        ax.set_yticks(range(4), ["All   ·   8,489", "3–5   ·   2,993", "6–12   ·   3,051", "13–25   ·   2,445"] if j == 0 else [])
        ax.axvline(0, color=MUTED, linestyle="--", lw=1)
        ax.grid(axis="x", linestyle=":")
        for y, z in enumerate(SIZES):
            for offset, seed, color in zip((-.115, .115), SEEDS, COLORS):
                data = d["linked"][key]["paired"][z]["seed"+seed+"_pp"]
                pos, delta = y+offset, data["estimate"]
                ax.plot([data["low"], data["high"]], [pos]*2, lw=2, c=color)
                ax.plot(delta, pos, "o", ms=7.5, c=color, mec="white")
                x = data["high"]+.28 if delta < -1.5 else data["low"]-.28
                ax.text(x, pos, signed(delta), fontsize=10.5, weight="bold", color=color,
                        va="center", ha="left" if delta < -1.5 else "right")
    return f


def survival(d):
    f = card(5, "Decision drift", "The same pair rarely survived late in training",
             "Live replay trajectory. Each curve uses the frozen acceptances in that interval, including pairs that became ineligible.",
             "In the last interval only 12 of 406 and 19 of 419 cached pairs survived naturally. Many more could be forced.",
             "Natural requires the original slot and alternative to recur and pass both CE thresholds. Forced starts from the current prefix.",
             "The five windows are disjoint. Step zero is a single identity check. Different windows contain different training examples.")
    legend(f, [("Same accepted pair", RUST), ("Original retained anywhere", NAVY),
               ("Forced pair comparable", PINE)], spacing=.286)
    for j, seed in enumerate(SEEDS):
        ax = panel(f, .095 + .466*j, .289, .382, .34)
        seed_title(ax, seed)
        bins = d["results"][seed]["drift"]["bins"]
        points = [b["live"]["live_replay"] for b in bins]
        ticks = ["0", "1–141", "142–283", "284–425", "426–567"]
        ax.set(xlim=(-.3,4.8), ylim=(-4,106))
        ax.set_xticks(range(5), ticks)
        ax.set_yticks([0, 25, 50, 75, 100], [f"{v}%" for v in (0,25,50,75,100)])
        ax.grid(axis="y", linestyle=":")
        ax.set_xlabel("Update range", labelpad=9)
        series = [([p["natural"]["accepted_pct"] for p in points],RUST,"o"),
                  ([p["membership"]["original"]["anywhere_pct"] for p in points],NAVY,"s"),
                  ([p["forced"]["accepted_pct"] for p in points],PINE,"^")]
        for yy, color, shape in series:
            ax.plot(range(5), yy, lw=2.15, color=color, marker=shape, ms=7, mec="white")
        # Label the well separated series with a small minimum vertical gap.
        last = sorted((yy[-1], col) for yy, col, _ in series)
        prev = -10
        for y, color in last:
            label_y = max(y, prev+11)
            ax.text(4.2, label_y, f"{y:.1f}%", color=color, weight="bold", va="center", fontsize=10.6)
            prev = label_y
    return f


def decisions(d):
    f = card(6, "Decision value", "The value of knowing the counterfactual sign",
             "Mean CE reduction vs the original choice, multiplied by 1,000. Higher is better. Only accepted frozen pairs enter here.",
             "Each sign maximizes its own hindsight reward. The size of the cross-rule penalty measures disagreement.",
             "The scheduled subset contributed to frozen supervision. Full cache includes the same observations and is a sensitivity check.",
             "Scoring a rule with the labels that defined it gives a hindsight diagnostic. It does not predict training or inference gains.")
    notes = ("Always replace", "Never replace", "Exchange sign", "Replay sign")
    rules = ("always", "never", "exchange", "replay")
    for left, scope, header in ((.05,"primary","Scheduled decisions"),(.515,"full","Full teacher cache")):
        note(f, left, .708, header, 14.5, INK, True)
        for x, title, color in ((.262,"Exchange CE",NAVY),(.397,"Replay CE",PINE)):
            note(f, left+x, .65, title, 11.8, color, True, "right")
        for j, seed in enumerate(SEEDS):
            v = d["results"][seed]["value"][scope]
            y = .646 - .225*j
            note(f, left, y, f"Seed {seed}  ·  {v['counts']['accepted']:,} pairs", 11.2, MUTED, True)
            for i, (name, key) in enumerate(zip(notes, rules)):
                yy = y-.048-i*.042
                note(f, left, yy, name, 11.4)
                for x, outcome, col in ((.262,"exchange",NAVY),(.397,"replay",PINE)):
                    gain = 1e3*v["cohorts"]["accepted"][outcome]["rules"][key]["gain"]
                    if outcome == key:
                        box(f, left+x-.104, yy-.018, .111,.036, "#E2EDF9" if col == NAVY else "#E0F4EE")
                    note(f, left+x, yy, signed(gain,3) if gain else "0.000", 12, col, outcome == key, "right")
                if i < 3:
                    rule(f,left,left+.401,yy-.02,LIGHT,.7)
    return f


def stability(d):
    f = card(7, "Sensitivity", "The opposite mIoU signs survived every deletion",
             "Live replay minus live exchange, in percentage points. Segments show the minimum and maximum estimates in each check.",
             "No single scene or class explains the sign change between seeds. Both primary adjusted intervals still cross zero.",
             "The nine two-image groups yield 512 possible ways to retain one recipient per linked scene. We evaluated every choice.",
             "The ranges describe response to deletion. All 150 classes are present in the pooled estimates.")
    legend(f, [("Seed 42", NAVY), ("Seed 43", PINE)], spacing=.14)
    ax = panel(f, .259, .256, .648, .393)
    ax.set(xlim=(-.165,.21), ylim=(4.55,-.55))
    ax.set_xticks([-.15,-.10,-.05,0,.05,.10,.15])
    ax.set_yticks(range(5), ["All 2,019 recipients","Omit one scene","Omit one class","Drop every linked group","One image per scene"])
    ax.axvline(0, lw=1.15, c=MUTED, ls="--")
    ax.grid(axis="x",linestyle=":")
    for seed, col in zip(SEEDS, COLORS):
        q = d["results"][seed]["sensitivity"]["contrasts"][MAIN]
        for j, field in enumerate((None, "leave_one_scene","leave_one_class","drop_linked","one_per_scene")):
            if field is None or field == "drop_linked":
                p = q["delta_pp"] if field is None else q[field]["delta_pp"]
                ax.plot(p, j, "o", c=col, ms=9, mec=PAPER)
                text = signed(p,3)
            else:
                lo, hi = q[field]["min_pp"], q[field]["max_pp"]
                ax.plot((lo,hi),(j,j), c=col, lw=3)
                ax.plot((lo,hi),(j,j),"|", c=col, ms=12,mew=2)
                p=(lo+hi)/2
                text=f"{signed(lo,3)} to {signed(hi,3)}"
            ax.text(p,j-.27,text,ha="center",va="center",fontsize=10.8,weight="bold",color=col)
    return f


def composition(d):
    f = card(8, "Class mix", "Similar win counts concealed different magnitudes",
             "Effects on pooled mIoU by class support. Each group contributes the sum of its 30 paired class differences divided by 150.",
             "Live replay won 73 of 150 classes in both seeds. The smallest-support group accounted for much of the reversal.",
             "Classes are grouped by mean pooled union across all eight policies per seed. Prediction-dependent support is descriptive.",
             "The groups sum to the observed effect. Class omissions and linked-scene sensitivity are separate checks.")
    legend(f, [("Seed 42", NAVY), ("Seed 43", PINE)], spacing=.14)
    ax = panel(f,.10,.274,.81,.39)
    ax.set(ylim=(-.075,.113))
    ax.set_xticks(range(5),["Q1  ·  Smallest","Q2","Q3","Q4","Q5  ·  Largest"])
    ax.set_yticks([-.05,0,.05,.10])
    ax.set_ylabel("mIoU contribution (pp)", labelpad=10)
    ax.grid(axis="y",linestyle=":")
    ax.axhline(0, lw=1, c=MUTED)
    for off, color, seed in zip((-.182,.182), COLORS, SEEDS):
        q = d["results"][seed]["sensitivity"]["contrasts"][MAIN]
        for x, z in enumerate(q["strata"]):
            num=z["delta_pp"]
            ax.bar(x+off,num,.33,color=color)
            ax.text(x+off,num+(.009 if num>=0 else -.009),signed(num,3),
                    ha="center",va="center",color=color,weight="bold",fontsize=11)
    return f


def time_cost(d):
    f = card(9, "Timing", "Refreshing the pair has a measurable cost",
             "Live minus corresponding frozen fits in 66 matched blocks of eight updates per seed. Positive values mean live took longer.",
             "Pricing a decision and checking whether it survived each accounted for about 0.12 s on a scheduled step.",
             "Means exclude the startup block and the four blocks containing checkpoint boundaries. Scheduled steps always came first.",
             "Columns overlap. Pricing and audit occur within step time. Host waits and between-step pauses can vary across runs.")
    cols=(("Price","price_difference_ms"), ("Audit","audit_difference_ms"),
          ("Scheduled","scheduled_ms"), ("Other step","ordinary_mean_ms"),
          ("Block","block_total_ms"))
    note(f,.05,.705,"Mean difference, ms",14.5,INK,True)
    for i,(head,_) in enumerate(cols):
        note(f,.415+.13*i,.68,head,12,MUTED,True,"right")
    for i,(seed,method) in enumerate((("42","exchange"),("42","replay"),("43","exchange"),("43","replay"))):
        cost=d["results"][seed]["cost"]
        fields=cost["pairs"][f"live_{method}-{method}"]["clean_blocks"]
        y=.608-i*.069
        if method == "replay":
            box(f,.043,y-.032,.914,.064,LIGHT)
        note(f,.053,y, f"Seed {seed}    /    "+method.capitalize(),12,INK,method=="replay")
        for j,(_,key) in enumerate(cols):
            v = fields[key]["mean"]
            note(f,.415+.13*j,y,signed(v,1),13,RUST if v>0 else PINE,True,"right")
    rule(f,.05,.948,.345)
    for i,seed in enumerate(SEEDS):
        x=.05+.46*i
        sh=d["results"][seed]["cost"]["shared"]
        note(f,x,.296,f"Seed {seed}   ·   five training fits plus shared preparation",11.8,COLORS[i],True)
        note(f,x,.238,f"{sh['elapsed_plus_targets_s']:.1f} s",19.8,INK,True)
        note(f,x+.14,.247,f"{sh['targets_s']:.1f} s preparation counted once",11.1,MUTED)
        note(f,x+.14,.212,f"{sh['diagnostic_s']:.1f} s audits and shadow probes",11.1,MUTED)
    return f


def sources(d, out):
    with (out / "component-changes.csv").open("x", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(["comparison","seed","area_cells","targets","gained","lost","net","delta_pp",
                    "scene_low95","scene_high95"])
        for key, row in d["linked"].items():
            for seed in SEEDS:
                t=d["results"][seed]["turnover"]["contrasts"][key]["crowded"]
                for band in SIZES:
                    summary = t["components"] if band == "all" else t["by_size"][band]
                    v=row["paired"][band]["seed"+seed+"_pp"]
                    assert abs(summary["delta_pp"]-v["estimate"]) < 1e-9
                    assert summary["net"] == summary["gained"]-summary["lost"]
                    if band == "all":
                        assert summary["gained"] == row["gain"]["seed"+seed]
                        assert summary["lost"] == row["loss"]["seed"+seed]
                    w.writerow([key,seed,band,summary["targets"],summary["gained"],summary["lost"],
                                summary["net"],v["estimate"],v["low"],v["high"]])
    with (out / "decision-value.csv").open("x", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(["seed","scope","cohort","outcome","policy","mean_ce_gain","mean_regret"])
        for seed in SEEDS:
            for scope,q in d["results"][seed]["value"].items():
                for group,v in q["cohorts"].items():
                    for outcome in ("exchange", "replay"):
                        for policy,r in v[outcome]["rules"].items():
                            w.writerow([seed,scope,group,outcome,policy,r["gain"],r["regret"]])
    with (out / "displacement.csv").open("x", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(["seed","arm","start","end","eligible_at_init","pair_recurs","original_retained",
                    "forced_comparable","forced_flipped","forced_flip_pct"])
        for seed in SEEDS:
            for item in d["results"][seed]["drift"]["bins"]:
                window = item["exposure"]
                for method,z in item["live"].items():
                    sign=z["signs"]["replay"]
                    w.writerow([seed,method,window["first_update"],window["last_update"],
                                window["frozen_accepted"],z["natural"]["accepted"],
                                z["membership"]["original"]["anywhere"],z["forced"]["accepted"],
                                sign["repriced_flips"],sign["repriced_flip_pct"]])


FIGURES=(breakdown, ledger, overlap, by_size, survival, decisions, stability, composition, time_cost)


def render(d, out):
    assert d["study_sha256"] == "2199d6319bef178ceddaa42077f5df7fea8788d11fc337bde295b27c2461337a"
    with document(out, "decision-audit", "K72 live replay • What changed in the saved runs?") as save:
        for i, draw in enumerate(FIGURES,1):
            save(draw(d), f"{i:02d}-"+draw.__name__.replace("_","-"))
        sources(d,out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    render(json.loads(args.input.read_bytes()), args.output)
