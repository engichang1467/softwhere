"""Run a credential-free PR55 fixed-panel diagnostic from the sealed artifacts."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np

import signal_action
import signal_infer
import signal_receipt
import signal_sets
import signal_space
from panel import ARMS, FIT_COMMIT, REPORTER, STUDY_SHA256, align, load, receipt, require

PROTOCOL = "5aa68bc42b7e2a0402372d713549bd04f6ab4c24e073dad637c7e062bb146e3d"
RULES = {"E": "sign_E", "R": "sign_R", "A": "always", "B": "spatial"}
EFFECTS = {rule+layout: layout+"_"+rule_name for layout in "ER" for rule, rule_name in RULES.items()}
EFFECTS.update(switchE="E_sign_R-E_sign_E", switchR="R_sign_R-R_sign_E",
               joint="R_sign_R-E_sign_E", room="R_spatial-R_sign_R")
GEOMETRY = {"E": "exchange_original", "R": "replay_original", "cascade": "replay_exchange"}
DIRECTION = {"EE": "exchange_ce_exchange_hits", "ER": "exchange_ce_replay_hits",
             "RR": "replay_ce_replay_hits"}


def normalize_action(a):
    return dict(n=a["n"], preferred=a["score"]["match"], ties=a["score"]["tie"],
                available=a["reachable"]["both"], chosen=a["decision"]["pair"],
                match=a["decision"]["match"], any_preferred=a["anywhere"]["match"],
                any_other=a["anywhere"]["mismatch"])


def normalize_counts(space, effects, check):
    geom = {}
    for short, label in GEOMETRY.items():
        a = space[label]
        cell = dict(n=space["images"], added=a["extra_hits"], lost=a["lost_hits"],
                    different=a["changed_hit_sets"], positive=a["more"], negative=a["fewer"],
                    newsites=a["changed_site_sets"])
        require(cell == check["geometry"][short], "Set and array geometry differ")
        geom[short] = cell
    agree = {}
    for short, label in DIRECTION.items():
        a = space["agreement"][label]
        cell = dict(aligned=a["agree"], opposed=a["conflict"], ties=a["tie_only"], flat=a["hit_flat"])
        require(cell == check["agreement"][short], "Preference comparisons differ")
        agree[short] = cell
    changes = {}
    for short, label in EFFECTS.items():
        row = effects[label]
        require(check["net"][short] == row["net"] and row["estimate"] == 100*row["net"]/8489,
                "Policy percentages differ from independent site sets")
        changes[short] = dict(estimate=row["estimate"], low=row["lower"], high=row["upper"],
                              net=row["net"])
    return dict(geometry=geom, agreement=agree, effects=changes)


def analyze(panel):
    P, audit = signal_receipt.hydrate(panel)
    frozen = panel.arms["frozen"]
    targets = frozen["targets"]
    crowded = targets >= 6
    changes, space = signal_space.measure(P, panel.labels, frozen["hits"])
    check = signal_sets.spatial(P, panel.labels, changes, targets, frozen["hits"])
    effects = signal_infer.infer(P, changes, targets, panel.scenes, draws=20000, seed=42)
    support = dict(total=len(targets), crowded=int(crowded.sum()), components=int(targets[crowded].sum()),
                   eligible=audit["ok"], robust=audit["robust"], eligible_crowded=audit["crowded_ok"],
                   robust_crowded=audit["crowded_robust"])
    view = dict(support=support, actions=dict(all={}, crowded={}))
    for scope in ("ok", "robust"):
        view[scope] = normalize_counts(space["crowded_"+scope], effects[scope], check[scope])
    actual = {}
    for name in ARMS:
        rows = panel.arms[name]
        actual[name] = signal_action.evaluate(P, rows["scores"], rows["sites"], crowded)
        for label, key, mask in (("all", "robust", np.ones_like(crowded)),
                                 ("crowded", "robust_crowded", crowded)):
            cell = normalize_action(actual[name][key])
            require(cell == signal_sets.action(P, rows, mask), "Independent action counts differ")
            view["actions"][label][name] = cell
    return dict(audit=audit, effects=effects, counts=space, actions=actual, verification=check, view=view)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("release", type=Path)
    p.add_argument("receipts", type=Path)
    p.add_argument("destination", type=Path)
    args = p.parse_args()
    require(os.environ.get("SOFTWHERE_BACKEND") == "cpu" and not args.destination.exists(),
            "Use offline CPU and a new destination")
    require(sha256(Path(__file__).with_name("signal_protocol.md").read_bytes()).hexdigest()
            == PROTOCOL, "Wrong protocol")
    record = receipt(args.release)
    panels = [load(seed, record, args.receipts, exposures=True) for seed in (42, 43)]
    align(*panels)
    out = dict(study_sha256=STUDY_SHA256, fit=FIT_COMMIT, reporter=REPORTER,
               protocol_sha256=PROTOCOL, draws=20000, bootstrap_seed=42,
               seeds={str(panel.seed): analyze(panel) for panel in panels})
    content = (json.dumps(out, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n").encode()
    with args.destination.open("xb") as fh:
        fh.write(content)
    print("Verified PR55 fixed calibration decisions", sha256(content).hexdigest(), flush=True)


if __name__ == "__main__":
    main()
