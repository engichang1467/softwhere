"""Check the original probe ranking and conditional geometry of the PR55 fits."""
import argparse
import json
import os
from hashlib import sha256
from pathlib import Path

import numpy as np

import choice_geometry
import choice_rank
import choice_trace
import choice_verify
import signal_receipt
from panel import ARMS, FIT_COMMIT, REPORTER, STUDY_SHA256, align, load, receipt, require


PROTOCOL = "75ce674a0ea41c1f3243807d6e4c9f5686b195729fb4a20d069cba604eadc885"
PRIOR = "15c41516c205e1df366e5b5fba16af3f9cd0742037ce1b2f4b73a9e50cea3b85"


def hypotheses(probes, labels):
    idx = probes["robust"]
    steps = probes["step"][idx].astype(np.int64)
    orig, alternate, replay = probes["sites"][idx].astype(np.int64).transpose(1, 0, 2)
    row = np.arange(len(orig))
    data = dict(orig=orig, step=steps, alt=alternate[row, steps],
                prefer=probes["gain"][idx, 1] > 0, crowd=labels[idx].max(1) >= 5)
    return data, labels[idx].astype(np.int64), replay


def hits(row, sites):
    return {int(x) for x in row[sites] if x >= 0}


def geometry(labels, old, A, D, T, mask):
    """Independent image-local component sets. Never count the same ID twice."""
    stats = dict(original_effect=0, forced_effect=0, vs_natural=0, forced_gain=0,
                 forced_loss=0, change_count=0)
    for i in np.flatnonzero(mask):
        p = int(D["prefer"][i])
        x = hits(labels[i], D["orig"][i])
        y = hits(labels[i], old[i])
        natural = hits(labels[i], A[i])
        best = hits(labels[i], T["forced"][i, p])
        other = hits(labels[i], T["forced"][i, 1-p])
        stats["original_effect"] += (2*p - 1) * (len(y) - len(x))
        stats["forced_effect"] += len(best) - len(other)
        stats["vs_natural"] += len(best) - len(natural)
        stats["forced_gain"] += len(best - other)
        stats["forced_loss"] += len(other - best)
        stats["change_count"] += int(len(best) != len(other))
    require(stats["forced_effect"] == stats["forced_gain"]-stats["forced_loss"],
            "Incorrect component ledger")
    return stats


def compact(D, A, T, labels, old, mask):
    prefer = D["prefer"]
    rows = np.arange(len(prefer))
    which = prefer.astype(np.int64)
    score = T["pref"]
    both = (T["rank"] > 0).all(axis=1)
    winner = T["rank"][rows, which] == 1
    rival = T["rank"][rows, 1-which] == 1
    preferred = np.where(prefer, D["alt"], D["orig"][rows, D["step"]])
    picked = np.any(A == preferred[:, None], axis=1)

    def cnt(flag):
        return int(np.count_nonzero(mask & flag))

    def rank_table(key):
        rank = T[key][rows, which]
        return [cnt(rank == 1), cnt(rank == 2), cnt((rank >= 3) & (rank <= 5)),
                cnt((rank >= 6) & (rank <= 18)), cnt(rank > 18), cnt(rank == 0)]

    cell = dict(n=int(mask.sum()), x=cnt(~prefer), y=cnt(prefer),
                strict_x=cnt(~prefer & (score < 0)), strict_y=cnt(prefer & (score > 0)),
                ties_x=cnt(~prefer & (score == 0)), ties_y=cnt(prefer & (score == 0)),
                both=cnt(both), old_rank=rank_table("oldrank"), rank=rank_table("rank"),
                winner=cnt(both & winner), rival=cnt(both & rival),
                third=cnt(both & ~winner & ~rival), preferred_any=cnt(picked),
                **geometry(labels, old, A, D, T, mask & both))
    require(sum(cell["rank"]) == sum(cell["old_rank"]) == cell["n"]
            and cell["old_rank"][-1] == 0
            and cell["winner"]+cell["rival"]+cell["third"] == cell["both"],
            "Incomplete or incompatible denominator")
    return cell


def check_prior(cell, a):
    expected = dict(n=cell["n"], preferred=cell["strict_x"]+cell["strict_y"],
                    ties=cell["ties_x"]+cell["ties_y"], available=cell["both"],
                    chosen=cell["winner"]+cell["rival"], match=cell["winner"],
                    any_preferred=cell["preferred_any"])
    require(all(v == a[k] for k, v in expected.items()), "Failed original action ledger check")


def check_rollup(cell, rank, geometry):
    # Independent compact counts must exactly equal the separate rank and
    # component summaries before rendering any labels or figures.
    cmp = geometry["pooled"]["comparisons"]
    p = cmp["preferred_rival"]
    both = rank["trained"]["both"]
    values = dict(n=rank["n"], x=rank["score"]["prefer_x"]["n"], y=rank["score"]["prefer_y"]["n"],
                  ties_x=rank["score"]["prefer_x"]["tie"], ties_y=rank["score"]["prefer_y"]["tie"],
                  strict_x=rank["score"]["prefer_x"]["strict_correct"],
                  strict_y=rank["score"]["prefer_y"]["strict_correct"],
                  winner=both["preferred_first"], rival=both["lost_to_rival"],
                  third=both["ahead_lost_to_third"]+both["behind_lost_to_third"],
                  preferred_any=rank["membership"]["preferred"]["anywhere"], both=both["n"],
                  original_effect=cmp["old_preferred_rival"]["net_hits"],
                  forced_effect=p["net_hits"], forced_gain=p["extra_hits"], forced_loss=p["lost_hits"],
                  change_count=p["more"]+p["fewer"], vs_natural=cmp["preferred_natural"]["net_hits"])
    for name, prefix in (("old_rank", "old"), ("rank", "trained")):
        values[name] = [rank[prefix]["preferred"][k] for k in (
            "rank_1", "rank_2", "rank_3_5", "rank_6_18", "rank_gt_18", "blocked")]
    require(values == cell and cell["both"] == geometry["pooled"]["both"],
            "Count or cohort disagreement")


def analyze(panel, earlier):
    probes, receipt_info = signal_receipt.hydrate(panel)
    require(receipt_info == earlier["audit"], "Probe inventory mismatch")
    idx = probes["robust"]
    D, labels, old = hypotheses(probes, panel.labels)
    scopes = dict(all=np.ones(len(labels), dtype=bool), crowd=D["crowd"])
    view, ranks, changes, live = {}, {}, {}, {}
    for array in (*D.values(), labels, old):
        array.setflags(write=False)
    for arm in ARMS:
        raw = panel.arms[arm]
        S = raw["scores"][idx]
        A = raw["sites"][idx].astype(np.int64)
        S.setflags(write=False)
        A.setflags(write=False)
        T = choice_trace.compute(D, S, A)
        for array in T.values():
            array.setflags(write=False)
        choice_verify.verify(D, S, A, T)
        ranks[arm] = choice_rank.summarize(D, A, T)
        changes[arm] = choice_geometry.summarize(D, A, T, labels, old)
        view[arm] = {}
        for name, mask in scopes.items():
            cell = compact(D, A, T, labels, old, mask)
            before = earlier["view"]["actions"]["all" if name == "all" else "crowded"][arm]
            check_prior(cell, before)
            check_rollup(cell, ranks[arm][name], changes[arm][name])
            view[arm][name] = cell
        if arm.startswith("live_"):
            live[arm] = A, T
        print("Checked ranks, suffixes and prior counts", panel.seed, arm, flush=True)

    # Cohort membership here depends on both fits. Never count blocked sites
    # as zero-value outcomes or compare unequal denominators as paired effects.
    both = {arm: (T["rank"] > 0).all(axis=1) for arm, (_, T) in live.items()}
    R, E = both["live_replay"], both["live_exchange"]
    matched, support = {}, {}
    for name, mask in scopes.items():
        joint = mask & R & E
        matched[name] = {arm: compact(D, A, T, labels, old, joint)
                         for arm, (A, T) in live.items()}
        support[name] = dict(common=int(joint.sum()), only_replay=int((mask & R & ~E).sum()),
                             only_exchange=int((mask & E & ~R).sum()), neither=int((mask & ~R & ~E).sum()))
        require(sum(support[name].values()) == int(mask.sum())
                and len({v["original_effect"] for v in matched[name].values()}) == 1
                and all(v["n"] == v["both"] == support[name]["common"] for v in matched[name].values()),
                "Unpaired live comparison")
    return dict(view=view, ranks=ranks, changes=changes, matched=matched, support=support)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("release", type=Path)
    p.add_argument("receipts", type=Path)
    p.add_argument("signal", type=Path)
    p.add_argument("destination", type=Path)
    args = p.parse_args()
    require(os.environ.get("SOFTWHERE_BACKEND") == "cpu" and not args.destination.exists(),
            "Use offline CPU with a new destination")
    require(sha256(Path(__file__).with_name("choice_protocol.md").read_bytes()).hexdigest()
            == PROTOCOL, "Wrong protocol")
    audit_bytes = args.signal.read_bytes()
    require(sha256(audit_bytes).hexdigest() == PRIOR, "Wrong prior audit")
    earlier = json.loads(audit_bytes)
    record = receipt(args.release)
    panels = [load(seed, record, args.receipts, exposures=True) for seed in (42, 43)]
    align(*panels)
    out = dict(study_sha256=STUDY_SHA256, fit=FIT_COMMIT, reporter=REPORTER, prior_sha256=PRIOR,
               protocol_sha256=PROTOCOL,
               seeds={str(p.seed): analyze(p, earlier["seeds"][str(p.seed)]) for p in panels})
    content = (json.dumps(out, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n").encode()
    with args.destination.open("xb") as fh:
        fh.write(content)
    print("Verified PR55 trained choice anatomy", sha256(content).hexdigest(), flush=True)


if __name__ == "__main__":
    main()
