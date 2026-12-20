"""Can one method choice per scene work across both seed-specific fits?"""
import argparse
from fractions import Fraction as F
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np

from joint_align import aligned
from joint_hits import frontier
from joint_check import verify as check_pairs
from joint_value import envelope
from panel import ARMS, align, load, receipt, require
from routing_analyze import LIVE, SCALE, ceil_pp, floor_pp, exact, choose
from routing_bound import construct
from routing_verify import verify


PROTOCOL = "5afbbfaf59132978b4dbe7fdd12688cd6350015679ea45cb34509cd41f6346a1"
INDIVIDUAL = "50f1346e35ddf2ba27e33fe9924003d869daa8bd5e9387c548d9ca915cd7228c"


def summarize(h0, h1, floor0, floor1):
    pairs = frontier(h0, h1)
    check_pairs(h0, h1, pairs)
    max0, max1 = (int(h.max(axis=1).sum()) for h in (h0, h1))
    maxsum = int((h0+h1).max(axis=1).sum())
    require(int(pairs[:, 0].max()) == max0 and int(pairs[:, 1].max()) == max1
            and int(pairs.sum(axis=1).max()) == maxsum, "Mismatched exact maxima")
    margin, _, x, y = max((min(a-floor0, b-floor1), a+b, a, b) for a, b in pairs.tolist())
    return dict(max0=max0, max1=max1, maxsum=maxsum, floor0=floor0, floor1=floor1,
                margin=margin, best0=x, best1=y, frontier_size=len(pairs))


def validate_quality(b0, b1, c0, c1, out):
    """Check aggregate ceilings, seed-transfer orientation and feasible choices."""
    h0, h1, t0, t1 = b0["hits"], b1["hits"], c0["cost"], c1["cost"]
    n, a, c = b0["I"].shape
    rows = np.arange(n)
    joint = t0+t1
    upper = (c0["independent"] + c1["independent"] -
             F(100*sum(map(int, joint.min(axis=1))), c*SCALE))/2
    require(out["upper"] == ceil_pp(upper), "Shared ceiling disagreement")
    choices = dict(first=choose(t0, h0), second=choose(t1, h1), joint=choose(joint, h0+h1))
    choices.update({"constant_"+str(k):np.full(n, k, dtype=np.int64) for k in range(a)})
    require(choices.keys() == out["evaluations"].keys(), "Witness names")
    achieved = {}
    for k, z in choices.items():
        u, v = exact(b0, z), exact(b1, z)
        h, g = int(h0[rows,z].sum()), int(h1[rows,z].sum())
        q = (u+v)/2
        val = out["evaluations"][k]
        require(q <= upper and (h,g) == (val["hits0"], val["hits1"])
                and all(abs(float(x)-val[name]) < 1e-10 for x,name in
                        ((u,"miou0"), (v,"miou1"), (q,"avg"))), "Wrong transfer or infeasible score")
        achieved[k] = q
    require(achieved[out["best_key"]] == max(achieved.values())
            and out["witness"] == floor_pp(max(achieved.values())), "Best witness mismatch")


def pair(first, second, names, grouped, individual):
    batches = aligned(first, second, names, grouped=grouped)
    b0, b1 = batches
    certs = []
    for b, ref in zip(batches, individual, strict=True):
        require(b["I"].shape == (ref["units"], len(names), 150) and int(b["targets"].sum()) == 8489,
                "Routing population changed")
        cert = construct(b["I"], b["U"])
        verify(b["I"], b["U"], cert)
        require(ceil_pp(cert["upper"]) == ref["upper"], "Permutation changed the bound")
        certs.append(cert)
    hit = summarize(b0["hits"], b1["hits"],
                    *(r["constraints"]["within"]["minimum"] for r in individual))
    require((hit["max0"], hit["max1"]) == tuple(x["max_hits"] for x in individual)
            and (hit["floor0"], hit["floor1"]) == (5094,5081), "Changed target")
    values = envelope(b0, b1, *certs)
    validate_quality(b0, b1, *certs, values)
    return {**hit, **values}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("release", type=Path)
    p.add_argument("receipts", type=Path)
    p.add_argument("individual", type=Path)
    p.add_argument("destination", type=Path)
    args = p.parse_args()
    require(os.environ.get("SOFTWHERE_BACKEND") == "cpu" and not args.destination.exists(),
            "Use offline CPU with a new destination")
    require(sha256(Path(__file__).with_name("joint_protocol.md").read_bytes()).hexdigest()
            == PROTOCOL, "Wrong sensitivity protocol")
    raw = args.individual.read_bytes()
    require(sha256(raw).hexdigest() == INDIVIDUAL, "Wrong individual bounds")
    prior = json.loads(raw)
    record = receipt(args.release)
    panels = [load(seed, record, args.receipts) for seed in (42, 43)]
    align(*panels)
    work = {}
    for scale in ("scene", "image"):
        work[scale] = {}
        for pool, names in (("live", LIVE), ("five", ARMS)):
            per_seed = [prior["seeds"][s]["view"][scale][pool] for s in ("42","43")]
            result = pair(*panels, names, scale == "scene", per_seed)
            for earlier in (work.get("scene", {}).get(pool), work[scale].get("live")):
                if earlier is not None:
                    require(all(earlier[k] <= result[k] for k in ("max0","max1","maxsum","margin"))
                            and earlier["witness"] <= result["upper"], "Inconsistent relaxation")
            work[scale][pool] = result
            print("Checked shared method assignment", scale, pool, flush=True)
    bundle = dict(individual=prior, individual_sha256=INDIVIDUAL, joint=work,
                  joint_protocol_sha256=PROTOCOL)
    out = (json.dumps(bundle, sort_keys=True, allow_nan=False, separators=(",", ":"))+"\n").encode()
    with args.destination.open("xb") as fh:
        fh.write(out)
    print("Verified shared routing", sha256(out).hexdigest(), flush=True)


if __name__ == "__main__":
    main()
