"""Witnesses and certificates for simultaneously preserving two outcomes."""
import argparse
from fractions import Fraction as F
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np

import cap_cases
import cap_score
from cap_solve import solve
from cap_verify import verify
from joint_align import aligned
from panel import ARMS, align, load, receipt, require
from routing_analyze import SCALE, ceil_pp, floor_pp, exact
from routing_bound import construct
from routing_verify import verify as verify_cost


PROTOCOL = "7e72f5aa12c7dfaae863ef26645e0ec07d507f4edf9724d80a743adabbf19e52"
PRIOR = "2538952f3389f63b3ee3356926c4c2b34a66079023c9158c1447c0cf664dd7c9"


def compare(batches, refs, floors):
    certs = []
    for b in batches:
        cert = construct(b["I"], b["U"])
        verify_cost(b["I"], b["U"], cert)
        certs.append(cert)
    n, a, c = batches[0]["I"].shape
    rows = np.arange(n)
    result, trace = [], []
    lower, upper = [], []
    for w in range(9):
        args = cap_cases.case(*batches, *certs, *floors, w)
        proposal = solve(*args)
        verify(*args, proposal)
        require(proposal is not None, "Unexpected infeasibility")
        val, z = proposal
        estimates = cap_score.score(*batches, *certs, w, val, z, refs)
        v0, v1 = (exact(b, z) for b in batches)
        count0, count1 = (int(b["hits"][rows, z].sum()) for b in batches)
        quality = (v0-refs[0], v1-refs[1])
        surplus = sum((k * (t["independent"]-base)
                       for k,t,base in zip((w,8-w), certs, refs, strict=True)), F())
        bound = (surplus - F(int(val)*100, c*SCALE))/8
        attained = min(quality)
        require(count0 >= floors[0] and count1 >= floors[1] and attained <= bound
                and w*quality[0] + (8-w)*quality[1] <= 8*bound
                and (estimates["hits0"], estimates["hits1"]) == (count0,count1)
                and (estimates["miou0"], estimates["miou1"]) == (v0,v1)
                and estimates["attained"] == attained and estimates["ceiling"] == bound,
                "Inconsistent joint quality or coverage")
        lower.append(attained)
        upper.append(bound)
        result.append(dict(w=w, miou0=float(v0), miou1=float(v1), hits0=count0, hits1=count1,
                           attained=floor_pp(attained), ceiling=ceil_pp(bound)))
        trace.append(dict(w=w, objective=int(val), uses=np.bincount(z, minlength=a).tolist()))
    require(max(lower) <= min(upper), "A witness rules out a ceiling")
    return dict(rows=result, floor0=floors[0], floor1=floors[1],
                grid0=float(refs[0]), grid1=float(refs[1]),
                strict=1 if max(lower) > 0 else (-1 if min(upper) <= 0 else 0),
                best=lower.index(max(lower)), tight=upper.index(min(upper))), trace


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("release", type=Path)
    p.add_argument("receipts", type=Path)
    p.add_argument("previous", type=Path)
    p.add_argument("destination", type=Path)
    args = p.parse_args()
    require(os.environ.get("SOFTWHERE_BACKEND") == "cpu" and not args.destination.exists(),
            "Use offline CPU with a new destination")
    require(sha256(Path(__file__).with_name("cap_protocol.md").read_bytes()).hexdigest()
            == PROTOCOL, "Wrong constrained protocol")
    raw = args.previous.read_bytes()
    require(sha256(raw).hexdigest() == PRIOR, "Wrong shared bounds")
    prior = json.loads(raw)
    record = receipt(args.release)
    panels = [load(seed, record, args.receipts) for seed in (42, 43)]
    align(*panels)
    refs = tuple(cap_cases.exact_grid(p) for p in panels)
    view, trace = {}, {}
    for scale in ("scene", "image"):
        batches = aligned(*panels, ARMS, grouped=scale == "scene")
        shared = prior["joint"][scale]["five"]
        floors = shared["floor0"], shared["floor1"]
        peaks = tuple(int(b["hits"].max(1).sum()) for b in batches)
        require(floors == (5094, 5081) and peaks == (shared["max0"], shared["max1"])
                and (peaks[0]-floors[0], peaks[1]-floors[1]) == (99, 19),
                "Inconsistent previous totals or constraints")
        view[scale], trace[scale] = compare(batches, refs, floors)
        print("Verified all nine simultaneous weights", scale, flush=True)
    s, i = view["scene"], view["image"]
    require(s["rows"][s["best"]]["attained"] <= i["rows"][i["tight"]]["ceiling"],
            "Inconsistent relaxation")
    bundle = dict(previous=prior, prior_sha256=PRIOR, cap=view, trace=trace,
                  cap_protocol_sha256=PROTOCOL)
    content = (json.dumps(bundle, sort_keys=True, allow_nan=False, separators=(",", ":"))+"\n").encode()
    with args.destination.open("xb") as fh:
        fh.write(content)
    print("Verified simultaneous routing", sha256(content).hexdigest(), flush=True)


if __name__ == "__main__":
    main()
