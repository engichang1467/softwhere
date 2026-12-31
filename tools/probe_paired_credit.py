"""Algebraic stress test for the Issue #77 paired credit rule. No model or optimizer."""
import argparse
import json

import torch

from textaware.menu_objectives import Targets, choose, differences, objective
from textaware.refcoco_menu import require
from textaware.synthetic_menu import READERS, synthetic_photo


def candidates(h, r):
    """Unconstrained score witnesses, not test-time predictions."""
    require(h.shape == r.shape and h.ndim == 3 and h.shape[1:] == (2, 4), "bad shapes")
    half = h - .5*r
    paired = half + r.sum(1, keepdim=True)/4
    return half, paired


def compare(h, r, success):
    """Exercise all six unordered differences without fitting a scorer."""
    require(not any(x.requires_grad for x in (h,r,success)), "detached tables only")
    labels = Targets(h, r, torch.zeros_like(h), success)
    half, paired = candidates(h, r)
    delta = (paired[:,0]-paired[:,1]) - (half[:,0]-half[:,1])
    require(torch.equal(delta, torch.zeros_like(delta)), "between-request contrast drift")
    diagnostics = {}
    for key, x in (("paired",paired), ("half",half)):
        probe = x.detach().requires_grad_()
        loss, clipped = objective(probe, labels, key)
        grad, = torch.autograd.grad(loss, probe)
        require(torch.isfinite(grad).all() and grad.abs().max() < 1e-7, "stationarity")
        diagnostics[key] = dict(loss=float(loss.detach()), max_gradient=float(grad.abs().max()),
                                clipped=float(clipped))
    a, ta = choose(half)
    b, tb = choose(paired)
    changed = a != b
    def hits(index):
        return success.gather(-1, index[...,None]).squeeze(-1).bool()
    old, new = hits(a), hits(b)
    return dict(requests=a.numel(), comparisons=differences(h).numel()//2,
                changed=int(changed.sum()), unique_changes=int((changed & (ta==1) & (tb==1)).sum()),
                changed_with_ties=int((changed & ((ta>1)|(tb>1))).sum()),
                repairs=int((~old & new).sum()), harms=int((old & ~new).sum()), **diagnostics)


def fixture(reader):
    # Exhaust all 16 x 16 combinations, including all ties and total misses.
    cases = [synthetic_photo(reader, i) for i in range(256)]
    def get(payload, key):
        return torch.tensor([[[row["recipients"][s][key] for row in case["payloads"][payload]]
                              for s in (0,1)] for case in cases], dtype=torch.float32)
    h, r, hits = get("H","margin_nats"), get("R","margin_nats"), get("H","correct")
    require(len({tuple(row) for row in hits.flatten(1).tolist()}) == 256, "incomplete masks")
    return {name:compare(h*scale, r*scale, hits)
            for name, scale in (("small", .0625), ("original", 1.), ("stress", 8.))}


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--synthetic", required=True, action="store_true")
    p.parse_args()
    print(json.dumps(dict(source="synthetic_masks", fits=0, training_updates=0,
                          scientific_result=None, readers={r:fixture(r) for r in READERS}),
                     sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
