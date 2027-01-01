"""Exercise Issue #77 with invented tensors. This command accepts no manifests."""

import argparse
import io
import json

import torch

from textaware.menu_objectives import (
    OBJECTIVES, SiteScorer, choose, fixture_targets, objective, random_signs,
)
from textaware.refcoco_menu import fingerprint
from textaware.synthetic_menu import READERS, synthetic_photo


def exercise(reader, seed):
    indices = sorted([*range(0, 256, 17), 18, 237])
    rows = [synthetic_photo(reader, i) for i in indices]
    targets = fixture_targets(rows, [fingerprint(p) for p in rows], indices,
                              reader=reader, excluded={1, 2, 3})
    sites = torch.tensor([p["menu"]["options"] for p in rows])
    generator = torch.Generator().manual_seed(123)
    preview = torch.randn(len(rows), 8, 11, 11, generator=generator)
    queries = torch.randn(2, len(rows), 6, generator=generator)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        scorer = SiteScorer(8, 6)
        restored = SiteScorer(8, 6)
    buffer = io.BytesIO()
    torch.save(scorer.state_dict(), buffer)
    buffer.seek(0)
    restored.load_state_dict(torch.load(buffer, weights_only=True))
    with torch.no_grad():
        scores = torch.stack([scorer(preview, q, sites) for q in queries], 1)
        replay = torch.stack([restored(preview, q, sites) for q in queries], 1)
        if not torch.equal(scores, replay):
            raise ValueError("round trip changed scores")
        image = [scorer(preview, q, sites, image_only=True) for q in queries]
        if not torch.equal(*image):
            raise ValueError("image-only scores depend on query")

    selected, ties = choose(scores)
    _, reward_ties = choose(targets.success)
    _, reference_ties = choose(targets.logp)
    probe = scores.detach().requires_grad_()
    signs = random_signs(indices, seed)
    diagnostics = {}
    for mode in OBJECTIVES:
        loss, clipped = objective(probe, targets, mode, signs=signs)
        grad, = torch.autograd.grad(loss, probe)
        if not (torch.isfinite(loss) and torch.isfinite(grad).all()):
            raise ValueError("nonfinite fixture")
        diagnostics[mode] = dict(loss=loss.item(), score_gradient_norm=grad.norm().item(),
                                 clipped=None if clipped is None else clipped.item())
    hits = targets.success.bool()
    conflicts = hits.any(-1).all(-1) & ~hits.all(1).any(-1)
    if not conflicts.any():
        raise ValueError("no conflicting successes")
    return dict(disjoint_success_pairs=int(conflicts.sum()), reader=reader, scorer_seed=seed, requests=selected.numel(), roundtrip=True,
                tied_maxima=int((ties > 1).sum()), all_reward_ties=int((reward_ties == 4).sum()),
                all_reference_ties=int((reference_ties == 4).sum()),
                different_choices=int((selected[:, 0] != selected[:, 1]).sum()), objectives=diagnostics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic", action="store_true", required=True)
    parser.add_argument("--seeds", type=int, choices=(42, 43), nargs="+", default=[42, 43])
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("duplicate scorer seed")
    checks = [exercise(reader, seed) for reader in READERS for seed in args.seeds]
    print(json.dumps(dict(checks=checks, source="synthetic", real_photos=0, reader_calls=0,
                          training_updates=0, released=False), allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    main()
