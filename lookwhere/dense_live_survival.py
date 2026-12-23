"""Local survival and counterfactual repricing of previously accepted K72 pairs."""

import numpy as np
import torch

from . import dense_credit as credit
from .dense_credit_labels import ACCEPTED, TIE, VOID, pack, summarize
from .dense_credit_probes import _QUOTA, _complete
from .dense_disruption import GRID, _BLOCK
from .dense_engine import _features
from .dense_intervention import Probe


COUNTERS = (
    "frozen_accepted", "fresh_accepted",
    "original_eligible", "alternative_eligible", "both_eligible",
    "original_same_slot", "alternative_same_slot",
    "original_same_map", "alternative_same_map",
    "original_anywhere", "alternative_anywhere",
    "same_pair", "same_pair_accepted", "exchange_flips", "replay_flips",
    "repriced_conflict", "repriced_legal", "repriced_void", "repriced_tie",
    "repriced_accepted", "repriced_exchange_flips", "repriced_replay_flips",
)


def _force(scores: np.ndarray, live: Probe, x: int, y: int) -> Probe | None:
    """Both sites are prefix-eligible. Only the original's new suffix can veto y."""
    t = live.step
    prefix = live.original[:t]
    order = np.argsort(-scores, axis=1, kind="stable").tolist()
    baseline = _complete(order, prefix + (x,))
    suffix = baseline[t + 1:]
    if not set(_BLOCK[y]).isdisjoint(suffix):
        return None
    forced = prefix + (y,)
    return Probe(live.snapshot, t, live.owner, baseline, forced + suffix, _complete(order, forced))


@torch.no_grad()
def audit(ctx, model, readout, prepared, probes: list[Probe], data, fresh) -> dict[str, int]:
    """Count within frozen acceptances only, without changing either training label.

    Membership uses the live native layout. Same pair means the ordered proposal
    before suffix rejection. Fresh flips require same_pair_accepted. Forced flips
    require repriced_accepted, even if the live oracle proposed a different pair.
    """
    images, prefix, maps, labels, counts = prepared
    scores = maps.detach().cpu().numpy()
    if (scores.shape != (credit.LOCAL, 4, GRID**2) or scores.dtype != np.float32
            or not np.isfinite(scores).all() or len(probes) != credit.LOCAL
            or counts.shape != (credit.LOCAL,)):
        raise ValueError("Expected one local K72 batch of finite FP32 selector scores")
    for packed in (data, fresh):
        if summarize(packed)["attempts"] != credit.LOCAL:
            raise ValueError("Expected one packed label per local image")

    out = dict.fromkeys(COUNTERS, 0)
    legal: dict[int, Probe] = {}
    for i, p in enumerate(probes):
        t = p.step
        layout = p.original
        if (any(d["step"][i] != t or d["owner"][i] != p.owner for d in (data, fresh))
                or fresh["original"][i] != layout[t]
                or fresh["alternative"][i] != (layout[t] if p.skip else p.exchange[t])):
            raise ValueError("Frozen and live probe decisions are misaligned")
        if data["status"][i] != ACCEPTED:
            continue
        out["frozen_accepted"] += 1
        accepted = fresh["status"][i] == ACCEPTED
        out["fresh_accepted"] += int(accepted)
        x, y = int(data["original"][i]), int(data["alternative"][i])
        blocked = {j for site in layout[:t] for j in _BLOCK[site]}
        quota = layout[p.owner * _QUOTA:(p.owner + 1) * _QUOTA]
        for name, site in (("original", x), ("alternative", y)):
            out[f"{name}_eligible"] += int(site not in blocked)
            out[f"{name}_same_slot"] += int(site == layout[t])
            out[f"{name}_same_map"] += int(site in quota)
            out[f"{name}_anywhere"] += int(site in layout)

        # pack stores the original twice on a conflict. Inspect the actual proposal.
        if layout[t] == x and p.exchange and p.exchange[t] == y:
            out["same_pair"] += 1
            if accepted:
                out["same_pair_accepted"] += 1
                for branch in ("exchange", "replay"):
                    out[f"{branch}_flips"] += int(data[branch][i] != fresh[branch][i])

        if x in blocked or y in blocked:
            continue
        out["both_eligible"] += 1
        forced = _force(scores[i], p, x, y)
        if forced is None:
            out["repriced_conflict"] += 1
        else:
            legal[i] = forced

    # Keep every forward at B8, including ranks with no eligible pairs. Discard
    # native placeholders only after the three detached losses reach the host.
    losses = []
    for field in ("original", "exchange", "replay"):
        picks = [getattr(legal[i], field) if i in legal else p.original
                 for i, p in enumerate(probes)]
        sites = torch.tensor(picks, device=ctx.device, dtype=torch.long)
        features = _features(model, images, prefix, sites)
        losses.append(credit.per_image(features, sites, readout, labels))
    values = torch.stack(losses, 1).cpu().numpy()
    if values.shape != (credit.LOCAL, 3) or not np.isfinite(values).all():
        raise ValueError("Invalid forced K72 losses")
    rows = list(legal)
    priced = pack(list(legal.values()), values[rows], counts[rows])
    status = priced["status"]
    accepted = status == ACCEPTED
    out["repriced_legal"] = len(rows)
    out["repriced_void"] = int(np.count_nonzero(status == VOID))
    out["repriced_tie"] = int(np.count_nonzero(status == TIE))
    out["repriced_accepted"] = int(np.count_nonzero(accepted))
    for branch in ("exchange", "replay"):
        flips = accepted & (data[branch][rows] != priced[branch])
        out[f"repriced_{branch}_flips"] = int(np.count_nonzero(flips))
    return out
