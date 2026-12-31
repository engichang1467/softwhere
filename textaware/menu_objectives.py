"""Issue #77 single-request scoring and synthetic objective checks. No fitting."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from textaware.refcoco_menu import GRID, fingerprint, require
from textaware.synthetic_menu import PAIRS, validate_photo

OBJECTIVES = ("ordinary", "paired", "half", "paired_h", "unpaired_detail",
              "random_sign", "answer", "reward")


class SiteScorer(nn.Module):
    """Four options of four additions. One expression per row, no companion input."""

    def __init__(self, channels: int, embedding: int, hidden: int = 32):
        super().__init__()
        self.project = nn.Linear(embedding, channels, dtype=torch.float32)
        self.site = nn.Sequential(nn.Linear(3 * channels + 2, hidden, dtype=torch.float32),
                                  nn.GELU(), nn.Linear(hidden, 1, dtype=torch.float32))

    def forward(self, preview: Tensor, expression: Tensor, sites: Tensor, *, image_only=False):
        batch = len(preview)
        require(batch > 0 and preview.ndim == 4 and preview.shape[-2:] == (11, 11) and preview.shape[1] == self.project.out_features
                and expression.shape == (batch, self.project.in_features), "bad preview or query")
        require(sites.shape == (batch, 4, 4) and sites.dtype == torch.long
                and ((sites >= 0) & (sites < GRID**2)).all()
                and (sites.flatten(1).sort().values.diff() > 0).all(), "invalid or overlapping additions")
        require(all(p.dtype == torch.float32 for p in self.parameters()), "FP32 masters required")
        flat = F.interpolate(preview.detach().float(), size=(GRID, GRID), mode="bilinear",
                             align_corners=False).flatten(2).transpose(1, 2)
        features = flat[torch.arange(batch, device=sites.device)[:, None, None], sites]
        query = self.project(expression.detach().float())[:, None, None].expand_as(features)
        if image_only:
            query = torch.zeros_like(features)
        xy = torch.stack((sites % GRID, sites // GRID), -1).float() / (GRID - 1)
        score = self.site(torch.cat((features, query, features * query, xy), -1))
        return score.squeeze(-1).mean(-1)


def choose(scores):
    require(scores.shape[-1] == 4 and torch.isfinite(scores).all(), "expected four finite scores")
    values, index = scores.max(-1)  # First option in canonical order wins ties.
    return index, (scores == values.unsqueeze(-1)).sum(-1)


@dataclass(frozen=True)
class Targets:
    h: Tensor
    r: Tensor
    logp: Tensor
    success: Tensor


def fixture_targets(records, digests, indices, *, reader, excluded):
    """Validate externally pinned fixture slots, layout, answer identity and decoded rewards."""
    require(len(records) == len(indices) == len(digests) > 0 and len(set(indices)) == len(indices)
            and set(indices).isdisjoint(excluded), "incomplete or overlapping split")
    for row, digest, slot in zip(records, digests, indices, strict=True):
        require(isinstance(digest, str) and len(digest) == 64, "digest required")
        validate_photo(row, digest, reader=reader, index=slot)

    def field(payload, key):
        return torch.tensor([[[option["recipients"][side][key] for option in p["payloads"][payload]]
                              for side in (0, 1)] for p in records], dtype=torch.float32)

    return Targets(field("H", "margin_nats"), field("R", "margin_nats"),
                   field("H", "true_logp"), field("H", "correct"))


def random_signs(photo_pairs, seed):
    """One sign per photo and expression pair, invariant to minibatch order."""
    return torch.tensor([1. if int(fingerprint([key, seed])[-1], 16) % 2 else -1.
                         for key in photo_pairs])[:, None]


def differences(values):
    a, b = zip(*PAIRS)
    return values[..., list(a)] - values[..., list(b)]


def objective(scores, targets, mode, *, signs=None):
    """Return scalar loss and fraction of Huber residuals outside the quadratic region."""
    require(mode in OBJECTIVES, "unknown objective")
    require(scores.ndim == 3 and scores.shape[1:] == (2, 4) and len(scores) > 0
            and scores.dtype == torch.float32 and torch.isfinite(scores).all(), "expected FP32 paired scores")
    labels = (targets.h, targets.r, targets.logp, targets.success)
    require(all(x.shape == scores.shape and x.dtype == scores.dtype and x.device == scores.device
                and torch.isfinite(x).all() and not x.requires_grad for x in labels), "bad frozen labels")
    require((targets.logp <= 0).all() and ((targets.success == 0) | (targets.success == 1)).all(),
            "invalid reference log probability or success")
    if mode in ("answer", "reward"):
        value = targets.logp if mode == "answer" else targets.success
        return -(scores.softmax(-1) * value).sum(-1).mean(), None

    pred, h, r = map(differences, (scores, targets.h, targets.r))
    residual = pred - (h - .5 * r if mode == "half" else h)
    errors = [residual]
    if mode == "unpaired_detail":
        errors.append(pred - (h - r))
    elif mode in ("paired", "paired_h", "random_sign"):
        def gap(x):
            return (x[:, 0] - x[:, 1]) / 2

        target = gap(h) if mode == "paired_h" else gap(h) - gap(r)
        if mode == "random_sign":
            require(signs is not None and signs.shape == (len(scores), 1)
                    and not signs.requires_grad and (signs.abs() == 1).all(), "expected fixed signs")
            target = target * signs
        errors.append(gap(pred) - target)

    # Equal weight for the base and the auxiliary, regardless of their request counts.
    loss = torch.stack([F.huber_loss(e, torch.zeros_like(e), delta=1.) for e in errors]).mean()
    clipped = torch.stack([(e.abs() > 1).float().mean() for e in errors]).mean()
    return loss, clipped
