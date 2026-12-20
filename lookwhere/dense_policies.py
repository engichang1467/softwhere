"""Controlled Study A. Only spatial IDs change between frozen policies."""

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import sys
from typing import Literal

import torch
from torch import nn
import torch.nn.functional as F

# Stage2Transfer uses script-local imports, including when called via python -m.
if __package__ and str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import lookthere_model
from feature_losses import teacher_topk
from patch_selection import select_per_map_nms_batched
from stage2_transfer import Stage2Transfer, _maps, grid_ids
from swap_features import _centers
from transfer_features import _GRID


BUDGETS = (16, 72, 128, 136, 219)
_HEADS = ("t242", "t243")
_LEARNED = ("lookwhere", "lookwhere_nms", "t242_d2", "t243_d2")
_MAP_WIDTHS = (1, 4, 4)


@contextmanager
def _selector_precision(device):
    # As in lookthere_eval.parity_probe, disabling AMP alone can leave FP32
    # matmuls at medium precision on TorchTPU. Preserve the caller's settings.
    previous = torch.get_float32_matmul_precision()
    try:
        if previous != "highest":
            torch.set_float32_matmul_precision("highest")
        with torch.autocast(device.type, enabled=False):
            yield
    finally:
        if previous != "highest":
            torch.set_float32_matmul_precision(previous)


def _host_scores(scores):
    host = scores.cpu()
    if not torch.isfinite(host).all():
        raise ValueError("Nonfinite selector scores")
    return host


def _check_inputs(images, k, reassigned=None):
    if type(k) is not int or k not in BUDGETS:
        raise ValueError(f"Expected a Study A budget in {BUDGETS}")
    if (images.ndim != 4 or not len(images) or images.shape[1:] != (3, 518, 518)
            or not images.is_floating_point()):
        raise ValueError("Expected floating [B,3,518,518] images")
    if reassigned is not None and (reassigned.shape != images.shape or reassigned.device != images.device
                                   or reassigned.dtype != images.dtype):
        raise ValueError("Expected reassigned images matching the recipient batch")


def _grid(k):
    if k in (16, 72, 128):
        return grid_ids(k)
    # Near-square lattice. Center the wider rows in equal vertical bands.
    rows = {136: 12, 219: 15}[k]
    width, extra = divmod(k, rows)
    wider = {(2 * i + 1) * rows // (2 * extra) for i in range(extra)}
    return torch.cat([y * _GRID + _centers(width + (i in wider))
                      for i, y in enumerate(_centers(rows))])


def _random_scores(seed, image_id):
    """One permutation per image, shared across budgets and D1/D2."""
    key = f"dense:{seed}:{image_id}".encode()
    value = int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "little")
    rng = torch.Generator(device="cpu").manual_seed(value)
    return torch.randperm(_GRID**2, generator=rng, device="cpu").float()


def _boundary_scores(images):
    """Label-free boundary proxy: local RGB range on the selector's 154px view."""
    low = F.interpolate(images, size=154, mode="bilinear", align_corners=False)
    spread = F.max_pool2d(low, 3, 1, 1) + F.max_pool2d(-low, 3, 1, 1)
    # Keep the uneven 154 -> 37 adaptive bins on the host with the CPU NMS.
    return F.adaptive_avg_pool2d(spread.mean(1, keepdim=True).cpu(), _GRID).flatten(2)


class FrozenPolicies(nn.Module):
    """Share the original LookWhere prefix and normalized sparse extractor.

    Supply donors in recipient order when include_reassigned is enabled. Pairing
    is external so it can cross batch and rank boundaries. No donor pixels or
    prefix tokens enter extraction. All returned tensors are on the image device.
    """

    def __init__(self, transfer, *, seed=42, lookthere=None, include_reassigned=True):
        super().__init__()
        if tuple(transfer.labels) != _HEADS or len(transfer.heads) != 2:
            raise ValueError("Expected t242 and t243 in training seed order")
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("Expected a nonnegative 32-bit sampling seed")
        self.transfer = transfer
        self.seed = seed
        self.lookthere = lookthere
        self.include_reassigned = include_reassigned
        self.names = (*_LEARNED, "grid", "random", "random_d2", "boundary_d2")
        if include_reassigned:
            self.names += tuple(f"{name}_reassigned" for name in _LEARNED)
        if lookthere is not None:
            self.names += ("lookthere_fixed",)
        self.requires_grad_(False).eval()

    @torch.no_grad()
    def recipient_prefix(self, images):
        """Use the scoring prefix without computing any sparse site ranking."""
        with _selector_precision(images.device):
            return self._scores(images.float(), "lookwhere")[0]

    def _scores(self, images, name=None):
        """Device-only tensor forward. Keep host checks and ranking outside capture."""
        selector = self.transfer.model.selector
        if name in ("t242_d2", "t243_d2"):
            # The reg4 DINOv2 backbone returns the same post-norm tokens as
            # Selector.forward before the original MLP. Never invoke that MLP.
            low = F.interpolate(images, size=selector.img_size, mode="bilinear", align_corners=False)
            tokens = selector.model.forward_features(low)
            n = selector.model.num_prefix_tokens
            prefix = tokens[:, :n]
            head = self.transfer.heads[_HEADS.index(name.removesuffix("_d2"))]
            maps = [_maps(head, tokens[:, n:])]
            widths = (4,)
        else:
            selected = selector(images, fp32_resize=True)
            prefix = selected["prefix_tokens"]
            maps = [selected["selector_map"][:, None]]
            widths = (1,)
            if name is None:
                maps.extend(_maps(head, selected["patch_tokens"]) for head in self.transfer.heads)
                widths = _MAP_WIDTHS
        if (prefix.device != images.device or prefix.dtype != torch.float32 or prefix.ndim != 3
                or prefix.shape[:2] != (len(images), selector.model.num_prefix_tokens)
                or any(m.device != images.device or m.dtype != torch.float32 or m.shape != (len(images), s, _GRID**2)
                       for m, s in zip(maps, widths, strict=True))):
            raise ValueError(f"Expected an FP32 prefix and {widths} maps on the 37x37 grid")
        return prefix, maps[0] if len(maps) == 1 else torch.cat(maps, dim=1)

    def _sources(self, images, reassigned):
        prefix, own = self._scores(images)
        # Keep each forward at the standalone batch shape. Combine only the
        # finished maps for a single device-to-host synchronization.
        groups = {"": own}
        if reassigned is not None:
            groups["_reassigned"] = self._scores(reassigned.float())[1]
        host = _host_scores(own if reassigned is None else torch.cat(list(groups.values())))
        return prefix, {key: rows.split(_MAP_WIDTHS, dim=1)
                        for key, rows in zip(groups, host.split(len(images)), strict=True)}

    @torch.no_grad()
    def select_one(self, images: torch.Tensor, k: int, name: str) -> tuple[torch.Tensor, torch.Tensor]:
        """Run just lookwhere, lookwhere_nms, t242_d2 or t243_d2, including the prefix.

        Uses the same stable host ranking as select. Pass the two outputs to
        extract with the input images to complete the shared extraction path.
        """
        _check_inputs(images, k)
        if name not in _LEARNED:
            raise ValueError(f"Standalone selection supports only {_LEARNED}")
        with _selector_precision(images.device):
            prefix, maps = self._scores(images.float(), name)
            scores = _host_scores(maps)
            if name == "lookwhere":
                indices = teacher_topk(scores[:, 0], k)
            else:
                indices = select_per_map_nms_batched(scores, k, _GRID, min_dist=2)
        return prefix, indices.to(images.device)

    @torch.no_grad()
    def select_common(
        self, images: torch.Tensor, k: int, *, reassigned: torch.Tensor,
        normalization: Literal["softmax", "raw"] = "softmax",
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """Diagnostic only. Return recipient prefix, 12 ID sets and six [B,1369] scores.

        "softmax" applies FP32 spatial softmax (T=1) to each 37x37 map first.
        "raw" uses current FP32 selection scores directly, including the PR32
        softplus and epsilon. Both take the sitewise maximum without rescaling
        or imposing quotas.
        One ranking per source drives both D1 and D2. Ties favor lower flat IDs.
        D2 exhausts eligible sites before filling from unused IDs in ranking order.

        Score keys start with common_ for softmax or raw_ for raw, followed by
        {lookwhere,t242,t243}[_reassigned]. ID keys insert _d1 or _d2 before
        the optional suffix. These diagnostics never enter self.names.
        """
        if type(normalization) is not str or normalization not in ("softmax", "raw"):
            raise ValueError("Expected normalization 'softmax' or 'raw'")
        _check_inputs(images, k, reassigned)
        if reassigned is None:
            raise ValueError("Common allocation requires reassigned images")
        family = "common" if normalization == "softmax" else "raw"
        with _selector_precision(images.device):
            prefix, sources = self._sources(images.float(), reassigned)
            pooled = {
                (label, suffix): (maps.softmax(dim=-1) if normalization == "softmax" else maps).amax(dim=1)
                for suffix, group in sources.items()
                for label, maps in zip(("lookwhere", *_HEADS), group, strict=True)
            }
            flat = torch.cat(list(pooled.values()))
            d1 = teacher_topk(flat, k)
            d2 = select_per_map_nms_batched(flat[:, None], k, _GRID, min_dist=2)
        picks = {}
        for distance, group in ((1, d1), (2, d2)):
            rows = group.to(images.device).split(len(images))
            for (label, suffix), indices in zip(pooled, rows, strict=True):
                picks[f"{family}_{label}_d{distance}{suffix}"] = indices
        scores = {f"{family}_{label}{suffix}": row for (label, suffix), row in
                  zip(pooled, flat.to(images.device).split(len(images)), strict=True)}
        return prefix, picks, scores

    @torch.no_grad()
    def select(
        self, images: torch.Tensor, ids: list[str] | tuple[str, ...], k: int, *,
        reassigned: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Return the recipient prefix and ordered [B,K] long IDs by policy."""
        _check_inputs(images, k, reassigned)
        if (not isinstance(ids, (list, tuple)) or len(ids) != len(images)
                or any(not isinstance(i, str) or not i for i in ids)):
            raise ValueError("Expected one nonempty string ID per image")
        if self.include_reassigned != (reassigned is not None):
            raise ValueError("Pass reassigned images exactly when include_reassigned is enabled")

        with _selector_precision(images.device):
            images = images.float()
            prefix, sources = self._sources(images, reassigned)
            boundary = _boundary_scores(images)
            if not torch.isfinite(boundary).all():
                raise ValueError("Nonfinite boundary scores")
            picks = {"grid": _grid(k).repeat(len(images), 1)}
            random = torch.stack([_random_scores(self.seed, i) for i in ids])
            picks["random"] = teacher_topk(random, k)

            # Batch independent rows of equal map count into two host NMS passes.
            single = {"random_d2": random[:, None], "boundary_d2": boundary}
            four = {}
            for suffix, (teacher, first, second) in sources.items():
                picks["lookwhere" + suffix] = teacher_topk(teacher[:, 0], k)
                single["lookwhere_nms" + suffix] = teacher
                four["t242_d2" + suffix] = first
                four["t243_d2" + suffix] = second
            for group in (single, four):
                chosen = select_per_map_nms_batched(torch.cat(list(group.values())), k, _GRID, min_dist=2)
                picks.update(zip(group, chosen.split(len(images)), strict=True))

            if self.lookthere is not None:
                _, logits = self.lookthere.select(images)
                if (logits.device != images.device or logits.dtype != torch.float32
                        or logits.shape != (len(images), _GRID**2)):
                    raise ValueError("Expected FP32 LookThere logits [B,1369] on the image device")
                # The fixed-K adapter uses deterministic parents. Only native
                # stochastic draws use the ImageNet-HR row numbers for seeding.
                method = f"k{k}"
                rows = lookthere_model.policies(logits, range(len(images)), self.lookthere, (method,))
                picks["lookthere_fixed"] = torch.tensor([row[0] for row in rows[method]],
                                                       dtype=torch.long, device="cpu")

        packed = torch.stack([picks[name] for name in self.names]).to(images.device)
        return prefix, dict(zip(self.names, packed.unbind(), strict=True))

    @torch.no_grad()
    def extract(self, images: torch.Tensor, prefix: torch.Tensor, indices: torch.Tensor, *,
                projection=None) -> torch.Tensor:
        """Return final normalized [B,K,C] patch features under caller autocast."""
        if (indices.ndim != 2 or indices.dtype != torch.long or indices.shape[0] != len(images)
                or prefix.ndim != 3 or len(prefix) != len(images)
                or not images.device == prefix.device == indices.device):
            raise ValueError("Expected aligned images, prefix and [B,K] long patch IDs")
        # Negative padding would otherwise index the last patch. Keep device
        # extraction free of value-dependent synchronization.
        if indices.device.type == "cpu" and ((indices < 0).any() or (indices >= _GRID**2).any()):
            raise ValueError("Patch IDs must lie on the 37x37 grid without padding")
        if projection is not None:
            return self.transfer.model.extractor(images, prefix, indices, return_sparse=True, projection=projection)
        return self.transfer.model.extractor(images, prefix, indices, return_sparse=True)


def load_policies(
    checkpoint: Path | str, sources: dict[str, Path | str], device: torch.device, *,
    seed: int = 42, lookthere_checkpoint: Path | str | None = None, include_reassigned: bool = True,
) -> FrozenPolicies:
    """Map t242 and t243 to PR #32 run directories containing metrics.json and weights.pt.

    The sampling seed controls only the random arms. Source metadata and weight
    digests are available in transfer.provenance on the returned module.
    LookThere is validated in full and retained for selection only.
    """
    checkpoint = Path(checkpoint)
    if checkpoint.name != "lookwhere_dinov2.pt" or set(sources) != set(_HEADS):
        raise ValueError("Expected lookwhere_dinov2.pt and the t242 and t243 run directories")
    folders = {label: Path(sources[label]) for label in _HEADS}
    for label, folder in folders.items():
        report = json.loads((folder / "metrics.json").read_bytes())
        config = report.get("config") if isinstance(report, dict) else None
        expected = dict(arm="fixed", seed=int(label[-2:]), k=72, epochs=3, foveas=4,
                        nms_distance=2, map_weight=1, transport="fp32")
        if (not isinstance(config, dict) or any(config.get(key) != value for key, value in expected.items())
                or config.keys() & {"coverage_weight", "stop_task_gradient", "lambda_cls", "lambda_pat",
                                    "head_init", "native_nms", "final_grid"}):
            raise ValueError(f"Unexpected PR #32 training configuration for {label}")
    # Stage2Transfer verifies checkpoint and weight digests, run completion,
    # head layout and finite weights. It never loads the trained extractors.
    transfer = Stage2Transfer(checkpoint, folders, device, (2,))
    if transfer.provenance["t242"]["weights_sha256"] == transfer.provenance["t243"]["weights_sha256"]:
        raise ValueError("Expected distinct t242 and t243 weights")
    lookthere = None
    if lookthere_checkpoint is not None:
        lookthere = lookthere_model.load_model(lookthere_checkpoint)
        # Do not retain or later move a second ViT-B extractor on each rank.
        # The frozen sampler uses only selector parameters and cached betas.
        lookthere.extractor = None
        lookthere.selector.to(device)
    return FrozenPolicies(transfer, seed=seed, lookthere=lookthere, include_reassigned=include_reassigned)
