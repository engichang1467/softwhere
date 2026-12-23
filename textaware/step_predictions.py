"""Private teacher-forced caption diagnostics and aggregate-only comparisons."""

from inspect import signature

import torch
from torch.nn import functional as F

from device_utils import amp_autocast


_TEXT, _K = 128, 72
_LENGTH = _TEXT + _K - 1
_FIELDS = {"input_ids", "attention_mask", "pixel_values", "labels", "question_mask"}
_DTYPES = {"sites": torch.long, "mask": torch.bool, "targets": torch.long,
           "greedy": torch.long, "logp": torch.float32}


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _targets(batch, marker_id, vocab):
    """Check each answer suffix and align it with its predicting logits as in _row_ce."""
    _require(isinstance(batch, dict) and batch.keys() == _FIELDS
             and all(isinstance(t, torch.Tensor) for t in batch.values()), "Expected caption tensors")
    ids, labels = batch["input_ids"], batch["labels"]
    q, attn, pixels = batch["question_mask"], batch["attention_mask"], batch["pixel_values"]
    _require(ids.ndim == 2 and 1 <= ids.size(0) <= 8 and ids.size(1) == _TEXT
             and all(t.device == ids.device for t in batch.values())
             and ids.shape == labels.shape == q.shape == attn.shape
             and ids.dtype == labels.dtype == torch.long and q.dtype == torch.bool
             and attn.dtype in (torch.long, torch.bool)
             and pixels.dtype == torch.float32 and pixels.shape == (len(ids), 3, 518, 518),
             "Invalid fixed caption batch")
    used, answer, marker = attn.eq(1), labels.ne(-100), ids.eq(marker_id)
    # The ground truth must be the original, contiguous supervised suffix,
    # including any supervised terminal tokens. No relabeling or truncation.
    # The caller binds the tokenizer's actual pad ID before host transfer.
    pad = ids.masked_fill(used, -1).amax()
    valid = ((used | ids.eq(pad)) & (ids >= 0) & (ids < vocab) & (used | attn.eq(0))
             & (~answer | (used & labels.eq(ids))) & (~q | (used & ~answer))
             & (~marker | (used & ~q & ~answer)))
    _require(valid.all() & used[:, 0].all() & ~(used[:, 1:] & ~used[:, :-1]).any()
             & ~(answer[:, :-1] & used[:, 1:] & ~answer[:, 1:]).any()
             & q.any(1).all() & answer.any(1).all() & marker.sum(1).eq(1).all()
             & torch.isfinite(pixels).all(), "Invalid caption span, marker, pixels or reference")
    pos = torch.arange(_LENGTH, device=ids.device)[None]
    start = marker.long().argmax(1, keepdim=True)
    source = pos - (pos - start).clamp(0, _K - 1)
    expanded = labels.masked_fill(marker, -100).gather(1, source)
    return F.pad(expanded, (0, 1), value=-100)[:, 1:].contiguous()


def _check_sites(sites, n):
    _require(isinstance(sites, torch.Tensor) and sites.dtype == torch.long
             and sites.shape == (n, _K), "Invalid ordered patch tensor")
    y, x = sites.int() // 37, sites.int() % 37
    near = ((y[:, :, None] - y[:, None, :]).abs() < 2) & ((x[:, :, None] - x[:, None, :]).abs() < 2)
    _require(((sites >= 0) & (sites < 1369)).all() & near.sum(-1).eq(1).all(),
             "Invalid site range, duplicate or D2 conflict")


@torch.inference_mode()
def prediction_summary(model, batch, *, image_token_id: int, fixed_media=False):
    """Run one uncached eval forward. Keep only private device tensors.

    sites is [B,72]. mask, targets, greedy and logp are [B,199] in logit
    coordinates. A true mask at t scores the reference token at t+1. Outside
    the mask IDs are -100 and logp is zero. This is teacher forcing throughout.
    """
    _require(not model.training and model.config.connector_type == "mlp"
             and model.config.selection_mode == "question_aware" and model.num_media_tokens == _K,
             "Expected the question-aware K72 MLP in eval mode")
    vocab = model.get_input_embeddings().num_embeddings
    _require(type(image_token_id) is int and 0 <= image_token_id < vocab
             and image_token_id == model.image_token_id, "Unexpected image marker ID")
    _require(type(fixed_media) is bool, "Expected a boolean fixed_media flag")
    extra = {}
    if fixed_media:
        _require("verified_single_image" in signature(model.forward).parameters,
                 "Missing verified_single_image forward hook")
        extra["verified_single_image"] = True
    targets = _targets(batch, image_token_id, vocab)
    mask = targets.ne(-100)
    # The checked question mask is disjoint from every supervised position.
    # Skip the decoder's own pooled CE. Only this summary scores the answers.
    with amp_autocast(targets.device):
        output = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                       pixel_values=batch["pixel_values"], question_mask=batch["question_mask"],
                       use_cache=False, **extra)
    logits, sites = output.logits, output.patch_indices
    _require(isinstance(logits, torch.Tensor) and logits.is_floating_point()
             and logits.shape == (*targets.shape, vocab) and logits.device == targets.device,
             "Wrong decoder logits or vocabulary")
    _check_sites(sites.detach().cpu(), len(targets))
    _require(sites.device == targets.device, "Unexpected patch device")

    # Bound FP32 workspace for the Qwen vocabulary. No variable-length token
    # selection and no vocabulary-sized device-to-host transfer.
    greedy, logp = [], []
    for start in range(0, _LENGTH, 32):
        sl = slice(start, start + 32)
        scores = logits[:, sl].float()
        live = mask[:, sl]
        ref = targets[:, sl].masked_fill(~live, 0)
        greedy.append(scores.argmax(-1).masked_fill(~live, -100))
        values = scores.log_softmax(-1).gather(-1, ref.unsqueeze(-1)).squeeze(-1)
        logp.append(values.masked_fill(~live, 0))
    logp = torch.cat(logp, 1)
    _require(torch.isfinite(logp).all(), "Nonfinite supervised log probability")
    return dict(sites=sites, mask=mask, targets=targets, greedy=torch.cat(greedy, 1), logp=logp)


def _validate(summary):
    _require(isinstance(summary, dict) and summary.keys() == _DTYPES.keys()
             and all(isinstance(x, torch.Tensor) and x.device.type == "cpu"
                     and x.dtype == _DTYPES[k] and x.ndim == 2 for k, x in summary.items()),
             "Expected compact CPU prediction tensors")
    mask, targets = summary["mask"], summary["targets"]
    greedy, logp = summary["greedy"], summary["logp"]
    n = len(mask)
    _require(n > 0 and mask.shape == targets.shape == greedy.shape == logp.shape == (n, _LENGTH),
             "Empty or inconsistent prediction window")
    _check_sites(summary["sites"], n)
    starts = mask[:, 1:] & ~mask[:, :-1]
    _require(not mask[:, :_K].any() and not mask[:, -1].any() and starts.sum(1).eq(1).all()
             and (targets[mask] >= 0).all() and (greedy[mask] >= 0).all()
             and targets[~mask].eq(-100).all() and greedy[~mask].eq(-100).all()
             and torch.isfinite(logp).all() and (logp <= 0).all() and logp[~mask].eq(0).all(),
             "Invalid supervised mask, IDs or log probabilities")


def compare_predictions(ref, cand):
    """Compare aligned, concatenated CPU windows. Only return anonymous counts and max drift.

    The caller authenticates the same input order. Reject different masks or
    references rather than removing mismatches from the token denominator.
    """
    _validate(ref)
    _validate(cand)
    mask = ref["mask"]
    _require(torch.equal(mask, cand["mask"]), "Expanded answer masks differ")
    _require(torch.equal(ref["targets"], cand["targets"]), "Reference tokens differ")
    sites = ref["sites"].ne(cand["sites"])
    changed = mask & ref["greedy"].ne(cand["greedy"])
    first = mask.long().argmax(1, keepdim=True)
    delta = (ref["logp"][mask].double() - cand["logp"][mask].double()).abs()
    return dict(rows=len(mask), site_slots=sites.numel(), site_changes=int(sites.sum()),
                site_rows_changed=int(sites.any(1).sum()), tokens=delta.numel(),
                greedy_changes=int(changed.sum()), greedy_rows_changed=int(changed.any(1).sum()),
                first_changes=int(changed.gather(1, first).sum()),
                logp_changes=int(delta.ne(0).sum()), max_abs_logp=float(delta.max()))
