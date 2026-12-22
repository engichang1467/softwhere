"""Training and answer-gradient probes for the localized MLP pilot.

Use the ordinary TextAware model for inference. C and X have identical
parameters. The caller supplies either the matching or the paired prompt,
tokenized independently with the answer removed before collation.
"""

from typing import NamedTuple

import torch

from .model import TextAwareForConditionalGeneration


class _SelectorPrompt(NamedTuple):
    ids: torch.Tensor
    question: torch.Tensor
    attention: torch.Tensor


_ABSENT = object()
_MASK_TYPES = (torch.bool, torch.uint8, torch.int32, torch.int64)


class RegionModel(TextAwareForConditionalGeneration):
    """Keep the recipient text and image together while varying selector text."""

    def forward(
        self, input_ids=None, pixel_values=None, attention_mask=None, position_ids=None,
        cache=None, inputs_embeds=None, labels=None, use_cache=None, question_mask=None,
        visual_tokens=None, *, selector_input_ids=_ABSENT, selector_question_mask=_ABSENT,
        selector_attention_mask=_ABSENT, **kwargs,
    ):
        if any(key.startswith("selector_") for key in kwargs):
            raise ValueError("Unexpected selector argument")
        prompt = _SelectorPrompt(selector_input_ids, selector_question_mask, selector_attention_mask)
        kwargs.update(input_ids=input_ids, pixel_values=pixel_values, attention_mask=attention_mask,
                      position_ids=position_ids, cache=cache, inputs_embeds=inputs_embeds,
                      labels=labels, use_cache=use_cache, visual_tokens=visual_tokens)
        if self.config.selection_mode == "image_only":
            if any(t is not _ABSENT for t in prompt):
                raise ValueError("Image-only alignment takes no selector arguments")
            return super().forward(question_mask=question_mask, **kwargs)

        if not all(isinstance(t, torch.Tensor) for t in prompt):
            raise ValueError("Supply all three independent selector prompt tensors")
        if (self.config.connector_type != "mlp" or cache is not None or visual_tokens is not None
                or inputs_embeds is not None or "past_key_values" in kwargs):
            raise ValueError("Region selection requires a fresh MLP image forward")
        if (not isinstance(input_ids, torch.Tensor) or input_ids.ndim != 2 or not input_ids.numel()
                or not isinstance(pixel_values, torch.Tensor) or pixel_values.ndim != 4
                or len(pixel_values) != len(input_ids) or pixel_values.device != input_ids.device):
            raise ValueError("Expected one recipient image per text row")
        # The base model passes question_mask only to _pool_questions.
        # Keep this payload local to the call, including under DDP.
        try:
            return super().forward(question_mask=prompt, **kwargs)
        finally:
            # These are complete MLP forwards. Never pin an old training graph for decode.
            self._media_state = None

    def _pool_questions(self, input_ids, question_mask, attention_mask, labels, counts):
        if not isinstance(question_mask, _SelectorPrompt):
            raise ValueError("Missing independent selector prompt")
        ids, question, attention = question_mask
        if (ids.ndim != 2 or not ids.size(1) or len(ids) != len(input_ids)
                or ids.dtype not in (torch.int32, torch.int64)
                or any(t.device != input_ids.device or t.shape != ids.shape for t in question_mask)
                or question.dtype not in _MASK_TYPES or attention.dtype not in _MASK_TYPES):
            raise ValueError("Selector IDs and masks must be aligned integer [batch, prompt] tensors")

        vocab = self.get_input_embeddings().num_embeddings
        valid = ((ids >= 0) & (ids < vocab) & ((attention == 0) | (attention == 1))
                 & ((question == 0) | ((question == 1) & (attention == 1) & ids.ne(self.image_token_id))))
        if not (valid.all() & counts.eq(1).all()):
            raise ValueError("Expected valid selector IDs, binary masks on prompt text and one recipient marker per row")
        # Recipient labels index an unrelated token sequence. The prompt has
        # no answer, and the original pool excludes markers and padding.
        return super()._pool_questions(ids, question, attention, None, counts)
