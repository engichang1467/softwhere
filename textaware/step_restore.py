"""Reset a development-only PR59 C fit before each isolated update.

Build once per rank with HF_HUB_OFFLINE=1 already set. Restore outside the
timing window and fetch optimizer/scheduler/scaler *after* every restore.
Only the trainable stack was checkpointed. The frozen backbones and DDP
wrapper stay resident. The checkpoint contains no historical RNG stream.
"""

from argparse import Namespace
from hashlib import sha256
from io import BytesIO
import random

import numpy as np
import torch
from huggingface_hub import constants

from textaware import pilot_restore, train
from device_utils import cpu_state_dict
from tools import profile_textaware as profile
from tools import textaware_recovery_audit as audit


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _source(args, ctx):
    """Authenticate the pilot, training configuration, selector and caption manifest."""
    seed = args.seed
    _require(type(seed) is int and seed in (42, 43), "Expected C42 or C43")
    _require(ctx.enabled and ctx.world_size == 4 and 0 <= ctx.rank < 4, "Expected four DDP ranks")
    _require(constants.HF_HUB_OFFLINE, "Set HF_HUB_OFFLINE=1 before importing the model stack")
    receipt = pilot_restore._receipt(args.pilot, seed, "C")
    _, path, identity, steps, protocol = pilot_restore.pilot_spec(
        args, seed, "C", receipt["teacher_sha256"]
    )
    # _checkpoint checks the actual training configuration and manifest.
    # Its returned model state omits AdamW, so retain the pinned bytes instead.
    check = Namespace(pilot_dir=args.pilot, data_dir=args.data_dir, cache_dir=args.cache_dir,
                      lookwhere_checkpoint=args.lookwhere_checkpoint, seed=seed, arm="C",
                      checkpoint_sha256=receipt["checkpoint_sha256"], warmup=1, active=1)
    config, stripped, _, count, meta = profile._checkpoint(check, ctx)
    del stripped
    _require(identity == dict(seed=seed, arm="C", selector_sha256=receipt["selector_sha256"])
             and all(meta[k] == v for k, v in identity.items())
             and meta["checkpoint_sha256"] == receipt["checkpoint_sha256"]
             and meta["distill_sha256"] == receipt["distill_sha256"]
             and protocol["manifest"] == receipt["manifest_sha256"]
             and count == protocol["examples"] == 558_115, "Inconsistent C sources")
    _require(steps == meta["microbatches_at_restore"] == 8192
             and meta["updates_at_restore"] == 128 and meta["schedule_updates"] == 2000
             and meta["max_seq_len"] == 128 and meta["fixed_padding"] is True,
             "Wrong update, schedule or padding")
    _require(config.text_config is None and config.lookwhere_checkpoint
             and config.dtype == train.get_amp_dtype(ctx.device) == torch.bfloat16
             and meta["dtype"] == str(config.dtype), "Expected fresh pretrained BF16 configuration")
    return config, receipt, profile._file(path).read_bytes()


class _Step:
    def __init__(self, args, ctx):
        config, self._receipt, self._payload = _source(args, ctx)
        self.device = ctx.device
        self._seed = args.seed
        self.info = dict(seed=args.seed, arm="C", updates=128, epoch=0, sample_count=558_115,
                         **{k: self._receipt[k] for k in (
                             "checkpoint_sha256", "selector_sha256", "teacher_sha256")})

        from textaware.data import AlignmentDataset, FlamingoProcessor
        from textaware.model import TextAwareForConditionalGeneration

        # Preserve run_alignment's initialization order and non-reentrant API.
        train.seed_all(args.seed, self.device)
        raw = self.raw = TextAwareForConditionalGeneration(config)
        raw.pilot = dict(arm="C", seed=args.seed, selector_sha256=self.info["selector_sha256"])
        processor = FlamingoProcessor(config)
        processor.question_aware = True
        self.tokenizer = processor.tokenizer
        raw.setup_tokenizer(self.tokenizer)
        _require(self.tokenizer.pad_token_id not in (None, raw.image_token_id), "Invalid fixed padding")
        raw.to(self.device)
        raw.language_model.to(dtype=config.dtype)
        self.trainable = raw.configure_trainable_parameters()
        raw.language_model.activation_checkpointing_enable(
            activation_checkpointing_kwargs={"use_reentrant": False}
        )
        _require(all(p.dtype == torch.bfloat16 and not p.requires_grad for p in raw.language_model.parameters())
                 and not any(p.requires_grad for p in raw.vision_encoder.parameters())
                 and not raw.xattn_blocks and raw.media_marker_delta is None, "Wrong C trainable stack or dtype")
        self.ddp = train.DDP(raw, device_ids=[ctx.local_rank] if self.device.type == "cuda" else None)
        self.dataset = AlignmentDataset(processor, args.data_dir, 129)
        _require(len(self.dataset) == self.info["sample_count"], "Wrong training population")
        self._rng = random.getstate(), np.random.get_state(), torch.get_rng_state()
        self.restore()

    def _verify(self):
        # Hash installed values, including moments and optimizer group metadata,
        # using the same canonical representation as the independent PR59 audit.
        receipt = self._receipt
        tensors = cpu_state_dict(self.raw.resampler)
        _require(audit._sha({k: audit._tensor(t) for k, t in tensors.items()}) == receipt["tensors_sha256"],
                 "Restored parameter digest mismatch")
        optimizer = cpu_state_dict(self.optimizer.state_dict())
        scheduler = self.scheduler.state_dict()
        profile._check_boundary(optimizer, scheduler, 128, 2000)
        _require(audit._sha(audit._tree(optimizer)) == receipt["optimizer_sha256"]
                 and audit._sha(scheduler) == receipt["scheduler_sha256"]
                 and audit._sha(audit._tree(self.scaler.state_dict())) == receipt["scaler_sha256"],
                 "Restored training state digest mismatch")

    def restore(self):
        """Restore update 128 from immutable CPU bytes, without any disk reads."""
        _require(self.ddp.require_backward_grad_sync, "Cannot restore inside no_sync")
        # AdamW associates state by position, even when different leaves share a shape.
        _require(self.trainable and list(map(id, self.trainable)) == list(map(id, self.raw.resampler.parameters()))
                 and all(p.requires_grad and p.dtype == torch.float32 for p in self.trainable),
                 "Wrong trainable parameter order or dtype")
        _require(sha256(self._payload).hexdigest() == self._receipt["checkpoint_sha256"],
                 "Pristine checkpoint digest mismatch")
        state = torch.load(BytesIO(self._payload), map_location="cpu", weights_only=True)
        schedule = state["schedule"]
        _require(state["step"] == 8192 and state["grad_acc_steps"] == 64
                 and schedule["updates"] == 2000 and schedule["dtype"] == str(torch.bfloat16)
                 and list(state["resampler"]) == [k for k, _ in self.raw.resampler.named_parameters()]
                 and not state["xattn_blocks"] and state["media_marker_delta"] is None,
                 "Unexpected C checkpoint or optimizer parameter order")
        self.ddp.zero_grad(set_to_none=True)
        self.raw._media_state = None
        train.load_trainable(self.raw, state)
        self.optimizer = torch.optim.AdamW(self.trainable, lr=schedule["lr"], weight_decay=schedule["weight_decay"])
        self.scheduler = train.build_lr_scheduler(
            self.optimizer, schedule["updates"], schedule["warmup_ratio"], schedule["lr"]
        )
        self.scaler = train.make_grad_scaler(self.device)
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["lr_scheduler"])
        _require(not self.scaler.is_enabled() and state["scaler"] == {}, "Expected disabled BF16 scaler")
        self.scaler.load_state_dict(state["scaler"])
        self.ddp.train()
        self.ddp.require_forward_param_sync = True
        self._verify()
        # Repeat trainer device seeding and the post-construction host streams.
        train.seed_all(self._seed, self.device)
        random.setstate(self._rng[0])
        np.random.set_state(self._rng[1])
        torch.set_rng_state(self._rng[2])


def build_step(args, ctx):
    """Return a restored C42/C43 training step. Caller owns inputs and timing."""
    return _Step(args, ctx)
