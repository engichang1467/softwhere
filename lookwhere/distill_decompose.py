"""SoftWhere (P3) — distillation-decomposition mini-experiment.

Turns the randomly-initialized TokenLearner selector head into a MEANINGFUL
multi-foveal selector, cheaply (minutes on one A100/TPU, no labels), by
distilling the pretrained LookWhere saliency into it.

Run:  .venv/bin/python distill_decompose.py --variant v10 --steps 600
"""
import argparse
import glob
import os

import torch
import torch.nn.functional as F
import wandb
from PIL import Image
from torchvision import transforms

from device_utils import (
    amp_autocast,
    cpu_state_dict,
    resolve_device,
    save_checkpoint_cpu,
)
from modeling import LookWhereDownstream
from softwhere_experiment_utils import default_imagenette_val
from wandb_xprof import (
    StepPerfTracker,
    XProfCapture,
    init_wandb_run,
    is_wandb_active,
    log_checkpoint_artifact,
)

# ----------------------------- settings -----------------------------
checkpoint = "lookwhere_dinov2.pt"
high_res_img_size = 518
k_ratio = 0.10
imagenette_val = str(default_imagenette_val())
device = resolve_device()
# ---------------------------------------------------------------------

parser = argparse.ArgumentParser()
parser.add_argument("--variant", default="v10", choices=["v10", "v11"])
parser.add_argument("--num_tokens", type=int, default=4)
parser.add_argument("--steps", type=int, default=600)
parser.add_argument("--lr", type=float, default=1e-3)
parser.add_argument("--temp", type=float, default=1.0, help="softmax temperature")
parser.add_argument("--diversity", type=float, default=0.0,
                    help="weight on the cross-map diversity regularizer")
parser.add_argument("--n_images", type=int, default=16)
parser.add_argument("--batch_size", type=int, default=4)
parser.add_argument("--image_glob", default=None,
                    help="override image source (e.g. ADE20K train) for in-domain "
                         "distillation; default = ice_cream + imagenette val")
parser.add_argument("--tag", default="", help="extra suffix on the saved filename")
parser.add_argument("--xprof", dest="xprof", action="store_true", default=None)
parser.add_argument("--no-xprof", dest="xprof", action="store_false")
parser.add_argument("--wandb-name", default=None)
args = parser.parse_args()

grid = high_res_img_size // 14
k = int(k_ratio * grid * grid)

transform = transforms.Compose([
    transforms.Resize(high_res_img_size, interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.CenterCrop(high_res_img_size),
    transforms.ToTensor(),
    transforms.Normalize(mean=torch.tensor([0.485, 0.456, 0.406]),
                         std=torch.tensor([0.229, 0.224, 0.225])),
])

if args.image_glob:
    paths = sorted(glob.glob(args.image_glob))[: args.n_images]
else:
    paths = ["ice_cream.jpg"]
    paths += sorted(glob.glob(os.path.join(imagenette_val, "*", "*.JPEG")))[: args.n_images - 1]
images = torch.stack([transform(Image.open(p).convert("RGB")) for p in paths]).to(device)
print(f"distilling on {len(images)} images, variant={args.variant}, "
      f"S={args.num_tokens}, steps={args.steps}")

div_tag = f"_div{args.diversity:g}"
out = f"softwhere_head_{args.variant}{div_tag}{args.tag}.pt"
run_name = args.wandb_name or f"distill_decompose_{args.variant}{div_tag}{args.tag}"

with init_wandb_run(
    name=run_name,
    job_type="distill-decompose",
    device=device,
    config={**{kk: vv for kk, vv in vars(args).items() if kk != "image_glob"}, "k": k, "grid": grid},
    tags=[f"variant:{args.variant}", f"S:{args.num_tokens}", f"div:{args.diversity:g}"],
) as run:
    lw_mlp = LookWhereDownstream(checkpoint, high_res_size=high_res_img_size, num_classes=0,
                                 k=k, is_cls=True, device=device, head_type="mlp")
    lw_mlp.eval()
    with torch.no_grad():
        teacher = torch.cat([
            lw_mlp.selector(images[i:i + args.batch_size])["selector_map"]
            for i in range(0, len(images), args.batch_size)
        ])
    t_dist = F.softmax(teacher / args.temp, dim=-1).detach()
    del lw_mlp

    lw_tl = LookWhereDownstream(checkpoint, high_res_size=high_res_img_size, num_classes=0,
                                k=k, is_cls=True, device=device, head_type="tokenlearner",
                                num_tokens=args.num_tokens, tl_variant=args.variant, tl_agg="max")
    head = lw_tl.selector.head
    for p in lw_tl.parameters():
        p.requires_grad_(False)
    for p in head.parameters():
        p.requires_grad_(True)
    lw_tl.selector.train()

    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=0.01)


    def diversity_loss(attn):
        """Encourage the S maps to cover distinct regions (low pairwise overlap)."""
        b, s, h, w = attn.shape
        a = attn.reshape(b, s, h * w)
        a = a / (a.sum(dim=-1, keepdim=True) + 1e-8)
        gram = torch.bmm(a, a.transpose(1, 2))
        off = gram - torch.diag_embed(torch.diagonal(gram, dim1=1, dim2=2))
        return off.sum(dim=(1, 2)).mean() / max(s * (s - 1), 1)


    tracker = StepPerfTracker(device=device, warmup_steps=3, sync_every=25)
    final_loss = 0.0
    with XProfCapture(device=device, run_name=run_name, total_steps=args.steps, enabled=args.xprof) as xprof:
        for step in range(args.steps):
            tracker.start_step()
            with xprof.step_context(step, label="distill_decompose_step"):
                idx = torch.randint(0, len(images), (args.batch_size,), device=device)
                with amp_autocast(device, dtype=torch.bfloat16):
                    student = lw_tl.selector(images[idx])["selector_map"]
                    s_logdist = F.log_softmax(student / args.temp, dim=-1)
                    loss = F.kl_div(s_logdist, t_dist[idx], reduction="batchmean")
                    if args.diversity > 0:
                        loss = loss + args.diversity * diversity_loss(head._last_attn)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)

            is_log_step = step % 25 == 0 or step == args.steps - 1
            step_perf = tracker.end_step(step, args.batch_size, force_sync=is_log_step)
            if is_log_step:
                final_loss = float(loss.detach().float().item())
                if step % 50 == 0 or step == args.steps - 1:
                    print(f"  step {step:4d}  kl={final_loss:.5f}")
                if is_wandb_active(run):
                    wandb.log({"train/step": step, "train/loss": final_loss, **step_perf})

        xprof.log_to_wandb(run, perf_tracker=tracker, title=run_name)

    save_checkpoint_cpu(cpu_state_dict(head), out)
    print(f"\nsaved distilled head -> {out}")
    print(f"render with:  .venv/bin/python experiment_softwhere.py --distilled {out}")
    log_checkpoint_artifact(
        run,
        out,
        artifact_prefix="softwhere-distill-decompose",
        metadata={"variant": args.variant, "num_tokens": args.num_tokens, "diversity": args.diversity, "final_loss": final_loss},
    )
