"""Test how spatial shape affects the order of FP32 sums on BF16 inputs.

The inputs are synthetic. In output j a large positive coefficient and its
negative cancel. Unit coefficients accumulated in between can be lost to
roundoff. Three disjoint unit groups keep each individual count representable
in BF16. This diagnoses order; it is not an assertion of a serial reduction.
"""

import torch
import torch.nn.functional as F

from .dense_audit import write_json
from .device_utils import amp_autocast


def signature(device, rank, root):
    out, summary = {}, {}
    work = torch.arange(588)
    anchor = [0, 587, 196, 42][rank]
    bias = torch.zeros(768, device=device)
    for k in (64, 72):
        signatures = {}
        for lo in (0, 196, 392):
            w = torch.zeros(768, 588)
            w[:588, lo:lo+196] = 1
            w[:588, anchor] = 2.**40
            w[work, work] = -(2.**40)
            w[anchor] = 0
            w = w.to(device)
            with amp_autocast(device):
                def evaluate(tag, t):
                    content = t.reshape(-1, 768).cpu()
                    if not torch.equal(content, content[:1].expand_as(content)):
                        raise ValueError("Location-dependent sum")
                    signatures.setdefault(tag, torch.zeros(588, dtype=torch.long))
                    signatures[tag] += content[0, :588].long()

                for tag, h, width in (("full", 37, 37), ("wide", 8, k//8), ("thin", k//4, 4)):
                    x = torch.ones(1, 3, h*14, width*14, device=device)
                    y = F.conv2d(x, w.reshape(768, 3, 14, 14), bias, stride=14)
                    evaluate(tag, y.permute(0, 2, 3, 1))
                evaluate("linear", F.linear(torch.ones(1, k, 588, device=device), w, bias))

        out[str(k)] = {tag: v.tolist() for tag, v in signatures.items()}
        summary[str(k)] = {tag: int(v.unique().numel()) for tag, v in signatures.items()}
    write_json(root / f"signature-{rank}.json", dict(values=out, anchor=anchor))
    return summary
