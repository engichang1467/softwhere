# SoftWhere · K72 replay-aware credit during training

[PR #54](https://github.com/engichang1467/softwhere/pull/54) · [Protocol](https://github.com/engichang1467/softwhere/blob/ca14b9b960775b99c3047d48f6acef4d2bb12460/docs/replay-credit.md) · [Audit commands](https://github.com/engichang1467/softwhere/blob/dec83793016352d646eb081c9ff59bb1061b54da/docs/replay-credit-guide.md) · [Prospective refresh test](https://github.com/engichang1467/softwhere/blob/dec83793016352d646eb081c9ff59bb1061b54da/docs/replay-credit-next.md)

Replay changes which sites survive. Neither seed achieved the registered +0.50 percentage point primary gain over direct exchange. Retain existing defaults. This is one epoch of head-only training per arm on the development split. No ADE20K validation or COCO-Stuff examples were used.

- Measured revision `43f6baddc0320886433aa0f9ada10c8a696e19c3`
- Reporting revision `dec83793016352d646eb081c9ff59bb1061b54da`
- [11-page PDF](replay-credit.pdf) and numbered PNGs
- [Endpoint percentages](scores.csv), [paired estimates in percentage points](paired.csv), [label cohorts](probes.csv)
- [W&B, XProf and data / model hashes](runs.csv) and [56 rank summaries](profiles.csv)
- [Public aggregate data](study.json.gz) and [profile reconstruction receipts](profile-audit.json)
- [SHA-256 checksums](SHA256SUMS)

The first named policy minus the second defines each contrast. Ratios were recomputed over 20,000 paired resamples of 2,010 scenes with seed 42. Only the primary replay minus exchange mIoU uses the adjusted 97.5% intervals for the two training seeds. Every-step comparisons are sensitivity checks.

A tag ends in its two-digit training seed. The preceding 1 means the every-step arm. For example, replay143 means replay every step, seed 43. Each run has both a four-rank XProf and a host monitoring figure, plus the original rank-zero W&B dashboard and roofline image. Whole-job monitor figures encompass startup and teardown. Use the warm step summaries for measured host activity. W&B access may require project permissions.

Verify a flat copy of this directory with `sha256sum -c SHA256SUMS`. To rebuild the public charts from a checkout of the reporting revision use `uv run --no-sync python tools/credit_figures.py path/to/study.json.gz new-render`. The private examples, decision caches, raw observations, credentials and checkpoints are excluded. Replaying the paired bootstrap from scratch requires authorized access to the source receipts.
