# Issue #86 · Luna and Astra on twenty referring expressions

**29 December 2026 | Controlled development pilot | Training paused**

Keep Luna as the first candidate for the next calibration study. Its estimated API cost was $0.00355 across 60 calls, compared with $0.24162 for Astra. The geometry results do not establish that either model is more accurate. Independent human review remains required.

[Prior protocol and cost estimate](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8179524239) · [Research decisions on Issue #73](https://github.com/engichang1467/softwhere/issues/73#issuecomment-8178437675) · [Mock contract in PR #90](https://github.com/engichang1467/softwhere/pull/90#issuecomment-8178323177) · [Download the one-page figure](paired-cc0.pdf) · [Aggregate data](aggregate.json)

![Pilot geometry, median latency and token-based costs. Each model missed one different provisional outline.](paired-cc0.png)

## Issue #86 · What was compared

The same ten CC0 development photos and twenty descriptions went through two separate workflows. Each had 20 Describe, 20 Locate and 20 Verify calls. The worker ran on the existing VM’s CPU. All five agents contributed to preparation, testing and review. No accelerator training, frozen replay, human vote or scientific-panel evaluation occurred. This work did not use any of the 3,888 reserved review photos or private review links.

- **Describe** used a single expression. Luna used Decisions and Astra used Responses. The workflows agreed on 18 of 20 wording categories.
- **Locate** used the same unmarked images, coordinate convention, wording and structured answer schema through Responses. Both workflows selected `unique` for 20/20 descriptions. None of the 20 point pairs had identical integer coordinates. The median distance between points was 0.85% of the image diagonal.
- **Verify** used the relevant red box and the model’s own locked choice after all 80 prior answers were recorded. Luna used Decisions, Astra used Responses. They agreed on 19/20 dispositions. Luna accepted 20 and Astra accepted 19, flagging one as multiple. Verify could never change the original point.

The exact model aliases were `gpt-6-luna` and `gpt-6.3-astra`. Responses used original image detail, low reasoning and up to 2,048 output tokens including reasoning. The worker sent no batch, tool, shared conversation, companion expression or polygon. The order was counterbalanced with seed 42. Only Locate directly compares matched endpoints. Describe and Verify compare complete workflows.

## Issue #80 and Issue #76 · What the geometry establishes

| Outcome | Luna | Astra |
|---|---:|---:|
| In-bounds points | 20/20 | 20/20 |
| Primary point inside box | 20/20 | 19/20 |
| Ordinary subset | 10/10 | 9/10 |
| Challenge subset | 10/10 | 10/10 |
| Secondary point inside provisional outline | 19/20 | 19/20 |
| Verify acceptance after a box miss | 0 | 0 |
| Verify acceptance after a polygon miss | 1 | 0 |

The outlined regions were traced by an agent before dispatch. The box test includes some background. One Luna point was inside the box but outside the provisional outline. Astra’s sole box miss was a different request. Eighteen requests had two outline hits, one had a Luna-only hit and one had an Astra-only hit.

Astra minus Luna on the primary outcome was **−5 percentage points**. Resampling ten complete photos with both expressions together gave a descriptive 95% percentile interval of **−15 to 0 percentage points** over 20,000 draws, seed 42. One photograph determined the difference. Dropping that photograph yields a tie. The selected cohort and the absence of human-adjudicated truth rule out population, equivalence and human-substitution claims.

Every Locate call returned a unique object. The study cannot assess the ability to abstain or catch genuinely ambiguous cases. No independently labeled positives and negatives were available for wording macro-F1, semantic precision, false acceptance or false exclusion. The models’ agreement is not a reference label.

## Issue #86 · Cost and timing audit

The serial run took **179 seconds**. It completed 120 distinct model requests and 80 free input-count requests. Reconciliation found no duplicate task IDs, missing answers or unexplained spend in the ledger. The estimated API charge at the [standard rates](https://developers.openai.com/api/docs/pricing) and [Decisions rates](https://developers.openai.com/api/docs/guides/decisions) was **$0.2451688**. This is calculated from returned usage. Final invoicing, cloud infrastructure and taxes are separate.

| Stage | Calls per role | Luna USD | Astra USD | Both USD | Luna median ms | Astra median ms |
|---|---:|---:|---:|---:|---:|---:|
| Describe | 20 | 0.0003603 | 0.0305440 | 0.0309043 | 147.5 | 1,893.5 |
| Locate | 20 | 0.0020522 | 0.1110160 | 0.1130682 | 1,155.5 | 1,963.5 |
| Verify | 20 | 0.0011403 | 0.1000560 | 0.1011963 | 328.0 | 1,759.0 |
| **Total** | **60** | **0.0035528** | **0.2416160** | **0.2451688** | | |

| Workflow | Input tokens | Output tokens | Of which reasoning | Sum of model-call times |
|---|---:|---:|---:|---:|
| Luna | 26,633 | 1,779 | 1,319 | 35.602 s |
| Astra | 25,217 | 997 | 87 | 115.997 s |

The pre-run scenarios were $1.8206 and $5.4356. The combined 80 Responses calls reported 2,776 output tokens, about 35 per call versus the 500–2,000 assumed. The 120 model calls averaged 432 input tokens, also below the assumed levels. Input counting, ledger writes and local work contribute to wall time outside the timed model calls. A linear projection of this exact workload is about $2.45 per 100 photos, with no assurance that different imagery or reasoning effort will cost the same.

## Issue #73 · Recommendation

1. Keep D1 and both scientific gates closed. Retain independent human judgments. Neither the sample nor the results change the frozen-reader decision or authorize any restart.
2. Before expanding D2, have independent humans adjudicate an unexposed validation set that includes ambiguity, absent objects, misleading distractors and deliberately wrong references. Preserve paired random cases alongside hard examples. Preregister error tolerances and the sampling plan.
3. Test a Luna-first route with an independent Astra recheck on a randomized subset, including apparently easy cases. Compare incremental corrections, new errors, time and cost against the same human labels. This pilot cannot determine which cases an automated router should trust.

The worker is in a private cloud commit. Its full regression suite passed 8,519 tests, with nine skips and 27 warnings. No private images, manifests, per-example outputs, credentials or source files are included in this report.
