# Layout ownership at 72 patches

## Question

[PR 45](https://github.com/engichang1467/softwhere/pull/45#issuecomment-7869997221)
left two questions open. Does filling the eight largest gaps depend on where the
image's selector looked, and can we reproduce a complete single-image inference
exactly when the chip changes? This follow-up to SoftWhere TextAware experiments
1 and 3 freezes the policies, heads and splits. It tests a mechanism on reused
development data. No change to training or deployment defaults is at stake.

## Factorial replay

Use seeds 42 and 43 independently on the same four-chip v6e host. Keep the
PR 44 ADE20K training partition (20,210 total, 15 excluded, 18,176 fit,
2,019 evaluation images in 2,010 scenes). Leave official validation and
COCO-Stuff untouched. Use 154/518 views, PR 32 fixed heads, original frozen
ViT-B/14, FP32 selector and readouts, BF16 extraction, five-neighbor
interpolation and 150 classes. Score all eight cells per seed.

| Factor | Levels |
| --- | --- |
| Selector | SoftWhere and matched LookWhere with distance-two NMS |
| Geometry | Native and [gap-8](dense-hybrid.md) |
| Layout source | Own image and directed donor image |

Use the archived ordered 72 sites. For SoftWhere, retain the first 16 slots
in each of four groups of 18. For matched LookWhere retain the first 64.
Check all eight deterministic farthest-first fills, tie breaks, protected
slots, exclusions, budget and spacing **on the source image**. Transfer the
entire completed array with slot order intact. Do not rerank against recipient
scores. Fix recipient RGB, prefix, labels, weights, batch shape and order
within comparisons. Contextualized features can change with the layout.

Authenticate the PR 44 directed permutation before sorting or truncation.
Each seed has 1,008 pairs and one directed triple across distinct scenes.
Check the full layout multiset is invariant, then report overlap and
displacement. Differences in disruption magnitude limit interpretation.
Use B8 as primary and rerun at B1 as a shape sensitivity check. Verify B8
own results against PR 45 and native donor results against PR 44. Check
B1 against the complete PR 45 single-image diagnostic. Reject partial
receipts, changed sources and padded examples. Use 259 evaluation rows
for smoke checks only, retaining donors outside that subset.

## Analysis fixed before evaluation

Use pooled nonvoid pixel mIoU, recomputing class unions within each draw.
For each method m, define the ownership interaction in percentage points

    I_m = (gap8_own - native_own) - (gap8_donor - native_donor)

Report each mean, both completion gains, both ownership effects, both
interactions and the difference I_SoftWhere minus I_matched. Use 20,000
paired percentile bootstrap draws with RNG seed 42 over the **1,000
connected components** of donor and scene edges per seed, with shared
draws for all cells, probes and shapes. Keep seeds separate. Report
eligible and crowded one-hit and two-hit small-component recall under
the [existing definitions](dense-hybrid.md). Preserve images without
eligible components in the sampling frame.

Require the lower ends of nominal 95% intervals for I_SoftWhere and
I_SoftWhere minus I_matched to exceed zero in **both** seeds at B8 with
the balanced sparse probe. Show the dense-trained probe and B1 as
sensitivities. Check the −0.50 point one-hit guardrail against native
SoftWhere for own gap-8 in both eligible and crowded images. Inspect raw
gains, since worse donor performance alone can drive an interaction.
This exploratory conjunction cannot establish equivalence, an independent
replication or a deployment win.

## Single-request verification

Benchmark only live, deployable policies. Reuse all 12 PR 45 arms and
the same 32 blocks of 32 disjoint scenes per seed, with 28 warm-up
recipients per chip. Run two fresh four-rank sessions. Repeat the original
assignment, then cyclically move whole blocks to the next physical chip.
Preserve the recipient and policy order within each block. Join by ID,
verify owners and keep every stall. Repeated requests add no new scenes.
Session and chip effects are confounded in the second session.

Follow [the decoded RGB to synchronized host mask boundary](dense-hybrid.md).
One active chip per block. Exclude donor lookup, Ray, disk, logging,
profiling and verification from timing. Require zero differing ordered
sites, full mask SHA-256 values (including void locations) and per-image
class counts relative to the separately computed B1 reference and across
sessions. Report median, p90, p95, paired ratios and block wins separately
by session. Preserve PR 45's failed B1 versus B8 exactness gate.

Serialize TPU jobs, verify process exit and shard receipts, sample all
four chips and collect separate three-warmup, five-active XProf captures.
Publish aggregate evidence, attempt ledger, W&B links, profile archives,
figures and reproduction details. Keep image-level records private.
