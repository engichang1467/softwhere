# Next hypothesis for K72 replay-aware credit

**Proposal only.** Register the decision rule, model identity, subject
partitions and observation budget in a future PR before running it. This
document records what would distinguish a stale decision from a weak
learning signal. No new experiment is authorized by this document.

## What the experiment can identify

[PR #53](https://github.com/engichang1467/softwhere/pull/53#issuecomment-7888565370)
showed that including later suppression decisions can reverse a patch
preference. [PR #54](https://github.com/engichang1467/softwhere/pull/54)
tests the next step by teaching the live head to rank pairs sampled once at
initialization. A frozen pair can become irrelevant if the live prefix
changes. It can also remain relevant after being selected in a different
slot. The training slot-match statistic cannot discriminate these cases.

**Hypothesis.** Credit for the suffix improves ordinary K72 inference only
when the decision and eligible alternatives represent the current selector.
Refreshing the prefix on the scheduled updates should increase the benefit
of replay over exchange. A competing explanation is that pair ranking
changes many patches without teaching a useful global allocation. A third
possibility is simply that the auxiliary updates are too strong.

## Why a decision refresh is a discriminating test

For the same image, owner and eligible sites, define the live margin
$m=s_{\rm alternative}-s_{\rm original}$ and sign
$y_j=\operatorname{sign}(\mathrm{CE}_{\rm original}-\mathrm{CE}_j)$
for branch $j$. For a joint acceptance mask $w$ and common global count
$Z=\max(1,\sum_i w_i)$, the current pairwise terms satisfy

$$
L_j=Z^{-1}\sum_i w_i\,\mathrm{softplus}(-y_{j,i}m_i),\qquad
L_R-L_E=(2Z)^{-1}\sum_i w_i (y_{E,i}-y_{R,i})m_i.
$$

This follows from $\mathrm{softplus}(x)-\mathrm{softplus}(-x)=x$.
At identical weights and decisions, **only reversals change the auxiliary
gradient**. Shared labels can still change training relative to task only.
After the two fits diverge, this identity cannot isolate the cause of a
difference between their final predictions. A replay-specific effect should
be evaluated against a matched exchange update at the same model state.

## A prospective two-by-two comparison

| Decision source | Exchange label | Replay label |
|---|---|---|
| Frozen initial policy | Reproduce PR #54 exchange /8 | Reproduce PR #54 replay /8 |
| Live pre-update policy | Fresh exchange /8 | Fresh replay /8 |

Retain the task-only control, both seeds, 568 updates per arm, the same
training order, loss weights, batch, geometry, optimizer, frozen readout and
71 scheduled batches. Compare marks at the same hashed position on the
same training images. Do not redraw when a branch is illegal.

1. Run ordinary greedy selection on the current maps, then detach maps and
   hard IDs for oracle construction. Keep the actual task pass differentiable.
2. On scheduled batches, use the pre-update head to rebuild the prefix,
   pick the highest-scoring eligible neighbor and price original, exchange
   and full replay with the same frozen extractor and interpolation. Use
   the joint exclusions and deadband in the [protocol](replay-credit.md).
3. Gather scores on the owning **live** map, compute the auxiliary loss
   with detached signs and a common global accepted count, and update
   the head once. Preserve rank participation with zero valid local pairs.
   A nonscheduled update adds no pair gradient.
4. Independently audit frozen-pair survival on the live path. Count whether
   the original and alternative remain eligible, in the same map quota,
   at the same step and anywhere in the final layout. Reprice legal
   decisions and count sign changes. Condition each statistic on a clearly
   reported denominator. Never treat an ineligible pair as a negative label.
5. At a fixed sequence of task-only pre-update checkpoints, run both
   labeling rules from identical state and identical examples. Compare
   accepted counts, sign reversals, gradient norms and inner products with
   task gradients before clipping. Compute both hypothetical one-step
   updates from copies of the same optimizer state. Evaluate a separate,
   fixed training-only diagnostic batch and discard both updates. These
   controls address differences in which live cases the two fits encounter.

The primary effect is the interaction, in percentage points of dense mIoU,

$$
I=(M_{\rm live,R}-M_{\rm live,E})-(M_{\rm frozen,R}-M_{\rm frozen,E}).
$$

Recompute all four terms under the same 20,000 whole-scene draws per seed.
Require a positive adjusted lower bound for the interaction and a live
replay gain of at least 0.50 points over live exchange with a positive
adjusted lower bound in both seeds. For these two contrasts and two seeds
use two-sided 98.75% intervals (Bonferroni family of four). Require positive
observed gains against task only and nominal 95% crowded-recall lower
bounds ≥−0.50 points against both live exchange and task only. Keep the
frozen head, grid and LookWhere D2 visible. A positive interaction driven
only by a deteriorating control is insufficient. Record teacher forward
cost, host synchronization, rejected labels, wall throughput and four-rank
XProf separately. Inference must use unmodified greedy K72.

## What would change the decision

- If labels become stale and live replay passes, test independent
  replication and a cheaper refresh schedule. Establish inference speed
  separately at matched or lower physical budgets before any default change.
- If the interaction is small with a tight interval despite fresh, legal
  pairs and nonzero gradients, deprioritize this binary replay target.
  If intervals are wide, quantify the missing precision.
- If both labeling rules collapse with increased cadence, compare
  equal cumulative auxiliary weighting before claiming that frequency
  caused the decline. Do not introduce confidence weighting or a
  reversal-only loss in the refresh trial.
- If agreement rises without downstream gains, inspect the gap between
  the local score and actual site allocation before extending training.

Use training examples only for constructing targets. PR #53 confirmed cases
are diagnostics. The calibration split has already informed study design.
Keep ADE20K validation and COCO-Stuff sealed for independent confirmation.
