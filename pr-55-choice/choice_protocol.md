# Which competitors matter at a replay decision?

This is the closing mechanistic audit of the saved PR55 evidence. It is an
exploratory follow-up to the published signal audit. We know the principal
results, including that a third site often wins the old step and that the
alternative was never picked at that step by the final live replay heads
when both sites were available. This file fixes the diagnostic questions
before examining the new aggregates. It introduces no prediction criterion,
optimization, costed workload or new model evaluation.

## Panel

Retain all 147 and 157 confirmed exchange versus replay preference reversals
from the fixed pre-fit probe panel, separately by seed. Keep the nested
crowded subset (66 and 56 images with at least six eligible components).
A single probe per image was chosen on the original selector. The absolute
cross-entropy differences exceeded 0.0001 in the original and high-precision
checks, with opposite signs for direct exchange and suffix replay. The
selection sets differed. Use exactly the authenticated probe binding of
the signal audit. Name the original site X, its adjacent alternative Y.
A preference refers to the lower CE under the two original replay options.
The direction does not change between the fitted arms in this diagnostic.

## Do scores prefer the original site regardless of CE?

Examine the five trained fields in each seed. Use the owner map at the
old slot and strict FP32 comparisons, retaining ties. Compare directional
agreement with the rule that always favors X. Report separately when CE
favors X or Y. Average these two stratum accuracies with equal weight,
giving ties half a point in that average only. The always-X rule gets
50 percent by construction when both strata exist. The asymmetric probe
generation and prior advantage of X rule out interpreting this as a
randomized label test. It is a test of behavior on a selected panel.

## How many sites outrank the preferred site?

Use the same fitted score field with two prefixes. The first prefix is the
initial ordered layout before the probe step. The second is the fitted
layout before the same step. Neither condition changes the score field.
Record eligible ranks starting at one after distance-two exclusion and
ascending flat site ID tie breaking. Report 1, 2, 3–5, 6–18, 19+ and
blocked. Identify the earliest blocker separately when the site itself
was already selected or a neighbor blocked it. Count changes between
the prefixes and record when an unrelated site wins despite both X and
Y remaining available. Different fitted fields can induce different
eligible cohorts. Also compare the two live heads on the intersection
of their eligible rows. Report denominators even for empty cells.

## Force each option under the fitted prefix

Where both sites are eligible under the fitted prefix, force first X
and independently Y at the old slot. In both branches replay all later
slots with the fitted scores and the same distance-two rule, enforcing
18 slots per map. Preserve the prefix exactly. Verify all natural selected
IDs, stable order, forced-site identity, prefix, spacing, budget and
suffix by two independent algorithms. A forced branch matching a natural
choice must reproduce all 72 natural sites.

Compare the preferred branch with the rival branch, and with the natural
trained selection. On the same subset compare the corresponding original
replay contrast from the saved pre-fit proposals. Count distinct eligible
components per image. Record components gained and lost separately, including
equal-count identity swaps. Account for the entire fixed panel by showing
how many probes could enter the forced comparison. Skipped rows have
unknown effects. They are never counted as empirical successes or failures.

Prioritize the two live arms and retain all trained controls for context.
All summaries are descriptive. The two seeds can draw different decisions
on the same images. Keep them separate. Conditions on reachability are
post-fit. Changing an ordered prefix or forcing a site uses stored arrays
only and yields geometric counterfactuals. No new CE, predictions, mIoU,
runtime or training labels are generated. A change in geometry cannot
tell us the new preferred action for segmentation. These calibration
probes are not the decisions seen by the live training algorithm, and
the original model-selection decision is unchanged.
