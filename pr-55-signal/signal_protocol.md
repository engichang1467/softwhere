# Does a favorable replay price identify a spatially useful K72 decision?

## Scope

This is an exploratory follow-up to the [live credit experiment](https://github.com/engichang1467/softwhere/pull/55#issuecomment-7893323373).
The original decision, the robust reversal counts and earlier aggregate
results are known. Define the accounting below before recomputing these
spatial intersections. Nothing here changes the registered tests, promotes
an arm or chooses an operating point. Use only the sealed PR55 evidence
and its fixed calibration probes from PR53. Do not add samples from the optimization batches to this panel.
Calibration is an already reused subset of the ADE20K training split. Keep official validation and independent data sealed.
There are no new forwards, backward passes, timing claims or accelerator
jobs. No model or data upload.

## Pairing

For each of the two seeds authenticate all 2,019 calibration observations
including four rank receipts, row order, selection of the same 72 original
sites, each pixel support count and all saved final PR55 arm identities.
Check the paired keys, labels and scene equivalences across seeds. Never
pair by row offset. The reference decision belongs to the original head
before training. Its slot, map, candidate site and offered adjacent site
remain fixed. PR55 live updates generally saw different choices.
A legal nonvoid proposal supplies three actual stored layouts and three
pixel cross-entropies. Drop any label interpretation on a skipped or void
probe. These probes leave the original output unchanged in every policy.
Retain pixel-loss ties in the legal cohort and make the decision to stay.

Use the separate previously defined robust subset where the two signs
disagree, the replay set differs from the exchange set and both absolute
gaps exceed 0.0001 in both the original calculation and its consistent
high-precision check. The latter reuses fixed sparse features. It does
not increase the precision of the learned network. The robust subset
depends on both losses. Never treat it as a random sample of proposals.

## What can this particular proposal change?

A distinct component is covered when at least one chosen token lands
inside it. Count the same labeled region once per image. Use the study's
grid components of size 3 to 25 inclusive and its 810 crowded images
with at least six eligible regions (8,489 components). The unit is a
connected patch region, which can differ from an annotated object.
For direct exchange and replay, compare the forced alternative with the
same original. Compare replay with exchange to isolate the later choices
given the same forced patch. Count site set changes, any changes in the
set of covered regions, gains and losses and positive and negative net
changes. An image can gain a region and lose a different one. Distinguish
this from an unchanged set. Include the final slot and unchanged suffixes
as negative controls. Conserve component counts exactly. Confirm by a
separate implementation that recomputes membership sets.

## Decision table

A CE rule takes the offered alternative only if the pixel cross-entropy
decrease exceeds 0.000001. All effects below are changes from retaining
the original selection. Evaluate both predictors on both physical layouts.

| First letter | How the decision is made |
|---|---|
| E | Direct exchange CE decreases |
| R | Replay CE decreases |
| A | Always take the legal nonvoid alternative |
| B | Take the alternative when it covers more distinct eligible regions |

The second letter denotes the actual layout if the change is accepted.
E keeps every other slot fixed. R recomputes the downstream greedy picks.
B uses labels and gives the most that could be gained from the one
recorded proposal under that physical intervention. It places no bound
on other decisions or a learned head.

Compare RR minus ER and RE minus EE to change only the credit rule.
RR minus EE changes both the rule and the physical implementation.
BR minus RR quantifies room within these exact proposals. Also count
whether the sign of the CE change agrees with the sign of the change
in unique hits. Tabulate spatially flat choices first. Separate price
ties on the remaining choices. Report both the full legal cohort and
the restricted reversal cohort with the same crowded denominator.
A zero or small envelope means little opportunity through this particular
switch. A large envelope with no gain from repricing points to a possible
mismatch between the two objectives. Neither measures learned mIoU.

Resample all 2,010 linked scenes together across policies within each
seed, 20,000 times using PCG64 initialized at 42. Include noncrowded
scenes as zero contributors. Recompute the pooled ratio for every draw
using all crowded components in the resampled scenes. Use the 2.5th and
97.5th percentiles as descriptive conditional intervals. Report signed
hit counts and percentage points separately for each seed. No inference
over training seeds or over alternative proposal draws is implied.

## Do the final scores express that frozen preference?

Use the same fixed robust probes for all five arms, showing all and
crowded separately. Check strict score order in the original owner map,
report exact ties and compare the two sites with the actual prefix of
the same length in the final arm. Check whether both remain eligible,
whether either is picked at that slot and whether that pick follows
the original replay preference. Separately check for either site anywhere
in the final layout. They are adjacent and cannot both occur under D2.
A final score can follow an old preference even if the picked sites
differ. A favorable score with a third site winning cannot be credited
as an actual choice between the two. The correctness of transporting
an old preference across prefixes is unknown. Score agreement and hard
realization are descriptive. No result identifies which training example,
gradient or learned representation caused any endpoint change.
