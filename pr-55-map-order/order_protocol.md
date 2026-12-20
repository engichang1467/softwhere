# Does an early selection quota explain the difference between live credit heads?

## Scope

This is a descriptive decomposition of the completed PR55 calibration rows.
The native effect and the aggregate sensitivity analysis are known. It cannot
modify the registered decision. There is no model call, training, timing,
selection of a new deployment order or inspection of additional labels.
All work is offline on the CPU of the existing host. Use the authenticated
B1 scores already stored by the live exchange (E) and live replay (R) fits.

## Factorial intervention on the stored outputs

Authenticate all 2,019 rows, then retain the same 810 crowded recipients
with 8,489 eligible components per seed. For each of 16 subsets of the
four map identities, take members from R and all other maps from E. Keep
the raw FP32 scores intact. Evaluate every combination under each of the
24 possible orders of the maps. Use the same shared distance-two exclusion,
18 picks per map with ties resolved by lowest flat site ID. Check all
2 × 810 × 16 × 24 = 622,080 layouts for legality and exact cardinality.
Require the native endpoints to reproduce the stored ordered picks and
per-image coverage for both fits. Keep the image and labels fixed.

Count gains and losses of distinct components against the E endpoint
at the **same map order**. A component can be hit multiple times, yet
contributes only once. Let H(S,p) count distinct hits for subset S and
execution order p. For map m, at each p, sum its marginal contributions
over subsets S excluding m, with weights 6, 2, 2, 6 divided by 24 for
subset sizes 0, 1, 2, 3 respectively. Verify the result independently by
averaging all 24 insertion paths. Insertion order for the attribution
is independent of execution order for suppression.

Check per-image conservation of the four map contributions against
H(all,p) − H(empty,p). Attribute gains and losses separately as well as
their difference. Report each native contribution, its equal-order
average and its average at each position (six orders each). Show native
and order-averaged R−E and the difference between them. For each pure
endpoint show native minus its average over orders. Display all orders
and the number of positive, zero and negative gaps. Do not pick a winner
from the permutations. Average per image before estimating uncertainty.

## Interpretation

Use the same 20,000 paired whole-scene resamples, PCG64 seed 42, pooling
hits and eligible counts anew in each draw. Preserve all 2,010 scenes,
including those that contribute zero crowded components. Treat the
24 permutations as a finite set, never as independent scenes or training
replicates. Report descriptive 95% intervals in percentage points for
native and average gap, their difference, map effects and position
averages. No promoted endpoint or additional confirmatory hypothesis.

This is an exact decomposition of a specified replacement game. It is
motivated by [Ghorbani and Zou](https://proceedings.neurips.cc/paper_files/paper/2020/file/41c542dfe6e4fc3deb251d64cf6ed2e4-Paper.pdf)
on internal component contributions. [Kumar et al.](https://proceedings.mlr.press/v119/kumar20e.html)
discuss the limits of interpreting feature importance. Here map scores
share parameters and mixed outputs may be outside the training distribution.
The split among maps depends on the comparator, the combination rule,
the crowd metric and the execution order. An effect concentrated in a
particular position supports priority sensitivity. Persistence across
positions merits investigation of the corresponding output channel.
Neither identifies how training produced that behavior. Shifting the
order can change which co-occurring regions are hit and how often they
are hit. No dense accuracy for a hybrid is inferred from coverage.
