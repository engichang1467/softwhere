# How much headroom remains in the trained K72 outputs?

This final post hoc decision check uses only the sealed PR55 counts. The
single-arm scores, component diagnostics and limitations are already known.
We fix the scope of the routing questions before calculating the new bounds.
There is no new training, prediction, label collection or model selection.

Suppose an oracle could choose a complete PR55 output for each calibration
scene after seeing the answers. If even that freedom cannot reach a target,
a deployed rule restricted to those outputs cannot reach it on the same
finite sample. If the oracle reaches the target, that shows only that an
assignment exists. Predicting that choice from held-out inputs is a different
question. A label-assisted witness is never a submitted model score.

## Units, pools and targets

* Use all 2,019 development calibration images per seed. Keep the linked
  images together in 2,010 units. As a more permissive sensitivity check
  allow each image to choose independently. Two seeds remain separate.
* Use the pair of live heads in the order live exchange, live replay.
  As a sensitivity check use all five newly fitted heads in order task
  only, frozen exchange, frozen replay, live exchange, live replay.
  References outside each pool cannot be chosen. Each unit uses one arm
  across all classes, pixels and component decisions. No voting, ensembling,
  retraining, patch mixing, changed thresholds or new output scores.
* Recompute dataset-level mIoU from sums over 150 classes. Compare each
  upper bound and feasible value with live exchange plus 0.50 percentage
  points and with the matched grid. These point estimates do not evaluate
  the original interval, interaction or significance requirements.
* For crowded recall count the distinct covered components on images with
  at least six eligible components. Verify the denominator of 8,489 over
  810 images and take the exact sum of maximum hits per unit. Compare with
  the original frozen selector and matched LookWhere D2. The eligibility
  threshold is applied per image before linked images are aggregated.
* Also ask how much mIoU remains when requiring at least live exchange's
  observed crowded hit count, the initial selector's observed count, within
  0.50 pp of the initial count (no more than 42 hits below), or the exact
  maximum. Call infeasibility only from the integer maximum. Use no tests
  of significance on these outcomes. No held-out generalization is implied.

## Bounding the nonlinear score

For one class, let I and U be intersection and union counts. Compute its
best possible pooled ratio A/B independently of other classes. Require an
attaining choice and verify the exact identity

    sum_i max_a (B I_ia - A U_ia) = 0.

Here i indexes units and a indexes arms. This proves optimality because
the union of every assignment is positive. Define d_ia as that unit's
maximum in parentheses minus its value for arm a. For any assignment z

    IoU(z) = A/B - sum_i d_i,z(i) / (B sum_i U_i,z(i)).

Each d is nonnegative. Replace the denominator sum by H, the sum of
the largest union in each unit. This gives an upper bound. To enforce
one action for all classes, sum the per-class regret penalties for each
unit and arm before taking the minimum over arms. Round each nonnegative
penalty down to integer multiples of 10^-12. Subtract the sum of unit
minima from the sum of class maxima and multiply by 100/150. This rounds
toward a looser upper bound. Retain the uncorrected independent-class
upper as a check. Reproduce the certificates with a second implementation.

For a minimum hit target m, for any nonnegative rational t, the total
integer penalty is at least

    t m + sum_i min_a (penalty_ia - t hits_ia)

on qualifying assignments. Choose the tightest such lower bound from
the supported breakpoints. Independently check the proposed price
exactly. Subtracting that lower bound yields a valid quality upper bound.
Infeasible constraints have neither a score nor a zero imputation.

## Feasible witnesses

Score all constant choices, the assignments on the supported penalty
versus hit frontier, and the minimizing assignments using H or the sum
of per-unit minimum unions L. The minimizing choices break ties by
more hits, then the lower arm index. Report the highest actual pooled
mIoU observed among feasible witnesses in each comparison. Report upper
endpoints rounded outwards and feasible endpoints rounded down. Do not
call the witness the best possible assignment unless proved. Exact
certificates concern a fixed dataset and fixed saved predictions only.

Full label access, favorable routing, cost-free choice and reuse of the
development data all favor the oracle. The bound does not apply to a new
selector, vocabulary of outputs, interpolated features, independently
retrained readout or a rule mixing patches within one image.
