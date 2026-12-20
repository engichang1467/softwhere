# Can a shared assignment reach both performance targets?

This final sensitivity follows the independent-seed and shared-choice
analyses in this release. The first showed that with label access and
separate assignments per seed the five fitted arms have enough diversity
to exceed grid mIoU while staying within half a point of frozen crowded
recall. The second found that one common choice can meet both coverage
floors. The shared assignment with the best demonstrated mean mIoU in
that analysis missed the two coverage floors. Optimize under the floors
explicitly to avoid combining separate favorable results.

Use only the already computed K72 predictions, with no new model calls.
The two live fits cannot attain the two coverage constraints even when
the seeds can choose independently. Study all five trained arms together.
Each of the 2,010 linked scenes gets one common method (the respective
fits are still seed specific). Repeat with the 2,019 images as a sensitivity
check. Data and arm order follow the earlier two protocols.

## Admissible choices

Let h be the number of covered crowded components for a unit, arm and
seed. Within each unit and seed define an integer deficit as the maximum
h among the five arms minus the arm's h. The sum of each seed's deficits
equals its own maximum minus its achieved count. Both seeds must come
within 0.50 percentage points of the starting selector, so require at
least 5,094 and 5,081 hits. With maxima of 5,193 and 5,100, the allowed
deficits are exactly 99 and 19.

## Quality bracket

For each integer w from zero to eight minimize the sum of the per-unit
costs w K42 + (8 − w) K43 using the same rounded-down penalties K from
the two verified seed records. Constrain both deficit sums. Use an exact
dynamic program and an independent verification. Break equal total cost
ties by lower seed 42 deficit, lower seed 43 deficit and lexicographic
method order. Report a single assignment's two mIoUs and hit totals
together. Measure mIoU from the exact class intersection and union totals.

Define each seed's improvement as its mIoU minus that seed's matched grid
mIoU. The smaller of the two improvements is the objective. Score the
nine constructed assignments and take the largest attained objective as
a lower bound. For each w, the objective cannot exceed the weighted
average improvement at weights w/8 and 1 − w/8. Take the same weighted
average of the independent class maxima, subtract the constrained
minimum cost times 100/(8 × 150 × 10^12), and subtract the weighted grid
mIoU. This is a valid upper bound for every allowed assignment. Take the
smallest of the nine upper bounds. Display lower bounds rounded down and
upper bounds rounded up to eight decimal places. Within either list,
prefer the smallest w on exact ties.

A positive achieved minimum proves that a label-aware common choice
can clear both grid values under both floors on these data. A nonpositive
upper rules out strict improvement. Otherwise the test is inconclusive.
These are arithmetic bounds on stored outcomes, not predictive scores or
uncertainty intervals. Label access and cost-free assignment are optimistic.
No claim about speed, practical routing, or previously unseen images follows.
