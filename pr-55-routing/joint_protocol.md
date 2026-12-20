# Shared choice across the two seeds

This sensitivity analysis was motivated by the first routing calculation.
Independent five-arm assignments attained the crowded hit count required
to stay within 0.50 pp of the original model separately for both seeds.
In the two-arm pool, neither maximum came close enough. Those results
were known when we specified this addition to the [original routing
protocol](routing_protocol.md).

Consider one common method name per linked scene, evaluated at the
corresponding fitted parameters for each seed. This models a strong
invariance requirement on the assignment. A deployed procedure that
adapts to seed-specific scores need not obey it. The stored predictions,
arms and outcomes are unchanged. A separate sensitivity permits the
images in a linked scene to split, again using one shared arm per image.

## Exact simultaneous coverage check

Use the 2,010 scenes and both original pools. Map the image keys in seed
43 back to seed 42, verifying the scene IDs, labels, targets and valid
pixel supports. For each unit and possible arm form a pair of covered
component counts. Sum within linked scenes. Construct the exact
nondominated integer set of possible pooled hit counts across the two
seeds. Check it with an independent algorithm including points missed by
linear scalarization. Compute the largest sum of the two hits. Record

    max_assignment min(hits42 - 5094, hits43 - 5081).

The two floors are exactly 42 hits below the respective frozen counts.
Since there are 8,489 components, 43 misses would exceed the half-point
allowance. Break ties by larger combined hit count and then seed 42.
A negative margin proves that no shared assignment reaches both floors
on these saved results. This compares total counts and does not require
identical component identities across seeds.

## Average quality

For mIoU use the two separately checked cost tables in the original
protocol. Sum the unit costs across the two seeds before minimizing
over arms. Divide the combined cost by twice the class count and apply
the same correction to the mean independent ceiling. This upper bound
is on the arithmetic mean of the two pooled mIoUs. It does not certify
a specific value in each seed, or a joint cost and coverage point.

Evaluate all constant choices and three label-assisted assignments. Minimize
the joint cost, the first seed cost alone and the second seed cost alone,
with ties going to greater corresponding hit totals and then lower method
index. Apply each chosen assignment to both sets of saved predictions.
The image labels are the same on both sides. Using the other seed tests
assignment stability and cannot establish generalization to new images.
Never report a worst-seed coverage maximum and a separate quality maximum
as simultaneously attained.
