# Do the short profiles reveal the overhead of live credit?

This post hoc engineering audit dissects existing evidence from PR55. The
reported aggregate rates, profile summaries and cost of live pricing and
auditing are known. No new profiling, accelerator steps, performance tests,
uploads of raw traces, changes to model state or model selection are involved.

## Capture design

Use all 14 accepted jobs including the two auxiliary checks per seed.
Use all 56 rank profiles, regardless of duration or utilization. Pin
the study digest, W&B readback hashes, XPlane hashes and corresponding
Kineto trace bytes. Check all active counts, event and rank identities,
reported median annotation duration and minimum TPU events per step.
Read only the already saved profiles, one rank at a time. Reject missing
or ambiguous markers and nonpositive spans. Do not assume that the
profiler retained every asynchronous event just because markers exist.
Publish event counts and flag any capture with at least one million
trace entries for closer inspection. This check cannot prove the absence
of truncation at any other limit.

The capture in `lookwhere/dense_credit_fit.py` starts from a restored
initial state after evaluation and uses one untimed primer at input index
0, then three warmups. Host marker numbers 3 through 7 correspond to
input indices 4 through 8, inclusive. Each marker includes input fetching,
the corresponding work and a final synchronization. Index 8 is a scheduled
credit step on the four pair-supervised arms. Task only has no pair loss.
Smoke and target preparation serve as integrity and timing context only.
The live fit profiles explicitly omit the survival-only audit. There is one
scheduled annotation in a capture. Four simultaneous ranks share workload
and synchronization. They are not four repetitions.

## Interval accounting

Use host-aligned start times and durations supplied in the trace, expressed
relative to the first marker in integer nanoseconds. Do not combine raw device
clock offsets with host times. Resolve tracks by process and thread names.
Clip half-open spans to each host marker before merging them. Measure the
union on the TensorCore XLA Ops line. Separately merge XLA Modules and Sparse
Core Modules to get module time without double counting concurrent work.
Partition each annotation into four disjoint pieces.

* Operation time overlapping a recorded module.
* Module spans without an overlapping TensorCore XLA Ops span.
* TensorCore XLA Ops spans outside recorded modules.
* Time with neither of these recorded span types.

Sum all four pieces to marker duration. Independently reproduce every
duration and check raw versus merged span sums, leading and trailing
coverage, interior gaps and largest uncovered time. Sum within a rank
only after clipping. Report per-rank values and retain the spread across
ranks. Never add concurrent ranks to estimate elapsed time.

A gap on one lane can include sparse work, asynchronous copies, input,
host code, collectives, tracing overhead, alignment errors or events on
other tracks. Even a gap across all measured lanes need not be idle.
Keep XProf hardware duty, HBM allocation, bandwidth, computation rate
and roofline efficiency from the earlier report separate from these
wall-clock spans. No claim about isolated kernel speed or latency follows.

## Matched context

Compare index 8 with the preceding four annotations on the same rank
and report the range across ranks. Aggregate summaries retain the
five step positions, without choosing a preferred rank. Within each
unprofiled training fit use the corresponding every-eight-update
positions and preceding four steps over complete clean windows. Keep
the early capture-aligned window distinct. Remove windows crossing
checkpoint or diagnostic boundaries using the shared schedule. Report
counts, medians and interquartile ranges as appropriate. Compare
matched differences between live and fixed credit separately for exchange
and replay. Keep raw reader time and any algebraic removal of timers
separate. Logged steps have the actual survival audit. Subtraction
does not simulate how input overlap would respond to removing it.

The two seeds were run in reversed order, with one fit per configuration
and seed. Summaries describe these measurements only. No independent
replication is inferred from steps, annotated windows, overlapping lanes
or ranks. The original accuracy criteria remain in force.
