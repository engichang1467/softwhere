# PR 69 • Scalar gate precision

The operator reported a clean retry and a launcher error on the first attempt.
Only the retry contributes observations. Each of its four ranks wrote the same
384 synthetic scalar steps. The first attempt produced identical numerical files.
The audit verifies hashes and arithmetic. It cannot reconstruct process exit
status, actual source revisions, hardware placement or unreported warnings.

## Reading the controls

Each initial value has two opposite gradient histories plus a separate all-zero
history. Across both rates and dtypes there are 128 zero controls, excluded
from movement denominators. The positive-first history follows gradients
0.125, 0.125, −0.125, 0.03125, −0.125, −0.125, −0.125, 0.125.
A zero gradient with momentum would be a different experiment.
Missing-gradient behavior is checked in the producer before recording rows.
Stock AdamW has no weight decay and uses the parameter dtype for moments.
Reference arithmetic rounds to FP32, then rounds weights and moments separately
at storage boundaries. Proposal checks allow a relative tolerance of 3e−7 for
scalar versus tensor arithmetic. Stored reference changes must agree exactly.
The tanh check permits 3e−7 absolute error for FP32 and requires exact BF16
agreement. The files are also independently pinned at the byte level.

These trials show how rounding can suppress small steps in this fixed sequence.
They cannot establish why an earlier model did or did not learn, estimate a
precision benefit on downstream accuracy, or distinguish training duration
from a precision change.

## Reading the timing

The profile is a separate pass with two dtypes together at learning rate 0.0001.
Host annotations 3–7 are iterations 4–8. Kineto timestamps and durations use
microseconds independent of the display unit. Each XLA lane is merged separately
at nanosecond resolution. Inside measures overlap with the union of host windows.
Per-lane counts include starts outside those windows. Host and device clocks
can be misaligned. No dtype attribution, standalone timing, utilization, HBM or
roofline is inferred. XPlanes are identified by rank suffix and file SHA only.
The plotted events come exclusively from the paired Kineto trace JSON.
No raw trace, host metadata, model data or network operations are included.

## Reproducibility

Use the report module's two input directories and --verify with this folder.
The producer source fingerprints identify inspected contracts. They do not
certify the launched source. The audit binds each private input to its rank and
attempt. The public CSVs, JSON summaries and figure captions are aggregates.
SHA256SUMS covers all other files. The W&B summary is offline.
