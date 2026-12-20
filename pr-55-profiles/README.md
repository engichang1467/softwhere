# Where the live credit step spends time

[Original evaluation](https://github.com/engichang1467/softwhere/pull/55#issuecomment-7893323373) · [Runs and XProf downloads](https://raw.githubusercontent.com/engichang1467/softwhere/9fce1c5f4b08bfa44633807f27904667715a07b5/pr-55/runs.csv) · [Timing report](profile-timing.pdf) · [Analysis protocol](profile_protocol.md) · [Reader corrections](profile_notes.md) · [SHA-256 checks](SHA256SUMS)

The four live fits all show approximately **82.5 ms more TensorCore XLA Ops
line coverage** at the profiled credit step. The equivalent changes in
the six other fits are within 0.04 ms of zero. Both live methods recompute
choices and price them. The trace contains one scheduled position per
fit and ranks run together. It cannot isolate the time cost of replay
or attribute every extra span to a particular function.

## Two clocks

**Short synchronized profiles.** Each row compares input index 8 with
the median of input indices 4 through 7 on the same rank. The table
then takes the median across the four ranks. Changes are in milliseconds.
The task-only fit uses the same positions without scheduling any credit.

| Fit | Host 42 | Host 43 | Ops line 42 | Ops line 43 |
|---|---:|---:|---:|---:|
| Task only | −22.17 | −5.13 | ~0 | ~0 |
| Frozen exchange | +23.29 | +3.72 | −0.01 | ~0 |
| Frozen replay | +6.25 | −10.21 | ~0 | −0.01 |
| Live exchange | +87.24 | +131.40 | +82.53 | +82.53 |
| Live replay | +107.64 | +105.52 | +82.56 | +82.54 |

The traces start from restored initial weights after evaluation and omit
the live survival audit. Each annotation runs from input fetch through
synchronization. The percentages in the coverage chart are partitioned
within a marker before averaging. Line intersections prevent double
counting nested intervals. Missing line coverage can include other
work or profiler effects. Hardware utilization, roofline and HBM are
separate fields in the original study.

**Actual fits.** Take 64 clean windows per fit. Subtract the frozen time
from the live time at each matched position. Within each window subtract
the median of the four prior differences from the scheduled difference.
Take the median of these contrasts across the windows. The live replay
excess under this definition was **235.52 and 234.42 ms** for seeds 42
and 43. The live exchange excess was **225.17 and 259.00 ms**. Simply
subtracting each logged survival audit timer before applying the same
calculation gives 122.16 and 117.38 ms for replay. This is a sensitivity
calculation. Input overlap, queuing and the cost of the other work might
change if the audit were removed. No speedup was measured.

## Data dictionary

* [Captures](captures.csv) contains 56 rows, including 16 auxiliary ranks.
  The two hashes per row bind the XPlane and Kineto trace. Each event total
  includes host events and metadata. The largest is 305,610. No file crosses
  the million-entry review threshold. Smaller traces can still be incomplete.
  The device times count positive spans. The zero-duration metadata columns
  preserve the counts omitted from the union.
* [Annotations](annotations.csv) reports 280 aligned markers. Durations
  are integer ns. Raw span sums can exceed a union. The total is
  `ops_in_modules + modules_no_ops + ops_only + neither`.
* [Rank contrasts](rank_deltas.csv) reports the same-rank differences for
  seven fields in ms. Each field uses its own median.
* [Training windows](train_windows.csv) reports the first window and the
  warm quartiles separately in ms. Of 70 candidate windows, one crossed a
  recovery boundary, four overlapped diagnostics, and the first retained
  window is reported separately. The remaining 64 share training state.
  The matched calculation above is `matched_did`. The `did` column first
  computes preceding medians separately for each arm within each window.
  The unprofiled figure shows each arm on its own.
* [Audit](audit.json) contains the complete duration tables and binding
  receipts. No absolute event times, event strings, inputs or samples are
  published here. Quantities are descriptive on the saved runs.

## Reproduction

The reporting tree is `1cab1f00cfb1ea75f88a5928be8f99aabc306014` and the measured tree is `c583ad3669ad604064f18c21d9131d4600e02cee`. Set `AUDIT` to this directory and work from that reporting checkout with its locked CPU environment. Public figure regeneration uses only this release.

```bash
(cd "$AUDIT" && sha256sum -c SHA256SUMS)
export SOFTWHERE_BACKEND=cpu WANDB_MODE=disabled TORCH_DEVICE_BACKEND_AUTOLOAD=0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg PYTHONPATH="$PWD:$AUDIT"
uv run --no-sync python -m pytest -p no:cacheprovider -q "$AUDIT"/test_*.py
uv run --no-sync python "$AUDIT"/profile_render.py "$AUDIT"/audit.json render
```

For a private independent reanalysis, mount the same authenticated PR44, PR50, PR53 and PR55 archives below `personal` as in the [run guide](https://github.com/engichang1467/softwhere/blob/1cab1f00cfb1ea75f88a5928be8f99aabc306014/docs/live-replay.md). Supply [the original study](https://raw.githubusercontent.com/engichang1467/softwhere/9fce1c5f4b08bfa44633807f27904667715a07b5/pr-55/study.json.gz) as `STUDY` and the fourteen job-specific W&B and XProf verification directories as `RECEIPTS`. Reanalysis requires private image-level records. Those data, raw model scores, identifiers and optimizer states are excluded from this release.

```bash
uv run --no-sync python "$AUDIT"/profile_analyze.py "$STUDY" "$RECEIPTS" reproduced.json
cmp "$AUDIT"/audit.json reproduced.json
```

Private verification also needs the original rank captures below each
job directory. The study and both profile hashes per rank are verified
before measurement. Independent signed-endpoint and interval-union
algorithms agree on the trace accounting. Two full analyses produced
byte-identical results. The renderer binds the public JSON by digest.
