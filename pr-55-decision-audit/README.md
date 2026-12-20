# What changed under live K72 replay?

[Main result](https://github.com/engichang1467/softwhere/pull/55#issuecomment-7893323373) · [Analysis questions](https://github.com/engichang1467/softwhere/pull/55#issuecomment-7894486442) · [Original experiment and profiles](https://github.com/engichang1467/softwhere/tree/9fce1c5f4b08bfa44633807f27904667715a07b5/pr-55) · [W&B and XProf index](https://raw.githubusercontent.com/engichang1467/softwhere/9fce1c5f4b08bfa44633807f27904667715a07b5/pr-55/runs.csv) · [Nine-page figure report](decision-audit.pdf)

These are exploratory checks on PR #55's ten completed training fits. The decisions, layouts and outcomes are already recorded. No fitting, predictions, new W&B runs or requests for additional hardware are involved.

## What the numbers measure

- In 810 crowded training-calibration images, 8,489 connected regions each span 3–25 patch cells. A hit covers a region at least once. Another visit to the same component is a repeat. A pick outside this particular target set can still cover a useful region. Region identity comes from connected semantic cells and can differ from object identity.
- Each difference compares policies on the same recipients. Across the two seeds, calibration order is different. The analysis checks one-to-one image identity, linked scenes, components, valid pixel counts and fixed reference layouts before joining. Loss, tie and gain define the three rows for seed 42 and columns for 43 in each paired table in `audit.json`.
- The descriptive overlap reference holds image, size stratum and both baseline hit statuses fixed. In a stratum of n components with a and b gains, the expected common gains under uniform reassignment are ab/n. Apply the same calculation to losses. We report the feasible range too. The reference describes how much overlap can arise without identity-specific alignment in each stratum. It gives a descriptive reference only.
- The statistical intervals use 20,000 paired resamples with PCG64 seed 42. Sample the full 2,010 scenes with replacement, retain all linked observations and recompute pooled ratios. Resampling treats scenes as exchangeable, conditional on these fitted heads. All intervals here are nominal and exploratory. The original decision retains its multiplicity correction.
- Negative cross-entropy reductions on page 6 mean the rule raised loss. We report original minus chosen loss averaged over jointly accepted cached examples. The best sign for the same outcome is determined by definition. The pricing exercise quantifies disagreements, without estimating learned benefit on new images.
- The timing comparison uses synchronized training records. Each seed is charged one shared preparation pass. Setup, final cache sealing, the final checkpoint and closing barriers are not fully captured by these spans. Removing audit time by subtraction is hypothetical. Pricing follows selector preparation and cannot identify isolated accelerator latency. One scheduled step always preceded the other seven, so Ray overlap and ordering remain possible confounds.

## Reproduction

The reporting tree is `1cab1f00cfb1ea75f88a5928be8f99aabc306014` and the measured tree is `c583ad3669ad604064f18c21d9131d4600e02cee`. Set `AUDIT` to this directory and work from that reporting checkout with its locked CPU environment. Public figure regeneration uses only this release.

```bash
(cd "$AUDIT" && sha256sum -c SHA256SUMS)
export SOFTWHERE_BACKEND=cpu WANDB_MODE=disabled TORCH_DEVICE_BACKEND_AUTOLOAD=0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg PYTHONPATH="$PWD:$AUDIT"
uv run --no-sync python -m pytest -p no:cacheprovider -q "$AUDIT"/test_*.py
uv run --no-sync python "$AUDIT"/figures.py "$AUDIT"/audit.json render
```

For a private independent reanalysis, mount the same authenticated PR44, PR50, PR53 and PR55 archives below `personal` as in the [run guide](https://github.com/engichang1467/softwhere/blob/1cab1f00cfb1ea75f88a5928be8f99aabc306014/docs/live-replay.md). Supply [the original study](https://raw.githubusercontent.com/engichang1467/softwhere/9fce1c5f4b08bfa44633807f27904667715a07b5/pr-55/study.json.gz) as `STUDY` and the fourteen job-specific W&B and XProf verification directories as `RECEIPTS`. Reanalysis requires private image-level records. Those data, raw model scores, identifiers and optimizer states are excluded from this release.

```bash
uv run --no-sync python "$AUDIT"/analyze.py "$STUDY" "$RECEIPTS" reproduced.json
cmp "$AUDIT"/audit.json reproduced.json
```

The complete analysis was run twice with byte-identical JSON. Both renders produced identical PNGs, PDF and CSVs. The six synthetic test files contain 175 checks. The original image, model and run evidence stays unchanged.
