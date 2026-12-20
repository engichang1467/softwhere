# How image density contributes to the PR55 mIoU difference

[Main experiment](https://github.com/engichang1467/softwhere/pull/55#issuecomment-7893323373) · [Paired decision analysis](https://github.com/engichang1467/softwhere/pull/55#issuecomment-7894847168) · [Map order](https://github.com/engichang1467/softwhere/pull/55#issuecomment-7895028189) · [Fixed choices](https://github.com/engichang1467/softwhere/pull/55#issuecomment-7895185245) · [Analysis protocol](density_protocol.md) · [PDF](density-transfer.pdf) · [Original W&B runs and profiles](https://raw.githubusercontent.com/engichang1467/softwhere/9fce1c5f4b08bfa44633807f27904667715a07b5/pr-55/runs.csv)

The live replay advantage in percentage points changes sign across seeds. This audit checks which images contribute to that difference. It uses only the calibration evidence sealed by PR55. It does not fit a policy or consume unseen images.

## Definitions

- `live` compares live replay with live exchange. `frozen` compares newly fitted replay and exchange with their labels fixed at initialization. `interaction` subtracts the second contrast from the first. In `initial`, `task`, `grid` and `d2`, the candidate is always live replay. The alternatives are the untouched initial SoftWhere head, the task-only fit, the uniform grid and LookWhere with matched suppression. All policies select 72 patches.
- Allocate images to g0, g1 and g2 before any comparison, using 0–2, 3–5 and at least 6 eligible grid components. Score the same 2,019 images for each candidate/base mixture by summing class pixel counts before computing ratios. A mixture replaces the base predictions with those of the candidate for every image in a selected group. This hypothetical substitution uses privileged label information.
- `mixtures.csv` gives the full metric under each assignment and the group bits. The interaction row for a particular mask is the difference of two such levels. The change in that difference between mask seven and mask zero is the registered interaction.
- `contributions.csv` has additive group contributions, the total gap and paired whole-scene intervals. The effects average each group's incremental change over all six orders. The last two columns are the 98.75% limits used to reproduce the original endpoints. Those levels do not adjust for all additional exploratory subgroup questions.
- `standalone.csv` gives each group's own support and scores, and its second, symmetric allocation of the pooled difference. An isolated subgroup ratio has its own class denominators. The arithmetic contribution to the full score can have a different sign.
- `same_images.csv` partitions the 810 crowded images by hits, with two additional noncrowded bins to close the sums. Improved and worse count images by the sign of the change in correct pixels. Differences in correct pixels and mIoU can disagree because mIoU averages across classes. No region-wise causal statement follows from comparing images grouped by measured gains or losses.
- `audit.json` includes all the underlying aggregate summaries. Exact-rational order enumeration checks the floating-point implementation. Its results and all full-sample interval endpoints have to agree within 1e-10 pp. Mean marginal effects under equal weights on the four predecessor subsets are sensitivity checks only. Their sum need not equal the full gap.

## Reproduction

The reporting tree is `1cab1f00cfb1ea75f88a5928be8f99aabc306014` and the measured tree is `c583ad3669ad604064f18c21d9131d4600e02cee`. Set `AUDIT` to this directory and work from that reporting checkout with its locked CPU environment. Public figure regeneration uses only this release.

```bash
(cd "$AUDIT" && sha256sum -c SHA256SUMS)
export SOFTWHERE_BACKEND=cpu WANDB_MODE=disabled TORCH_DEVICE_BACKEND_AUTOLOAD=0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg PYTHONPATH="$PWD:$AUDIT"
uv run --no-sync python -m pytest -p no:cacheprovider -q "$AUDIT"/test_*.py
uv run --no-sync python "$AUDIT"/density_render.py "$AUDIT"/audit.json render
```

For a private independent reanalysis, mount the same authenticated PR44, PR50, PR53 and PR55 archives below `personal` as in the [run guide](https://github.com/engichang1467/softwhere/blob/1cab1f00cfb1ea75f88a5928be8f99aabc306014/docs/live-replay.md). Supply [the original study](https://raw.githubusercontent.com/engichang1467/softwhere/9fce1c5f4b08bfa44633807f27904667715a07b5/pr-55/study.json.gz) as `STUDY` and the fourteen job-specific W&B and XProf verification directories as `RECEIPTS`. Reanalysis requires private image-level records. Those data, raw model scores, identifiers and optimizer states are excluded from this release.

```bash
uv run --no-sync python "$AUDIT"/density_analyze.py "$STUDY" "$RECEIPTS" reproduced.json
cmp "$AUDIT"/audit.json reproduced.json
```

The analysis needs the private PR55 receipts. The renderer and numerical tests run independently of all private data. The raw profile captures, models, image keys and per-image arrays are excluded from this archive.
