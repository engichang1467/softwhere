# Can a lower replay loss recover crowded regions?

[Main results](https://github.com/engichang1467/softwhere/pull/55#issuecomment-7893323373) · [Decision audit](https://github.com/engichang1467/softwhere/pull/55#issuecomment-7894847168) · [Map order](https://github.com/engichang1467/softwhere/pull/55#issuecomment-7895028189) · [Protocol](signal_protocol.md) · [Six-page PDF](credit-signal.pdf) · [Run and profile index](https://raw.githubusercontent.com/engichang1467/softwhere/9fce1c5f4b08bfa44633807f27904667715a07b5/pr-55/runs.csv)

These data link the calibration probes used by PR55 to the observed hard layouts of all ten final heads. The unit is one adjacent proposal at a fixed point in the original K72 trace. All policies keep the baseline when that proposal is unavailable or excluded. An old proposal can cease to be actionable after the selector changes. This is an offline descriptive audit. It gives no causal estimate of replacing a training loss.

## Reading the tables

- `geometry.csv` compares direct exchange E and replay R against the original. The cascade compares R with E while holding the forced alternative fixed. The set and hit columns count images. Added and lost are distinct components. Different regions can exchange places while leaving the total count unchanged.
- `agreement.csv` compares the first letter's CE sign with the change in component count under the second letter. The flat category includes all zero changes, including CE ties. The ties column counts CE ties only among spatially nonflat choices.
- `effects.csv` reports absolute differences in pooled recall in percentage points with descriptive 95% limits. The denominator is the full 8,489 components. Use the first letter to pick a policy and the second to apply the change. E and R follow the corresponding decrease in cross-entropy. A always switches, B uses component labels to take only improvements. The rows switchE and switchR compare the two signs holding the intervention fixed. Joint is RR minus EE. Room is BR minus RR. The label-assisted value applies only to the single recorded alternative.
- `realization.csv` reports final scores, availability and hard decisions for the fixed robust cohort. Preferred counts strict score matches to the old replay preference in the original map. Available requires both sites under the final prefix at that same slot. Chosen requires one of the sites to win that slot with both available. Match counts preferred choices among those wins. The anywhere columns count final membership at any slot, without the prefix restriction.
- `audit.json` includes all raw **aggregate** counts, a second implementation of the key totals, the signed directions, verification hashes, and a view for plotting. The three bits of each component pattern identify hits in the original, E and R selections in that order. Only the presence bits are summarized. No per-image records or model weights are included.

## Reproduction

The reporting tree is `1cab1f00cfb1ea75f88a5928be8f99aabc306014` and the measured tree is `c583ad3669ad604064f18c21d9131d4600e02cee`. Set `AUDIT` to this directory and work from that reporting checkout with its locked CPU environment. Public figure regeneration uses only this release.

```bash
(cd "$AUDIT" && sha256sum -c SHA256SUMS)
export SOFTWHERE_BACKEND=cpu WANDB_MODE=disabled TORCH_DEVICE_BACKEND_AUTOLOAD=0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg PYTHONPATH="$PWD:$AUDIT"
uv run --no-sync python -m pytest -p no:cacheprovider -q "$AUDIT"/test_*.py
uv run --no-sync python "$AUDIT"/signal_render.py "$AUDIT"/audit.json render
```

For a private independent reanalysis, mount the same authenticated PR44, PR50, PR53 and PR55 archives below `personal` as in the [run guide](https://github.com/engichang1467/softwhere/blob/1cab1f00cfb1ea75f88a5928be8f99aabc306014/docs/live-replay.md). Supply [the original study](https://raw.githubusercontent.com/engichang1467/softwhere/9fce1c5f4b08bfa44633807f27904667715a07b5/pr-55/study.json.gz) as `STUDY` and the fourteen job-specific W&B and XProf verification directories as `RECEIPTS`. Reanalysis requires private image-level records. Those data, raw model scores, identifiers and optimizer states are excluded from this release.

```bash
uv run --no-sync python "$AUDIT"/signal_analyze.py "$STUDY" "$RECEIPTS" reproduced.json
cmp "$AUDIT"/audit.json reproduced.json
```

Run the tests and figures in a fresh output directory. The rendering entry point pins the aggregate digest. Recomputing the private analysis also requires both original PR53 probe receipts with the four corresponding shards per seed under `personal/pr53-probe{seed}/budget-{seed}`. Their hashes are authenticated against the PR55 checkout. No network service, live W&B login or accelerator is required to reproduce these calculations.
