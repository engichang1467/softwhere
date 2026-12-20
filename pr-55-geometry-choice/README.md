# Choosing a K72 output without seeing the answers

This is an exploratory analysis of the ten saved training results in [PR 55](https://github.com/engichang1467/softwhere/pull/55#issuecomment-7893323373). The [earlier label-assisted calculation](https://github.com/engichang1467/softwhere/pull/55#issuecomment-7896187889) showed that all five trained selectors together left some room to improve both metrics on the same panel. Can patch geometry alone identify useful choices?

We compared three fixed rules in each seed. Each rule picks one whole output for each image. See [the protocol](blind_protocol.md) for tie handling, the comparison distribution and scope. The rule functions receive only integer grid locations. They do not receive feature values or target labels. This costs multiple candidate layouts in practice. We measured no new inference time. No rule is a proposed production default.

## Findings

No rule in either seed reached grid mIoU or stayed within 0.50 percentage points of the initial head on crowded recall. Retain came closest to the initial recall but still missed 223 and 251 components net versus the allowance of 42. Spread improved mIoU over its own frequency-matched mix by +0.203 and +0.283 pp but reduced performance by 0.450 and 0.656 pp in crowded recall. Only seed 43's two Spread intervals excluded zero after adjustment. The signs of the Spread point estimates persisted across all 120 global tie orders. This is evidence of a tradeoff on these saved outputs, with uncertainty about its size across training seeds.

[Four-page report](geometry.pdf) · [Reference outcomes](references.csv) · [Arm allocation](choices.csv) · [Paired effects](contrasts.csv). Counts refer to the same 2,019 development images, 2,010 linked scenes, 810 crowded images and 8,489 components as the primary study. Each tie goes to the first maximizing arm, with IDs in the order shown in the allocation table. The two seeds pick independently. This unit differs from the earlier shared label-assisted assignment.

We compute the neutral reference from expected class counts and hits under a random permutation of the assigned arms. We recomputed these quantities in each of 20,000 shared scene bootstrap draws. Between 79 and 272 draws per rule and seed lacked at least one common class. We averaged per-class IoUs over the same supported classes on both sides in each draw. All 150 classes contributed to the point estimates. Intervals are exploratory and the twelve-way correction applies within this follow-up only.

## Reproduction

The reporting tree is `5320a9d8f9d773bd80dafbf435dd34d1c1d4a071` and the measured tree is `c583ad3669ad604064f18c21d9131d4600e02cee`. Set `AUDIT` to this directory and work from that reporting checkout with its locked CPU environment. Public figure regeneration uses only this release.

```bash
(cd "$AUDIT" && sha256sum -c SHA256SUMS)
export SOFTWHERE_BACKEND=cpu WANDB_MODE=disabled TORCH_DEVICE_BACKEND_AUTOLOAD=0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg PYTHONPATH="$PWD:$AUDIT"
uv run --no-sync python -m pytest -p no:cacheprovider -q "$AUDIT"/test_*.py
uv run --no-sync python "$AUDIT"/blind_render.py "$AUDIT"/audit.json render
```

For a private independent reanalysis, mount the same authenticated PR44, PR50, PR53 and PR55 archives below `personal` as in the [run guide](https://github.com/engichang1467/softwhere/blob/5320a9d8f9d773bd80dafbf435dd34d1c1d4a071/docs/live-replay.md). Supply [the original study](https://raw.githubusercontent.com/engichang1467/softwhere/9fce1c5f4b08bfa44633807f27904667715a07b5/pr-55/study.json.gz) as `STUDY` and the fourteen job-specific W&B and XProf verification directories as `RECEIPTS`. Reanalysis requires private image-level records. Those data, raw model scores, identifiers and optimizer states are excluded from this release.

```bash
uv run --no-sync python "$AUDIT"/blind_analyze.py "$STUDY" "$RECEIPTS" reproduced.json
uv run --no-sync python "$AUDIT"/blind_public.py reproduced.json chart-data.json
cmp "$AUDIT"/audit.json chart-data.json
```

The two reductions from authenticated private inputs were byte-identical. The full working record remains private. The public chart data omit decision fingerprints, row-level choices and source records. They retain only whole-panel counts and chart quantities rounded to six decimal places. The renderer derives recall from integer counts and recovers the neutral mIoU from the displayed contrast. The rounding error is at most 0.00000101 pp for the plotted point estimates. All four plots, the PDF and three CSVs were regenerated and compared byte for byte. The tests use synthetic cases. No official validation or COCO-Stuff data were used.
