# Map order and the K72 crowded coverage difference

[Original experiment](https://github.com/engichang1467/softwhere/pull/55#issuecomment-7893323373) · [Linked decision audit](https://github.com/engichang1467/softwhere/pull/55#issuecomment-7894847168) · [Analysis protocol](order_protocol.md) · [Five-page report](map-order.pdf) · [W&B runs and original XProf evidence](https://raw.githubusercontent.com/engichang1467/softwhere/9fce1c5f4b08bfa44633807f27904667715a07b5/pr-55/runs.csv)

Execution order accounts for part of the magnitude of the difference between the two fitted heads. The seed-specific signs persist after averaging over all orders. Mixed-map inference in this supplement means replaying the site-selection rule against saved output fields. Only the native endpoints have full segmentation measurements.

## Reading the archive

- `factorial.csv` contains every pooled cell for both seeds. The four source letters are indexed by map identity 1 through 4. E uses the live exchange fit and R the live replay fit. The four digits specify the order of suppression. Bit zero of the subset mask corresponds to map 1. Every slot takes the highest remaining eligible score with deterministic ties.
- `contributions.csv` contains signed attributions in percentage points and descriptive scene intervals. Map ID runs from 1 to 4. Each replacement changes both the set of distinct gains and the set of distinct losses relative to E at the same order. The net attribution is the gain contribution minus the loss contribution. The average row gives equal weight to each of the 24 execution orders. These are all the orders, and they share the same observations.
- `audit.json` contains the full aggregate. Its internal map identities are zero-based and positions are one-based. For each seed, `totals` has 24 rows in lexicographic order and 16 columns in integer subset order. Component totals are pooled hit counts. Timing and dense mIoU are outside this calculation.
- The measured PR55 checkout is `c583ad3669ad604064f18c21d9131d4600e02cee`. Use `1cab1f00cfb1ea75f88a5928be8f99aabc306014` to load the private inputs. `panel.py`, `plates.py` and `concordance.py` are the same files as in the first supplement.

## Regenerate the public figures

From the reporting checkout with its locked CPU dependencies and this directory as `AUDIT`, run

```bash
(cd "$AUDIT" && sha256sum -c SHA256SUMS)
export PYTHONPATH="$PWD:$AUDIT" PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export SOFTWHERE_BACKEND=cpu WANDB_MODE=disabled TORCH_DEVICE_BACKEND_AUTOLOAD=0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
uv run --no-sync python -m pytest -q -p no:cacheprovider "$AUDIT"/test_*.py
uv run --no-sync python "$AUDIT"/order_render.py "$AUDIT"/audit.json order-plots
```

## Recompute from the private evaluation scores

Use the authorized archives and paths from [the decision audit](https://github.com/engichang1467/softwhere/tree/7821065c720a955776232581a4daabb2de9b839b/pr-55-decision-audit). Supply the original compressed PR55 results as `STUDY` and the W&B and XProf readbacks as `RECEIPTS`. Computation is offline. The run does not load any new examples, score new images, change a model, or issue work to the TPU chips.

```bash
uv run --no-sync python "$AUDIT"/order_analyze.py "$STUDY" "$RECEIPTS" order-check.json
cmp "$AUDIT"/audit.json order-check.json
```

The generator uses stable descending rankings and cached shared prefixes. The independent verifier ranks sites by score and then flat ID. For each pick it checks that every better-ranked site is already suppressed. The contribution calculator compares all subset weights against direct summation along 24 insertion paths. It also checks per-image conservation of gains and losses. No raw layouts, logits, identifiers, masks or training checkpoints are included.
