# Reproduce the K72 live replay evidence

[Main results and all run links](https://github.com/engichang1467/softwhere/pull/55#issuecomment-7893323373) · [Registered protocol](live-replay.md) · [Public release](https://github.com/engichang1467/softwhere/tree/9fce1c5f4b08bfa44633807f27904667715a07b5/pr-55)

The ten fits used commit `c583ad3669ad604064f18c21d9131d4600e02cee`. The original report used `1cab1f00cfb1ea75f88a5928be8f99aabc306014`. Use the checkout containing this guide for the collector below. These commands read completed jobs on a CPU. They never launch training or create W&B runs.

## Rebuild the public report without credentials

Use a separate analysis checkout on the cloud host with the locked CPU extra. Leave any training environment intact. Run from the repository root and use new output directories.

```bash
umask 077
export SOFTWHERE_BACKEND=cpu TORCH_DEVICE_BACKEND_AUTOLOAD=0 MPLBACKEND=Agg PYTHONPATH="$PWD"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export UV_PROJECT_ENVIRONMENT="$PWD/personal/live55-reader-env"
uv sync --frozen --extra cpu
```

Set `RELEASE` to the absolute path of the downloaded `pr-55` directory. Verify the pinned manifest before using any input.

```bash
(
  cd "${RELEASE:?Set RELEASE to the pr-55 directory}" || exit 1
  echo "acb6dfe2e5bde3ecf0922a0a9a9cefd0e0260c1200cb1379811a82167d8a2f09  SHA256SUMS" | sha256sum -c - && sha256sum -c SHA256SUMS
) &&
uv run --no-sync python tools/live_figures.py "$RELEASE/study.json.gz" ../live55-figures
```

The renderer writes 18 panels, a PDF and 13 tables. The release also preserves per-job charts, the exclusion ledger, a separate profile audit and other evidence. [Seven follow-up analyses](https://github.com/engichang1467/softwhere/pull/55) publish their own reproduction commands and inputs. The public aggregate omits private observations. Regeneration from it cannot independently recompute the bootstrap draws.

## Recheck private job evidence

Keep all 14 sealed groups under `personal/pr55-{arm}{seed}/credit-{seed}`, including the launcher status next to each job and the parent directory's `confirmed.sha256`. Keep the original relative paths, monitor samples, four rank traces, XPlanes and rank-zero media. The report also requires the original split, priors, reference readouts, saved decision records and fitted heads. Preserve the lockfile and the protocol file unchanged.

If you already have the verified receipt directory, set `CHECKS` to it and skip collection. Otherwise, use a new directory per study. Shared arm names exist in both PR #54 and #55. The collector defaults to #54, so specify `--live-study` on **every** #55 command that accepts it. The collector reads W&B credentials from the protected environment or ignored `.env` file. Never put a key in the command or commit the file.

```bash
export CHECKS=../live55-receipts
uv run --no-sync python -m lookwhere.dense_credit_checks "$CHECKS" --live-study
```

The collector reads the smoke run, frozen targets, task-only control, frozen exchange, frozen replay, live exchange and live replay for seeds 42 and 43. It verifies the W&B history, summary, evidence and XProf artifacts before installing each complete receipt. A failed collection leaves earlier complete groups intact. Retry missing groups individually, for example with `--tag live_replay42 --tag live_exchange43`. Repeating an existing tag requires a fresh destination.

After collection, the audit and analysis run offline. W&B media show rank zero. The profile audit compares all four XPlanes per job against their original receipts. It also uses host monitoring and local traces, which a W&B download alone cannot supply.

```bash
export WANDB_MODE=disabled
uv run --no-sync python -m lookwhere.dense_credit_profiles_audit "$CHECKS" ../live55-profiles --live-study
uv run --no-sync python -m lookwhere.dense_credit_report "$CHECKS" ../live55.json --live-study
uv run --no-sync python tools/live_figures.py ../live55.json ../live55-rebuilt
```

Expect 14 distinct jobs, 56 rank captures, 28 regenerated profile plots and 128 paired metric rows. Check the two live versus exchange contrasts and two interactions together as the four registered tests. The other rows remain exploratory. The calibration images come from the ADE20K training split. Official validation and COCO-Stuff remain reserved.
