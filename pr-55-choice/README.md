# Which patch wins when replay and exchange disagree?

[PR55 results](https://github.com/engichang1467/softwhere/pull/55#issuecomment-7893323373) · [Signal audit](https://github.com/engichang1467/softwhere/pull/55#issuecomment-7895185245) · [Choice report](choice.pdf) · [Protocol](choice_protocol.md) · [Audit record](audit.json) · [Checksums](SHA256SUMS)

We kept exactly the **147 and 157** fixed, high-precision preference
reversals used in the original PR55 evaluation. **X** was the patch
selected by the initial model. **Y** was its legal neighbor. Direct
exchange and replay gave opposite loss preferences. This makes these
probes useful for separating two questions. Does the trained map rank
the replay-preferred member of the pair above its rival? Does it rank
that site above *all* other eligible sites?

## Direction

Final live replay scores agreed with the earlier replay label for **79 of
83** and **79 of 80** cases when replay favored X. Agreement dropped to
**0 of 64** and **1 of 77** when it favored Y. Neither fit had any tied
scores on these pairs. Direction-balanced agreement was 47.59% and
50.02%. Always favoring X would give 50% under that weighting. The
raw agreement of 79/147 and 80/157 obscures the disparity.

The initial selector picked X by construction. The original proposal drew
an adjacent replacement. These data are therefore asymmetric. The always-X
comparison is descriptive and cannot be interpreted as a chance distribution.

## Competition

With **the same final scores**, using the old prefix of selections would
put the historically preferred site first 14 and 20 times. Using the actual
fitted prefix reduced those counts to 5 and 11. Earlier picks excluded
that site 55 and 69 times. In 24 and 28 of those exclusions it had already
been selected earlier. It remained in the final set at some position in
55 and 51 cases.

Where both X and Y were eligible, the median number of other sites outranking
both of them was eight in each seed. On 45 and 33 of these rows the preferred
candidate outranked its paired rival but a third site still won. A pair
comparison cannot by itself describe a global competition.

## Force each legal choice

On the fitted prefix, force X or Y at the old slot and recompute the full
greedy suffix with the stored final score field. This reuses stored arrays.
The preferred member is defined by the *original* replay CE. We do not
have the loss for the forced layouts of the final head.

| Live replay fit | Seed 42 | Seed 43 |
|---|---:|---:|
| Both sites eligible | 91 / 147 | 87 / 157 |
| Third site won the slot | 84 / 91 | 71 / 87 |
| Distinct component count differed under the two forces | 1 / 91 | 0 / 87 |
| Preferred-only vs rival-only component hits | 1 vs 2 | 0 vs 0 |
| Net hit change, preferred force vs natural picks | +1 | −2 |

The two live fits had **90 and 86** probes with both sites legal in
both models. On this shared set, the preferred force minus the rival
changed total component hits by −1 and 0 in live replay, and −1 and −1
in live exchange. Only 41 and 32 of the shared probes were crowded.
This small, selected cohort makes broad claims inappropriate. No
current CE, segmentation improvement or training effect follows.

## Files

* [Decisions](decisions.csv) counts direction and rank bands across all
  five fits and both seeds. The crowded rows are a subset.
* [Competitors](competitors.csv) quantifies eligibility, earlier selections,
  rival and third-site competition. The quartiles are over both-eligible
  probes in the given fit. Blank cells denote unsupported summaries.
* [Forced geometry](forced.csv) measures changes of site sets, ordered
  suffixes and distinct component IDs. `targets` counts only components
  on rows with both choices eligible. Direction X or Y is conditional
  on which site the original replay loss favored. Pooled combines both.
* [Shared rows](shared.csv) reports live replay and live exchange restricted
  to common eligibility. `only_exchange`, `only_replay` and `neither`
  refer to membership outside the intersection, by seed and cohort.

## Reproduction

The reporting tree is `1cab1f00cfb1ea75f88a5928be8f99aabc306014` and the measured tree is `c583ad3669ad604064f18c21d9131d4600e02cee`. Set `AUDIT` to this directory and work from that reporting checkout with its locked CPU environment. Public figure regeneration uses only this release.

```bash
(cd "$AUDIT" && sha256sum -c SHA256SUMS)
export SOFTWHERE_BACKEND=cpu WANDB_MODE=disabled TORCH_DEVICE_BACKEND_AUTOLOAD=0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg PYTHONPATH="$PWD:$AUDIT"
uv run --no-sync python -m pytest -p no:cacheprovider -q "$AUDIT"/test_*.py
uv run --no-sync python "$AUDIT"/choice_render.py "$AUDIT"/audit.json render
```

For a private independent reanalysis, mount the same authenticated PR44, PR50, PR53 and PR55 archives below `personal` as in the [run guide](https://github.com/engichang1467/softwhere/blob/1cab1f00cfb1ea75f88a5928be8f99aabc306014/docs/live-replay.md). Supply [the original study](https://raw.githubusercontent.com/engichang1467/softwhere/9fce1c5f4b08bfa44633807f27904667715a07b5/pr-55/study.json.gz) as `STUDY` and the fourteen job-specific W&B and XProf verification directories as `RECEIPTS`. Also set `SIGNAL` to a downloaded copy of the [earlier probe aggregate](https://raw.githubusercontent.com/engichang1467/softwhere/d1a6b2bdf6fb30dae630b47ed8a1a04e899757e3/pr-55-signal/audit.json). Reanalysis requires private image-level records. Those data, raw model scores, identifiers and optimizer states are excluded from this release.

```bash
uv run --no-sync python "$AUDIT"/choice_analyze.py "$STUDY" "$RECEIPTS" "$SIGNAL" reproduced.json
cmp "$AUDIT"/audit.json reproduced.json
```

We checked each score table against the stored natural layout and all
old counts against the previous probe release. Independent implementations
checked the eligible ranks, exclusion and both forced suffixes. The first
scratch comparison caught additional rank tables being added to the
schema. All shared values were identical. We locked the source files
and reran twice to get byte-identical JSON. The initial and final renders
also matched. No development labels or per-image choices are in this release.
