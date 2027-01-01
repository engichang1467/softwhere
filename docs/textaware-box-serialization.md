# Can the base reader express a box?

[Issue #130](https://github.com/engichang1467/softwhere/issues/130) · [Registration](https://github.com/engichang1467/softwhere/issues/73#issuecomment-8272195402) · [Previous diagnostic](https://github.com/engichang1467/softwhere/pull/122#issuecomment-8261057423)

**Conclusion.** Explicit formatting improved parsing on a single engineering fixture.
The general coordinate grammar made almost every output parsable in the image
frame. It did not increase the number of hits. With formatting held fixed by
scoring the two reference strings directly, no pair favored both correct answers.

## Inputs and controls

Use the pinned unadapted Qwen3-4B-Instruct-2507 revision
`cdbee75f17c01a7cc42f958dc650907174af0554`. No reader adapter,
pixels or visual features entered the model. The single image marker in two
conditions is only a token. The six expressions are the two directions of
three pairs for one previously used engineering photograph. There are four
repeated conditions, not 24 independent samples. The historical PR #104
adapter could not be recovered for this comparison.

Run on the existing cloud host with a CPU build of PyTorch, BF16 inference,
greedy batch one, no text cache and no training. Set CACHE to the pinned
Hugging Face cache root and ENGINEERING to the previously audited directory.
The program checks tokenizer, model shards, prompt contract, published input
digests and pair counts. Use a fresh output path.

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=16 MKL_NUM_THREADS=16
uv run --no-sync python -m tools.box_serialization --cache "$CACHE" --engineering "$ENGINEERING" --output result.json
uv run --no-sync pytest -q tests/test_box_serialization.py
```

## Generation

| Text condition | Valid at 24 | Valid at 48 | Cut off at 24 → 48 | Valid with grammar | Grammar interventions |
|---|---:|---:|---:|---:|---:|
| Original, marker | 0/6 | 0/6 | 6 → 5 | 5/6 | 7 |
| Original, plain | 0/6 | 0/6 | 6 → 6 | 6/6 | 9 |
| Explicit format, marker | 2/6 | 2/6 | 4 → 0 | 6/6 | 4 |
| Explicit format, plain | 3/6 | 3/6 | 3 → 0 | 6/6 | 3 |

First score the 24-token prefix of free generation at 48. A second execution
generates free 24 independently and checks exact output IDs and raw logits.
All 546 shared vectors agreed. All four validity, syntax and cutoff totals at
24 agreed with the frozen PR #122 control. No box was gained, lost or changed
at 48. Every scored decoding retained all six requests per condition, counting
invalid results as misses. All settings yielded one hit at IoU ≥ 0.5 in the
explicit plain condition and none elsewhere. No unexpected control tokens
were hidden by special-token removal.

The grammar permits ordered integer rectangles in the full 000–999 grid,
including leading zeros and one-unit extents. It knows no target or support
mask. It forces termination after 17 box tokens. For 23 of 432 generated
positions including termination, the grammar changed the greedy decision at
that constrained prefix. All 24 strings had the requested syntax. One lay
outside the image after undoing letterboxing. A syntactic guarantee cannot
establish localization.

## Matched and foil string scoring

At each unpadded prefix, sum the shifted natural log probabilities of just
the 17 canonical answer tokens including punctuation and excluding EOS.
Repeat scoring with reversed candidate order and require exact equality.
Each directional margin is the reference score minus the competing score.
Each answer has four coordinates comprising 12 digits, plus five punctuation
tokens. Reverse scoring checks execution repeatability only. The model
never sees a list, so first-index preference cannot show presentation bias.
The average across the two directions of a pair cancels an additive candidate
preference shared by both questions. It can remain positive with one incorrect
direction, so we also require both preferences to be correct. No candidate
list is shown to the model.

| Text condition | Correct directions | Mean margin (nats) | First candidate preferred | Changed preference across questions | Both directions correct |
|---|---:|---:|---:|---:|---:|
| Original, marker | 3/6 | −0.608 | 6/6 | 0/3 | 0/3 |
| Original, plain | 3/6 | −0.491 | 6/6 | 0/3 | 0/3 |
| Explicit format, marker | 2/6 | −1.662 | 3/6 | 1/3 | 0/3 |
| Explicit format, plain | 1/6 | −1.711 | 4/6 | 2/3 | 0/3 |

There were no ties. Nine pairs of preferences were constant and three were
reversed relative to the targets. The first candidate is an index in the
original manifest, never a displayed position. Position, semantics and
coordinate priors are confounded. Wording and length changed together.
These descriptive counts cannot identify an effect of vision, a general
language-model bias, or the cause of the historical trained reader's failure.

Keep the scalar 24-token evaluator unchanged. Recovery or a separately
approved replication, fixed-site visual interventions, repeatable trained
readers and independent data are required before making a grounding claim.
No scientific panel, W&B training run or XProf trace was created.
