# Independent supply for the four-patch experiment

[Issue #129](https://github.com/engichang1467/softwhere/issues/129) · [Registration](https://github.com/engichang1467/softwhere/issues/73#issuecomment-8272195402) · [RefCLEF shortfall](https://github.com/engichang1467/softwhere/pull/124#issuecomment-8261055936)

**Verdict. Keep both scientific panels closed.** Flickr30k Entities has enough
annotation geometry to investigate further. Zero blocks have cleared enrollment.
No pilot has been drawn, no photograph opened and no labels purchased. RefCLEF
alone has 1,393 machine-screened photos left for 3,456 places. Keep the sources
separate. A donor block contains two different photos with identical letterbox
layout. Issue #80 needs 1,600 blocks. Issue #76 needs a separate 128.

## Reproduction

Run from the repository root in a network-isolated CPU environment with the
locked CPU and TextAware extras. METADATA contains the five pinned upstream files
and the previously archived Visual Genome image metadata. HISTORY contains only
the two pinned COCO metadata archives, coco.json and unlabeled.json. The
archive readers validate SHA-256 values declared in tools/grounding_source_screen.py
and tools/supply_provenance.py. Do not supply private review logs or photographs.

```bash
uv run --no-sync python -m tools.flickr_supply --metadata "$METADATA" --history "$HISTORY"
uv run --no-sync pytest -q tests/test_flickr_supply.py
```

The [upstream release](https://github.com/BryanPlummer/flickr30k_entities/tree/68b3d6f12d1d710f96233f6bd2b6de799d6f4e5b)
provides the annotations and instructions. Cite both Flickr30k and Flickr30k
Entities. See the [image access terms](https://shannon.cs.illinois.edu/DenotationGraph/data/).
A link to metadata gives no additional rights to process or publish pictures.

## Evidence from training metadata

Start with 29,783 training identifiers. Use validation and test ID lists only
to check split disjointness. Exclude 21 unrelated captions at the photograph
level. Of 29,762 remaining photographs, 25,605 have disjoint geometry.
Require unambiguous normalized wording within the photo, one valid rectangle
with one owner, no scene or no-box flag, a disjoint target pair, and at least
84 fully unpadded sites. Recompute matched capacity within each layout group
after **every** exclusion, dropping its odd remainder.

| Nested condition | Photos | Layouts | Odd | Blocks | Stop at most | Pass at least |
|---|---:|---:|---:|---:|---:|---:|
| Historical screen | 16,682 | 561 | 310 | 8,186 | 33 | 54 |
| Remove indexed overlaps | 16,492 | 559 | 304 | 8,094 | 33 | 55 |
| Two lexical words per phrase | 9,907 | 510 | 285 | 4,811 | 63 | 88 |
| Also four overlapping sites per target | 9,899 | 510 | 285 | 4,807 | 63 | 88 |
| Also 72 overlapping sites per target | 4,102 | 401 | 244 | 1,929 | 198 | Impossible |

The last three rows are sensitivity analyses. In particular, the final two
site thresholds implement the registered site sensitivity. The specific cuts
use the four additions and the 68 + 4 budget. They were specified after the
initial metadata count and before counting those strata. Punctuation, digits
and a fixed list of common determiners do not count as lexical words. Possessive fragments can count separately. This
heuristic cannot establish correct semantics, a unique referent, accurate
masks or a usable phrase outside its original caption. The site rule counts
positive-area intersections with the box, including fractional patch overlap.
Four sites can already lie in the common 68. Having 72 guarantees four left
under any 68-site core and preferentially selects large boxes.

The 190 unique original-ID exclusions include 100 matches to COCO training,
89 to COCO unlabeled and 94 to the Visual Genome index. The sets overlap.
The output distinguishes missing, unresolved, valid, unique and repeated IDs.
Both COCO tables resolve all 118,287 and 123,403 rows respectively, without repeats.
Of 108,077 Visual Genome rows, 5,000 lack an ID. The 103,077 resolved rows
contain 102,501 unique IDs and 576 repeats. A resolved original ID cannot
rule out a derivative or another photo of the same scene.
These matches reflect possible prior exposure. The earlier Open Images
exclusion file intentionally indexed all Flickr30k IDs. Reusing it verbatim
would exclude the candidate dataset from itself. Preserve earlier retirements.
Check actual exposure, missing source IDs, derivatives, repeated scenes, and
connected duplicate groups across development, training, confirmation and
transfer before freezing any eligible population.

## Conditional audit design

1. Obtain source-specific access, automation, retention and withdrawal decisions.
   Define a single primary population, phrase rule, donor assignment and
   duplicate policy before sampling. Fix a canonical roster and hash. Never
   switch rows to improve the outcome. Remove protected roles and recalculate.
2. Form fixed reciprocal pairs within layouts without looking at model outcomes.
   Freeze a separate random seed and draw 200 whole blocks uniformly without
   replacement. Permanently retire all 400 photos. Do not rematch after seeing
   outcomes. The tool in this PR performs no draw.
3. Before unblinding, fix independent, outcome-blind rules for phrase usability,
   region evidence, rights and both directions of the donor. Treat incomplete
   checks as operational failures for the pass decision. They remain unresolved
   for underlying eligibility. Require even the optimistic count, with all
   unresolved records treated as successes, to meet the stopping rule before
   declaring a shortfall. A block succeeds only if both photos and both directions
   qualify. Do not use the evaluated reader as judge.
4. Let N be the frozen block count and x the number of successes. For a
   residual demand D = 1,728, invert the hypergeometric distribution on 200 draws.
   Pass the supply screen when the probability of at least x under x + D − 1
   total successes is at most 0.05. For stopping only, let y count observed
   successes plus unresolved blocks. Stop when the probability of at most y
   under y + D total successes is at most 0.05. Otherwise report inconclusive.
   These are separate one-sided tests. Recompute cutoffs whenever N changes.
5. For N = 8,094 the inconclusive band is 34–54. At N = 1,929 even a perfect
   sample has a one-sided residual lower bound of just 1,702. The 72-site
   stress case would need another design or more supply. No row confers
   qualification, effect power, or permission to score.

No new processing authority, reader fits, scientific panel access, W&B runs,
XProf traces or changes to runtime defaults are part of this check.
