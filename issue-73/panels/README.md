# RefCLEF UNC training reservations for #80 and #76

**Technical reservations verified. Neither panel is approved for scoring. Training remains paused.** This report describes the candidate population, assignment and controls. It contains no reader outputs, model-based exclusions or private examples.

[Research decision](https://github.com/engichang1467/softwhere/issues/73) · [Registration](https://github.com/engichang1467/softwhere/issues/73#issuecomment-8112324470) · [Publisher comparison](../unc-audit/README.md) · [Photo screening](screen.json) · [Allocation](aggregate.json) · [Donors and geometry](geometry.json)

## What changed after the initial count

[RefCOCO+ had no unexposed photos](https://github.com/engichang1467/softwhere/issues/73#issuecomment-8111695046). This activated the predetermined RefCLEF fallback. The earlier 14,009-photo estimate described a geometric ceiling on a training export before exclusivity, deduplication and language checks. Here the source of truth is UNC `refs(unc).p` with the linked instance annotations. The comparison includes all 87,860 target records and their 108,652 occurrences of processed descriptions. It preserves repeated occurrences. The unprocessed transcriptions are a different field.

| Sequential check | Remaining | Unit |
|---|---:|---|
| Training tag, exactly matched across sources | 17,978 | Photo IDs |
| Quarantine 1,195 IDs also carrying another split tag | 16,783 | Training-only photos |
| Collapse 357 aliases in connected groups | 16,426 | Representatives |
| Remove 55 groups connected to possible directory collisions | 16,371 | Representatives |
| Remove 3,703 representatives without a pair passing all technical screens | **12,668** | One photograph per group |

The exclusive projection contains 80,000 targets and 97,639 expression occurrences. During initial staging, 963 temporary JPEGs for shared training keys had already arrived when we discovered the cross-split assignments. Retrieval was halted. These copies were isolated, removed and verified absent. No shared key contributes to these rosters or model scoring. Reproduction starts with the stricter projection. No official evaluation targets were scored.

The [publisher archive index](https://web.archive.org/web/20220413012842id_/http://bvisionweb1.cs.unc.edu/licheng/referit/data/images/saiapr_tc-12.zip) and two independently hosted image indexes yielded the same SHA-256 `9c7b8c3a1be40d0b47e898192743f535e1bc4c58f2bfd9e9f42052a5c7a9e1a1`. We checked paths, original lengths, CRCs, JPEG dimensions and byte hashes. Only the training-only allowlist enters the released range reader. A match to the length and CRC32 of any other nonempty, non-roster directory entry led to quarantine. This conservative metadata screen flagged 66 IDs, touching 55 connected groups and 70 training photographs. Three affected groups would be missed if only representatives were checked. The metadata test can produce false positives and does not detect all similar images.

The joint graph compared the 16,783 photos with all 16,993 prior UNC exposures across fit, engineering and development. Exact bytes, decoded RGB with dimensions and two predeclared visual similarity tests formed undirected edges. The near-duplicate rules are perceptual hash Hamming distance at most 6 with RGB mean absolute error at most 16, or difference hash Hamming distance at most 3 with grayscale error at most 3. Entire connected groups stay together. No candidate group matched prior exposure under these tests. They cannot prove there are no visual near-duplicates of sealed or unexamined data.

## Locked allocation

| Reservation | Photos | Target directions | Reciprocal pairs | Below 9,216 px² | Same letterbox pairs |
|---|---:|---:|---:|---:|---:|
| #80 primary | 3,200 | 6,400 | 1,600 | 1,421 | 1,598 |
| #76 primary | 256 | 512 | 128 | 123 | 126 |
| #80 alternates | 400 | 800 | 200 | 190 | 199 |
| #76 alternates | 32 | 64 | 16 | 23 | 15 |

**8,780 representatives remain unallocated.** They cannot be counted as approved confirmation cases or reused for both tuning and confirmation. No RefCOCOg examples were opened. Reserve confirmation first when a future protocol specifies its sample size.

Reserve one same-photo pair of expressions addressing two disjoint targets under the technical screen. Validate original unrotated, half-open XYXY coordinates against mask bounds and the 518-pixel letterbox. The archive and the export share 636 discrepancies between supplied boxes and mask bounds. Affected target boxes cannot enter these reservations. The eligibility rules retain small targets. The salt `softwhere/refclef/73/v1/42` and separated SHA-256 domains determine target order, expressions, assignment and donor ties. Adjacent photos in aspect-ratio order are reciprocal donors within their own roster. B42 and B43 share each roster. No model output informs this order.

The private allocations and blind review tickets reproduced byte for byte in a separate implementation. The original #80 donor array remains unchanged. The #76 manifest originally specified membership only. The [separate donor file commitments](geometry.json) add the #76 mismatched-image control without changing any membership or crossing panels. In the original allocation receipt, `donor_groups=0` on #76 refers to the absence of inline donors. The sidecars now supply 128 primary groups and 16 alternate groups.

| Ordered private artifact | SHA-256 |
|---|---|
| #80 primary | `f5e3212b1133a909adc14128c225750d7b08374a06685b97d01bc3bf84adadda` |
| #76 primary | `f0d0e50ea97eb495b0d59631d54b54e75593cb12cd87453d2fb9d6973ac3f16e` |
| Mixed review queue | `82cedcc5471bcf4bde4db39d63165b7f69b44f0433b4bbf0a50b4bd7bcfc9035` |
| Public allocation receipt | `b72d1e8632b2b0f22f53cbaa0e4182ed09d7f3df017dfedddeae3a1a5475a293` |
| Public geometry receipt | `35b3a1d71f1963ac2bec1560bd26521ffd5d726838678ab322e87198bb1045f7` |

## Before scoring

1. **Independent review.** Blind reviewers to model outcomes, study assignment, donor identity and reserve status. Review both descriptions in each of the 3,888 private tickets. Confirm that the original pixel orientation, boxes, masks and expressions identify distinct, unambiguous objects. Record each exclusion and review agreement. Separately label fine-attribute and coarse-location language from text alone. Keep this separate from box size. A mechanical text flag cannot serve as a human judgment. No human approval has been issued.
2. **Orientation and small targets.** Three #80 photos carry axis-swapping EXIF. Display the stored pixels without automatic orientation changes, exactly as the evaluator does. Check alignment explicitly before release. Three #80 directions have fewer than four overlapping valid sites before core removal and one lacks a valid patch center. Retain shortfalls and saturation in the denominator. All primary targets overlap at least one valid patch. This is a geometry check only.
3. **Paired sensitivity.** Preserve the complete primary rosters. Two reciprocal pairs per primary have unequal letterbox support. In each study three directed targets lose some eligible sites under donor substitution, none lose all. Report an additional equal-letterbox donor analysis on 1,598 and 126 intact blocks, respectively. Never repair a layout after seeing outcomes. Withhold an unqualified content interpretation if the conclusion depends on padding. Recipient-only contrasts continue to use all photos. For the #76 decision use all 256 photos for the shared oracle, regardless of the donor sensitivity.
4. **Changes before sealing.** If a blind review fails, stop and publish a versioned amendment before any scoring. Preserve these hashes and record old-to-new membership, rationale, renewed pairing and donor hashes privately. Never substitute after a failed prediction. Recheck the independent roster and expose only aggregate evidence.
5. **Sequential gates.** Use the [#80 rules](https://github.com/engichang1467/softwhere/issues/80#issuecomment-8111386923) for both readers. Bootstrap whole reciprocal groups for image controls and whole photographs for recipient-only quantities, 20,000 draws at seed 42. Require positive one-sided 95% lower bounds on each primary effect in each reader. #76 additionally requires completed #74 and #75 handoffs and a [positive shared-oracle lower bound](https://github.com/engichang1467/softwhere/issues/76#issuecomment-8111382248) in each reader. Four-patch-only replay is diagnostic before fitting and mandatory for attributing gains to added detail. A technical reservation supplies no passing result for either gate.

## Reproduction on a private cloud host

Use Python 3.12 with the locked CPU and TextAware extras at [the #83 evaluator revision](https://github.com/engichang1467/softwhere/tree/d8c8115c367b97a0549062e2a4bf72fb70a3fec5). Use the entire `issue-73` evidence directory as `REPORT`. `DATA` and `UNC` are absolute, private, non-symlinked directories. `UNC` contains the historical fit, engineering and development manifests, audit and their photos. First reproduce the [exclusive UNC training projection](../unc-audit/README.md) and verify the two releases. The code below uses its `archive` output. Work from the evaluator checkout with a new output location and the pinned u-LLaVA training export. The geometry check imports the evaluator without calling a model.

```bash
set -eu
umask 077
P="$REPORT/panels"
C="$DATA/archive/unc-training.jsonl"
export PYTHONPATH="$P:$REPORT/unc-audit:$REPORT:$PWD:$PWD/lookwhere"
uv sync --frozen --extra cpu --extra textaware
uv run --no-sync python -m pytest --rootdir="$REPORT" --confcutdir="$REPORT" \
  -o pythonpath= -p no:cacheprovider -q "$P" "$REPORT/unc-audit"

uv run --no-sync python "$P/index_train_photos.py" "$C" "$DATA/directory.zip"
uv run --no-sync python "$P/stage_training.py" --canonical "$C" --index "$DATA/directory.zip" \
  --output "$DATA/approved-photos"
uv run --no-sync python "$P/check_directory_overlap.py" "$C" "$DATA/directory.zip" \
  "$DATA/cross-exclusion.json"
IDS="$DATA/approved-photos/assignment.json"
IMAGES="$DATA/approved-photos/jpeg"
IDPIN=4bd91237c52c776efc86cf73bdf071d142867529a10b26585b83c474def9f4e8
SCREEN=26bad560f5fb129e2d8b17fe1876674676e39a26b0f01a7116f5df4e767cd848
CROSS=778a6251435b490c4b89486a853a769015334b362c3732defeb9ac1aad8b2deb
BASE=(--train "$DATA/refclef_train.json" --ids "$IDS" --ids-sha256 "$IDPIN"
      --images "$IMAGES" --unc-root "$UNC" --output "$DATA/exclusions")
uv run --no-sync python "$REPORT/tools/refclef_exclusion.py" "${BASE[@]}"
uv run --no-sync python "$REPORT/tools/refclef_exclusion.py" "${BASE[@]}" \
  --verify-sha256 "$SCREEN"
cmp "$DATA/exclusions/summary.json" "$P/screen.json"

ALLOC=(--canonical "$C" --ids "$IDS" --ids-sha256 "$IDPIN" --screen "$DATA/exclusions"
       --screen-sha256 "$SCREEN" --directory-exclusions "$DATA/cross-exclusion.json"
       --directory-sha256 "$CROSS" --output "$DATA/reservation-v1")
GEO=(--reservations "$DATA/reservation-v1" --images "$IMAGES" --output "$DATA/donors-v1")
for pass in create verify; do
  extra=()
  if [ "$pass" = verify ]; then extra=(--verify); fi
  uv run --no-project --isolated --python 3.12 --with pycocotools==2.0.10 --with numpy==2.5.5 \
    python "$P/reserve.py" "${ALLOC[@]}" "${extra[@]}"
  uv run --no-sync python "$P/donor_geometry.py" "${GEO[@]}" "${extra[@]}"
done
cmp "$DATA/reservation-v1/aggregate.json" "$P/aggregate.json"
cmp "$DATA/donors-v1/geometry.json" "$P/geometry.json"
```

The packaged suite passed 72 synthetic tests, including the nine membership tests. The directory test covers non-JPEG aliases as well as corrupted or missing members. The original JPEG-only and strengthened all-entry screens yielded the same exclusion hash. The geometry verification used the exact #83 evaluator source. A second private verifier passed another 32 synthetic checks and reproduced the seven original reservation files independently. It reconstructed connectivity from the pinned signature and link records. The duplicate screen itself was also rerun from pixels.

The archive contains no results about grounding or performance. `full_training_pool=false` in the screen receipt reflects the original 17,978-photo denominator. All 16,783 exclusive training JPEGs were checked. The public receipt files are aggregates. Keep panel rows, review text, images, source records, membership lists and per-photo hashes in restricted storage.
