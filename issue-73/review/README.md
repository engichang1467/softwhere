# Blinded mask alignment for the reserved photographs

[Source and reservations](../panels/README.md) · [Aggregate receipt](lookup.json) · [Main research decision](https://github.com/engichang1467/softwhere/issues/73#issuecomment-8112777230)

**Every one of 7,776 review targets joined to one canonical training annotation.** A fresh decode of each binary mask reproduced the original half-open XYXY rectangle. The 3,888 two-target tickets mix both panels and both sets of alternates. This check establishes geometric alignment. It cannot tell us whether a description is unambiguous to a human.

## Reproduce the mask lookup

Use the [training-only projection](../unc-audit/README.md) and the original [reservation recipe](../panels/README.md). Work in the locked CPU environment of the private cloud repository. Set `REPORT` to the absolute path of the complete `issue-73` directory and `DATA` to the private work directory. Keep the command outputs private except for `lookup.json`.

```bash
umask 077
export PYTHONPATH="$REPORT/review:$REPORT/panels:$REPORT:$PWD:$PWD/lookwhere"
uv run --no-sync --with pycocotools==2.0.10 python -m pytest -q \
  --rootdir="$REPORT" --confcutdir="$REPORT" -o pythonpath= \
  -p no:cacheprovider "$REPORT/review/test_review_masks.py"
ARGS=(--queue "$DATA/reservation-v1/blind-review.jsonl"
      --canonical "$DATA/archive/unc-training.jsonl"
      --output "$DATA/masks-v1")
for mode in create verify; do
  flags=()
  if [ "$mode" = verify ]; then flags=(--verify); fi
  uv run --no-project --isolated --python 3.12 --with pycocotools==2.0.10 --with numpy==2.5.5 \
    python "$REPORT/review/review_masks.py" "${ARGS[@]}" "${flags[@]}"
done
cmp "$DATA/masks-v1/lookup.json" "$REPORT/review/lookup.json"
```

For an offline restore, the original reservation archive contains the private projection under `independent/identity/exclusive/` and the review queue under `independent/panels/reservation-v1/`. These replace the corresponding input paths above. Recreate the review masks by running this code after verifying the archive. The separate JPEG collection can be rebuilt using the range reader and the stored assignment. No mixed-release payload is needed for the mask check.

A join requires the same photograph, exact original-pixel box, same stored orientation and exact processed expression after stripping outer whitespace. A repeated description within one target counts once. Fail on any missing or multiply matching target, wrong split, overlapping boxes, frame discrepancy, changed queue, transposed RLE, or mismatch between the mask foreground and the rectangle. The resulting private file contains only the ticket and two RLE masks in the original ticket order. No donor assignments, role markers, predictions, seeds or study tags appear.

The lookup reproduced twice. The private mask file has SHA-256 `332738d9bbb8f1f5bf9b07e9a4f56424d659c2c7469e3f0724cc8b2d8f2c8e9c`. The public receipt has SHA-256 `5b5973f8b5dc69a2179dea0882fc906c246a3fb0c25473f7c62d508eb87ee93c`. Eleven artificial-input tests passed. The pinned mask library emitted a NumPy copy-keyword deprecation warning. Both full runs returned the same foreground checks.

## Suggested review procedure

1. Give reviewers access only to the private, mixed ticket stream, matching mask records and corresponding JPEGs. Hide study and alternate assignments, model outputs, donors, full manifests and all grouping keys. Lock ticket order. Review language separately from target size.
2. Resolve each photo by the queue's relative name and verify its SHA-256. Display the stored RGB pixels without EXIF transpose. Verify width and height. Match mask records by ticket and target ordinal. Do not infer coordinate order from RLE dimensions. Masks are height by width. Boxes are horizontal then vertical, with right and bottom excluded.
3. First record whether each description identifies a unique object on its own and whether it relies on a fine attribute, coarse location, both or neither. Only then reveal its reference box and mask and record agreement. Flag unclear descriptions, multiple plausible referents, and coordinate or mask errors separately. Adjudicate disagreements before any model evaluation.
4. Maintain a private decision log keyed by ticket, including reviewer, target, disposition, reason and reconciliation. Report aggregate counts. Stop on an unresolved case. Any roster change requires a versioned, blinded amendment with a new digest before scoring. The review tool has no path to approve an experiment, release the roster or initiate fitting.
