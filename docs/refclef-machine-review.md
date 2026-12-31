# RefCLEF machine review

This development audit asks how often a fixed model-based review procedure qualifies both descriptions of the same photograph. It does not measure human agreement, human accuracy or the performance of a trained reader.

[Study registration](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8223492724) · [Research tracker](https://github.com/engichang1467/softwhere/issues/73) · [Results and limitations](https://github.com/engichang1467/softwhere/issues/86)

## What was measured

The mixed set has 3,888 photographs and 7,776 expressions. A wording classification and a point on the unmarked image precede the marked judgment. The registered uncertainty rule selects a subset for an independent second model pass. Both models must qualify a rechecked expression. Both expressions must qualify the photo. A marked acceptance cannot rescue a missed point or an abstention. A refusal contributes to withholding and remains distinct from a model verdict.

Agreement on a selectively rechecked subset is descriptive. Ground truth for semantic uniqueness would require independent judgments. Machine outcomes have no effect on the human record or scientific eligibility. No training or scientific scoring is part of the procedure.

## Checking the implementation

The offline tests use generated examples. They cover isolated inputs, ordering, nonrectangular geometry, independent accounting, uncertainty, irreversible withholding and interrupted work.

```bash
python -m pytest -q tests/test_machine_review.py tests/test_review_transport_loss.py tests/test_review_seat_isolation.py
```

Only aggregate results and plots are appropriate for the research discussion. Private examples, responses, credentials and operational procedures are excluded from this document.

## Recovery boundary

The launcher now records the specific interrupted reservation and quiescent journal head after the workers finish. Keep this evidence private and retain the original digest independently. Certification requires that digest and the exact incident record. A generic refusal message or a manual choice of error category cannot authorize a replacement. Missing evidence, multiple pending assignments and failed replacements leave the original reservation on hold. An explicit Verify refusal stays terminal.

The completed study's existing certificates remain readable under their original rules. The new binding is prospective. It cannot authenticate old incidents retroactively. The six modules identifying the archived study are unchanged.
