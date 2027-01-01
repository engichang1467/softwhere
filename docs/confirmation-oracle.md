# Issue #79 | Exact synthetic oracle

This checks arithmetic on invented tables only. It is independent of the real confirmation decision. No development or protected inputs are accepted. The defaults remain 10,000 common whole-photo bootstrap draws, with B42 primary and B43 separate.

Use four artificial photos with 1, 3, 2 and 4 expression pairs. Enumerate all 256 ordered bootstrap samples per reader and check the counts of all 35 possible multiplicity vectors. Use exact fractions for photo contrasts, fifth percentiles, centered upper tails with plus-one correction, and the eight Holm comparisons. Inject those enumerated draws into the reducer in the test only. Test a loss and a repair that cancel.

Two additional 100-photo controls each pass the six primary contrasts and fail exactly one of the two mandatory R4 contrasts. Keep the image-only arms invariant to swapping the selected sites. This repairs a bookkeeping inconsistency in the earlier synthetic controls without changing their matched accuracies.

```bash
python -m tools.confirmation_oracle --synthetic
python -m tools.synthetic_confirmation --synthetic
python -m pytest -q tests/test_confirmation_oracle.py tests/test_synthetic_confirmation.py
```

The oracle is an implementation test. The centered tail arithmetic is reproduced as specified. No inference about coverage, real power, sample size, or activation of the protected panel follows.
