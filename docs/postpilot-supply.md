# Issues #80 and #76 | Post-pilot eligibility audit

[Scope declared before matching](https://github.com/engichang1467/softwhere/issues/73#issuecomment-8260232779) · [Machine review](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8226889234) · [Pilot-only decision](https://github.com/engichang1467/softwhere/issues/73#issuecomment-8229281196)

Run on an approved private host with the locked review dependencies, network disabled and read-only copies of the original reservation, review and retirement evidence. The command accepts no photograph bank, cannot start training and produces no membership file.

```bash
export SOFTWHERE_BACKEND=cpu PYTHONPATH="$PWD:$PWD/lookwhere"
python -m tools.audit_postpilot_supply --sources "$PINNED_SUMMARIES" \
  --reservations "$RESERVATIONS" --review "$LOCKED_REVIEW" --roster "$PILOT_ROSTER" \
  --evidence "$ARCHIVED_PILOT_PINS" --evidence-sha256 "$PREVIOUSLY_PUBLISHED_OR_LOGGED_DIGEST"
python -m pytest -q tests/test_postpilot_supply.py tests/test_donor_feasibility.py
```

## Evidence chain

Require an independent SHA-256 from the original pilot run logs for the three-file commitment. Verify the original cohort, exclusion roster and checks before reading the journal. The authenticated cohort binds the journal head, which binds the catalog through the study identity. Recorded RGB hashes check membership only. No new RGB decoding is performed. Verify the eight aggregate digests in the committed source manifest. Validate the original frozen rosters, queue order and reciprocal donor links. Open the completed machine database read-only, reconstruct the blind lock, and reproduce the decisions using stored point-to-mask membership. Reconcile the original role counts before reconstructing the deterministic pilot draw. Require the excluded groups, role, purpose and prohibition on reuse to match that draw. Inspect metadata and masks only. No protected photographs, questions, outputs or ticket identities are exported.

## Counting

Each reciprocal block contains two distinct photographs. Each photograph needs two passing expressions. A singleton has a qualifying photograph whose original partner did not qualify. Keep intact pairs, remove the variance-only singletons once, then count potential new singleton pairs by exact rounded letterbox and verify compatible patch support. Independent layout-bin floors must agree. Compute reserve roles separately before summing any sensitivity. A sensitivity does not assign a reserve or change a donor.

The arithmetic ceiling ignores geometry and rounds down independently in each role. The perfect-screen bound asks how many original links would remain even if every nonretired expression could be accepted. Every retired singleton destroys a different original link. PR #101 used 400 such endpoints, so even all 1,800 original Issue #80 links including reserves would leave only 1,400. This is a constraint imposed by the assignment structure.

The original 1,663-photo gap predated those retirements. The current shortfall of 2,063 is a lower bound under the machine screen with all reserves included. It does not account for donor compatibility or independent release. The protected 8,780 were neither re-enrolled nor counted as eligible. No previously used RefCOCO+ component becomes fresh by relabeling.

Keep both scientific gates closed. To retain the current criteria, preregister an independently authorized expansion with duplicate-component checks before assignment, reserve a distinct confirmation population, form complete reciprocal pairs and verify both expressions before scoring. Rebuild the certificate on the amended design. Do not lower a threshold or reuse a retired group to meet the target.
