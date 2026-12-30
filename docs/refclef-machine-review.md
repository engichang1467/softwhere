# RefCLEF machine review

[Issue #86 protocol](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8223492724) · [Data-use decision](https://github.com/engichang1467/softwhere/issues/73#issuecomment-8223473180)

This opt-in operator processes one sealed development catalog. It has no path to write a human vote, replace a photo, score the scientific panels or start training. Keep the human service independent. Keep source files, decisions, pins, journals and raw logs private. Never include those files in commits, CI fixtures or model training.

## Reproduction

Use the CPU environment with PIL, NumPy and the operator's pinned pycocotools 2.0.10. No TPU is required. The supplied tests use only generated data and an injected transport. Run them with the tutorial and mock tests.

```bash
python -m pytest -q tests/test_{machine_review,review_seat_isolation,refclef_review_tutorial,mock_refclef_review,textaware_queue}.py
```

1. Verify the independently pinned deployed catalog SHA-256 and the queue and masks commitments. Stage the two immutable files `panel.json.gz` and `photos.bin` and the trusted catalog digest in `expected.sha`. Only accept the original mixed 3,888 rows and 7,776 expressions. Keep the byte order, native stored pixels, RGB digests, EXIF convention and half-open reference extents intact.
2. In a 0700 operator workspace set `SRC` to that private directory and `DB` to a single new journal directory. Run `python -m tools.refclef_machine_review dry --source "$SRC" --journal "$DB"` offline. The dry action validates both possible roles' blind payloads and returns the study pin. It sends no requests.
3. Invoke the same command with `initialize` and `--study "$PIN"` exactly once. Save the head and restore-test a private key-free copy. Do not reinitialize after interruption. Every subsequent command uses the same source, journal and study arguments.
4. Live execution additionally requires a private, dedicated mode 0400 or 0600 file with just the approved project key, supplied via `--private-env "$ENV_FILE"`, plus `--accept-api-cap-usd 200 --journal-head "$LAST_VERIFIED_HEAD"`. Use only on the authorized machine. Never pass the credential itself in a command. Submit `canary` for the first eight photos, inspect technical health and cost only, then `primary` for outstanding Luna blind tasks and `blind` for the frozen Astra subset. No request goes through an SDK retry loop.
5. At a quiescent boundary save a backup and check `readback` offline without live flags. Compare the external journal head, study pin and global blind commitment. Review all expected identity and usage counts. Only then issue `verify` with the live flags and `--blind-seal "$VERIFIED_SEAL"`. The separate lock applies only to this machine review.
6. Run `report` and `readback` offline after completion. Independently reprice, recompute placement using the original masks, reconcile every stage and preserve an audited archive. Raw command output contains operator pins. Publish only reviewed aggregates.

## Review and recovery rules

Luna Decisions scores wording alone. Both models use structured Responses for Locate. The operator uses low reasoning and disables Responses storage. Luna uses Decisions for Verify, while Astra uses structured Responses for both choice stages. No model sees its peer, the other description, panel membership or recheck reason. The reference box and only the same workflow's original point or abstention are available in Verify. Native x and y are zero-based. All non-unique responses require null coordinates.

Route Luna non-unique cases, confidence below 0.80, top-two margin below 0.25 and both members of a pair of unique clicks at distance at most 3% of the diagonal. Preserve ties as unresolved. Require an in-mask unique point plus explicit acceptance, with no tie, per assigned workflow. Differing eligible pixels do not constitute disagreement. Retain both wording categories for diagnostics. Withhold disagreements. Both descriptions must qualify for a photograph to count. Machine eligibility cannot establish accuracy or release either research panel.

One writer owns the journal. A thread-safe reserve precedes every paid POST. Charge in integer USD nanodollars based on [standard short-context pricing](https://developers.openai.com/api/docs/pricing), including cache reads and writes. [Decisions](https://openai.com/index/decisions-api/) bills input. Count Responses input before dispatch and cap outputs at 2,048 tokens. Reserve conservative maxima and use full cache-write input pricing if the detailed split is incomplete. Count reasoning once. This ledger estimates API usage and does not reconcile invoices, taxes or non-API charges.

On failure keep all receipts and outstanding holds. An uncertain dispatch blocks further work. Resolve with independent provider evidence before any recovery. Never resend a pending task or fall back to a stale backup. A local hash chain detects edits but cannot authenticate a malicious rewrite or prove a restored copy is current. Compare independently stored pins at every restart. Keep the original database and its rollback journal together. A clean restart skips completed requests. A different catalog, contract, price or implementation needs a separate reviewed decision.

## Independent checks and single-writer operation

At each phase boundary verify the current journal head against the latest separately retained checkpoint. Keep one live directory. A copied journal is for read-only recovery testing. Never run a second live copy. The directory lock cannot prevent forks on another disk. Keep an independent, exclusive, create-once phase record and reconcile the latest head before a new phase. A missing latest checkpoint or unresolved pending reservation is a hold.

The offline `readback` and `report` commands also run a second implementation of routing, normalized-answer validation, original-mask placement, budget and coverage accounting. Supply `--aggregate` with a new private path to save this audit. It checks normalized answers, not raw provider text. Model aliases identify the requested series where the provider omits a revision. They do not prove an immutable snapshot.

For a failed dispatch use the read-only `tools.audit_machine_review.exposure_only` function on a consistent ledger snapshot. It reports pending counts and conservative exposure, never clears a reservation and does not authorize recovery. A missing or malformed provider response may leave no usable receipt even when the provider has charged the request. Preserve the full reservation and request independent billing reconciliation. New transport entries, including token-count retries, check the shared cancellation flag.

## Narrow exception for a lost transport response

The [prospective transport amendment](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8224683877) supersedes the original stop only for a documented missing response. It does not cover schema errors, negative decisions, ties, refusals or API policy errors. It does not license replay of any settled slot.

1. Stop dispatch and verify the quiescent full journal against the independently preserved archive. Confirm the sole pending slot, the run failure class, the lack of a recoverable answer and the external head. Preserve a full maximum hold. Never clear or edit an event.
2. Use the offline `certify` action with the pinned study, `--journal-head` from the verified snapshot, and the documented `--loss-cause`. A certificate keeps the original debit permanently in exposure. The digest and stage of the lost request are bound to its logical slot. Read back the journal, independently reprice it, and save a private checkpoint.
3. Use the live `replace` command only for this outstanding slot. Supply the new verified journal head and the same live flags. If the original request occurred after the barrier, supply the verified blind seal too. Start one distinct replacement attempt with an unchanged payload and its own maximum reservation. Stop on failure. Re-certifying the same slot or authorizing an eleventh loss is rejected.
4. Verify the replacement independently. Preserve the updated ledger, then resume untouched work in the interrupted phase. The blind seal and release criteria remain unchanged. Report unique decisions, attempts, successful replacements, measured charges and retained uncertainty separately. No missing answer counts as a decision.
