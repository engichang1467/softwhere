# Offline RefCLEF review

Human annotation only. The program cannot run a model, access a study assignment, release a panel, or launch training. It accepts only the mixed queue and matching mask file pinned by the public [8d4cbb18 lookup](https://github.com/engichang1467/softwhere/tree/8d4cbb1848cfab8e160608cf5cc0123fd4504cfd/issue-73/review). The custodian supplies the approved private JPEG directory. Never mount extra directories in a reviewer interface.

## Operator setup

Use Python 3.12 in an offline CPU environment with NumPy 2.5.5, Pillow 13.0.0 and pycocotools 2.0.10. The decoder version is mandatory. Use an existing CPU environment with NumPy, Pillow and pytest, and an offline uv cache containing pycocotools. Set UV_CACHE_DIR and UV_PROJECT_ENVIRONMENT to those approved locations. Do not proceed if the native mask test skips. Keep the browser, shell and files private. No browser synchronization, third-party extensions, translation services, proxying to external sites or recording. Use a different private browser profile and a separately controlled, owner-only workspace for each reviewer. Keep reviewer identities, local access codes and backend filesystem access with the custodian.

Run the fixture tests in the code directory. They create artificial images and SQLite files in disposable directories, with no listener. When installed, the pinned native decoder processes the synthetic queue, including the check command and mask overlay. Without it the UI tests use a fixture substitute, the native test skips and the application refuses to start.

```bash
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export SOFTWHERE_BACKEND=cpu TORCH_DEVICE_BACKEND_AUTOLOAD=0
export PYTHONDONTWRITEBYTECODE=1 UV_OFFLINE=1 TMPDIR="$PWD"
uv run --offline --no-sync --no-env-file --with 'pycocotools==2.0.10' python -B -m pytest -q -rs -p no:cacheprovider test_review.py --tb=short
```

Only after private input review is authorized, set QUEUE and MASKS to the approved mixed JSONL files and JPEG to their image directory. Keep the original filenames and original byte content. The check reads only paths in the pinned queue. It examines 3,888 photos and 7,776 target masks, checks the original orientation and matches the foreground bounds against half-open XYXY rectangles. It writes no report files.

```bash
review=(uv run --offline --no-sync --no-env-file --with 'pycocotools==2.0.10' python -B review.py --queue "$QUEUE" --masks "$MASKS")
"${review[@]}" --check --images "$JPEG"
```

Start one seat from a private interactive terminal. Only a local browser on the same host or an approved private loopback tunnel on the identical port can connect. Never bind a public address. The access code is ephemeral and printed only to the interactive terminal. Deliver it directly to the assigned reviewer. End the session with Ctrl+C, close the private browser, and record the aggregate count and terminal digest in the secure review ledger.

```bash
"${review[@]}" --serve --images "$JPEG" --reviewer A --state "$STATE_A" --port 8740
"${review[@]}" --serve --images "$JPEG" --reviewer A --state "$STATE_A" --port 8740 --resume
"${review[@]}" --serve --images "$JPEG" --reviewer B --state "$STATE_B" --port 8741
```

The first and second commands illustrate separate sessions. Use an absent state directory for first use, an existing matching directory and --resume for subsequent sessions. Never share a seat, browser profile, state folder or activity log between reviewers. A local process with filesystem rights could inspect the queue and journal, so do not give reviewers shell, source-directory or administrative access. Separate human reviewers and access isolation are operational requirements. The app cannot establish that two seats correspond to different people.

## Independent decisions

Each person makes 23,328 locked decisions in six sweeps of the sealed ticket order. Each stage covers the first target of every photograph, then the second. The other expression is never on the same page. The browser receives a temporary opaque ticket label and only the material for the current decision. It never receives filenames, original IDs, queue or mask records, role, donor, peer answers, evaluation outputs or scores.

1. Read the expression in isolation. Label fine attributes and coarse location as neither, fine only, location only or both. Do not infer these labels from image size.
2. Review the unannotated original photograph. Click inside the uniquely identified object, or choose multiple plausible objects, unidentifiable, or invalid. This decision has to be saved for both targets of all tickets before any annotation is shown.
3. Inspect the reference and the original click. Teal shows mask foreground and yellow shows the box. Check that they match the expression in the stored orientation. Choose accept, multiple, unidentifiable, invalid or mismatch. An earlier nonunique choice cannot be silently upgraded to accept. Select a reason code where helpful. Escalate mistakes for independent adjudication.

Keys 1–5 select the displayed options. Z changes zoom and V toggles the reference during alignment. Enter saves. Each save is a separate SQLite transaction. There is no back-edit route. Reload after interruption or a stale-tab warning. Resume checks an ordered hash chain and the code, input and reviewer bindings. Keep the exact same source bytes. Retain separate external digest records and private backups, since an internal chain alone cannot prove that the tail was never removed.

## Custodian-only reconciliation

Stop both servers before comparing. The command opens the two completed journals read-only. It outputs aggregate counts only.

```bash
"${review[@]}" --agreement "$STATE_A" "$STATE_B"
```

Counts include label disagreements by stage, final dispositions by anonymous seat, and accepted points outside their reference mask (counted per reviewer and target). The review count is the union of affected tickets, including every nonacceptance, even when both people agreed. A click disagreement can reflect annotation imprecision. Refer flagged cases to a separate blinded adjudication process. Retain the original journals unchanged. No comparison changes membership, issues an eligibility receipt, clears scoring or authorizes a fit.
