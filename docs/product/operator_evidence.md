# Evidence required for an operational release

**Review branch only.** No workflow in this change confers approval to start a service, merge, register a secret, contact an external monitor or deploy. The running service and its private writer must be reviewed together. Older deployments used different fields and different release checks.

## Which command may change what?

The default dispatch is status. Only the default branch could use the production template. The existing schedule and operator commands other than status remain dormant unless the owner explicitly enables the reviewed writer. Keep that switch off while the private staging service is being evaluated. Never provision a second staging writer from this repository. The two former public staging jobs now accept manual synthetic test runs only. They cannot create, sweep, reset or delete real staging storage.

| Request or exit | State | Signed model | Confirmation |
|---|---|---|---|
| Status | Download and inspect only | Unchanged | None |
| Pause, resume, weekly report, operator restriction, restoration or decline succeeds | Store and test a fresh restore | Unchanged until the next authorized refresh | None |
| Start, activation, rollback or approved promotion succeeds | Store and test a fresh restore | Upload to the verified private destination and check the service | No daily signal |
| Daily run succeeds | Store and test a fresh restore | Require the exact signed artifact | Only after a verified Boston publication for today |
| Daily or approval command exits with a critical incident | Preserve the incident in encrypted state | No new publication | No signal, operator review required |
| Paused daily run, missing result, crash, timeout or unrecognized code | No save | No publication | None |

A permission to save state never implies that its model reached the service. A failed upload can leave private state newer than the model currently answering. Compare both identities before a recovery action. The initial setup is separate and must follow the [new destination and recovery procedure](rotation_recovery.md). Never start over an existing, unlisted or unreadable private store.

## Publishing and verification

1. The command step does not have a storage token. It prepares signed pointers and a bounded private signing receipt. The upload step does not have the signing key. The state and model releases use separate names in the verified private destination.
2. Restore the newly stored state and compare its contents and pointers before pruning. Failure must leave earlier state intact. A lost response can mean the release now contains the new file. Inspect the latest verified record before another command.
3. A clean reader with the existing read-only service configuration verifies the signed ACTIVE pointer, download, hashes, manifest, floor and a second pointer read. It cannot succeed from a cached or fallback bundle. A healthy timer poll can reuse a recent proof for up to six hours. Explicit checks and recovery from a failure verify the archive again.
4. Read readiness on both sides of the public model metadata. Require the expected active identity and model version, consistent nonfuture Boston cutoff, plausible age, source retrieval clock, held service and pending long horizon. Stale, withheld, failed refresh, fallback and rollback states cannot certify a current model.
5. A current-day signal requires a successful daily command, successful readback, serving evidence and the same Boston day at delivery. The generic job signal confirms the dated active model. Staging additionally checks the City's catalog and its own issue routing. An alarm or signal never proves the model is calibrated.

The reader, storage and activation roles require separate review. Never give the signing step a write token, reuse the uploader as the independent verifier or put a monitor address in source. A missing binding must stop confirmation. When the City has no new file yet, continuing to serve an eligible older model and announcing a new current publication have different requirements.

## Training and promotion

The hosted form cannot turn a fresh, unrestricted file into experimental development data. It deliberately omits experimental fitting. Use the separate reviewed historical input and candidate evaluation path. A promotion requires a matching champion, candidate, independent quality review, serving budget for those exact bytes and an owner action. Keep every earlier restriction through a rollout and a rollback. A service reinstatement cannot lift an evaluation hold.

Synthetic checks are in [the job tests](../../tests/test_job_checks.py), [reader tests](../../tests/test_active_verification.py), [workflow tests](../../tests/test_workflows_and_keys.py) and [interruption tests](../../tests/test_rotation_recovery.py). The complete integration builds an invented two-system history, fits the released recipe at small size, applies the real floor, creates a signed bundle and confirms the reader and HTTP metadata together. No live fixture or stored forecast is needed for that test.
