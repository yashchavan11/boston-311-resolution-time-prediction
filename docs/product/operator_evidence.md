# Evidence required for an operational release

**Non-release candidate.** The former staging API is suspended and the refresh workflow is disabled. The private collector has a separate schedule. This describes verification logic only. It grants no authority to activate, merge, alter access, send a signal, run a drill, spend money or deploy.

## Which command may change what?

The default dispatch is status. Only the default branch could use the production template. The existing schedule and operator commands other than status remain dormant unless the owner explicitly enables the reviewed writer. Keep that switch off while the private staging service is being evaluated. Never provision a second staging writer from this repository. The two former public staging jobs now accept manual synthetic test runs only. They cannot create, sweep, reset or delete real staging storage.

| Request or exit | State | Signed model | Confirmation |
|---|---|---|---|
| Status | Download and inspect only | Unchanged | None |
| Pause, resume, weekly report, operator restriction, restoration or decline succeeds | Store and test a fresh restore | Unchanged until the next authorized refresh | None |
| Authorized start, activation or policy-compatible rollback succeeds | Store and test a fresh restore | Upload to the verified private destination and check the service | No daily signal |
| Daily run succeeds | Store and test a fresh restore | Require the exact signed artifact | Only after a verified Boston publication for today |
| Daily command exits with a critical incident | Preserve the incident in encrypted state | No new publication | No signal, operator review required |
| Paused daily run, missing result, crash, timeout or unrecognized code | No save | No publication | None |

A permission to save state never implies that its model reached the service. A failed upload can leave private state newer than the model currently answering. Compare both identities before a recovery action. The initial setup is separate and must follow the [new destination and recovery procedure](rotation_recovery.md). Never start over an existing, unlisted or unreadable private store.

## Publishing and verification

1. The command step does not have a storage token. It prepares signed pointers and a bounded private signing receipt. The upload step does not have the signing key. The state and model releases use separate names in the verified private destination.
2. Restore the newly stored state and compare its contents and pointers before pruning. Failure must leave earlier state intact. A lost response can mean the release now contains the new file. Inspect the latest verified record before another command.
3. A clean reader with the existing read-only service configuration verifies the signed ACTIVE pointer, download, hashes, manifest, floor and a second pointer read. It cannot succeed from a cached or fallback bundle. A healthy timer poll can reuse a recent proof for up to six hours. Explicit checks and recovery from a failure verify the archive again.
4. Read readiness before and after model metadata. Require the exact signed manifest hash, serving source digest, ordinary records, matching filing interface, model version, nonfuture Boston cutoff, source retrieval clock, plausible age, held service and pending long horizon. Stale, withheld, failed refresh, fallback and rollback states cannot certify a current model. Independently verify the deployed revision and separately hosted site. A source checksum alone cannot attest either.
5. A current-day signal requires a successful daily command, successful readback, serving evidence and the same Boston day at delivery. The generic job signal confirms the dated active model. Staging additionally checks the City's catalog and its own issue routing. An alarm or signal never proves the model is calibrated.

The reader, storage and activation roles require separate review. Never give the signing step a write token, reuse the uploader as the independent verifier or put a monitor address in source. A missing binding must stop confirmation. When the City has no new file yet, continuing to serve an eligible older model and announcing a new current publication have different requirements.

## Training and promotion

[Training safety](training_safety.md) takes precedence. Neither hours on a machine, a file date, a trigger name nor a budget file proves that a snapshot and the full operational history are authorized for development. The ordinary training and approval commands refuse access. The [review criteria](candidate_review.md) describe what a future authorized comparison would need. The current implementation exercises fitting, gates and recovery only with bound, invented fixtures.

Synthetic checks are in [the job tests](../../tests/test_job_checks.py), [reader tests](../../tests/test_active_verification.py), [workflow tests](../../tests/test_workflows_and_keys.py) and [interruption tests](../../tests/test_rotation_recovery.py). The complete integration builds an invented two-system history, fits the released recipe at small size, applies the real floor, creates a signed bundle and confirms the reader and HTTP metadata together. No live fixture or stored forecast is needed for that test.
