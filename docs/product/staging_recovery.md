# Recovery review for a suspended or stale private staging API

**Offline design only.** [The predicates](../../b311/ops/staging_recovery.py) have no access to a host, credentials, storage or the clock. No workflow calls them. They grant no permission to deploy, upload, enable a workflow, close an incident or contact a monitor. The scheduled writer and the ordinary exit-code rules are unchanged.

## Why a separate review is necessary

The daily job checks the old host before uploading its new bundle. A deliberately suspended host raises `service_unreachable`. A working but overdue host raises `service_behind` above 36 hours. A critical incident returns exit 2, which can preserve private state but cannot publish. The following daily attempt can encounter the same old host indefinitely.

The [ordinary verification gate](../../b311/ops/job_checks.py) must continue to refuse that exit. Deleting state, bootstrapping, skipping the probe, changing the threshold or reselecting the local current ID would lose evidence or bypass a required check. Reselecting that same ID can also replace the previous rollback slot. Training and promotion remain locked. This design concerns only a fresh recount using the already approved model.

## Trust boundary

Every call returns a boolean. Missing or contradictory evidence fails closed. The arguments are private, structured **projections** from separate, trusted checks. A caller cannot authenticate itself by supplying a dictionary. A future integration needs authenticated owner review, verified platform metadata, a single serialized writer, durable one-use enforcement and role separation. Until those exist, real recovery is unavailable. Never use form text, an environment switch, a local file or a date as proof of approval.

The proposed owner grant is bound to one manual run, the existing private staging destination, the reviewed product and workflow revisions, a digest of the two approved host identities and origins, serving-source digest, predecessor state and pointer digests, predecessor manifest, fitted tree bytes, exact holds and one host condition. It expires on the same Boston date. Use an independently authenticated, unconsumed approval for that exact scope. The preflight evidence records the status **at reservation**. Rechecking that immutable evidence cannot itself prevent replay. Independent storage must reject reuse and changed heads. A grant for private preparation is never authority for a live change outside its approved scope.

## Evidence contract

Use the actual UTC observation time as the keyword `now_utc`. Do not feed an operator-entered clock to a real verifier. The [synthetic fixtures](../../tests/test_staging_recovery.py) illustrate the field names. Their invented external attestations are useful for logic tests only.

| Predicate | Required evidence | Meaning of true |
| --- | --- | --- |
| `can_prepare(approval, preflight, now_utc=…)` | Approval action `recover-private-staging-once`, exact owner and scope, UTC approval and expiry, repository identity, protected revision, original manual run and verified owner, prior independent encrypted restore and signed cold read, no operator pause, automation disabled, exclusive writer, verified host state, zero-cost allowance and a viable rollback | The record meets the preconditions for an isolated preparation review. |
| `can_recover(approval, preflight, draft, now_utc=…)` | All preceding evidence plus the completed daily run, its projected monitoring summary, latest applied entry and local selection, exact verified input, approved model and policy, restored new private state, unchanged predecessor, signed choice and independently reviewed pointer digest | This one prepared artifact meets the narrow incident exception for review. No claim of upload or activation follows. |
| `confirmed(approval, preflight, draft, observed, now_utc=…)` | All preceding evidence plus independent cold verification of the active archive, unchanged full pointer, both ready observations and intervening model metadata, deployed and static revisions, source-day proof, live restriction checks and filing smoke result | The exact candidate was independently observed at the check time. This cannot establish earlier continuous service or clear an alert. |

For each predicate the named boolean evidence fields in the module represent completed checks. They must be derived by their responsible verifier. Omit the evidence when a check cannot be made. In particular:

- The platform review supplies the owner and destination evidence. The restored operator policy supplies sorted, unique effective and pending holds. The old alert inventory must be empty of other unresolved critical conditions. A fallback or unverified old deployment can share `release_check_failed` with a damaged local build. That code never qualifies.
- The writer supplies the original successful `daily_refresh` run and its matching monitoring record. The only critical alert must be the exact old-host condition. Known warnings remain visible. A repeated input, incomplete build, changed policy, new fit, unexplained host outage, unverified prior model or second critical condition stops the review.
- The intake verifier supplies the one new-system resource, its catalog time, actual transfer and receipt times, reviewed column order, projection and verified snapshot content digest. Verify the [private source evidence](source_evidence.md) in the signed manifest. The snapshot ID is the acquisition start. The exclusive cutoff can fall during acquisition, but cannot exceed receipt. A carried file, missing receipt or publication from another Boston day cannot qualify.
- The private reviewer verifies the restricted bundle, existing operator holds and rollback target using the ordinary release and return-scope checks. `signed_choice` contains only bundle ID, manifest digest, version, recipe and cutoff from the validated local pointer. Compare the fingerprint of the entire signed pointer separately. The saved-state evidence comes from verified readback of the encrypted state for this exact run and attempt. Preserve the prior state and both pointers.
- Independent post-activation evidence includes the Boston day returned by the existing activation check, its two readiness observations around the model response, and the exact signed publication fingerprint before and after an independent cold read. Check the latest City resource again. The API and static revision and actual host pair need independent hosting evidence. A source checksum alone cannot attest them.

No raw records, identifiers, signatures, credentials, addresses or arbitrary diagnostics belong in the decision output. Keep the incident history. Any subsequent current-day notification still needs its ordinary, separately verified eligibility and delivery path. The winter evaluation, collector and other research permissions are outside this procedure.
