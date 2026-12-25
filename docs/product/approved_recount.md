# Private filing recount

This adapter serves one private batch renderer. It can verify the previously uploaded incumbent or recount its daily service and time-slot curves on a freshly verified new-system projection. It cannot train trees, authorize a model change, evaluate outcomes, change a pointer or activate a service. The ordinary CLI still requires the original evaluation evidence for protected dates. There is no command-line switch for this adapter.

## Trust boundary

Use only the exact reviewed source package on an isolated runner after the private state loader has authenticated and restored its latest predecessor. The package must exclude prior runs, evaluation material and case-level data. Its reviewer must independently verify the original completed evaluation, current release decision and exact uploaded assets before pinning the approval. The private approval contains only these fields.

| Field | Required value or digest |
| --- | --- |
| `version` | Integer 1 |
| `purpose` | `private_filing_recount` |
| `evaluation_completion_sha256` | Independently verified original completion log |
| `floor_sha256` | Checked-in release floor with CRLF normalized to LF, including its final newline |
| `announcement_sha256` | Exact uploaded ACTIVE announcement bytes |
| `archive_sha256` | Exact uploaded incumbent archive bytes |

The reviewed program pins the digest of the **whole raw approval file**. A caller cannot substitute another file, supply a replacement digest or choose a different operation by editing an environment variable. The approval attests to a prior independent check. It cannot redo that check or unlock an evaluation. A changed floor, predecessor or approval requires a new review.

The existing restore receipt must identify a completed load from the approved private `staging-state` release, bound to this job attempt and these restored stores. That local receipt detects accidental changes. Its checksum alone cannot authenticate a restore. The private loader and the verified source package are required trust anchors. Preserve the isolated runner and serialized workflow through handoff.

## Private Python interface

Both functions receive the same keyword-only inputs. The caller supplies the approved raw bytes, the restore context, the existing private asset reader, the signing key in memory and a new empty private temporary directory separate from both restored stores.

```python
from b311.ops.approved_recount import recount, verified_predecessor

bundle = recount(receipt=approval_bytes, state_env=restore_context,
                 reader=private_reader, signing_key=key_bytes, scratch=work)
```

For the separately reviewed first manual rendering only, call `verified_predecessor` with those arguments **instead**. The renderer must check the 36-hour limit immediately before any use or publication. Verification of a prior archive does not establish freshness. A fresh recount may legitimately reuse older authenticated trees.

The restore context contains string values for `B311_OPS_STORE`, `B311_SNAPSHOT_STORE`, `B311_LOADED_STATE`, `B311_STATE_REPO`, `B311_STATE_RELEASE`, `GITHUB_RUN_ID` and `GITHUB_RUN_ATTEMPT` from the same completed load. The reader takes an asset name and byte limit. It must be bound by the private workflow to the approved private release. Both entry points recheck the exact announcement and verify its signature, archive and manifest. They refuse an unknown predecessor, fallback, pause, inconsistent local ACTIVE, changed inventory or malformed operator policy.

## Verify the restored predecessor

The signed model fixes the original snapshot and entire inventory digest. Require that exact retained inventory and a matching final entry in the applied-input metadata, with no pending activation. An older inventory may predate the approved projection. Only inventory metadata enters the new scratch store. No earlier source blob is needed or accepted.

The older writer could receive the same input again, advance LATEST and leave the original model selected. Accept this only on a complete chain back to the signed snapshot. Every later inventory must retain the same content digest, dataset, unique live resource, file digest, byte size and row count. Receipts must advance, publication times cannot regress, and every intervening run must have succeeded with unchanged data, unchanged policy and only the registry no-op step. A missing inventory, a different input or a failed activation blocks both paths. The new observation uses the **latest** verified inventory for continuity.

The latest daily run, current monitoring projection and open-alert list must agree. Require a completed job, the expected source, the selected model and no pause. Check alert identities, canonical severities and critical status before accepting a predecessor. A prior critical calibration alert absent from the current lists also needs a matching retained clearance record. That record establishes the operational disposition only. It cannot demonstrate improved calibration. A missing historical cohort score is never itself an alert. The legacy writer's bare NaN is tolerated only in unscored aggregate metric slots, never in the selected metadata.

Every critical alert blocks the ordinary reader and recount. The static-only entry point treats one specific reachability alert separately. The owner suspended the former Render API on December 24 before its last scheduled refresh. The private review independently verified the suspension, the exact scheduled run, encrypted state version, earlier model approval and former probe destination. Only that exact combination can qualify for the independent Pages path. The old probe must have failed, its alert must match the current scheduled run, and it must be the only critical. Another release, asset, operator instruction, failure or destination cannot inherit that disposition. The static release neither changes the old state nor declares its host healthy.

`RecountRefused.stage` is a fixed diagnostic category. A failed check never authorizes a release. Keep the underlying state, alert details and exception chain private.

The daily path uses the official `verified_daily` transfer, the checked 22-column projection, fresh normalization, source receipts, clock and data quality checks, and the ordinary release check. It verifies unchanged trees and model identity, preserves all holds and rechecks restored state. A manual rendering refuses any pending hold the signed artifact does not already honor.

Treat `RecountRefused` as a stop. Never substitute an older archive or a different input. Neither path runs the regular monitoring job or reads its case registry or historical forecasts. There is no drift, calibration, delivery, activation or retraining evidence from this adapter. No alert or heartbeat is sent.

The returned bundle and scratch tree remain strictly private. Keep them within the caller's temporary-directory context and discard the entire directory after rendering. Never serialize the bundle, paths, private metadata, credentials, source rows or diagnostic tables into the page. Only the separately checked static answer projection may leave the renderer.

## Offline verification

With the pinned environment from this checkout, run `python -I -B -m pytest --noconftest -p no:cacheprovider -q tests/test_approved_recount.py`. Tests generate a small signed predecessor, restore context and replacement approval entirely from invented inputs. The network transport is disabled. They exercise the actual projection, normalization, receipt, release and tree-preservation checks. They cannot establish availability of a live asset or authorize a deployment.
