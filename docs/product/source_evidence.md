# Current City publication evidence

**A signed historical bundle can still load.** Current-day confirmation needs additional private evidence from a verified daily download. This change does not rewrite a saved artifact, authorize a deployment, start a new writer or change the model, cohort, source column policy or research locks.

## What the daily job records

The ordinary `daily` command with no snapshot override requests only the live new-system file. It requires a successfully restored earlier inventory. The City dataset name and the prior dataset and resource IDs must match a unique new-system CSV in the official catalog. The catalog must stay on the City HTTPS origin. A resource begins there and can end at the exact approved object store only via the City's redirect. An ambiguous resource, changed identity, incomplete response, conflicting declared SHA-256 or changed catalog during the transfer stops the operation.

The prior writer stored the full network location, including the default TLS port. A metadata-only check of the original inventory and a December 25 HEAD request to the City resource confirmed that its terminal location used the S3 HTTPS endpoint with explicit port 443. New transfers require the pinned Boston bucket prefix, the same catalog resource ID, the same CSV basename, a query-bearing City-issued location and a full successful terminal response without further redirection. Direct object-store input, alternate buckets and lookalike hosts are rejected. Signed query strings are never written to a report. The legacy manifest check accepts only the two exact netlocs for each approved host, with or without the default port. A historical hostname alone cannot prove that the older transfer met every new path restriction.

The existing stream projection retains only the reviewed 22 columns. A fresh job verifies the projected blob before and after normalization, rebuilds into temporary storage, and validates the clock, row count, mappings and normalized-record fingerprint. Earlier legacy inventories can travel with the state without their CSV files. A newly listed legacy year cannot widen the daily download. A verified predecessor is a trust anchor. Missing history or a genuine resource replacement needs independent review.

The existing snapshot content hash combines resource IDs with stored-byte hashes across the inventory. It can remain unchanged when the source changes only in excluded columns. The new, versioned `provenance.daily_source` inside a **private** bundle distinguishes the downloaded stream and the approved projection. It binds their sizes and hashes, dataset and resource identity, source clocks, schema and ordered column policy, mapping and normalized-record fingerprints, and the newest event clock. It carries no case values or source addresses. The existing signature covers the manifest digest and archive digest. The pointer format has not changed.

These are the approved writer's observations of the official source. An absent catalog hash cannot establish independent City attestation of the bytes. The observation depends on a trusted writer, approved origin, restored predecessor and isolated verification roles.

## Keep the clocks separate

- CKAN modification timestamps without an offset mean UTC. Explicit offsets are normalized. The snapshot name describes **acquisition start**. The transfer starts after catalog selection. Receipt follows the transfer and validation of the projected stream.
- The `+00` suffix on case event values has a different interpretation. Use the verified Boston wall-clock digits and the existing daylight-saving rules. Never reinterpret the City event fields as UTC.
- The model cutoff remains the first whole minute strictly after the newest event. It may fall during acquisition but cannot exceed the actual receipt. Reject inconsistent evidence instead of adjusting the recorded event, receipt or cutoff.
- A confirmation day requires the checked publication, receipt and cutoff to agree on the Boston date. A prior date cannot confirm today, even when a running service may still answer. A no-op can reuse only the same witnessed publication. Changed catalog metadata or a different source digest with an unchanged projection cannot be used to relabel earlier observations.

## Private verification contract

The writer checks the signer's locally trusted pointer, its exact manifest bytes, and the latest captured resource. Only a separate reader can establish what is actually in private storage. In an approved verifier the interface is

```python
proof = bundles.verified_active_source(
    expected, resource_id=publication[1], published_utc=publication[0],
    now_utc=started, env=config,
)
if proof is None:
    raise RuntimeError("The current publication is unverified.")
first_day = checks.assess(expected, first, model, finished, source=proof)
second_day = checks.assess(expected, second, model, finished, source=proof)
```

Use the already verified ACTIVE pointer as `expected`. The reader compares every field with that pointer, cold-loads the signed archive, verifies the release policy and re-reads the pointer. Both service observations must surround the model metadata and match the verified manifest, serving revision and source. Require an unchanged official catalog and pointer throughout the proof, same-day eligibility and the existing separate delivery checks. Never forward the proof object to logs, a public API or workflow outputs. The public model route continues to expose only its restricted projection.

`verify_active_release` remains an archive integrity check. `wait_for_activation(..., integrity_only=True)` checks a compatible serving identity and returns no date. Neither can confirm the day. The ordinary daily gate rejects absent current evidence. A missing receipt does not justify starting over, changing a previous manifest, overwriting a rollback copy or reading a different source.

## Synthetic checks

[Source tests](../../tests/test_source_evidence.py) cover a fake catalog and transfer, redirects, clock transitions, inherited metadata, altered bytes and the no-argument actor. [Combined service tests](../../tests/test_combined_service_gates.py) exercise an invented signed release, private read-only transport, API and monitoring gates. [Recovery tests](../../tests/test_staging_recovery.py) keep the failed-host exception separate from ordinary publication. These checks do not establish that any live source, host or monitoring service is current.
