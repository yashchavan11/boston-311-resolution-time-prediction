# New-system source safety

The new-system adapter and the snapshot writer have different jobs. The adapter limits what enters the normalized table. The snapshot writer must restrict the first persisted bytes. An adapter alone cannot protect a raw file already saved by the downloader.

## What may enter a private snapshot

`b311.raw_schema.NEW_SYSTEM_ARCHIVE_COLUMNS` names the same 22 structured fields, in order, as the private collector. The full City header is kept separately in `NEW_SYSTEM_COLUMNS` to detect drift. Extending that header does not authorize another field.

The six exclusions cover closure comments, street address components and both photo links. Unknown additions and the datastore row number are also excluded. The archive still includes sensitive structured fields needed by the approved study. Keep the entire reduced file private. Never put it in Git, an issue, a model bundle, logs or a public report.

`project_new_system(source, destination)` accepts a binary reader or an iterable of byte chunks and an empty binary output stream. Callers own both streams. The scanner interprets only CSV structure in excluded fields. It does not decode their text or follow links. A quoted line break is allowed in a discarded field. Inputs with ambiguous quotes, duplicate headings after normalization, missing approved headings, ragged rows, invalid retained text or a malformed identity are refused before writing to the destination. Only approved rows can enter the temporary spool. A failed destination must be discarded by the caller.

| Evidence | Interpretation |
|---|---|
| `source_sha256`, `source_size_bytes` | Digest and length of the incoming stream. Compare a declared uncompressed transfer length to this size. |
| `sha256`, `size_bytes` | Digest and length of the reduced UTF-8 CSV. Use these to verify the stored object. |
| `header`, `columns`, `row_count`, `ragged_rows` | Ordered retained names, validated row total and zero ragged rows. The caller still applies the normal snapshot size and shrinkage checks. |
| `projection_version`, `schema` | Projection format, retained count, known exclusions present or missing, count of unknown additions, order changes and whether review is due. Unknown names and values stay out of metadata. |

Reordered columns preserve meaning. Added columns and missing exclusions raise `needs_review` even when the approved projection is complete. The serving refresh must reject an unreviewed layout. The separately authorized research collector may preserve the approved projection under its own review policy. Neither route may widen the allowlist.

## What reaches the adapter

The adapter reads the 20 fields needed by the current schema. It drops `on_time` and `precinct` before constructing a DataFrame. The two coordinate fields become presence indicators before pandas sees them. Only the combined `has_coordinates` flag persists in the normalized table. `has_submitted_photo` stays in the schema as an unknown nullable Boolean. No photograph metadata is read to infer its value.

Nonempty statuses and closure codes must be recognized. Missing closure reasons on valid closed records still map to the existing unclassified closure class. The mapping of transfers and recorded closures in `b311.target` remains unchanged. All present timestamps must retain the verified `+00` suffix. The digits describe Boston wall time. Elapsed durations use the UTC twins. The filing-hour profile also guards against a shifted export. Invalid source values never appear in a rejection message.

The new-system diagnostics omit unrecognized mapping labels and suppress small cells, complements and unsafe breakdowns. A withheld field means unavailable. Use `withheld_fields` when consuming empty diagnostic maps. Raw keys, geographic fields and row-level outcomes belong only in authorized private processing.

## Existing files and rollout

Earlier snapshot code wrote the entire source to staging and moved it into content-addressed storage. Existing historical files may still contain excluded fields. Preserve frozen evidence and keep it private. A new projection cannot retroactively sanitize an earlier object. Older normalized caches can also retain earlier diagnostics. Do not silently relabel them as reviewed builds.

For a new snapshot, verify the projection version and ordered header on any carried-over entry as well as a newly downloaded one. Retain reviewed metadata only. A matching projected digest can coexist with a different source digest when only discarded fields or CSV formatting changed. Recheck the stored bytes before reuse. On failure, preserve the last verified publication.

The legacy adapter, archived evidence and research workflow pins remain separate. Any change to how they read or store information needs its own review. This work grants no additional City permissions and enables no ticket lookup.

## Offline verification

```powershell
python -m pytest -q tests/test_source_projection.py tests/test_adapters.py tests/test_clock_guards.py tests/test_snapshot.py
```

These tests use invented records and simulated transport. They check byte boundaries, quoted fields, field ordering, exclusions, both file digests, source failures, unsafe diagnostics, clock changes and normalized output parity. They provide no evidence about a live publication or deployment.
