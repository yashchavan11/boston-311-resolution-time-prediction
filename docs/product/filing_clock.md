# How the filing build handles a change in time convention

This is an integration candidate. Deploying it requires a separately reviewed source package and a successful public readback. A green software test alone does not refresh the resident guide.

The [official CSV catalog](https://data.boston.gov/dataset/311-service-requests) can publish a new edition of the same resource. A field's spelling, its offset label and the meaning of its digits can change independently. The December 31, 2026 publication failed the existing local-time checks even though all three time columns remained parseable. The UTC interpretation is an operational inference, without a City guarantee about later files.

## What changed

| Source | Time used for calendar features | Time used for elapsed durations |
| --- | --- | --- |
| Reviewed historical version 1 | Boston wall digits | Their original conversion under the historical convention |
| Candidate daily version 2 | Boston local time derived from UTC | The UTC instant supplied in the source |

A Boston event at 10 a.m. corresponds to 14:00 UTC in daylight time and 15:00 UTC in standard time. A constant hour adjustment would misplace one season. When clocks move back, two different UTC instants can have the same local hour. The new path keeps those instants distinct. It never fabricates precision lost in a later file.

The [clock selection rule](../../b311/ops/source_evidence.py) binds the dataset, exact resource and catalog publication time before transfer. The [projector](../../b311/adapters/projected_snapshot.py) keeps the 22 reviewed columns and the original timestamp strings. The [adapter](../../b311/adapters/new_system.py) supplies Boston calendar features and compares openings with closures on the UTC timeline. A target date can lie in the future. It is excluded from the observation bound.

## What must pass

- The catalog identity must agree before and after the transfer. Preserve HTTP framing, schema validation, duplicate checks, source hashes and the previous row-loss limit. The catalog's size field contributes to the identity of a publication. Its value can differ from a transferred file's byte length.
- For the new convention, UTC opening hours must have the expected four- or five-hour shift. After conversion, the historical Boston filing-hour check must pass for the full file and for the preceding 14 complete local days. Each profile needs at least 5,000 openings. A partial current day cannot dominate the recent test.
- For openings and closures separately, no observed instant may exceed publication. Require at least 11 distinct recent instants in each column that would lie after publication under the old reading. This additional test catches a recent reversion that older history could hide. A quiet or substantially delayed file may be withheld even if its times are correct.
- Round the newest observed event up to the next minute for the exclusive cutoff. It must not exceed receipt time. Reject a repeated or nonexistent local minute when it would make the release cutoff ambiguous.
- Verify the normalized fingerprint again before staging. Version 2 binds both UTC columns, the target and closure state alongside the earlier fields. A different clock mode cannot reuse the normalized cache.

A refusal leaves the previous approved answers subject to their original expiry. Keep the City reporting links available and withhold an expired estimate. Do not try a second clock to force acceptance. Review the public source metadata, the internal failure stage and a separately authorized comparison before resuming delivery.

## Evidence and limits

The diagnostic method compares identical historical development requests from two publications. Check opening, closure and target timestamps separately across daylight and standard time, calendar boundaries and the end of daylight saving. Compare exact precision first, then explicitly label any second-level comparison as a follow-up. Coarse agreement cannot prove identical timestamps or guarantee that future reports will follow the same rule. These checks say nothing about predictive accuracy.

The [generated regression suite](../../tests/test_verified_utc.py) covers incorrect source identities, false clock declarations, both daylight-saving transitions, premature events, a recent change in one date column, the cache and a full rebuild with unchanged synthetic trees.

```bash
python -m pytest -q tests/test_verified_utc.py tests/test_source_evidence.py tests/test_approved_recount.py
```

The filing build has no authority to reinterpret a historical evaluation, change a research day or authorize any scoring. A frozen study retains its own source checks and stopping rule.
