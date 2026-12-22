# Project record

A running log of decisions, the evidence behind them, what was run, and what is still open. Newest milestone last. Each decision names the alternative that was rejected, so the reasoning can be challenged.

## Milestone 1: repository and data audit (22 December 2026)

### State found

- Branch `main` at `d89f424`, clean, in step with the remote. No CI, no hooks, no deployment triggers. Work happens on `product/boston-311`.
- 28 existing tests, all passing before any change.
- Local raw files for 2015 to 2024, downloaded 11 March 2026: 2,550,536 rows, the raw count in the README. Processed features and 19 saved models are present locally, so the original experiment can be re-run.
- `src/data_loader.py` hardcodes resource ids for 2015 to 2024, skips files that already exist and continues past failed downloads. `scripts/02_preprocessing.py` hardcodes `range(2015, 2025)`.
- Development machine: 24 CPU cores, 31 GB RAM, one 12 GB laptop GPU. Compute costs in later sections refer to this machine.

### Decisions

**D1. New code goes in a new package, `b311/`. `src/` and `scripts/` are left untouched.**
Why: the original study must stay reproducible exactly as published. Rejected: editing `src/features.py` in place, which would make the published numbers impossible to regenerate.

**D2. Raw data is kept as immutable, content-addressed snapshots outside Git.**
Each file is stored under its SHA-256 hash. A manifest records the source, retrieval time, size, hash, row count and header. A pointer to the latest good snapshot moves only after every file passes validation. Why: the City rewrites its files in place and re-issued every historical year in September 2026. Without the exact bytes, neither a model nor a later correction to an old case can be reproduced or detected. Rejected: overwriting `data/raw/` on each download, which is what silently destroyed nothing only because the old loader never re-downloads.

**D3. A refresh fails closed.** A truncated transfer, a missing column, a file with too few rows, or a file that lost more than 2% of its rows stops the refresh and leaves the previous snapshot in place. An operator can accept a shrink explicitly. Why: in August 2026 the City's 2026 file silently lost the migrated services for about two weeks. Rejected: accepting whatever downloads, as the old loader did.

**D4. All timestamps are read as Boston wall-clock time. The new system's `+00` label is ignored.**
Evidence: hour-of-day profile of 113,518 new-system cases (peak 8 am as written, 4 am if converted), calls peaking at 10 am as written, close times peaking 7 to 11 am as written, zero cases closed before they opened. Rejected: trusting the label. That is the mistake that put the March 2026 legacy files 4 to 5 hours early.

**D5. Durations are computed on the UTC timeline.** Why: a case that spans a daylight-saving change is otherwise off by an hour. Known limit: a wall-clock time in the repeated hour when clocks go back is ambiguous; it is read as the first occurrence.

**D6. Identity is source system plus case number. No matching across systems by address.**
Evidence: 3,494,678 legacy and 113,518 new-system numbers, all unique, no overlap, no legacy case in two files. The only cross-system link is a new-system case number cited in 1,687 legacy closure notes.

**D7. Closure is classified into kinds, and a transfer is never a resolution.**
Kinds: resolved, noted, invalid, duplicate, transferred, referred, scheduled automation, unclassified. Legacy kinds are read from the fixed, system-generated opening of the closure note. The staff text after it is never interpreted, stored or shown. Rejected: the original filter on the substring "Case Noted", which misses the same outcome written as "Noted".

**D8. Free text, addresses and coordinates are not carried into the normalised data.** The product asks a resident for an issue type and a neighborhood. Nothing more precise is needed, so nothing more precise is kept.

**D9. Department, team and legacy reporting channel are not prediction inputs.** Department and team are routing outcomes that can change after a case is opened, and only the final value is published. The legacy channel label differs between two versions of the same file for 41% to 53% of cases.

**D10. Final holdout: every case opened on or after Monday 23 November 2026, 00:00 Boston time.**
Fixed from intake counts before any outcome analysis. Development also hides closures recorded on or after that time. Rejected: an earlier start, which would leave the services that migrated on 5 November with no new-system history at all; and a later start, which would leave too few matured cases to test on.

**D11. The two systems share a schema. Their outcomes are not pooled in one model by default.**
Pooling is a hypothesis to test against a model trained on new-system data only, on identical new-system test cases. See the audit for the four reasons (closure process, category mismatch, label instability, neighborhood definitions).

**D12. The March 2026 files are preserved as an imported snapshot.** They are the only copy of the inputs the published results were computed from, and the City's current files for the same years differ in 133,000 cases added or removed and in every timestamp.

### What was run

| Command | Result |
|---|---|
| `python -m pytest tests/` before any change | 28 passed |
| `python -m b311.snapshot refresh` | snapshot `20261222T165551Z`, 17 files, 3,608,196 rows, no warnings |
| `python -m b311.snapshot verify` (both snapshots) | all hashes match |
| `python -m b311.dataset` | 3,608,196 rows normalised, schema validation passed, records hash `9cc3726424ab…` |
| `python -m b311.audit --baseline 20260311T000000Z-local-import` | 20 tables and a summary written |
| `python -m pytest tests/` | 117 passed (28 original, 89 new) |

### A test that earned its place

`test_later_events_cannot_change_the_earlier_view` builds the view of the data at 9 am, then changes everything that happens later (a different outcome for the 9 am case, a moved 4 pm arrival, a new closure) and requires the 9 am view to be identical. It failed on the first run: the view hid the later closure time but still showed the case's status as "Closed". The published status is a fact about the future. The view now derives status from what is visible at the cutoff.

### Open issues

- Source cadence is measured from one day only. Needs consecutive daily snapshots.
- The service mapping is a judgment from names and has not been validated.
- 55,405 older cases were removed by the City between March and December. The cause is not documented.
- Snow services have no history in the new system.
