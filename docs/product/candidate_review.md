# Candidate review and rollback

**Review branch only.** The deployed staging pin is unchanged. The original baseline, release policy and [evaluation plan](evaluation_plan.md) remain in force. No ordinary refresh fits trees. Production, staging changes and model promotion require the owner’s explicit approval.

## When to investigate

| Time or signal | Review | Action |
| --- | --- | --- |
| Each City publication | Approved schema, clock, checksums, size, arrival age and duplicate inputs | Recount from the validated update. Record a pending activation separately from registry ingestion. A failed build can retry the same publication without duplicating forecasts. |
| After publication | Fresh process loads the intended signed archive. Readiness reports the intended ID, no fallback, failed refresh or rollback | Keep or restore the previous release on failure. Serving an older bundle is degraded operation. |
| Weekly, after labels mature | Latest mature week’s seven-day gap and the 28-day three-horizon measure, coverage, missing labels, service mix, within-service movement, calibration, age and latency | Investigate the existing alert rules. A seven-day absolute gap above eight points on at least 1,000 answered cases calls for rollback review, never automatic retraining. |
| Monthly or after persistent degradation | Confirm a genuine regime change and check data permissions, missing cases, clock, coverage and feed reliability first | If approved, compare a single documented challenger. A changed recipe also needs prospective evidence and a separate eight-week shadow. No retraining schedule is enabled here. |

## Before training

A recent download can include protected study windows. The hosted shortcut for challenger training is blocked. The operational CLI accepts verified pre-reservation publications only, with the new 22-column input contract. A file downloaded after the boundary is not automatically a development input even if someone filtered its contents. Use the separately registered development projections on the research branch for historical experiments. A future operational training cohort and a private delivery path for measurements require review before enabling training on the running workflow. The prior command that backfilled earlier requests with the current model has been retired.

For an eligible snapshot keep the snapshot ID, matched source checksums, normalized records hash, clock evidence, input version, mapping version and recipe revision together. A missing source, changed digest or unverified snapshot stops training. Candidate names must be unused. Daily ingestion, training and promotion must be serialized in the private operations workflow. Independent approval should record the comparison report revision and both manifest hashes.

## A paired review

1. Take the monitored requests that were answered at filing and opened 35 to 7 elapsed days before the newest verified event. Exclude retrospectively filled predictions. Verify every forecast file against its original hash. The registry keeps the first observed closure. Require all three labels for the same requests. Duplicate, missing or chronologically impossible outcomes stop comparison.
2. Fit a candidate only through the last publication available at the start of that window. Replay the state before each filing. Compare the logged champion, challenger and daily service curve by the same internal match key. The reference provides service membership, independent of replay sort order. All models must produce valid nondecreasing probabilities on the full cohort. The log includes cases whose outcomes were already in the file when the historical bundle was applied. Describe these separately from forecasts made before an outcome was known.
3. P1 checks source integrity. P2 requires 3,000 requests. P3 permits at most 1% relative deterioration against the logged champion and none versus the service baseline. P4 allows a mean calibration error up to 0.05 at each horizon. P5 prohibits new seven-day service gaps above 0.10 at 200 or more cases. P6 checks the artifact and requires measurements before activation. Full internal metrics must not be printed or published.
4. A failure is a rejection or a wait. An unchanged passing recipe receives `verify_budget`. A different recipe is ineligible for this route, even with a written reason. It needs the predeclared change review, at least eight shadow weeks, at least 2% gain and a week-block interval entirely below zero. Do not change the evaluated floor as part of a training job.

## Resource evidence

Measure the exact bundle built for release, separately from the earlier-window fit. Retain the measurements privately. Bind them to `manifest_sha256`, `bundle_id` and `recipe`. A different artifact’s CI run or numbers from a demonstration cannot satisfy this check.

| Fields in the private JSON receipt | Evidence required |
| --- | --- |
| `serving_cpus`, `memory_limit_mb` | A constrained service using at most one CPU and 512 MB |
| `ready_seconds`, `memory_mb` | Process start through verified readiness within 15 seconds, memory up to 400 MB |
| `requests`, `concurrency`, `failed_requests`, `p95_ms` | Load test at 20 concurrent visitors, no failures, 95th percentile at most 250 ms. Use the existing 2,000-request benchmark for stable tail measurement. |
| `refresh_seconds`, `training_seconds`, `training_cores` | Refresh within 600 seconds and training within 1,800 seconds on at most four cores |
| Bundle size | Checked directly against 50,000,000 bytes |

An authorized operator supplies the receipt via `--budget` on the approval command or stores it alongside the private candidate report as `budget.json`. The checker validates consistency, limits and identity. It does not authenticate a person or establish that measurements were honestly obtained. Review the runner settings and raw benchmark provenance independently. Never transfer a real receipt or candidate to the public repository.

## Promotion and recovery

The current champion hash and the reviewed source, candidate hash, policy, feature version, data age, release floor and checks must still agree. Any mismatched or stale review requires a new comparison. The operator’s name is required. The approval step recopies the exact artifact if necessary, validates it before switching and checks the new active copy. A failed or throwing post-switch check restores the previous bundle and records a rollback.

The local post-switch test cannot verify the network host. After an approved publication, use the service check with the expected ACTIVE pointer and an independent cold process. Confirm the website, the latest signed archive, primary identity, release restrictions, latency and alerts. If public verification fails, preserve both artifacts, stop further promotion and obtain the owner’s rollback decision. Do not delete a damaged or ambiguous asset to force a recovery, replay missing daily snapshots or discard evidence.

## Isolated regression

```powershell
python -B -m pytest -q tests/test_promotion_integrity.py tests/test_ops_pipeline.py tests/test_monitoring_safety.py tests/test_evaluation_decision_enforced.py tests/test_failed_publication.py
```

These use invented cases and fake storage. They cover receipt limits, misordered and missing forecasts, incomplete evidence, service assignment, stale decisions, failed or interrupted publication, rollback and repeated delivery. They do not call an external service or certify the live environment.
