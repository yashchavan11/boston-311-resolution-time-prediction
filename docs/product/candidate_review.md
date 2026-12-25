# Candidate review and rollback

**Review branch only.** The staging API is suspended and the writer paused. Keep the original [evaluation plan](evaluation_plan.md), release policy and thresholds. No ordinary refresh fits trees. A local selection cannot establish that a host served it. Operational training and promotion are locked. Only the [invented rehearsal](training_safety.md) is available here.

## When to investigate

| Time or signal | Review | Action |
| --- | --- | --- |
| Each City publication | Approved schema, clock, checksums, size, arrival age and duplicate inputs | Recount from the validated update. Record a pending activation separately from registry ingestion. A failed build can retry the same publication without duplicating forecasts. |
| After publication | Fresh process loads the intended signed archive. Readiness reports the intended ID, no fallback, failed refresh or rollback | Keep or restore the previous release on failure. Serving an older bundle is degraded operation. |
| Weekly, after labels mature | Latest mature week’s seven-day gap and the 28-day three-horizon measure, coverage, missing labels, service mix, within-service movement, calibration, age and latency | Investigate the existing alert rules. A seven-day absolute gap above eight points on at least 1,000 answered cases calls for rollback review, never automatic retraining. |
| Monthly or after persistent degradation | Confirm a genuine regime change and check data permissions, missing cases, clock, coverage and feed reliability first | If approved, compare a single documented challenger. A changed recipe also needs prospective evidence and a separate eight-week shadow. No retraining schedule is enabled here. |

## Before training

The ordinary CLI refuses both training and promotion before opening a store. A pre-reservation download cannot establish the contents of the registry, forecast index or prior deployments. No independently reviewed development-only input and store pair has been supplied. The operational archive, one-time evaluation and prospective records cannot be used as a training shortcut. The existing historical projections live separately on the research branch. Never backfill a filing with the current model.

For an eligible snapshot keep the snapshot ID, matched source checksums, normalized records hash, clock evidence, input version, mapping version and recipe revision together. A missing source, changed digest or unverified snapshot stops training. Candidate names must be unused. Daily ingestion, training and promotion must be serialized in the private operations workflow. Independent approval should record the comparison report revision and both manifest hashes.

## A paired review for a future authorized workflow

1. First establish the releases observed at filing separately from the writer’s intended versions. An upload failure, a missing observation, a fallback or an operator rollback can invalidate attribution. A successful check at the end of a job cannot establish uninterrupted delivery. Keep unresolved intervals unknown. For the planned comparison, restrict to the answered cohort opened from 35 to 7 elapsed days before the newest verified event. Require the original file digests, all three mature outcomes and one unique decision per case. Report unavailable comparisons and coverage alongside any score.
2. Require the same verified champion and information schedule. Never pool earlier model versions under today’s champion name. Fit the challenger only through the last available publication before the window. Compare the logged champion, challenger and daily service baseline on the same filings with the same effective restrictions. Use identical service membership and matching keys. Separate outcomes already closed at first sight from those still open. A reconstruction from a later snapshot can diagnose a method, but cannot substitute for the actual publications.
3. P1 checks source integrity. P2 requires 3,000 requests. P3 permits at most 1% relative deterioration against the logged champion and none versus the service baseline. P4 allows a mean calibration error up to 0.05 at each horizon. P5 prohibits new seven-day service gaps above 0.10 at 200 or more cases. P6 checks the artifact and requires measurements before activation. Full internal metrics must not be printed or published.
4. A failure is a rejection or a wait. An unchanged passing recipe receives `verify_budget`. A different recipe is ineligible for this route, even with a written reason. It needs the predeclared change review, at least eight shadow weeks, at least 2% gain and a week-block interval entirely below zero. Do not change the evaluated floor as part of a training job.

Separately assess [the resident-facing answer](resident_integration.md) under the actual five-minute clock, no neighborhood selected, optional area, permitted duration or frequency, abstention and missing outcomes. The current model diagnostic uses exact time and recorded area, and may include services without a checked display. The invented presentation exercise has no live measurements.

## Resource evidence

Measure the exact bundle built for release, separately from the earlier-window fit. Retain the measurements privately. Bind them to `manifest_sha256`, `bundle_id` and `recipe`. A different artifact’s CI run or numbers from a demonstration cannot satisfy this check.

| Fields in the private JSON receipt | Evidence required |
| --- | --- |
| `serving_cpus`, `memory_limit_mb` | A constrained service using at most one CPU and 512 MB |
| `ready_seconds`, `memory_mb` | Process start through verified readiness within 15 seconds, memory up to 400 MB |
| `requests`, `concurrency`, `failed_requests`, `p95_ms` | Load test at 20 concurrent visitors, no failures, 95th percentile at most 250 ms. Use the existing 2,000-request benchmark for stable tail measurement. |
| `refresh_seconds`, `training_seconds`, `training_cores` | Refresh within 600 seconds and training within 1,800 seconds on at most four cores |
| Bundle size | Checked directly against 50,000,000 bytes |

The rehearsal tests the receipt checker against a private candidate report. It checks limits and identity. A budget file cannot establish that measurements were honest, identify a reviewer, open the operational CLI or authorize deployment. Require independent review of the runner settings and benchmark provenance. Do not put real receipts or candidates in Git.

## Promotion and recovery

In the synthetic path the current selection, candidate hash, policy, input version, age, release floor and checks must agree. The local switch requires a named reviewer and a callable post-switch check. A failed or throwing check exercises return to an eligible earlier bundle. Returning to an older model cannot remove an existing hold, longer-horizon warning or narrower forecast window. Any restoration requires its own review and the original evaluation restrictions still apply.

The local post-switch test cannot verify the network host. After an approved publication, use the service check with the expected ACTIVE pointer and an independent cold process. Confirm the website, the latest signed archive, primary identity, release restrictions, latency and alerts. If public verification fails, preserve both artifacts, stop further promotion and obtain the owner’s rollback decision. Do not delete a damaged or ambiguous asset to force a recovery, replay missing daily snapshots or discard evidence.

## Isolated regression

```powershell
python -B -m pytest -q tests/test_promotion_integrity.py tests/test_ops_pipeline.py tests/test_monitoring_safety.py tests/test_evaluation_decision_enforced.py tests/test_failed_publication.py tests/test_training_guard.py tests/test_integrated_operations.py
```

These use invented cases and fake storage. They cover receipt limits, misordered and missing forecasts, incomplete evidence, service assignment, stale decisions, failed or interrupted publication, rollback and repeated delivery. They do not call an external service or certify the live environment.
