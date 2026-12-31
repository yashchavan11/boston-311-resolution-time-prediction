# Can daily filing forecasts move to Cloud Run Jobs?

**Private comparison · December 30, 2026.** The public [filing guide](https://boston311waits.web.app/#planning) uses a scheduled publication with a fixed validity window. This experiment checks whether a private batch can preserve the fitted model, produce exactly the same decisions across environments, and recover without overwriting earlier results. The reproducible examples use generated data. A separate one-time comparison checked one live publication. GitHub Actions remains the only scheduled publisher.

## What matched on the live publication?

The private Cloud Run job loaded the approved forecasting model and processed a fresh City export in memory using the same 22 fields as the scheduled job. Every rounded decision matched across all 23 services and every original five-minute slot, including every withheld answer. A second check covered just the slots still in force when the comparison ran.

The job completed in 101.28 seconds with no retry. It could neither publish nor replace the existing table. Temporary access was revoked after verification. The check established that a resident would see the same answers on this release. It cannot establish source-file byte identity, accuracy on future cases or reliability over repeated daily renewals.

## Reproduce the generated experiment

Use the [development environment](../reproducing.md#environment). The commands below do not require a City request, cloud login, source archive, private key or production weights.

```sh
python -I -B benchmarks/service/filing_trial.py
python -I -B benchmarks/service/filing_recount.py
python -B -m pytest -q -p no:cacheprovider tests/test_filing_trial.py tests/test_filing_recount.py
```

The [initial fit](../../benchmarks/service/filing_trial.py) uses invented legacy and current histories, a five-round LightGBM competing-risks model and partially pooled counts. The example covers 23 service labels and 425 five-minute slots. A comparison requires at least 100 earlier, mature observations and adequate closures and nonclosures at each primary deadline. The hold on Illegal Graffiti remains active.

The [daily refresh](../../benchmarks/service/filing_recount.py) signs the generated predecessor with an ephemeral verifier and restores it through the ordinary signed-bundle reader. A different verifier must fail. The second day supplies only later generated inputs to the new counts. The tree text, tree metadata, model version, recipe, training timestamp, service restrictions and deadline policy must survive. A simulated earlier release cannot replace the later one.

The [read-only rehearsal](../../benchmarks/service/filing_readback.py) checks the exact two authorized object generations, their approved digest and the clock boundary. The [browser contract](../../tests/js/filing_trial.cjs) parses the bytes, checks both sides of each decision change for all categories, then refuses the exclusive end. A fixture measured in October must never be served to a resident today.

## The storage protocol

1. Build a canonical ASCII table of approved decision codes. Keep generated rows, fitted parameters and signing material out of the result.
2. Create the table under an isolated name only if that generation is absent. The private transport uses [Cloud Storage generation preconditions](https://docs.cloud.google.com/storage/docs/request-preconditions).
3. Read the exact table back before creating its approval record. A lost acknowledgment can succeed only when the stored bytes match. A missing or incorrect approval keeps the table unavailable.
4. A repeat must match the existing data and approval. Never replace an existing generation or recreate a missing body under a completed approval. A separate read-only identity receives access to exactly the generated grid and its approval.
5. Validate source time and expiry independently of delivery. Do not renew a deadline just because a file was fetched or written again. Never use an expired predecessor after failure.

The tests include conflicts, an interrupted marker write, missing objects, changed bytes, refusal of extra fields and unsupported time codes. [Storage tests](../../tests/test_filing_trial.py) and [refresh tests](../../tests/test_filing_recount.py) deliberately exercise these paths.

## Generated results

The standalone Windows fit and non-root Linux container agreed on the generated grid and its successor. Both private batch executions returned the same approved bytes, and a repeat left every object generation intact. The following times are Cloud Run execution intervals, excluding trigger delay. The tests used one task and zero automatic retries.

| Stage | First pass | Second pass | Independent check |
| --- | ---: | ---: | --- |
| Initial model and grid, reviewed revision | 25.68 s | 28.09 s | Exact grid and marker, unchanged generations |
| Newly started read-only consumer | 10.49 s | — | Pinned versions accepted at the invented observation, rejected as stale at the current time |
| Signed predecessor and next-day recount | 34.50 s | 34.23 s | No tree change, successor and predecessor read back independently |

On the invented input, the two days differed in 41 decisions at corresponding positions. The next-day table displayed a number for 22 service labels. No visitor data or repair outcome contributed to the tests. Neither throughput nor a model score on real requests follows from the result.

## Remaining production boundary

The generated jobs use pre-agreed synthetic bytes and isolated storage. Operational identities, resource names and deployment controls are held separately. The original daily publisher authenticates the predecessor, verifies the City catalog, projects only permitted fields, reconciles prior deliveries and enforces limits on expensive recounts. A production cloud path must retain these checks, use independent release authorization and test the actual public output before switching traffic.

A successful API response when [starting a Cloud Run job](https://docs.cloud.google.com/run/docs/reference/rest/v2/projects.locations.jobs/run) establishes only that the request was accepted. Verify completion, the immutable result and its availability separately. [Cloud Scheduler may send duplicate requests](https://docs.cloud.google.com/scheduler/docs/configuring/deduplicate-job-requests). A safe cutover needs a single writer and an independently checked recovery path. The protected collection and March evaluation require their own separate lock. This rehearsal never touched those inputs.
