# Can daily filing forecasts move to Cloud Run Jobs?

**Three published editions · December 30, 2026 through January 1, 2027.** The [resident guide](https://boston311waits.web.app/#planning) uses an expiring table of filing estimates. Can a private Cloud Run job reproduce those estimates and deliver the right version to a separate reader? GitHub Actions remains the only scheduled publisher. The examples you can run here use generated data.

## What matched on the live publications?

For each successful comparison, the private worker used the approved fitted model and the same 22 fields in an in-memory City export. It updated the counts while keeping the fitted trees fixed. Every rounded choice matched the corresponding published answer, including every withheld estimate.

| Publication in Boston | Calculation time | Observed agreement |
| --- | ---: | --- |
| December 30 | 101.28 s | All five-minute positions across 23 categories |
| December 31, after the clock repair | 67.36 s | 23 × 368 positions, all 8,464 matched |
| January 1, corrected four-job exercise | 65.54 s | 23 × 362 positions, all 8,326 matched |

These counts describe table entries. One decision can apply to many people or to nobody. Matching those choices measures delivery consistency. It provides no estimate of accuracy on future cases, repair time or daily uptime.

## What failed before the January 1 result?

The first calculation process could not import a helper. The test harness had added the parent directory to Python’s search path. The installed program ran with Python isolation and could not see that directory. It stopped before claiming a calculation or reading a City export. The previously published table stayed available.

The correction put the helper inside its package and checked the actual isolated startup commands before loading test fixtures. A separate exercise on the **same publication** then ran one publisher, one verifier, one calculation worker and one independent reader. All four tasks finished on their first invocation in that exercise. The earlier failure remains part of the record.

The first three tasks ran concurrently for part of the exercise. The reader ran only after their successful completion and a check of 30 linked objects, including the approvals and selected version. At the comparison time, 70 of the original 362 five-minute positions had elapsed. All **6,716 remaining decisions** matched the corresponding part of the 8,326-entry table. The expiry stayed fixed. The private result had no public write path. Afterward, the operator restored the four job configurations and verified the original access policies.

The comparison needs an existing publication as a reference. A replacement must also handle a previously unseen day. A separate local exercise checked a generated worker result against its reservation, task status, storage generation and deadline. Only after selection did the test compare all 9,729 positions with the fixed synthetic benchmark. The provider records were simulated. A live installation still needs independent checks of access, storage and delivery.

## How a clock shift can leak future information

Consider a filing at 7:15 a.m. on a January day in Boston. Its UTC time is 12:15. The historical forecasting rule relies on a day's 8:30 a.m. data cutoff only from noon onward. A model reading the UTC digits as local time would select that day's cutoff. It could see the next **75 minutes** of activity. Even if filing and closure moved together and the recorded duration still looked correct, the features could now include the future.

Run the [generated clock exercise](../../benchmarks/service/filing_clock.py) to see how that happens. It uses the same [time readers](../../b311/clock.py) and [information cutoff](../../b311/features.py) as the historical replay. The two representations carry the same offset label. Only the meaning of the digits changes.

```sh
python -I -B benchmarks/service/filing_clock.py
python -B -m pytest -q -p no:cacheprovider tests/test_filing_clock.py
```

| Invented workday | Apparent shift | Later cutoff chosen | Cutoff after the actual filing | Disagreements after correction |
| --- | ---: | ---: | ---: | ---: |
| January | 5 hours | 3,620 | 1,200 | 0 |
| July | 4 hours | 3,220 | 800 | 0 |

Each workday contains the same 8,880 invented arrivals. The first count includes any filing assigned to a later publication than the rule allows. The second counts the subset whose assigned cutoff is in the future. Even the earlier data in a later publication would have been unavailable before noon under the rule. These counts reflect the designed example. They say nothing about how often Boston reports were affected or how much a real model's score would change.

A second check spans the daylight-saving boundaries. The same elapsed hour appears to last 120 minutes in spring and zero minutes in fall if the calculation subtracts only local clock labels. Keep instants for durations and Boston time for calendar features.

### What happened in the operational source

The December 31 edition of the [official export](https://data.boston.gov/dataset/311-service-requests) still parsed, but its hourly pattern shifted and the previous interpretation placed observed events in the future. In overlapping development history, four hours of daylight-time offset and five hours of standard-time offset explained the shift at whole-second precision. Fractional-second agreement was imperfect. A separate Open311 check was inconclusive. The UTC interpretation remains an operational inference.

The [filing implementation](https://github.com/yashchavan11/boston-311-resolution-time-prediction/blob/28d6f537cca99513d2c40e591153636e7333a9d1/docs/product/filing_clock.md) binds the source identity and publication date before calculation. It checks recent and full-source patterns, distinct opening and closing times, and the observation boundary. The [integration tests](https://github.com/yashchavan11/boston-311-resolution-time-prediction/blob/28d6f537cca99513d2c40e591153636e7333a9d1/tests/test_verified_utc.py) include a mixed-clock file, repeated fall hours and a source changing during delivery. The illustrative profile test here alone cannot authorize a release. The frozen study keeps its original clock checks.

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

## Can a failed update look successful?

A reader can display a valid table even when evidence of how it got there is missing. An earlier test with invented answers separated the writer, verifier and reader. It made it possible to test a failure after the write without waiting for another City publication.

| Test | What was exercised | Result |
| --- | --- | --- |
| Manual Cloud Run trial | Two invented tables, three keyless identities, private object storage | Publisher finished in 19.265 s. A separately launched reader finished in 7.523 s. Each ran once. |
| Independent verification | Check the original table, reservation, replacement and final selection | Six successful verifier responses. The same twelve linked objects passed inspection after both jobs. |
| Local integration | Fit on generated histories, encrypt the model archive, discard the training directory and restore only after admission | One recount matched an independent fit on the same generated histories across 23 categories and 423 remaining positions. |

The controller records an attempt before calculation. A separate verifier approves the exact proposed change **before** each [conditional storage write](https://docs.cloud.google.com/storage/docs/request-preconditions). If the writer loses its reply, the verifier can compare that proposal with the actual stored version. It cannot refund the attempt or create another forecast. A duplicate clock position in the trial produced no second calculation.

The operator initially expected a full execution path when Cloud Run returned a short name. The corrected check verified the original execution without starting a replacement. Temporary access was removed and the earlier test images were restored. That three-role cloud trial used fixed invented outputs. The end-to-end model rehearsal ran locally with simulated transport and the actual [asynchronous reader](../../deploy/reader/filing.py). Neither test used a resident submission, changed the public answer or demonstrated scheduled uptime.

## What happens if a reader switches servers?

At 10:15, a new reader might return a table that starts at 10:15 while an open tab still has a table starting at 10:00. The 10:15 answer is the fourth five-minute slot in the original and the first in the replacement. Compare those slots by **filing time**. Comparing the first value of each row would compare different forecasts.

For the same source timestamp, the [server](../../deploy/reader/filing.py) and [browser](../../b311/serving/static/beta.js) in this revision require identical answers when the start stays fixed. A later start may remove elapsed slots, shorten the window or withdraw more answers. It cannot extend the expiry, change a number or restore a withheld estimate. A conflict anywhere in the table pauses estimates until a newer source arrives. [Generated tab tests](../../tests/js/beta.test.js) exercise switching, the exact expiry and recovery. A fresh page and a new server process have no earlier copy in memory, so the publisher still needs durable evidence of its predecessor.

## Remaining production boundary

The generated jobs use pre-agreed synthetic bytes and isolated storage. Operational identities, resource names and deployment controls are held separately. The original daily publisher authenticates the predecessor, verifies the City catalog, projects only permitted fields, reconciles prior deliveries and enforces limits on expensive recounts. A production cloud path must retain these checks, use independent release authorization and test the actual public output before switching traffic.

A successful API response when [starting a Cloud Run job](https://docs.cloud.google.com/run/docs/reference/rest/v2/projects.locations.jobs/run) establishes only that the request was accepted. Verify completion, the immutable result and its availability separately. [Cloud Scheduler may send duplicate requests](https://docs.cloud.google.com/scheduler/docs/configuring/deduplicate-job-requests). A safe cutover needs a single writer and an independently checked recovery path. The protected collection and March evaluation require their own separate lock. This rehearsal never touched those inputs.
