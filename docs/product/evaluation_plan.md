# Final evaluation and promotion criteria

This document was written and committed before any outcome of the reserved cases was read. Its purpose is to make the final test count: every choice that could be bent toward a good-looking result is fixed here first.

## 1. What is reserved

Cases opened on or after **Monday 23 November 2026, 00:00 Boston time**: 17,535 in snapshot `20261222T165551Z`.

What has been done with them so far:

- Counted by opening time, service and neighborhood (data audit, coverage reports). Opening times say nothing about how a case ended.
- Checked for duplicates, missing fields and date validity.
- Nothing else. Development code cannot see their outcomes: `b311.experiments.prepare` cuts the data at the holdout start and hides every closure recorded after it.
- Disclosure, repeated from the audit: before the date was fixed, two whole-file tallies (status values and closure categories of the entire new-system file) were printed during profiling. They were not broken down by date or service.

## 2. Different horizons need different cases

A forecast of "closed within 7 days" can only be checked on cases opened at least 7 days before the data ends. So each horizon has its own set of cases, defined by the calendar and nothing else. With data ending on 22 December at 08:30 (counts from opening times):

| Question | Reserved cases that can be scored | Of which the product would answer | Opening days covered |
|---|---|---|---|
| Closed within 1 day | 16,985 | 15,314 | 29 |
| Within 3 days | 16,052 | 14,426 | 27 |
| Within 7 days | 13,409 | 11,903 | 23 |
| Within 14 days | 8,995 | 7,870 | 16 |
| Within 30 days | 0 | 0 | 0 |

Consequences, fixed now:

- **The primary metric is computed on the 7-day cohort**: the 13,409 cases for which the 1-, 3- and 7-day answers are all known.
- **The 14-day result is secondary.** It rests on 16 days of cases and is reported with that caveat.
- **The 30-day forecast cannot be tested at release.** No reserved case is 30 days old. It is tested on **20 January 2027**, on the cases opened from 23 November to 20 December, using forecasts stored at release (section 6). Until then the product labels the 30-day figure as checked on development data only.

## 3. What is evaluated

Three sets of forecasts for every reserved case:

| | What it is |
|---|---|
| Candidate | The model chosen by the rule in `benchmarks/new_system/run_strategies.py`, committed before that script produced a result |
| Reference | One closing curve per service, by counting, refreshed at every daily publication |
| No-skill baseline | One closing curve for all requests |

Forecasts are produced by replaying the service: each request is forecast from the state the City had published before it arrived. Counting models are refreshed daily, as in service. A tree model is fitted once on development data as of 23 November and held fixed for the whole reserved period, which is harder than the weekly refit planned for production.

If the rule picks the reference itself, the evaluation has two rows instead of three and criterion R2 does not apply.

## 4. Measures

- **Primary:** mean Brier score over the 1-, 3- and 7-day questions, on the 7-day cohort. Reported for all requests and for the requests the product answers (status "supported" on the day of the request). The release criteria use the second, because those are the forecasts residents will see.
- **Calibration** at each horizon: average forecast against the share that closed, and the calibration gap across ten bands of forecast.
- **Range:** how often the 10%-to-90% range for time to closure, capped at 7 days, contains the outcome, against how often it claims to.
- **By service**, for every service with at least 200 answered requests in the 7-day cohort: forecast against outcome.
- **Coverage:** share of reserved requests that are supported, limited and unsupported.
- **Uncertainty:** paired differences are resampled over **opening days** (23 of them), not weeks. Development used weeks, but the reserved period has only four, which is too few to resample. Days within a week are not independent, so these intervals are somewhat too narrow. That is stated next to every interval.

## 5. Release criteria

Written as pass or fail so that the decision does not depend on how a result is read afterwards. "Answered requests" means supported requests in the 7-day cohort.

| | Criterion | Why |
|---|---|---|
| R1 | On answered requests, the primary metric is at least 20% lower than the no-skill baseline's | A forecast must be clearly better than knowing nothing about the request. In development the reference was 38% lower |
| R2 | The candidate is not worse than the reference by more than 2%, and the interval of the difference is not entirely above zero | The candidate earned its place on development data. Here it only has to show it did not get there by luck |
| R3 | On answered requests, at each of 1, 3 and 7 days, the average forecast is within 0.03 of the share that closed and the calibration gap is at most 0.03 | "80%" has to mean about 80% |
| R4 | The 10%-to-90% range contains the outcome within 6 points of how often it claims to | The range shown to residents must be honest in both directions |
| R5 | No service with at least 200 answered requests has an average 7-day forecast more than 0.10 away from the share that closed | An acceptable average can hide a service that is badly wrong |
| R6 | At least 85% of reserved requests are supported | Already known from opening times: 90.3% |

What follows from each outcome:

- **Candidate passes all:** the candidate is released.
- **Candidate fails R2 only:** the reference is released, if it passes R1, R3, R4 and R5.
- **R5 fails for some services:** those services are released as "limited" (no forecast shown) and listed in the report. This is not a rejection of the model. If they hold more than a quarter of answered requests, no forecast is released.
- **R1, R3 or R4 fails for both models:** no forecast is released. The site shows recorded history only, and the report says so.
- **The 14-day check** (average forecast within 0.05 of the share that closed, on its own cohort): if it fails, the 14- and 30-day figures are hidden at release. The 1-, 3- and 7-day forecasts are unaffected.

Whatever happens, the result is reported as it is. Nothing about the model, its inputs, the support rule or these criteria is changed after the reserved outcomes have been read.

## 6. One evaluation, and what is stored

- `benchmarks/new_system/final_evaluation.py` is the only code that reads reserved outcomes. It records each run in `reports/final_evaluation/unlock_log.jsonl` with the time, the code version and the data version, and refuses to run a second time unless a written reason is passed, which is recorded as well.
- At release, the forecasts for every reserved case at every horizon are written to a file whose hash goes into the report. The 30-day check on 20 January scores those stored forecasts, so nothing about them can change in the meantime.
- After the evaluation the release model is refitted on all data to date with the same recipe and no re-tuning. From then on its accuracy is measured on live requests (section 7), which is the test that matters.

## 7. Promotion criteria for retraining

The model in service is the champion. A newly trained model is a challenger. Both are compared on the most recent requests whose 7-day answer is known: answered requests opened between 35 and 7 days ago. The champion is scored on the forecasts it actually logged. The challenger forecasts the same requests from the state as it stood when each arrived.

A challenger that is the same recipe refitted on newer data is promoted automatically if all of these hold. Otherwise the champion stays and an alert is raised.

| | Criterion |
|---|---|
| P1 | The data snapshot passed every check: file hashes, schema, row counts, clock guards |
| P2 | At least 3,000 requests in the comparison window |
| P3 | The challenger's primary metric is not worse than the champion's by more than 1% |
| P4 | At 1, 3 and 7 days the challenger's average forecast is within 0.03 of the share that closed |
| P5 | No service with at least 200 requests in the window has a 7-day gap above 0.10 under the challenger unless it also has one under the champion |
| P6 | The model bundle verifies against its checksums, and a fixed set of test requests returns valid, non-decreasing curves |

A challenger with a different recipe (another model family, new inputs, a changed support rule) must in addition run in shadow for at least eight weeks and beat the champion by at least 2% with a week-block interval entirely below zero. A person approves that promotion.

**Rollback.** The previous bundle is always kept. The service goes back to it, and an alert is raised, if over the last seven days and at least 1,000 answered requests with known 7-day answers the average 7-day forecast is more than 0.08 away from the share that closed. If the City's data is more than 48 hours old the product says so next to every forecast, and after 96 hours it stops showing forecasts until the feed returns.

## 8. What this plan does not cover

- Whether a closed case means a fixed problem. The data records closure only. The product reports closure and shows how often each service is closed as "Noted", meaning acknowledged with no work recorded.
- Seasonal services with no season yet in the new system, such as snow. They stay unsupported until they have their own history.
- Changes in how the City records closures. The clock guards and the weekly calibration check are the defences. Neither can tell a real speed-up from a change in recording.
