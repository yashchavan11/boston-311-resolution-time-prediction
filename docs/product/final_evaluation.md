# Final evaluation on the reserved cases

Run once, on 22 December 2026, from commit `1bc08c4`, on snapshot `20261222T165551Z`, following `evaluation_plan.md`. Machine-readable results: `reports/final_evaluation/`.

## The result in one paragraph

The model chosen on development data passed every release criterion on cases it had never seen. On the 11,905 reserved requests the product would answer, its forecasts score 0.1105 on the primary measure, against 0.1145 for the simple reference and 0.1855 for a forecast that knows nothing about the request. Its average forecast is within 2 points of what happened at 1, 3 and 7 days. One service, Illegal Graffiti, missed its own check and will show counts instead of a forecast. The largest service, Illegal Parking, passed its check by half a point, and that is the result to watch.

## What was tested

Cases opened from Monday 23 November 2026, 00:00, to the end of the data on 22 December, 08:31: **17,535 requests**. Each one was forecast from what the City had published before it was opened, by replaying the service day by day. The trees were fitted once, as of 23 November, and not touched again. Counted curves were refreshed with each day's file, as they are in service.

A forecast of "closed within 7 days" can only be checked on a request at least 7 days old, so each horizon has its own set of requests.

| Question | Requests that can be checked | Of which the product answers | Opening days |
|---|---|---|---|
| Closed within 1 day | 16,985 | 15,314 | 29 |
| Within 3 days | 16,053 | 14,427 | 27 |
| Within 7 days | 13,411 | 11,905 | 23 |
| Within 14 days | 8,995 | 7,870 | 16 |
| Within 30 days | 0 | 0 | 0 |

The 3-day and 7-day rows hold one and two requests more than the plan's table. The plan counted with data ending at 08:30. The data cutoff rule, fixed before the run, ends the data at the first whole minute after the newest event, which is 08:31.

**Primary measure:** the average squared gap between the stated chance and what happened (1 for closed, 0 for not), averaged over the 1-, 3- and 7-day questions, on the 7-day cohort. Lower is better. Always saying 50% scores 0.25.

| | Answered requests (11,905) | All requests (13,411) |
|---|---|---|
| **Chosen model:** average of the time-slot curve and trees trained on both systems | **0.1105** | **0.1182** |
| Reference: one closing curve per service, refreshed daily | 0.1145 | 0.1233 |
| No-skill baseline: one closing curve for every request | 0.1855 | 0.1973 |

## The release criteria

Each was written as pass or fail before any reserved outcome was read. "Answered requests" means supported requests in the 7-day cohort.

| | Criterion | Chosen model | Reference | |
|---|---|---|---|---|
| R1 | At least 20% better than the no-skill baseline on answered requests | 40.4% better | 38.3% better | pass |
| R2 | Not worse than the reference by more than 2%, and the interval not entirely above zero | 3.5% better. Difference −0.0040, interval −0.0072 to −0.0013 | | pass |
| R3 | Average forecast within 0.05 of the share closed at 1, 3 and 7 days | largest gap 0.020 | 0.026 | pass |
| R3 | Calibration gap across ten bands at most 0.06 | largest 0.030 | 0.037 | pass |
| R4 | The 10%-to-90% range holds the outcome within 6 points of what it claims | covers 83.1%, claims 83.2% | covers 81.5%, claims 82.9% | pass |
| R5 | No service with 200 or more answered requests is more than 0.10 off at 7 days | **Illegal Graffiti: 0.164 off** | Illegal Graffiti 0.100, Abandoned Vehicles 0.147 | fails for one service |
| R6 | At least 85% of reserved requests are supported | 90.3% | 90.3% | pass |
| 14-day check | Average forecast within 0.05 of the share closed, on its own cohort | 0.003 off, on 7,870 requests | 0.004 off | pass |

The interval in R2 comes from resampling the 23 opening days. Days in the same week share weather and staffing, so the interval is somewhat too narrow. Even so, it lies entirely below zero.

**Decision under the plan.** The chosen model is released. A service that fails R5 is released as "limited": the product shows what has happened to its recent cases and no forecast. Illegal Graffiti holds 2.0% of answered requests, far below the quarter that would have blocked the release. The 14- and 30-day figures are shown, because the 14-day check passed.

## By horizon

Answered requests, each horizon on its own cohort.

| Horizon | Requests | Share closed | Average forecast | Squared-gap score: chosen | Reference | No-skill |
|---|---|---|---|---|---|---|
| 1 day | 15,314 | 68.4% | 70.2% | 0.1322 | 0.1424 | 0.2172 |
| 3 days | 14,427 | 76.3% | 77.6% | 0.1059 | 0.1086 | 0.1819 |
| 7 days | 11,905 | 79.5% | 81.5% | 0.1033 | 0.1045 | 0.1633 |
| 14 days | 7,870 | 83.9% | 83.7% | 0.0897 | 0.0902 | 0.1367 |

The model is slightly optimistic at 1, 3 and 7 days: it says between 1.3 and 2.0 points more than happened. The gain over the reference is largest at 1 day and nearly gone by 14 days.

## By service

Every service with at least 200 answered requests in the 7-day cohort. "Off by" is the average 7-day forecast minus the share that closed. Positive means the model promised more than happened.

| Service | Answered requests | Closed within 7 days | Average forecast | Off by | Reference off by |
|---|---|---|---|---|---|
| Illegal Parking | 3,861 | 84.5% | 94.0% | **+0.095** | +0.083 |
| Litter & Debris | 1,362 | 96.9% | 92.5% | −0.045 | −0.039 |
| Missed Waste Pick-up | 735 | 98.5% | 97.4% | −0.011 | −0.019 |
| Needle Pickup | 506 | 98.6% | 98.3% | −0.003 | −0.014 |
| Street Light Outage | 456 | 21.3% | 26.2% | +0.049 | +0.074 |
| Illegal Dumping or Disposal | 374 | 99.2% | 96.7% | −0.025 | −0.037 |
| Trash Placed Out Early | 372 | 99.7% | 98.3% | −0.014 | −0.024 |
| Improper Trash Storage | 354 | 98.9% | 97.3% | −0.016 | −0.025 |
| Dead Animal General | 318 | 97.5% | 95.5% | −0.020 | −0.010 |
| Sidewalk Repair | 254 | 11.8% | 19.5% | +0.077 | +0.083 |
| **Illegal Graffiti** | 240 | 55.0% | 38.6% | **−0.164** | −0.100 |
| Abandoned Vehicles | 239 | 15.1% | 21.3% | +0.062 | +0.147 |
| Traffic Signal Request | 237 | 66.2% | 65.7% | −0.006 | −0.018 |
| Illegally Blocked Sidewalk | 234 | 84.2% | 80.8% | −0.034 | −0.043 |
| Domestic Animal Issue | 226 | 85.0% | 83.2% | −0.018 | −0.014 |
| Overflowing Trash | 224 | 96.9% | 92.8% | −0.040 | −0.041 |
| Missing / Knocked Down Sign | 219 | 49.3% | 45.0% | −0.043 | −0.045 |
| Pothole | 201 | 55.7% | 59.6% | +0.039 | +0.041 |

These 18 services hold 10,412 of the 11,905 answered requests. The other 23 answered services have fewer than 200 each and are not judged by R5.

## What this result does not show

Said plainly, because a passed test invites more trust than it has earned.

- **Illegal Parking passed by half a point.** It is a third of all answered requests. The model said 94% would close within a week and 84.5% did. The limit is 10 points and the miss is 9.5. The chosen model is slightly worse here than the reference (8.3). Parking moved to the new system in October, so its history is short, and enforcement over the Thanksgiving weeks may differ from October. It is the first number to check in monitoring, and the first service that would be limited if it drifts.
- **Small services are not checked one by one.** Among services with fewer than 200 answered requests, six with at least 35 requests were more than 10 points off: Other (163 requests, 16 points under), Street Light Other (129, 11 over), Rat Activity (123, 12 under), Park Groundskeeping (70, 11 over), Pruning Request (70, 11 over) and Tree or Stump Removal (35, 17 under). With so few cases a gap of this size can be chance, which is why the plan sets the bar at 200. It can also be real.
- **One month, and an unusual one.** The reserved period runs from Thanksgiving week to just before Christmas. It says nothing about spring, summer or snow.
- **The 30-day figure is untested on reserved cases.** No reserved case was 30 days old. It is checked on 20 January 2027 against the forecasts stored now.
- **Closed is not fixed.** Every number here is about the City recording a case as closed.
- **The pre-run review was mine alone.** Four separate reviewers were started on the evaluation code and were stopped by a usage limit before any of them reported. My own line-by-line reading of the plan against the script found one defect before the run (the calibration criterion was computed on the wrong set of requests) and I cannot rule out that a second reader would have found another.
- **Incident I1.** On 22 December a trial command built a model file whose counts included reserved outcomes. It was deleted 11 seconds later and nothing from it was displayed or used. DECISIONS.md has the full account. The selection rule and these criteria were already committed.
- **The trees saw fifteen unpublished hours.** They were fitted as of midnight on 23 November, as planned. Requests before noon that day were forecast from the file of 22 November, so for twelve hours the trees knew slightly more than had been published. The effect is on the order of a thousandth of the training rows.

## How it compares with development

| | Development folds, average | Reserved period |
|---|---|---|
| Chosen model, all requests | 0.1134 | 0.1182 |
| Reference, all requests | 0.1167 | 0.1233 |
| Chosen against reference, all requests | 2.9% better | 4.2% better |
| Chosen against reference, answered requests | 1.3% better | 3.5% better |
| Share of requests answered | 56% to 97% by fold | 90.3% |

Both models score a little worse in absolute terms than the development average, inside the range of the development folds (0.091 to 0.147). The chosen model's lead over the reference did not shrink on unseen cases. It grew.

## What is stored, and the 30-day check

`reports/final_evaluation/stored_forecasts.parquet` holds one row per reserved request: a keyed hash, the status the product would have given, and each of the three models' chances at 1, 3, 7, 14 and 30 days. It holds no case number, service, place or time. Its hash is in `summary.json`, and `unlock_log.jsonl` records the run as started and completed with a hash of every result file. The key behind the hashes is `data/ops/match_salt` on the machine that ran the evaluation. It is not in Git and must be kept: without it the stored forecasts cannot be matched to later outcomes.

On 20 January 2027 the 30-day forecasts for cases opened from 23 November to 20 December are scored against a fresh copy of the City's file. The rule, written here before any 30-day outcome exists: the 30-day figure stays in the product if the average 30-day forecast on answered requests is within 0.05 of the share that closed, the same rule as the 14-day check. If it fails, the 30-day figure is removed.

## Reproducing it

```
python benchmarks/new_system/final_evaluation.py --candidate blend_slot_curve_joint_gbm --rehearse     # development data only
python -m pytest tests/test_final_evaluation.py tests/test_holdout_lock.py -q
python -c "from b311 import holdout; print(holdout.verify_completion()['files'])"                      # the saved results are intact
```

The evaluation itself is not rerun. A second run needs a written reason and is recorded as run 2.
