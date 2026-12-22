# Benchmark: what the published 2.669 days does and does not show

The original study reports a mean absolute error (MAE) of 2.669 days for CatBoost on 2023 to 2024 cases. This document reproduces that number, measures the problems found in its features, and then defines the target the product uses instead.

MAE is the average size of the miss, in days, ignoring direction.

Everything here can be regenerated:

```bash
python benchmarks/original_study/reproduce_headline.py     # retrain the published model
python benchmarks/original_study/rebuild_from_raw.py       # rebuild the study's data with its own code
python benchmarks/original_study/rebuild_from_raw.py --fix-clock
python benchmarks/original_study/ablations.py              # remove one feature group at a time
```

The study's own files in `data/processed/`, `models/` and `results/` are never modified. Rebuilt data goes to `outputs/original_study/` and summaries to [`reports/original_study/`](../../reports/original_study/).

## 1. The number reproduces

| Check | Result |
|---|---|
| Rebuild the processed data from the March 2026 raw files with the study's unmodified code | Filter counts, split sizes and the feature list match the README. All 99 feature columns are identical, value for value, in train, validation and test. |
| Retrain CatBoost with the published settings, on GPU as published | **2.673 days**, against 2.669 published. The gap is 0.004 days, about 5 minutes. |
| Same on CPU | 2.689 days. CatBoost uses a different method for this loss on CPU. |
| Three random seeds on GPU | 2.669 to 2.673. Run-to-run noise is about 0.004 days. |

So the published result is what the committed code produces from the files it used. Any difference smaller than about 0.005 days between two variants below is noise.

One detail: every run stopped at the limit of 1,000 rounds without the early-stopping rule triggering, so the published model was still improving slowly when training ended.

## 2. What the number measures

The 409,130 test cases are not "requests filed in 2023 and 2024". They are the requests that:

- were closed by March 2026 (7.9% of all 2015 to 2024 cases were not);
- closed within 90 days (129,876 closed cases took longer and were removed);
- did not have the words "Administratively Closed" or "Case Noted" in their closure note.

Each rule looks at the outcome, which nobody knows when a request is filed. A forecast for a new request cannot be restricted to "requests that will close within 90 days". So 2.669 is the error on cases that turned out well, not the error a resident would experience.

Three more facts about that test set, all measured on the study's own inputs:

- **22.9% of it are "Noted" closures.** The filter removed notes containing "Case Noted" but kept 93,767 test cases whose note says "Noted", the same outcome written by a different route. The README says administrative closures were excluded.
- **About 75,000 cases are missing from it.** Bulk item and mattress pickups from 2023 and 2024 were absent from the March 2026 files and were added by the City in September.
- **The transportation department stopped recording many closures in June 2024.** Its cases are mostly parking enforcement. In the City's current files, between 14% and 47% of each month's cases from June to December 2024 show no closure, against about 1% before. Only the part that did get a recorded closure is in the test set.

A new score on a different set of cases cannot be compared with 2.669. Nothing later in this project claims to beat it.

## 3. Where the error comes from

The brief asked to verify that cases lasting over 30 and up to 90 days account for about 49% of total absolute error. A bucket's share is `count × bucket MAE` divided by the same sum over all buckets.

| Model | Cases lasting over 30 days | Share of cases | Share of total absolute error |
|---|---|---|---|
| Published Step 7 table (tuned LightGBM) | 14,395 | 3.52% | **48.98%** |
| CatBoost MAE, recomputed | 14,394 | 3.52% | **48.24%** |

Half of the headline number is decided by one case in twenty-eight. Those cases are in the test set only because the 90-day cap, an outcome rule, let them in and kept longer ones out.

The model also runs low on purpose. Its average error with sign is −1.4 days: it predicts a typical (median) duration, which for a quick-closing service is a few hours, and is then far off for the slow minority. That is the right way to minimise MAE and the wrong thing to tell a resident. It is the reason the product reports chances by horizon instead of one number.

## 4. The five risks in the feature code

Each risk named in the brief was checked on the study's saved features. "Published model" below means CatBoost MAE with all 99 features. Differences are on the same 409,115 test cases, with a 95% interval from a paired bootstrap over 106 calendar weeks (explained in `b311/stats.py`).

| Risk | What the code does | Measured effect |
|---|---|---|
| **Department velocity uses outcomes grouped by opening date** | It averages the durations of cases opened the same day, including the case itself. Correctly aligned, that value correlates 0.63 with the target in training. But a second bug scrambles it: rolling means are computed per group and written back into a table sorted by date, so each row gets another group's number. | The saved value equals the intended one in **0.00%** of training rows (correlation 0.012). In test every request type has one constant. Removing all 10 velocity features changes MAE by −0.009 days (−0.015 to −0.001). They are noise. The leak that would have inflated the result was cancelled by the alignment bug. |
| **Backlog adds a whole day's openings** | Every request in a neighborhood on a given day gets the same backlog, whatever its time, and only cases that survived the outcome filters are counted. | Removing the backlog features costs +0.013 days (+0.008 to +0.018), 0.5% of the error. A small real signal. |
| **Workload counts follow the outcome filters** | Previous-day and previous-week counts include only cases that later passed the filters. | Removing them: −0.003 days (−0.007 to +0.001). No measurable contribution. |
| **Target encoding and historical averages use a row's own outcome** | Category averages are computed on the training set and applied to the same rows. | The type encoding correlates 0.62 with the target in training and 0.48 in test. Part of the gap is the row seeing itself. It affects training rows only, so it wastes model capacity instead of inflating the test score. |
| **Walk-forward reuses engineered data** | The three yearly folds reuse features fitted once on 2015 to 2021, and train without early stopping. | The walk-forward numbers are a stability check of one model family, not independent refits. |

Removing velocity, backlog and workload together (84 features left) gives 2.678 against 2.673: a difference of +0.005 (−0.003 to +0.014), which is noise. The three families described in the README as district backlog, department velocity and workload proxies contribute nothing measurable. The result rests on the request-type encodings and the calendar.

### The clock error

The March 2026 files carried timestamps 4 or 5 hours early (see the data audit). Rebuilding the whole pipeline on corrected times, and checking the correction against the City's re-issued files (equal within one second for 99.9% of cases):

| | Published inputs | Corrected clock |
|---|---|---|
| Busiest opening hour in the test set | 4 am | 8 am |
| Requests between midnight and 6 am | 30.0% | 4.0% |
| Flagged as business hours | 38.0% | 51.6% |
| MAE, three seeds | 2.669 to 2.673 | 2.675 to 2.679 |

Correcting the clock does **not** improve the score. The difference is +0.002 to +0.006 days, inside or just above the noise. I expected a gain and did not get one. The reason is that a tree model splits on thresholds and does not care whether the busy hour is labelled 4 or 9, so a constant shift loses almost nothing.

What the error did break is meaning. `is_business_hours`, `is_night` and `is_weekend` did not describe what their names say, and the same feature would have meant something different for any file on the correct clock. That matters as soon as two sources are combined or a live request is scored.

### Summary

The published number is not inflated by the leaks examined here, and it is not hurt by the clock error. Its weakness is the population it is computed on.

## 5. The target the product uses

The resident asks: "If I report this issue in my neighborhood now, when is the City likely to close the case?"

| | Definition |
|---|---|
| **Prediction instant** | The moment the case is opened. |
| **Event** | The City records the case as closed, and the closure is not a hand-off. Closures recorded as Resolved or Noted count, as do the 2% with no reason stated. |
| **Competing event** | The case is closed as transferred (or, in legacy data, duplicate, invalid, referred or automated). The request has left this case record and cannot be followed. For every horizon the answer for such a case is "not closed". It is never counted as a success and never dropped. |
| **Still open** | Known to have lasted at least as long as it has been watched. Kept, with exactly that information. |
| **Horizons** | Closed within 1, 3, 7, 14 and 30 days. |
| **Who counts for a horizon** | Every case opened at least that many days before the end of the data. The rule looks at the calendar only. |
| **Eligibility** | Every case with a known service. No rule uses the outcome. |
| **"Noted" and "Resolved"** | Both are closures. The product also shows how often each service is closed as Noted, because Noted means acknowledged, not repaired. |
| **Reopened cases** | The City publishes only the latest state, so history cannot show an earlier closure of a reopened case. 4 of 2.5 million cases went from closed to open between the two file versions. Going forward, the monitoring pipeline records the first closure it sees. |

### Why "who counts" must ignore the outcome

My first version of the labelling code kept every case whose answer was already known. Among cases opened three days ago, the ones that had closed had a known answer to the 7-day question (yes) and the open ones did not. Keeping the known ones fills the sample with fast cases. A test for this now fails if a cohort is split by outcome (`test_whether_a_case_counts_depends_on_the_calendar_not_the_outcome`).

### Two ways to learn from it

- **Fixed horizon.** For one horizon, take the cases old enough and fit a yes/no model. Simple. A case opened yesterday teaches it nothing about the 7-day question, and separate models can contradict each other (a higher chance at 3 days than at 7).
- **Time to event.** Cut time into intervals. For each interval a case entered and was watched through, record whether it stayed open, closed, or left by a competing event. Estimate the chance of closing in each interval, then chain them into a curve. A case opened yesterday still contributes its first day, and one curve answers every horizon consistently.

A check on simulated cases with a known answer (`test_estimator_recovers_a_known_curve`): the interval method recovers the true closing curve to within about one percentage point when cases are watched for random lengths of time. Using only the cases that closed overstates the 7-day closing share by more than three points on the same data.

## 6. Features available when the resident asks

Only three kinds of input exist: what the resident says (issue type, neighborhood), the clock, and the state of the 311 system as last published by the City.

The City exports once a day with events up to about 08:30. The rule (`b311/features.py`): a request at or after noon uses the state as of 08:30 that day; a request before noon uses 08:30 the previous day. A 9 am request therefore cannot see a 4 pm arrival, and nothing after a request can reach its features.

| Feature group | Source | Known when |
|---|---|---|
| Issue type, neighborhood | The resident | At the request |
| Hour, weekday, weekend, holiday, season | The clock | At the request |
| Open cases, arrivals and closures in the last 7 and 28 days, by service, by neighborhood and overall | City export | Up to the information cutoff, 3.5 to 27.5 hours before the request |
| Share closed within h days, by service | City export | Uses only cases opened at least h days before the cutoff |
| Days of history for the service | City export | Cutoff |

All arrivals count, whatever happened to them later. Not used: department, team, the City's target date, the reporting channel, anything from the closure.

Assumption that cannot be verified from final snapshots: a case's service and neighborhood at opening are the ones published now. Between two file versions nine months apart, request type changed for 0 of 2.5 million cases.

### Regression tests

`tests/test_target_and_features.py` and `tests/test_models_and_scoring.py` build a history, add a 9 am request and a 4 pm request on the same day, and then:

| Change made after the 9 am request's cutoff | Required | Result |
|---|---|---|
| Move the 4 pm request, add 300 arrivals that afternoon, add later cases | Features of the 9 am request identical | Pass |
| Change the 9 am request's own outcome: quick, slow, transferred, never closed | Features identical | Pass |
| Rewrite every closure after the cutoff | Features identical | Pass |
| All of the above, with a model fitted once and frozen | Forecast identical, bit for bit | Pass |
| Shuffle the input rows | Features identical | Pass |
| Service never seen before | Counts zero, shares fall back to the overall share, history reported as unknown | Pass |
| Neighborhood missing | Neighborhood numbers missing, service numbers present | Pass |
| Case opened or closed exactly at a cutoff | Not counted until the next cutoff | Pass |
| A week with no events for a service | Count is zero | Pass |
| Data stopped two days ago | Not zero: the last valid state is used and its age is reported | Pass |
| Replay history from a later snapshot | Same features as the live service would have computed from the snapshot of that day | Pass |

A first version of the as-of view failed its own test: it hid a later closure time but still showed the case's published status as "Closed". The published status is a fact about the future.
