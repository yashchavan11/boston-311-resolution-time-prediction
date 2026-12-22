# Benchmark: what the published 2.669 days does and does not show

The original study reports a mean absolute error (MAE) of 2.669 days for CatBoost on 2023 to 2024 cases. This document reproduces that number, measures the problems found in its features, and then defines the target the product uses instead.

MAE is the average size of the miss, in days, ignoring direction.

Everything here can be regenerated:

```bash
python benchmarks/original_study/reproduce_headline.py     # retrain the published model
python benchmarks/original_study/rebuild_from_raw.py       # rebuild the study's data with its own code
python benchmarks/original_study/rebuild_from_raw.py --fix-clock
python benchmarks/original_study/ablations.py              # remove one feature group at a time
python benchmarks/original_study/af_build.py --input march --population original   # inputs for runs A to F (see section 5)
python benchmarks/original_study/af_run.py                 # runs A to E
python benchmarks/original_study/af_population.py          # run F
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

Correcting the clock does **not** improve the score. On identical test cases and three seeds the corrected clock is worse by 0.009 days (run B in section 5), which is at the edge of the noise. I expected a gain and did not get one. The reason is that a tree model splits on thresholds and does not care whether the busy hour is labelled 4 or 9, so a constant shift loses almost nothing.

What the error did break is meaning. `is_business_hours`, `is_night` and `is_weekend` did not describe what their names say, and the same feature would have meant something different for any file on the correct clock. That matters as soon as two sources are combined or a live request is scored.

### Summary

The published number is not inflated by the leaks examined here, and it is not hurt by the clock error. Its weakness is the population it is computed on.

## 5. Controlled ablations: A to F

Section 4 removed feature groups. This section corrects them, one at a time and together, and then changes the data and the population, so that each cause is measured separately.

**How the runs are made comparable**

- Same model and settings as the published result: CatBoost, absolute-error loss on log days, 1,000 rounds, the 99 published inputs.
- Three random seeds per run. A case's error is averaged over the seeds before anything is compared.
- **Same test cases for runs A to E:** the 403,795 cases present in the test set of all three inputs (the March files, the March files with the clock corrected, and the City's re-issued files).
- Differences are paired, with a 95% interval from a bootstrap over 106 calendar weeks.
- Nothing in `src/` is changed. Corrected inputs are computed beside the originals (`benchmarks/original_study/corrected.py`, 20 tests). My re-implementation of the study's category statistics reproduces the study's own saved values to within 1e-13 when nothing is held out, which is the check that the corrected versions differ only where intended.

**How much is noise.** Seeds differ by up to 0.004 days for the published setup and by up to 0.06 for some variants. The GPU is also not bit-reproducible: the same configuration run twice gave 2.669 and 2.673 on the full test set. The intervals below cover the choice of test weeks only. Any difference under about 0.01 days should be read as no difference.

### The six runs

| Run | What changes | MAE, same 403,795 cases | Against A (95% interval) |
|---|---|---|---|
| A | Nothing. Original code, original timestamps | 2.655 | |
| B | Timestamps corrected | 2.664 | +0.009 (+0.006 to +0.012) |
| C | Every leakage path corrected | 2.635 | −0.020 (−0.034 to −0.005) |
| D | Timestamps and leakage paths corrected | 2.641 | −0.014 (−0.027 to −0.0005) |
| E0 | Original code on the City's re-issued files | 2.692 | +0.037 (+0.026 to +0.049) |
| E | Corrected code on the re-issued files | 2.674 | +0.019 (−0.002 to +0.042) |

On its own full test set of 409,130 cases, run A scores 2.669 to 2.673, the published 2.669.

What this says:

- **The published number was not inflated by leakage.** With every path corrected the error is 0.8% lower, not higher. The corrections are worth having for their own sake. They do not change the headline.
- **The clock error cost nothing measurable** (B), and still costs nothing once the leaks are fixed (D against C: +0.006).
- **The data version matters more than either.** The same code on the same 403,795 cases is 0.03 to 0.04 days worse on the re-issued files (E0 against B: +0.028, interval +0.018 to +0.040). The corrected code is hit by the same amount (E against D: +0.033).

### One leakage path at a time

Each row corrects one path and leaves the rest as published.

| Path | Correction | MAE | Against A (95% interval) |
|---|---|---|---|
| Target encoding uses a row's own outcome | Out of fold: a training row's value comes from the other four fifths of the training set | 2.662 | +0.007 (+0.004 to +0.009) |
| Historical averages and percentiles, same problem | Out of fold | 2.658 | +0.002 (0.000 to +0.004) |
| Department velocity | Mean duration of cases *closed* in the 7, 14 or 30 days before the opening day | 2.636 | −0.020 (−0.036 to −0.003) |
| Backlog adds a whole day's openings and counts filtered cases only | Cases open at the moment of opening, all cases | 2.710 | +0.055 (+0.045 to +0.065) |
| Same, counting only cases opened in the last 90 days | | 2.679 | +0.023 (+0.017 to +0.030) |
| Workload counts follow the outcome filters | All arrivals | 2.658 | +0.003 (0.000 to +0.006) |
| Training uses labels not yet known at the training date | Drop the 1,514 training cases that closed after 1 January 2022 | 2.664 | +0.009 (+0.003 to +0.016) |
| **All of the above** | | **2.635** | **−0.020 (−0.034 to −0.005)** |

- **The own-outcome leak is real and small.** Removing it changes the score by 0.002 to 0.007 days. With 1.2 million training rows spread over a few hundred categories, one row's own outcome barely moves its category's average.
- **Velocity is the one correction that helps.** As published it was noise (section 4). Computed from closures that had already happened, it carries real signal.
- **The corrections do not add up.** The six single changes sum to +0.056. All six together give −0.020. The backlog shows why. Corrected alone it costs 0.055, because the honest count includes every case that never closed and so climbs year after year (in the re-issued files, a median of 2,700 open cases per department in 2015 and 26,800 in 2024), which leaves the test years outside anything seen in training. Corrected together with velocity it costs nothing (2.637 against 2.636 for velocity alone). A single-path number shows how sensitive the model is to that input. It is not that input's share of the total.
- **The limited backlog (last 90 days) is better alone and no better in combination** (+0.008 against the full correction, interval +0.001 to +0.014). I kept the plain correction in run C, because choosing between variants by test score would be tuning on the test set.

### Leak removed, or rebuilt in time order: two different corrections

For the category statistics there are two ways to be correct, and they give different answers.

| | Target encoding | Historical aggregates | All paths |
|---|---|---|---|
| As published | 2.655 | 2.655 | 2.655 |
| Out of fold (leak removed, design unchanged) | 2.662 | 2.658 | 2.635 |
| Rebuilt in time order (a row sees only cases closed before its opening month) | 2.731 | 2.711 | 2.701 |
| Time order, frozen at the training date for test rows | 2.712 | 2.729 | 2.693 |

Strict time order costs 0.05 to 0.08 days. The reason is not the leak. In 2015 a time-ordered statistic has almost no history behind it, so the early training rows carry noisy values, and the model learns to trust the input less than it deserves in the test years, where the same statistic is well estimated. The published design gives every category one stable number, which also works as a label for the category.

So "use only earlier data" is the right rule for a system that runs forward in time, and it has a price in the first years that an out-of-fold fix does not pay. The product is built in time order throughout, because it has to run that way.

Time order also has an advantage the common test cases cannot show. On the re-issued files' full test set of 457,965 cases the time-ordered version scores 3.066 against 3.164, because its statistics keep updating and pick up the 54,170 cases the City added.

### E: what "updated historical data" changes

Two things, measured separately.

**The test population grew.** The re-issued files contain 54,170 test cases that were not in the common set, mostly bulk item and mattress pickups. The model has never seen their like in training, and its error on them is 6.8 to 6.9 days. So rerunning the published pipeline today gives **3.19 days, not 2.67**, with no change to the code (3.185 with the 102 inputs the study's own selection rule would pick on these files, where three district columns happen to be numeric).

| Scored on | Original code | Corrected code |
|---|---|---|
| Same 403,795 cases as run A | 2.692 | 2.674 |
| The 54,170 added cases | 6.886 | 6.795 |
| Full test set of the re-issued files (457,965) | 3.187 | 3.164 |

**The same cases look different.** For identical test cases, some inputs changed between the two versions of the files (`af_reissue_input_changes.csv`):

- the reporting channel changed for 41% of them, which moves the five inputs built on it by 0.5 to 1.6 standard deviations;
- backlog and workload counts rose (for example the average count of open cases in a department from 848 to 1,210), because they are counted over a population that grew;
- the velocity constants changed for every case, since each is a single number per request type taken from the last training rows.

Request type, subject and queue did not change for any case. A benchmark whose inputs shift when the publisher re-issues its files is not stable, and that is a separate finding from any leak.

### F: revised outcome and censoring

Everything in F uses the corrected implementation on the re-issued files.

**F1. Who is in the benchmark.** The same model design, trained and scored under four rules for which closed cases count.

| Population rule | Test cases | MAE on its own test cases | MAE on the 287,463 cases every rule keeps | Against the study's rule, same cases |
|---|---|---|---|---|
| The study's rule | 457,965 | 3.163 | 2.937 | |
| Also drop closures written as "Noted" | 364,167 | 3.538 | 2.937 | −0.001 (−0.008 to +0.006) |
| No filter on the closure note at all | 523,007 | 3.659 | 2.991 | +0.054 (+0.036 to +0.073) |
| Product definition: resolved, noted or no reason given; hand-offs, duplicates and invalid cases are not closures | 446,296 | 3.299 | 2.947 | +0.010 (−0.004 to +0.024) |

The headline moves from 3.16 to 3.54 or 3.66 depending on the rule. On the same cases the models are almost identical. The rule changes *which cases are scored*, not how well any case is forecast. Dropping "Noted" closures raises the error because those are quick, easy cases, 20% of the study's test set.

**Who the published number leaves out.** All 614,547 cases opened in 2023 and 2024 in the re-issued files:

| | Cases | Share |
|---|---|---|
| Kept by the study's rule | 457,965 | 74.5% |
| of which closed as duplicate, invalid, transferred, referred or automated | 76,704 | 12.5% |
| Never closed | 68,605 | 11.2% |
| Closed after more than 90 days | 22,935 | 3.7% |
| Closed within 90 days, dropped by the note filter | 65,042 | 10.6% |

One request in four is not in the benchmark. One in six of those that are in it was closed without anything being resolved under that case number. Counting only resolved, noted or unexplained closures, 62.9% of all requests were closed within 7 days and 69.7% within 30.

**F2. Scoring every case.** A request filed today may be one of the cases no rule keeps, so the honest test scores all 614,547. Error in days is undefined for a case that never closes. Two measures that are defined for every case are used instead: the time to closure capped at 30 or 90 days ("how many of the next 30 days was the case still open?"), and yes or no at each horizon.

Two things are varied independently: whether the model learns from closed cases only or from every case old enough for its first 90 days to be known at the training date, and whether "closed" means any closure or the product's definition.

| Learns from | "Closed" means | Capped at 30 days | Capped at 90 days |
|---|---|---|---|
| *Scored against any closure* | | | |
| Closed cases only (run E) | any closure | 6.25 | 15.82 |
| Every case | any closure | 5.13 | 13.58 |
| *Scored against the product's definition* | | | |
| Closed cases only (run E) | any closure | 9.00 | 26.00 |
| Closed cases only | product definition | 9.11 | 26.10 |
| Every case | any closure | 7.14 | 22.34 |
| Every case | product definition | **5.03** | **17.00** |

- **Run E's 3.16 days becomes 15.8** when every case is scored against the study's own notion of closed, capped at 90 days. On the 156,582 cases the rule drops, it forecasts 3.6 days on average and the capped truth is 55.6.
- **Learning from every case is the large effect**: −18% at 30 days under the study's notion of closed (−1.12 days, interval −1.18 to −1.06), and −45% under the product's definition (−4.08, interval −4.22 to −3.92).
- **Changing the definition alone, while still learning from closed cases only, does nothing** (+0.11). A model that has never seen an unclosed case cannot learn that some cases do not close, however the closed ones are labelled.

The same comparison as yes-or-no forecasts, same inputs, same classifier, all 614,547 cases:

| Horizon | Share that closed | Closed-only model says | Brier | All-case model says | Brier | Change |
|---|---|---|---|---|---|---|
| 1 day | 49.0% | 67.5% | 0.201 | 54.1% | 0.136 | −33% |
| 3 days | 56.7% | 79.7% | 0.225 | 62.2% | 0.127 | −44% |
| 7 days | 62.9% | 87.1% | 0.248 | 65.2% | 0.105 | −58% |
| 14 days | 66.7% | 91.8% | 0.259 | 68.8% | 0.103 | −60% |
| 30 days | 69.7% | 95.4% | 0.264 | 71.3% | 0.097 | −63% |

A model trained on closed cases says 95% of requests are closed within 30 days. 70% are. Its Brier score at 7 days, 0.248, is the score of answering 50% to everything.

Two cautions. The transportation department stopped recording many closures in June 2024, and 48,145 of the scored cases are its cases from that period. Excluding them changes no conclusion (the gain from learning on every case becomes 50% instead of 45%). And the study's inputs include the queue a case was routed to, which is decided after a request is filed. The product does not use it.

**A mistake of mine in this experiment.** My first all-case table gave out-of-fold statistics to training cases the population rule kept and the plain training-set statistic to those it dropped. The two differ in the last digits. The model learned to read off which cases had been kept, which is the outcome, stopped improving after its first tree and forecast 44% where 63% closed. Every training case now gets out-of-fold statistics, and a test fails if rows with and without a usable label can be told apart by their values (`test_statistics_do_not_reveal_which_training_rows_had_a_usable_label`).

### What the six runs say together

| Question | Answer |
|---|---|
| Was 2.669 inflated by leakage? | No. Correcting every path gives 2.635 on the same cases |
| Did the clock error matter? | Not to the score: +0.009 |
| Does 2.669 survive the City's re-issue of its files? | No: 3.19 with the same code, because 54,170 cases were added to the test years |
| Does it describe requests in general? | No. It covers 74.5% of them, and scored on all of them the same model is off by 15.8 days where it reported 3.2 |
| What fixes that? | Learning from every case, not only the closed ones: 45% lower error on the capped time, 58% lower Brier score at 7 days |

## 6. The target the product uses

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

## 7. Features available when the resident asks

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
