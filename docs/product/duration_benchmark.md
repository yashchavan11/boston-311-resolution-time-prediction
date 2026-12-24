# Duration benchmark: the original regression approach against the survival approach, on the same requests

The original study predicts one number: how many days a case will take. The product predicts a closing curve: the chance that a case is closed by each moment. The study is scored in days and the product in Brier scores, so the two had never been compared on the same requests by the same rule. This benchmark does that.

Everything here uses development data only: new-system requests opened before 23 November 2026, with every later closure hidden. No reserved case was read, and nothing about the released model changes.

```bash
python benchmarks/duration/run.py      # every contender forecasts the same 63,012 requests (about an hour and a half on a shared PC)
python benchmarks/duration/score.py    # writes the tables of reports/duration_benchmark/
python -m pytest tests/test_duration_benchmark.py tests/test_duration_report_rule.py -q    # 94 tests
```

Nothing here describes fewer than 11 requests. The rule was strengthened on 23 December 2026, after these tables were first published: a count from 1 to 10 is written as "under 11", and a share is left empty when its numerator, or what is left of its group, is from 1 to 10. `score.py` produced the tables again through that rule on 24 December (`benchmarks/duration/report_rule.py` classifies every column). One cell of the 13 tables is held back, a share that was within ten requests of 100% in `yes_no_by_horizon.csv`. No figure on this page comes from it, and no other number changed. `score.py` no longer prints the tables: read the files.

## The result in one table

Lower is better in every column. The scores are explained in section 5. "All requests" are the 57,721 development requests old enough for a 7-day answer and the 42,751 old enough for a 30-day answer.

| | Typical miss, capped at 7 days | Typical miss, capped at 30 days | Distribution score, 7 days | Distribution score, 30 days |
|---|---|---|---|---|
| Original regression, adapted to today's inputs | 1.46 days | 5.65 days | 1.46 | 5.65 |
| Strong regression baseline | 1.16 days | 4.66 days | 1.16 | 4.66 |
| **Selected survival ensemble** | **1.10 days** | **4.54 days** | **0.81** | **3.22** |
| Service curve, recounted daily (statistical baseline) | 1.15 days | 4.61 days | 0.84 | 3.28 |

"Typical miss" is the mean absolute error (MAE) of each model's middle estimate.

Four things to take from it.

1. **The original approach is clearly worse once every request counts.** Its typical miss is 32% larger than the ensemble's at 7 days and 24% larger at 30 days (differences of 0.36 and 1.11 days, intervals 0.31 to 0.40 and 0.97 to 1.24). It is worse in every fold. It learns only from cases that closed, so it answers "within a day" for four requests in five, and is wrong by nearly the whole cap for the one request in six that is not closed within a month.
2. **Most of that gap is not "survival against regression".** A regression that learns from every case, with a capped target, closes 83% to 89% of the gap. Its typical miss is about 5% above the ensemble's at 7 days and 3% above at 30 days. On the requests the product answers the two are 2.5% and 0.9% apart, and at 30 days the interval includes zero. What matters for a single number is which cases the model learns from, far more than the kind of model.
3. **What a curve adds is the split.** Seven requests in ten close within a day and about one in six is not closed within a month. No single number can say that. Scored as distributions, the ensemble is 31% better than the strong regression and 43% to 45% better than the original approach. Its ranges also hold what they claim (covers 86%, claims 84%), where the regression's range covers 75% to 78% against a claim of 82%.
4. **The simple counting baseline is hard to beat.** The ensemble's typical miss is 4% smaller than the service curve's at 7 days and 1.6% at 30 days. That is the same order of gain the product experiments found in Brier scores (2.9%).

**None of these numbers can be set beside the published 2.669 days.** Section 1 says why. Section 7.7 shows the trap: on cases that closed, which is how 2.669 was computed, the original approach looks best of the four (1.31 days against 2.03 for the ensemble). The ranking reverses when no request is left out.

## 1. Why this is not a comparison with 2.669

| | The published 2.669 days | This benchmark |
|---|---|---|
| System and period | Legacy system, cases opened in 2023 and 2024 | New system, requests opened 3 August to 22 November 2026 |
| Who is scored | Cases closed by March 2026, within 90 days, without two kinds of administrative note: 74.5% of requests | Every request old enough by the calendar: 100% |
| A case still open | Left out | Counted, at the cap |
| A case closed as a hand-off, duplicate or invalid | Counted as a closure: one in six of the cases it keeps | Counted as never closed |
| What is scored | Days from opening to closure | Days of the first 7 (or 30) during which the case was not yet closed |
| Inputs | 99, including the queue, the department, the reporting channel and coordinates, none known when a resident asks | The product's: issue type, neighborhood, clock, published state of the system |
| Time splits | One: train 2015 to 2021, test 2023 to 2024 | Eight rolling folds, each forecast made only from what had been published |

A lower or higher number here says nothing about 2.669, in either direction. The study's result stays what [benchmark.md](benchmark.md) established: reproducible at 2.669 to 2.673 days on its own files, not inflated by leakage, and computed on the three requests in four that turned out well.

## 2. What is held identical

**The same requests.** The test windows of the eight rolling development folds: every new-system case opened from 3 August to 22 November 2026, 63,012 requests. No request is left out for how it ended.

**The same moment and the same information.** For each fold a model is fitted on what was known on the fold's Monday and forecasts the requests of the next 14 days. A forecast may use only what the City had published before that request arrived (the information cutoff of [benchmark.md](benchmark.md), section 7). Training outcomes are the ones known on the training date: a case opened three days earlier and still open is "open for three days so far", whatever happened to it later.

**The same inputs.** Every trained contender gets the product's 51 inputs and nothing else: issue type, neighborhood, ten clock features, and the published state of the system (open cases, recent arrivals and closures, recent closing shares).

**The same pool of training rows.** New-system cases plus the 568,271 mapped legacy cases, with an input that says which system a row came from, exactly as the released model's trees use them (`b311.pooled`). Each regression is also run on new-system rows alone, to show what the legacy rows are worth to it.

**One thing is not identical, on purpose.** The two counting models are recounted at every daily publication, as they are in service. The trained models are fitted once per fold and held for two weeks. Two extra rows measure that difference instead of hiding it: the service curve counted once per fold, and the ensemble's trees alone, which are trained and frozen exactly like the regressions.

**A check that the ensemble here is the released one.** The ensemble, its two halves and the service curve were regenerated by this benchmark through the release code. All 63,012 forecasts equal the forecasts stored when the model was selected, at every point of the curve, with a largest difference of zero (`stored_forecast_check.csv`).

## 3. The outcome every forecast is scored on

A duration exists only for a case that closed. Scoring durations therefore means scoring closed cases, and that choice decides the result before any model is fitted. So the benchmark scores a quantity that exists for every case.

**Capped time to closure.** Pick a cap, 7 or 30 days. The capped time is the number of those days during which the case was not yet closed.

- Closed after 2.5 days: 2.5.
- Closed after 40 days, with a cap of 30: 30.
- Still open: the cap. This is how a censored case is handled. Censored means we stopped watching before the case closed, so its duration is unknown. Its capped time is not unknown: it was open for all of the first 30 days.
- Handed to another record ("Transitioned"): the cap. A hand-off is a competing event: it ends the case without the event we forecast, and what happened afterwards cannot be followed. Under this case number the request was never closed, so it was "not yet closed" for all 30 days. It is not dropped, and it is not counted as a quick closure.

**Who is scored.** Every request opened at least 7 (or 30) days before the end of development. The rule looks at the calendar and nothing else. For those requests the capped time is fully known, so the scores need no statistical correction for censoring.

Why the rule must ignore the outcome: among requests opened three days before the data end, the ones that already closed have a known capped time and the rest do not. Keeping the known ones would fill the sample with quick cases. A test pins this (`test_whether_a_case_counts_depends_on_the_calendar_not_on_how_it_ended`).

| | Cap 7 days | Cap 30 days |
|---|---|---|
| Requests scored | 57,721 | 42,751 |
| Opened | 3 August to 15 November (15 weeks) | 3 August to 24 October (12 weeks) |
| Closed within the cap | 79.6% | 83.2% |
| Handed off within the cap | 3.0% | 3.5% |
| Still open at the cap | 17.3% | 13.4% |
| Average capped time | 1.90 days | 6.05 days |
| Median capped time | 0.49 days | 0.52 days |
| Of which the product would have answered | 45,827 (79%) | 37,203 (87%) |

The average and the median are the whole difficulty in miniature. Half of all requests are closed within twelve hours, and the average at the 30-day cap is six days, because one request in six sits at the cap.

Coverage matters next to accuracy, so every table is also given for "answered requests": the ones the product would have answered on the day (status "supported"). On the others it shows counts or nothing.

## 4. The contenders

| | What it is | Learns from | Gives |
|---|---|---|---|
| **Original regression, adapted** | CatBoost with the published settings (1,000 rounds, depth 8, absolute error on log days) | Cases closed within 90 days, as known on the training date | One number of days |
| **Strong regression baseline** | LightGBM on the time to closure capped at 7 and at 30 days. Three models give a low, middle and high estimate, a fourth the average | Every case whose first 7 (or 30) days are known on the training date | A middle and an average estimate, and a range |
| **Selected survival ensemble** | The released model: the average of the time-slot closing curve and survival trees fitted on both systems | Every case, for as long as it has been watched | A closing curve |
| **Service curve, recounted daily** | One closing curve per service, by counting. The reference of every product experiment | Every case, for as long as it has been watched | A closing curve |

### How the original approach was adapted

The study's code is untouched (`src/`, `scripts/`). The benchmark uses a copy of its method (`benchmarks/duration/models.py`, `ClosedCaseRegressor`).

| Kept from the study | Why |
|---|---|
| Learn only from cases that closed within 90 days | This is the approach. It is what the benchmark measures |
| Predict the logarithm of the duration, minimise the absolute error | So the number it gives is the typical duration of a case that closes |
| CatBoost, 1,000 rounds, depth 8, learning rate 0.05 | The published settings. The study's early stopping never triggered, so 1,000 rounds is what it ran |

| Changed | Why |
|---|---|
| Inputs: the product's 51, not the study's 99 | The queue, the department, the reporting channel and coordinates are not known when a resident asks. Each family of the study's features has a counterpart: its category averages (recent mean log duration and closing shares per service), its velocity (closures in the last 7 and 28 days), its backlog (open cases now) and its workload (recent arrivals) |
| Category statistics built by CatBoost itself | The study's averages saw each row's own outcome. CatBoost's keep a row's outcome out of its own inputs |
| "Closed" means resolved, noted or no reason given. A hand-off is not a closure | The same event the other contenders are scored on. This favours the original approach: it is trained toward the outcome it is scored on |
| Outcomes as known on the training date | A model that runs forward cannot know closures that have not happened |
| Mapped legacy rows added, with the source input | The same pool of rows as the ensemble's trees. It helps: see section 7.6 |
| Eight rolling folds instead of one split | The same splits as every contender |

Three variants check that these choices do not decide the result: new-system rows only, LightGBM instead of CatBoost, and learning only from cases opened at least 90 days before the training date, so that "closed within 90 days" is known for every one of them.

### How the strong regression baseline was built

It keeps the regression framing and fixes what regression can fix.

- **It learns from every case.** Its target is the capped time, so a case still open after the cap, or handed off, teaches it "at least the cap". A case too recent for the cap is left out by the calendar, whatever happened to it.
- **One model per statistic.** A model that minimises the absolute error learns the median, which is what MAE rewards. A model that minimises the squared error learns the average, which is what RMSE and bias reward. The baseline has both, and each score uses the one that suits it.
- **A range that is adjusted to cover what it promises.** The low and high estimates are fitted on older cases and then widened or narrowed on the newest quarter of new-system cases, until the range would have covered 80% of them. This is conformalized quantile regression (Romano et al., 2019).
- **The survival trees' settings.** Same library, same tree settings, same 400 rounds, same rows, same inputs as the ensemble's trees. The only difference between the two is the question the trees are asked.
- **No tuning on the test windows.** The number of rounds was checked on training data only: on the newest two weeks of two folds' training cases, anything between 100 and 1,200 rounds changes the error by less than 1.5%.

## 5. The scores, and where a common comparison is valid

| Score | Plain meaning | Valid for all four? |
|---|---|---|
| **MAE of the middle estimate** | The typical miss, in days, of each model's median, capped | Yes |
| **Median absolute error** | The miss that half of the forecasts stay under | Yes |
| **RMSE** | Like MAE, with large misses counted more heavily | Yes, with a caveat: it rewards an average estimate, and the original approach has none |
| **Bias** | The average miss with its sign. Negative means the model says "sooner" than happened | Yes, same caveat |
| **Distribution score** | How well the whole forecast matches what happened, in days (see below) | Yes. For a single number it equals its absolute error |
| **Closed within h days? (Brier score)** | The squared gap between a stated chance and what happened | Only by reading a number as a certain yes or no |
| **Log loss and calibration** | Whether "80%" means 80% | No. A single number states no chance. Curves only |
| **Range coverage** | How often the stated range holds the outcome | Curves and the strong regression. The original approach gives no range |
| **MAE on closed cases** | The study's kind of score | It can be computed. It is not a measure of live accuracy for any of them |

**Middle and average.** A curve gives both: its median (the day by which half are expected to be closed), and its average (the expected number of the first 30 days spent not yet closed, which is the area above the curve). A median is expected to run low on bias, because a few very long cases pull the average up and not the median. That is not a fault of a median. It is the reason a single typical duration is the wrong thing to show a resident.

**The distribution score** is the continuous ranked probability score (CRPS), capped. Take every moment between 0 and the cap. The forecast says "closed by now" with some chance. The truth is yes or no. Square the gap and add it up over all moments. It is in days and lower is better.

For a single number the forecast is "certainly open before, certainly closed after". Its squared gap is 1 exactly on the stretch between the number and the true time, so its score is the distance between them:

> distribution score of a single number = its absolute error.

That identity is why this score is the fair common one. A curve and a number are judged by one rule, and the number is not penalised for being a number beyond what its absolute error already says. A test checks the identity by brute force, and another checks the closed form used for curves against a fine numerical sum.

## 6. Decisions, and the reasons

**B1. Score the capped time, not the duration.** Rejected: MAE on closed cases, which is undefined for one request in six and rewards a model for ignoring them. Rejected: giving open cases a made-up duration. Rejected: weighting cases to correct for censoring, which is the standard tool when follow-up is incomplete. It is not needed here, because the calendar rule keeps only requests whose first 7 or 30 days are fully known.

**B2. A hand-off counts as never closed.** Rejected: dropping hand-offs, which removes 3% of requests by their outcome. Rejected: treating a hand-off as a case we stopped watching, which would assume it went on to close like the others. The product's target makes the same choice.

**B3. Two caps, 7 and 30 days.** They are the product's main horizon and its longest one, and the two Yash asked for. A longer cap would leave too few requests old enough.

**B4. Each model is scored on its best statistic for each score.** MAE on the middle estimate, RMSE and bias on the average estimate where a model has one. Rejected: one number per model for every score, which would compare a median with an average on RMSE and call the difference accuracy.

**B5. The original approach learns from what is closed "so far".** Run forward in time, "closed cases" can only mean cases closed by the training date. Among recent cases those are the quick ones. The variant that waits 90 days removes that effect and is reported beside it.

**B6. The strong baseline is LightGBM with the survival trees' settings.** Rejected: tuning it on the test windows. Rejected: CatBoost for it, which would have confused a change of method with a change of library. The library turns out not to matter (section 7.6).

**B7. A number is read as a certain yes or no for the Brier comparison.** "2.3 days" means "closed within 3 days: yes; within 1 day: no". Rejected: attaching a spread to the number after the fact, which would no longer be the method under test. The strong regression's estimate at its 30-day cap means "30 days or more", so it gives no answer at exactly 30 days.

**B8. Uncertainty by resampling calendar weeks.** As in every product experiment. Requests of the same week share weather, staffing and backlog.

## 7. Results

### 7.1 Typical miss and its relatives

All requests.

| Cap 7 days (57,721) | MAE | Median abs. error | RMSE, middle | Bias, middle | RMSE, average | Bias, average |
|---|---|---|---|---|---|---|
| Original regression, adapted | 1.461 | 0.253 | 2.695 | −1.147 | none | none |
| Strong regression baseline | 1.163 | 0.238 | **2.288** | −0.303 | 2.105 | +0.089 |
| Selected survival ensemble | **1.103** | **0.147** | 2.331 | −0.259 | **2.076** | −0.036 |
| Service curve, recounted daily | 1.149 | 0.258 | 2.352 | −0.258 | 2.106 | −0.025 |

| Cap 30 days (42,751) | MAE | Median abs. error | RMSE, middle | Bias, middle | RMSE, average | Bias, average |
|---|---|---|---|---|---|---|
| Original regression, adapted | 5.650 | 0.268 | 12.135 | −5.345 | none | none |
| Strong regression baseline | 4.663 | 0.290 | **10.190** | −2.528 | 9.266 | +0.081 |
| Selected survival ensemble | **4.539** | **0.216** | 10.194 | −1.995 | **9.114** | −0.305 |
| Service curve, recounted daily | 4.611 | 0.335 | 10.272 | −2.042 | 9.180 | −0.195 |

Answered requests.

| | MAE, cap 7 (45,827) | MAE, cap 30 (37,203) | Bias, middle, cap 30 | Bias, average, cap 30 |
|---|---|---|---|---|
| Original regression, adapted | 1.493 | 5.536 | −5.334 | none |
| Strong regression baseline | 1.135 | 4.456 | −2.286 | +0.061 |
| Selected survival ensemble | **1.107** | **4.416** | −1.764 | −0.274 |
| Service curve, recounted daily | 1.150 | 4.473 | −1.750 | −0.174 |

- **Bias.** The original approach runs low by 5.3 days at the 30-day cap: it forecasts 0.7 days on average where the capped truth averages 6.0. The middle estimates of the other three run low by 2.0 to 2.5 days, which is what a median does when most cases are quick and some never close. Their average estimates are within about 0.3 days of the truth.
- **RMSE.** On middle estimates the strong regression is as good as the ensemble or slightly better. On average estimates the ensemble is best by 1% to 2%.
- **Median absolute error** is under 9 hours for every model. Half of all forecasts are quick cases that every model gets nearly right. The differences are in the other half.

### 7.2 Is a difference real?

Paired differences from the ensemble on the same requests, with a 95% interval from resampling calendar weeks. Positive means worse than the ensemble.

| | MAE, cap 7 | MAE, cap 30 | Distribution score, cap 7 | Distribution score, cap 30 |
|---|---|---|---|---|
| *All requests* | | | | |
| Original regression, adapted | +0.357 (+0.310 to +0.403) | +1.111 (+0.974 to +1.242) | +0.654 (+0.594 to +0.725) | +2.435 (+2.198 to +2.692) |
| Strong regression baseline | +0.060 (+0.035 to +0.086) | +0.124 (+0.028 to +0.229) | +0.357 (+0.322 to +0.394) | +1.448 (+1.258 to +1.662) |
| Service curve, recounted daily | +0.045 (+0.034 to +0.056) | +0.072 (+0.022 to +0.117) | +0.033 (+0.027 to +0.039) | +0.062 (+0.031 to +0.094) |
| *Answered requests* | | | | |
| Original regression, adapted | +0.386 (+0.341 to +0.428) | +1.120 (+0.965 to +1.283) | +0.677 (+0.631 to +0.728) | +2.399 (+2.198 to +2.616) |
| Strong regression baseline | +0.028 (+0.020 to +0.036) | +0.040 (−0.000 to +0.071) | +0.319 (+0.299 to +0.341) | +1.319 (+1.214 to +1.427) |
| Service curve, recounted daily | +0.042 (+0.036 to +0.049) | +0.057 (+0.004 to +0.102) | +0.023 (+0.018 to +0.027) | +0.035 (+0.015 to +0.050) |

The 7-day cohort spans 15 weeks and the 30-day cohort 12, so the 30-day intervals are wider.

Fold by fold, the ensemble's MAE is lower than the original approach's in all eight folds at 7 days and in all six folds that have requests old enough at 30 days. Against the strong regression it is lower in all eight folds at 7 days and in five of six at 30 days.

### 7.3 The distribution score

| All requests | Cap 7 days | Cap 30 days |
|---|---|---|
| Original regression, adapted | 1.461 | 5.650 |
| Strong regression baseline | 1.163 | 4.663 |
| Survival trees alone (half of the ensemble) | 0.809 | 3.244 |
| Selected survival ensemble | **0.806** | **3.215** |
| Service curve, recounted daily | 0.839 | 3.277 |

For the two regressions this is their MAE, by the identity of section 5. For the curves it is lower than their own MAE, because a curve is allowed to say "70% within a day, 15% never" where a number has to pick one.

The clearest pair is the strong regression against the survival trees alone. Same library, same rows, same inputs, same training date, both frozen for two weeks. Their typical miss is almost the same (1.163 against 1.114 at 7 days, 4.663 against 4.640 at 30 days). Their distribution score is 30% apart. That 30% is what asking for a curve instead of a number buys.

### 7.4 Closed within h days?

Each regression's number read as a certain yes or no. Brier score on all requests old enough for each horizon. For a yes or no, the Brier score is the share of answers that were wrong.

| Horizon | Share that closed | Original says yes for | Original, wrong | Strong regression, wrong | Ensemble, Brier | Service curve, Brier |
|---|---|---|---|---|---|---|
| 1 day | 69.8% | 80.3% | 0.202 | 0.180 | 0.124 | 0.129 |
| 3 days | 76.5% | 94.8% | 0.203 | 0.147 | 0.107 | 0.110 |
| 7 days | 79.6% | 98.6% | 0.198 | 0.155 | 0.107 | 0.109 |
| 14 days | 81.6% | 99.8% | 0.183 | 0.159 | 0.105 | 0.107 |
| 30 days | 83.2% | 100.0% | 0.168 | no answer | 0.102 | 0.103 |

The original approach's number implies that 98.6% of requests are closed within a week and all of them within a month. 79.6% and 83.2% are. This is the same finding as [benchmark.md](benchmark.md), section 5, where a model trained on closed legacy cases said 95% close within 30 days when 70% did. Here it is measured on new-system requests with the product's inputs.

On the product's primary metric (the mean Brier score over 1, 3 and 7 days) the yes-or-no reading gives 0.203 for the original approach and 0.160 for the strong regression, against 0.113 for the ensemble and 0.117 for the service curve. One curve for every request, knowing nothing about the issue, scores 0.189. So the original approach's number, read as a certain answer, does worse than a forecast that knows nothing about the request and says so.

**Where the comparison stops.** Calibration and log loss ask whether a stated chance is honest. A single number states no chance, so there is nothing to compare. For the two curves, the calibration gap (the average distance between stated and observed shares across ten bands of forecast) is 0.008 to 0.018 across horizons for the ensemble and 0.008 to 0.015 for the service curve, as the product experiments reported.

### 7.5 Ranges

The 10%-to-90% range for the capped time. A request not closed within the cap is inside the range only if the range's upper end is "the cap or more". Such a range claims 90%, not 80%, which is why the claim is above 80%.

| All requests | Covers | Claims | Covers of requests not closed in time | Average width |
|---|---|---|---|---|
| *Cap 7 days* | | | | |
| Strong regression baseline | 75.4% | 82.2% | 58.8% | 3.2 days |
| Selected survival ensemble | 86.0% | 83.8% | 83.6% | 3.5 days |
| Service curve, recounted daily | 84.6% | 83.9% | 83.0% | 3.6 days |
| *Cap 30 days* | | | | |
| Strong regression baseline | 77.7% | 82.1% | 57.2% | 10.1 days |
| Selected survival ensemble | 86.5% | 83.6% | 80.6% | 12.0 days |
| Service curve, recounted daily | 85.1% | 83.8% | 81.5% | 12.7 days |

The curves cover slightly more than they claim. The regression's range covers 4 to 7 points less than it claims on all requests, and 2 to 3 points less on answered requests. Its range is narrower because it too often stops short of the cap: it holds only 57% to 59% of the requests that were not closed in time. Its adjustment is learned on cases from before the fold, and during a migration the weeks before are a poor guide to the weeks after. The product experiments found the same for their quantile model.

The original approach gives no range, so it has no row.

### 7.6 What explains the gap

One change at a time, all requests. MAE of the middle estimate.

| Step | Cap 7 days | Cap 30 days |
|---|---|---|
| Original method, new-system rows only | 1.644 | 5.801 |
| Add mapped legacy rows with the source input (**the original regression, adapted**) | 1.461 | 5.650 |
| Same with LightGBM instead of CatBoost | 1.450 | 5.634 |
| Learn only from cases at least 90 days old | 1.403 | 5.566 |
| Learn from every case, capped target (**the strong regression baseline**) | 1.163 | 4.663 |
| Ask for a curve instead of a number: survival trees alone | 1.114 | 4.640 |
| Average with the time-slot curve (**the selected survival ensemble**) | 1.103 | 4.539 |

- **Learning from every case is the large step.** Compare the two LightGBM rows that differ only in this: closed cases only (1.450 and 5.634) against every case with a capped target (1.163 and 4.663). That is 0.29 of the 0.35 days that separate the closed-cases-only model from the ensemble at 7 days, and 0.97 of the 1.10 days at 30.
- **The library does not matter.** CatBoost and LightGBM give the same result for the original method (1.461 against 1.450).
- **Legacy rows help the regressions too**, by 0.15 to 0.18 days for the original method. The strong regression without them scores 1.273 and 4.882.
- **Waiting 90 days helps a little.** It removes the tilt toward quick closures among recent cases. It cannot give the model a case that never closed.
- **Recounting daily is worth about 0.04 to 0.07 days.** The service curve counted once per fold scores 1.190 and 4.680 against 1.149 and 4.611 recounted daily. The frozen strong regression beats the frozen service curve and comes close to the daily one.

### 7.7 Where the misses are

Share of each model's total absolute error at the 30-day cap, by what happened to the request.

| What happened within 30 days | Share of requests | Original: average miss | Original: share of its error | Ensemble: average miss | Ensemble: share of its error |
|---|---|---|---|---|---|
| Closed within 1 day | 69.7% | 0.3 days | 3% | 1.1 days | 17% |
| Closed in 1 to 7 days | 9.9% | 1.8 days | 3% | 5.3 days | 12% |
| Closed in 7 to 30 days | 3.6% | 12.2 days | 8% | 9.9 days | 8% |
| Handed off | 3.5% | 29.4 days | 18% | 24.3 days | 19% |
| Still open after 30 days | 13.3% | 28.6 days | 68% | 15.4 days | 45% |

Two readings.

- **The original approach is the best of the four on quick cases and loses everything on the rest.** One request in six (still open or handed off) carries 86% of its error. For those it forecast about a day and the truth was 30.
- **This is why it wins the study's kind of score.** On the 52,266 requests that closed within 90 days, the MAE is 1.31 days for the original approach, 2.00 for the strong regression, 2.03 for the ensemble and 2.22 for the service curve (`closed_cases_only.csv`). A score on closed cases rewards exactly the model that has never seen an open one. It is not the accuracy a resident would experience, for any of the four, and it is not comparable with the capped scores.

By service the picture is the same. For quick services (litter, missed waste pickup, trash storage, dead animals) the four models are within 0.1 days of each other. The gap is made by slow services:

| Service | Not closed within 30 days | Original, MAE at cap 30 | Ensemble | Strong regression | Service curve |
|---|---|---|---|---|---|
| Sidewalk Repair | 79% | 23.5 | 5.8 | 6.0 | 5.8 |
| Street Light Outage | 42% | 14.8 | 12.6 | 12.9 | 13.2 |
| Pothole | 27% | 9.6 | 9.4 | 9.4 | 9.4 |
| Illegal Parking | 8% | 3.4 | 3.0 | 3.2 | 3.1 |
| Litter & Debris | 7% | 2.3 | 2.3 | 2.3 | 2.3 |

For sidewalk repair the original approach says under a day (0.8 on average), for a service where four requests in five are still open after a month.

### 7.8 Cost

Per fold, on a PC shared with other jobs (8 threads for the regressions).

| | Seconds per fold | Training rows |
|---|---|---|
| Original regression, CatBoost | 246 | 500,000 to 551,000 closed cases of 594,000 to 654,000 offered |
| Same with LightGBM | 16 | the same |
| Strong regression baseline (eight models) | 138 | 563,000 to 618,000 for the 30-day cap |
| Survival trees | 162 | 594,000 to 654,000 |
| Counting curves, 14 daily recounts | 4 to 7 | every new-system case |

## 8. One request, start to finish

The street light outage from the data audit: Dorchester, reported on Tuesday 6 October 2026 at 3:46 pm, closed on 19 October after 12.79 days.

| Stage | What it looks like |
|---|---|
| Inputs at 3:46 pm | Street Light Outage, Dorchester, Tuesday, hour 15. The published state is 7.3 hours old: 904 street light cases open, 144 opened and 128 closed in the last week, 39% of recent ones closed within 7 days |
| Outcome, capped at 7 days | 7. It was not closed within a week |
| Outcome, capped at 30 days | 12.79 |
| Original regression | 1.8 days. Misses by 5.2 days at the 7-day cap and by 11.0 at the 30-day cap |
| Strong regression baseline | 7-day model: "7 or more". Miss 0. 30-day model: middle 15.7 days, average 16.0, range 0.3 to "30 or more". Miss 2.9 |
| Selected survival ensemble | 20% within a day, 36% within 7 days, 45% within 14, 56% within 30. Middle estimate at the 7-day cap: "7 or more", miss 0, distribution score 0.5. At the 30-day cap: middle 20.2 days, miss 7.4, distribution score 5.7 |
| Service curve | 15%, 30%, 39%, 48%. Fewer than half within 30 days, so its middle estimate is "30 or more": miss 17.2, distribution score 6.6 |

Why the original approach is so low: on the training date of this fold, 28 September, 2,392 street light outage cases had closed and 1,604 had not. It learned from the first group only. Over the whole 30-day cohort it forecasts 3.3 days for street light outages on average, where the capped truth averages 16.8.

On this one request the strong regression's number was the closest. One request decides nothing. The tables are the comparison, and the example is here to show the mechanics.

## 9. What this does not show

- **It is a development result.** The ensemble was chosen on these same folds, as the best of seventeen. The regressions were not tuned on them. Selection alone could explain a few percent. The ensemble's lead over the strong regression on typical miss (1% to 5%) is of that size and should be read as "about level". Its lead over the original approach (20% to 26%) and the distribution-score gaps (31% to 45%) are far beyond it. The reserved period was not used: it has had its one evaluation.
- **One seed per trained model.** In round 1 of the product experiments, three seeds of the new-system survival trees differed by up to 0.014 days at the 7-day cap and 0.07 days at the 30-day cap. That is small against every gap reported here as real, and about half of the gap between the strong regression and the ensemble at 30 days.
- **"Strong" is one sound design, not the best possible regression.** A different capped regression might gain a percent or two. What a single number cannot do, which is describe a split outcome, does not depend on tuning.
- **Fifteen weeks during a migration.** Services were still arriving. The 30-day cohort ends on 24 October, so it holds only the first two weeks of Illegal Parking and none of the services that moved in November.
- **A cap hides the tail.** A capped score at 30 days treats a case closed on day 31 and a case never closed alike. Nothing here says how long the long cases take.
- **Closed is not fixed.** Every score is about the City recording a closure.
- **Not 2.669.** See section 1.

## 10. Things I expected and did not get

- I expected the survival ensemble to beat a well-built regression clearly on typical miss. It does not. Once a regression learns from every case with a capped target, its middle estimate is within 1% to 5% of the ensemble's. The lesson of the benchmark is about what a model learns from more than about the kind of model.
- I expected waiting 90 days to repair much of the original approach, because it removes the tilt toward quick closures. It moves the typical miss from 5.63 to 5.57 days. The problem is the cases that never close, and no waiting period brings them into a closed-cases-only training set.
- I expected the adjusted range of the regression to cover what it claims. It is 4 to 7 points short.
- I expected CatBoost to do better than LightGBM on the original method, since the study chose it. The two are the same to 0.02 days.

## 11. Can it be repeated?

| Check | Result |
|---|---|
| The ensemble, its two halves and the service curve, regenerated here, against the forecasts stored when the model was selected | Identical for all 63,012 requests at every point of the curve (`stored_forecast_check.csv`) |
| A second fit of the fold of 3 August for the original regression (CatBoost and LightGBM) and the strong regression baseline, from the committed code | Identical to the first fit for all 6,618 requests (`repeat_check.csv`) |
| Any case opened in the reserved period, or closure recorded in it, in any table | None. The run stops if it finds one (`benchmarks/duration/data.py`) |

The first fit was made from the working copy just before its first commit, so `fits.csv` names the parent commit for it. The files that ran are the committed ones, which is what the second check confirms.

## 12. Files

| | |
|---|---|
| `benchmarks/duration/metrics.py` | The scores, with the reasons |
| `benchmarks/duration/models.py` | The two regression contenders |
| `benchmarks/duration/data.py` | Development data only, read where it lies |
| `benchmarks/duration/run.py`, `score.py` | Forecast, then score |
| `tests/test_duration_benchmark.py` | 36 tests: the scoring rules on cases whose answer is known, the two regressions, and the brief's test that nothing after the training date reaches a model |
| `reports/duration_benchmark/` | Thirteen tables and a summary. Aggregates only: no case number, address or exact time |

Per-request forecasts stay outside Git in `outputs/duration_benchmark/`.
