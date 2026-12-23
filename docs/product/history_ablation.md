# How much legacy history is worth keeping

The release configuration trains on legacy cases opened since January 2023. This document asks whether the older years hold predictive information that is being left unused.

It is research for the next model generation. The release model was chosen, evaluated and released without this study, and nothing here changes it or reads the reserved period: every table is cut at 23 November 2026 before anything else sees it, and a run stops if it finds a reserved row.

Everything can be regenerated:

```bash
python benchmarks/history_ablation/eligibility.py      # usable and excluded legacy records by year and reason
python benchmarks/history_ablation/drift.py            # how far each legacy period sits from the new system (no model)
python benchmarks/history_ablation/check_fit.py        # the study's tree fit against the release code on a real fold
python benchmarks/history_ablation/run_trees.py --variant from_2015     # one history window (the script lists them all)
python benchmarks/history_ablation/run_counting.py     # counting models that start from legacy priors
python benchmarks/history_ablation/score.py            # scores, breakdowns and the decision rule
python benchmarks/history_ablation/winter_backtest.py  # winter services, in the legacy system only
python benchmarks/history_ablation/costs.py            # time, memory and data per window, one fit at a time
python -m pytest tests/test_history_ablation.py        # 44 tests
```

Tables are in [`reports/history_ablation/`](../../reports/history_ablation/). They hold counts, shares, scores and category labels only. Per-case forecasts stay outside Git in `outputs/history_ablation/`.

## The short answer

**Keep January 2023 as the start of the legacy window. The older years add nothing that can be measured, and they cost up to three and a half times as much to train on.**

1. **More legacy history does not improve the forecasts.** Training the release model's design on legacy cases back to 2020, 2015 or 2011 moves its score by between +0.15% and −0.06%. No difference can be told from zero, and for every window the data rule out a gain as large as 1%.
2. **Having legacy history at all matters, but only for services the new system has barely seen.** Without any legacy cases the same design is 1.4% worse overall and 17% worse for services in their first month. On the requests the product actually answers the difference is 0.1% and cannot be told from zero.
3. **Weighting cases by their age is the one variant that points the right way** (−0.29% on one seed, −0.25% on three). It does not pass the rule that was fixed in advance, and the gain is a quarter to a third of what the rule asks for. Giving the model each case's age as an input, a fourth idea added afterwards, changes nothing (−0.07%).
4. **The older years are also less trustworthy data.** Before 2021 the Inspectional Services request types recorded closures in a form whose kind cannot be read, and between a seventh and a third of each year's pothole cases were logged by crews as already done. Two checks for this leave out 258,245 of the 1,570,835 usable older cases. Applying them made no measurable difference to accuracy either.
5. **Winter cannot be measured in the new system, which holds one snow request.** Inside the legacy system, over eight past winters, history beyond four years did not improve the trees (−0.3%, not distinguishable from zero) and made a counting curve 37% worse.
6. **Rare and seasonal services gain nothing that can be established.** The largest effects are 3% to 4% for requests the product declines to answer, with intervals that include zero.
7. **Cost.** All years means 3.5 times the training rows and training time, and 11 GB of memory where the release window needs 5. Time stays far inside the training budget. Memory does not leave much room on a standard hosted runner. Forecasting costs the same.

## Terms used below

- **Legacy system** and **new system**: Boston replaced its 311 software between June 2025 and November 2026, one service at a time. Legacy intake ended on 10 November 2026.
- **Usable legacy case**: a legacy case whose request type is matched to a new-system service with high or medium confidence, opened before its service migrated and before closure recording broke for its type. These are the existing safeguards of `b311.pooled`.
- **History window**: the earliest opening date from which usable legacy cases are trained on. The release window starts on 1 January 2023.
- **Closing curve**: for one request, the chance that the City has recorded the case as closed by the end of each time interval. The chances at 1, 3, 7, 14 and 30 days are read off it.
- **Trees**: the gradient-boosted model of the release configuration. It is trained on new-system cases and legacy cases together, with an input that says which system a row came from.
- **Counting curve**: a closing curve obtained by counting, per service and time of filing. It uses new-system cases only and is recounted every day.
- **Blend**: the average of the counting curve and the trees. This is the released model's design.
- **Fold**: one imitation of a deployment. A model is fitted on what was known on a Monday and forecasts the requests of the next 14 days. There are eight, from 3 August to 22 November 2026.
- **Brier score**: the squared gap between a forecast probability and what happened (1 or 0), averaged over requests. Lower is better. **Primary metric**: its mean over the 1-, 3- and 7-day questions.
- **Interval**: differences between two models are recomputed 2,000 times on resampled calendar weeks. The middle 95% of those values is the interval. If it includes zero the data cannot tell the two models apart. A star (*) in a table marks an interval that excludes zero.
- **Seed**: the trees use random sampling while they are fitted. The seed fixes the random numbers. Two fits that differ only in the seed give slightly different forecasts.
- **Weighting by age**: every training case counts in proportion to a weight that halves for every two years of age. A case from 2016 then counts for about 3% of a case from last month.
- **Prior**: the curve a service starts from before it has cases of its own.

## 1. What was checked first

| Claim | Result |
|---|---|
| 3.49 million legacy cases | 3,494,678 in the development snapshot |
| 568,271 are used | Exactly. Reproduced by the pooling code and by an independent account written for this study (a test requires the two to agree case by case) |
| Eight rolling folds, 57,721 requests | Confirmed: 63,012 requests are forecast, and 57,721 have all three primary answers |
| The legacy history holds no outcome of the reserved period | Confirmed. The last legacy case was opened on 10 November 2026 and the last legacy closure recorded that evening. The table is cut at 23 November anyway, and `assert_development_only` stops a run that finds a later row |
| The release model can be reproduced | The release code, re-run, returns the stored forecasts to within 0.00000003 (they were stored in single precision). This study's own fit returns them exactly |

One correction to the premise of the question. The window is not the main reason legacy cases go unused:

| Of the 2,926,407 legacy cases the release configuration does not train on | Cases | Share |
|---|---|---|
| No usable match to a new-system service (672,151 with no counterpart, 504,735 matched with low confidence only) | 1,176,886 | 40% |
| Opened after closure recording broke for the request type, or after the service migrated | 178,686 | 6% |
| **Usable, and older than January 2023** | **1,570,835** | **54%** |

So the question this study can answer is about 1.57 million cases, not 2.9 million. The 1.18 million left out by the mapping were not touched: the brief for this study was to keep the mapping as it is. The largest of them are bulk item pickups, which are closed by a scheduling system, and four request types matched with low confidence (`unmatched_types.csv`).

## 2. Usable records by year

`eligibility_by_year.csv`. Each excluded case is counted once, under the first reason that applies.

| Opened in | Legacy cases | No counterpart service | Low-confidence match only | After its service migrated | After closure recording broke | Usable under the existing safeguards | Inconsistent dates | Fails a recording check | Reliable |
|---|---|---|---|---|---|---|---|---|---|
| 2011 | 56,203 | 25,696 | 5,200 | 0 | 0 | 25,307 (45%) | 0 | 6,649 | 18,658 (33%) |
| 2012 | 116,959 | 47,189 | 11,489 | 0 | 0 | 58,281 (50%) | 0 | 26,362 | 31,919 (27%) |
| 2013 | 139,945 | 46,990 | 11,592 | 0 | 0 | 81,363 (58%) | 0 | 30,824 | 50,539 (36%) |
| 2014 | 141,024 | 45,364 | 15,328 | 0 | 0 | 80,332 (57%) | 0 | 32,502 | 47,830 (34%) |
| 2015 | 202,066 | 48,374 | 19,165 | 0 | 0 | 134,527 (67%) | 114 | 34,259 | 100,154 (50%) |
| 2016 | 210,483 | 43,097 | 35,295 | 0 | 0 | 132,091 (63%) | 135 | 19,737 | 112,219 (53%) |
| 2017 | 245,475 | 44,750 | 38,152 | 0 | 0 | 162,573 (66%) | 162 | 25,014 | 137,397 (56%) |
| 2018 | 257,610 | 38,886 | 42,064 | 0 | 0 | 176,660 (69%) | 0 | 29,491 | 147,169 (57%) |
| 2019 | 253,782 | 41,415 | 40,591 | 0 | 0 | 171,776 (68%) | 1 | 27,796 | 143,979 (57%) |
| 2020 | 246,165 | 46,177 | 35,958 | 0 | 0 | 164,030 (67%) | 0 | 24,360 | 139,670 (57%) |
| 2021 | 269,665 | 39,531 | 39,600 | 0 | 0 | 190,534 (71%) | 0 | 846 | 189,688 (70%) |
| 2022 | 272,931 | 38,770 | 40,800 | 0 | 0 | 193,361 (71%) | 0 | 121 | 193,240 (71%) |
| 2023 | 307,791 | 65,004 | 48,391 | 0 | 0 | 194,396 (63%) | 0 | 0 | 194,396 (63%) |
| 2024 | 306,756 | 49,196 | 51,544 | 0 | 41,731 | 164,285 (54%) | 0 | 0 | 164,285 (54%) |
| 2025 | 276,093 | 27,225 | 46,069 | 4 | 65,332 | 137,463 (50%) | 0 | 0 | 137,463 (50%) |
| 2026 | 191,730 | 24,487 | 23,497 | 566 | 71,053 | 72,127 (38%) | 0 | 0 | 72,127 (38%) |
| all | 3,494,678 | 672,151 | 504,735 | 570 | 178,116 | 2,139,106 (61%) | 412 | 257,961 | 1,880,733 (54%) |

The last three columns are this study's additions and apply to years before 2023 only. They are explained in the next section.

The windows compared (`history_windows.csv`, legacy training cases at the last training date):

| Window | Legacy cases from | Cases | Share of all legacy cases |
|---|---|---|---|
| `from_2023` (the release window) | January 2023 | 568,271 | 16% |
| `from_2020` | January 2020 | 1,116,196 | 32% |
| `from_2015` | January 2015 | 1,893,411 | 54% |
| `all_years` | July 2011, where the files begin | 2,138,694 | 61% |
| `all_reliable` | July 2011, minus what the recording checks leave out | 1,880,733 | 54% |

## 3. Were the older years recorded the same way?

The existing reliability rule asks one question: from 2024 on, did a request type stop having its closures recorded? It takes 2021 to 2023 as normal and says nothing about earlier years. Before trusting those years with a model, I looked at how closures were recorded in them (`recording_by_year.csv`, usable cases only).

| Opened in | Usable cases | Closures whose kind cannot be read | Closed within a minute of opening | Closures in the file whose note carries a time |
|---|---|---|---|---|
| 2011 | 25,307 | 18.0% | 2.1% | 0.4% |
| 2012 | 58,281 | 22.0% | 8.9% | 1.0% |
| 2013 | 81,363 | 14.2% | 7.7% | 0.7% |
| 2014 | 80,332 | 12.1% | 6.2% | 3.2% |
| 2015 | 134,527 | 5.8% | 3.2% | 58.1% |
| 2016 | 132,091 | 7.8% | 2.3% | 98.3% |
| 2017 | 162,573 | 6.3% | 2.8% | 97.6% |
| 2018 | 176,660 | 5.6% | 4.2% | 97.5% |
| 2019 | 171,776 | 4.5% | 3.4% | 97.0% |
| 2020 | 164,030 | 5.9% | 2.6% | 93.7% |
| 2021 | 190,534 | 1.0% | 0.6% | 95.0% |
| 2022 | 193,361 | 0.8% | 0.7% | 95.6% |
| 2023 | 194,396 | 1.2% | 0.7% | 95.5% |

Three things were different, and each changes what "closed" means in the data.

**Closures whose kind cannot be read.** The product counts a closure as the event only if it is not a hand-off, a duplicate or an invalid request. In legacy files that kind is read from the fixed opening of the closure note. Where the note does not follow a known layout the kind is "unclassified", and an unclassified closure counts as the event because nothing says otherwise. From 2021 on that is 1% of closures. For the Inspectional Services request types (rodent activity, living conditions, heat, permits and others) it is between 41% and 100% of closures in every year before 2021, above 85% until 2016, and a few percent after. Their duplicates and invalid requests cannot be told from real closures, and their closing speed jumps in January 2021: rodent activity closed within 7 days in 15% to 53% of cases before, and in 80% to 94% after.

**Cases closed in the minute they were opened.** Nobody waited on such a case. A crew logged work it had already done. From 2021 on this is at most 1% of usable legacy cases, and it is 0.2% of new-system cases. For pothole requests it was 14% to 34% of every year from 2014 to 2020, and 37% of the pothole cases of 2015 to 2020 that are recorded as generated by employees. The reporting channel cannot be used to remove them one by one: it carries a different label in two versions of the same file for about half of all cases (data audit, finding 3).

**The clock check rests on less.** The audit verified every legacy file's clock by comparing each close time with the time printed inside the closure note. From 2016 on, more than 93% of closures have such a note. In 2011 to 2014 fewer than 4% do, and those years were not in the March 2026 files either, so there is no second version to compare. Their hour-of-day profile passes, and that is the only clock evidence they have.

### Two recording checks

A request type's cases from one calendar year are left out of "reliable history" when, in that year,

- more than 10% of its closures have no readable kind, or
- more than 10% of its cases were closed within a minute of being opened.

A year with fewer than 100 cases of the type is judged together with the type's other years of the same recording period (2011 to 2014, 2015 to 2020, 2021 to 2022), and is kept if even that is fewer than 30 cases. The verdicts are computed from what was visible on the first training date, so every fold can use them. The limits were set from these recording shares, before any model was fitted on an older year.

Rejected: removing instant closures case by case. That would select cases by their outcome, which is the mistake the project's benchmark work found in the original study. A whole type-year is kept or left out, instant closures included.

What the checks leave out (`recording_checks_by_type.csv`): 241 of 749 type-years, 258,245 cases.

| Legacy request type | Usable cases before 2023 | Left out | Years left out | Why |
|---|---|---|---|---|
| Request for Pothole Repair | 113,744 | 89,273 | 2012 to 2020 | instant closures (and unreadable kinds in 2012) |
| Requests for Street Cleaning | 170,358 | 43,678 | 2011 to 2015 | instant closures, unreadable kinds |
| Unsatisfactory Living Conditions | 33,444 | 28,864 | 2011 to 2020 | unreadable kinds |
| Rodent Activity | 31,297 | 23,422 | 2011 to 2020 | unreadable kinds |
| Work w/out Permit | 14,281 | 11,717 | 2011 to 2020 | unreadable kinds |
| Heat - Excessive Insufficient | 11,734 | 9,902 | 2011 to 2020 | unreadable kinds |
| Contractors Complaint | 12,110 | 8,409 | 2011 to 2020 | unreadable kinds |
| Pest Infestation - Residential | 8,110 | 5,320 | 2011 to 2020 | unreadable kinds |
| Pick up Dead Animal | 41,528 | 5,266 | 2011 to 2013 | instant closures, unreadable kinds |
| 22 further request types | | 32,394 | | |

One more safeguard for the older years: 412 usable cases whose published close time is earlier than their open time are left out. The adapter treats such a record as never closed, which is wrong in a way that cannot be repaired. All are from 2015 to 2019. The release window has none of them and is used exactly as released.

## 4. Is recent legacy history closer to the new system than old history?

Before fitting anything I measured the thing the whole question turns on. If older years closed cases very differently from the new system, they would have little to teach a model that forecasts new-system requests.

For every mapped service, `drift.py` counts the share closed within 1, 7 and 30 days in four periods of the legacy system and in the new system. The gap is the difference in percentage points, averaged over services, each weighted by its share of the test requests.

| Legacy period | Usable cases | Gap to the new system at 1 day | At 7 days | At 30 days |
|---|---|---|---|---|
| 2011 to 2014 | 245,283 | 10.7 | 7.1 | 6.8 |
| 2015 to 2019 | 777,627 | 7.2 | 5.4 | 4.8 |
| 2020 to 2022 | 547,925 | 7.6 | 5.0 | 5.3 |
| 2023 on (the release window) | 568,271 | 11.1 | 5.1 | 3.5 |

I expected the release window to be the closest. It is the closest at 30 days and the farthest at one day. The reason is parking enforcement, 13% of test requests, and it accounts for 6.8 of the 11.1 points. Legacy parking cases were closed within a day in 80% to 89% of cases from 2015 to 2021, in 73% in 2022 and in 52% in 2023 and early 2024. The new system closes 90% of illegal parking cases within a day. The reliability rule dates the breakdown of parking's closure recording to June 2024, because it looks at cases never closed within 60 days. Whatever changed in 2023 changed in the first day, where that rule does not look. So the release window's largest request type describes a slower service than the new one, and the older years do not.

Two readings. No period of legacy history is a faithful picture of the new system: every one is 4 to 11 points away, and the change of system is a bigger step than the difference between periods. And "older" does not simply mean "less like today". Some services drifted steadily (sidewalk repair closed within 7 days in 48% of cases in 2011 to 2014, 20% since 2023, and 20% in the new system). Others did not move, or moved back.

That left the question open, which is why the comparison below was worth running.

## 5. The comparison

### What is compared

One model design throughout, the released one, with only the legacy training rows changed. The counting curve uses no legacy history, so it is the same in every window. The trees are refitted on new-system cases plus the window's legacy cases, 400 rounds, the release settings.

| Window | What the trees are trained on, beside new-system cases |
|---|---|
| `new_only` | nothing |
| `from_2023` | the reference: legacy cases since January 2023 |
| `from_2020`, `from_2015`, `all_years` | legacy cases since 2020, since 2015, since the files begin |
| `all_reliable` | all years, minus the type-years that fail a recording check |
| `all_reliable_decay_2y` | the same cases, each weighted by its age at the training date (the weight halves every two years) |
| `older_as_priors` | rows as in `from_2023`. The years before 2023 are not trained on. They supply ten extra inputs: each service's long-run closing shares, how much evidence is behind them, and how each calendar month differs from the service's own year |

The reference differs from the release configuration in one detail. The release code counts the state of the legacy system (open cases, recent arrivals) from September 2022 only, so the same legacy case would get different inputs in different windows. In the study the legacy state is counted over the whole history, so a case has the same inputs in every window and the only thing that changes is which rows are trained on. The release configuration was run as well (`from_2023_release`). It reproduces the stored release forecasts exactly, and it differs from the reference by 0.11% (interval −0.0004 to +0.0002), which is nothing.

**Seasonal patterns in `older_as_priors`** are measured against each year's own level. If a service closed 80% of cases within a day in 2015 and 20% in 2020, and 2015 happens to hold more winter cases, a plain average would call winter fast. Each month is compared with what that same year's share predicts, so a service that slowed down over a decade does not show up as a seasonal pattern. A test covers exactly this case.

### The rule, fixed in advance

The rule was committed in [`f0ed286`](https://github.com/yashchavan11/boston-311-resolution-time-prediction/commit/f0ed286d6aaf7bd29824ca9551d1f6b40c2ef3f3) before any comparison between windows had been run. It is the docstring of `score.py`. In short:

- Measure: the primary metric of the **blend**, on the 57,721 requests the release model was chosen on.
- A window is a **supported improvement** if its interval against the reference is entirely below zero, it is better in at least 6 of 8 folds, its calibration stays inside the limits the release model was chosen under, and it is not worse at 30 days or on answered requests.
- It is **worth its cost** if the gain is also at least 1%, or at least 5% on one of three groups named in advance (young, rare and seasonal services), and a candidate still trains within the serving budget.
- Otherwise the release window stays. Between windows that cannot be told apart the shorter one is kept, because every extra year has to be downloaded, verified, mapped and defended.

Why 1%: when the rule was written, the one measurement available was that two fits of the trees differing only in their seed had differed by about 0.35%. 1% is three times that, and half of the 2% a new model had to gain on the reference model to be chosen. Measured in this study, the seed spread of the blend is 0.1%.

Seven windows are compared with one reference. With seven tries, at least one interval clears zero by chance alone in about one study out of six. That is why the rule also asks for 6 of 8 folds, and why a group result counts only for the three groups named beforehand.

### One case, start to finish

**Two legacy cases, as training data.**

| | A pothole request, Dorchester (case ending 926) | A street light outage, Dorchester (case ending 051) |
|---|---|---|
| Raw record | opened Monday 14 March 2016, 9:38:24 am. Closed 1.2 seconds later, "Case Resolved" | opened Monday 18 November 2019, 4:58 pm. Closed 26 November, 3:38 pm, "Case Resolved" |
| Existing safeguards | usable: mapped to Pothole with high confidence, opened long before the service migrated | usable |
| Recording check | fails: in 2016, 14% of pothole cases were closed within a minute | passes |
| In `from_2023` | not used (too old) | not used (too old) |
| In `all_years` | one training row: "closed in the first hour" | 14 rows: "still open" through each interval up to 7 days, then "closed" between 7 and 10 days |
| In `all_reliable` | left out | the same 14 rows |
| Weight in `all_reliable_decay_2y` | left out | 0.089, against 1 for a case opened at the training date |
| Inputs | the state of the legacy system the morning before: 1,250 pothole cases open, 193 opened and 176 closed in the last week | 3,390 street light cases open, 86 opened and 91 closed in the last week, 41% of recent ones closed within 7 days |

The pothole case shows what a recording check is for. Taken at face value it says a resident who reported a pothole at 9:38 had it fixed by 9:38.

**One request, as a forecast.** An abandoned vehicle reported in Dorchester on Monday 19 October 2026 at 9:05 am (case ending 715). The service had been in the new system for four days: 42 cases opened so far, 5 closed. The case was closed on 26 October at 1:00 pm, a little over seven days later. So the answers are no at 1, 3 and 7 days and yes at 14.

| Model | Chance of closure within 1 day | 3 days | 7 days | Score for this request (lower is better) |
|---|---|---|---|---|
| Counting curve (new-system cases only) | 29% | 40% | 50% | |
| Trees, `new_only` | 62% | 71% | 76% | |
| Trees, `from_2023` | 12% | 25% | 37% | |
| Trees, `all_years` | 14% | 30% | 44% | |
| Trees, `all_reliable_decay_2y` | 12% | 26% | 39% | |
| **Blend, `new_only`** | 45% | 56% | 63% | 0.302 |
| **Blend, `from_2023`** | 21% | 33% | 43% | 0.112 |
| **Blend, `all_years`** | 22% | 35% | 47% | 0.130 |
| **Blend, `all_reliable_decay_2y`** | 21% | 33% | 44% | 0.116 |

The score is the average of the three squared gaps. For the `from_2023` blend, before rounding: (0.205² + 0.328² + 0.432²) / 3 = 0.112.

This one request shows the whole result in small. With four days of history and nothing else, the trees guess 76% and are far off. Legacy history tells them that abandoned vehicles are slow, and the forecast drops to 37%. The years before 2023 add nothing to that. Abandoned vehicles closed faster a decade ago (a third within 7 days in 2011 to 2013, a tenth since 2017), so the oldest years pull the forecast the wrong way.

## 6. Results

### Overall

`scores.csv`, `paired_differences.csv`. One seed (42) per window. The reference has three.

| Window | Legacy training cases | Blend | Against the reference (95% interval) | Folds better | Trees alone | Against the reference trees |
|---|---|---|---|---|---|---|
| `new_only` | 0 | 0.1152 | +1.54% (+0.0003 to +0.0040) * | 1 | 0.1206 | +5.52% (+0.0026 to +0.0118) * |
| `from_2023` | 568,271 | 0.1135 | reference | | 0.1143 | reference |
| `from_2020` | 1,116,196 | 0.1137 | +0.15% (−0.0003 to +0.0007) | 2 | 0.1143 | +0.04% (−0.0010 to +0.0010) |
| `from_2015` | 1,893,411 | 0.1136 | +0.09% (−0.0007 to +0.0009) | 4 | 0.1142 | −0.07% (−0.0016 to +0.0013) |
| `all_years` | 2,138,694 | 0.1134 | −0.06% (−0.0009 to +0.0007) | 4 | 0.1139 | −0.36% (−0.0019 to +0.0009) |
| `all_reliable` | 1,880,733 | 0.1136 | +0.06% (−0.0008 to +0.0009) | 3 | 0.1141 | −0.13% (−0.0019 to +0.0014) |
| `all_reliable_decay_2y` | 1,880,733 | 0.1132 | −0.29% (−0.0009 to +0.0003) | 5 | 0.1134 | −0.78% (−0.0021 to +0.0002) |
| `older_as_priors` | 568,271 | 0.1135 | −0.00% (−0.0003 to +0.0003) | 4 | 0.1142 | −0.06% (−0.0006 to +0.0004) |

What the rule says (`decision_rule.csv`):

- **No window is a supported improvement.** No interval lies below zero and no window is better in 6 of 8 folds. Under the rule that also means no window qualified for the second stage, so the verdicts above are final.
- **`new_only` is a supported loss**, confirmed on three seeds (+1.37%, interval +0.0002 to +0.0036).
- **A gain of 1% is ruled out for every window.** 1% of the reference is 0.0011. The lower end of every interval is closer to zero than that.
- **Calibration stays inside the limits for every window**, and so does every 30-day and answered-request check.

Three windows quadruple the training data and move the score by a tenth of a percent in either direction. That is the main finding, and it is a finding of no gain.

### Answered requests and the 30-day question

| Window | Requests the product answers (45,827) | 30-day question (42,751) |
|---|---|---|
| `new_only` | +0.21% (−0.0004 to +0.0009) | +1.43% (−0.0001 to +0.0031) |
| `from_2020` | +0.08% (−0.0002 to +0.0004) | +0.14% (−0.0003 to +0.0006) |
| `from_2015` | +0.18% (−0.0001 to +0.0006) | +0.02% (−0.0005 to +0.0006) |
| `all_years` | +0.25% (−0.0000 to +0.0007) | −0.18% (−0.0006 to +0.0003) |
| `all_reliable` | +0.25% (−0.0000 to +0.0007) | −0.04% (−0.0006 to +0.0005) |
| `all_reliable_decay_2y` | −0.14% (−0.0003 to −0.0000) * | −0.38% (−0.0009 to +0.0000) |
| `older_as_priors` | +0.06% (−0.0001 to +0.0003) | +0.12% (−0.0001 to +0.0004) |

On the forecasts residents actually see, unweighted older history is slightly worse (the intervals for `all_years` and `all_reliable` end almost exactly at zero), and weighted history is slightly better. Both effects are about a fiftieth of a point on a 0 to 100 scale.

The row that surprised me is the first. On answered requests the blend without any legacy history is 0.21% worse than the reference, and 0.11% on three seeds (interval −0.0004 to +0.0006). **For the forecasts the product shows, even the release window's legacy history cannot be shown to matter.** Its value lies elsewhere, as the next table shows.

### Service age, rare services, seasonal services

`by_group.csv`. Difference of the blend from the reference, in percent of the reference's score for that group.

| Requests | Number | Reference score | `new_only` | `from_2020` | `from_2015` | `all_years` | `all_reliable` | `all_reliable_decay_2y` | `older_as_priors` |
|---|---|---|---|---|---|---|---|---|---|
| Answered by the product | 45,827 | 0.1150 | +0.2% | +0.1% | +0.2% | +0.2% | +0.2% | −0.1% * | +0.1% |
| Limited (counts shown, no forecast) | 10,038 | 0.0921 | +3.6% | +0.0% | −1.0% | −1.1% | −0.5% | −0.6% | −0.5% |
| Unsupported (no number shown) | 1,856 | 0.1930 | +15.8% * | +1.5% | +1.5% | −1.8% | −1.3% | −1.5% | +0.4% |
| **Young services**: under 30 days of new-system history | 3,779 | 0.1362 | +17.1% * | +1.1% | +0.2% | −1.5% | −1.2% | −1.4% | +0.1% |
| 30 to 90 days of history | 29,449 | 0.0837 | +0.6% | +0.4% | +0.3% | +0.1% | +0.5% | −0.1% | −0.1% |
| Over 90 days of history | 24,493 | 0.1459 | −0.1% | −0.2% | −0.1% | +0.1% | −0.0% | −0.2% * | +0.1% |
| **Rare services**: 30+ days of history, under 100 recent cases | 1,743 | 0.1705 | +0.1% | −0.6% | +0.5% | −0.5% | +0.4% | +0.0% | +0.2% |
| **Seasonal services** | 2,916 | 0.2063 | −0.0% | +0.1% | +0.1% | −0.2% | +0.1% | −0.3% | −0.0% |

The three groups in bold were named in the rule before the comparison was run.

- **Legacy history is worth 17% for a service in its first month and nothing measurable after it.** This is the same pattern the strategy comparison found, now with the reason visible: once a service has a month of its own cases, the trees and the counting curve no longer need the legacy system.
- **Older years do not add to that.** For young services the longer windows range from +1.1% to −1.5% in the blend, none distinguishable from zero. For the trees alone the largest windows reach −4%, and one interval ends just short of zero (`all_reliable` −4.1%, −0.0107 to −0.0001). Averaging with the counting curve takes most of it away.
- **Rare services: nothing.** Between −0.6% and +0.5%.
- **Seasonal services: nothing that can be measured here.** Section 7 explains what "here" leaves out.

These are also the requests the product declines to answer. A young or unsupported service gets counts or no number at all, whatever its forecast would have been. So even a real gain in these rows would not reach a resident under the current support rule.

### By service

`by_service.csv` lists the 34 services with at least 200 test requests and the two seasonal services with fewer. Across the five windows that train on older rows there are 175 comparisons of one service under one window. In 26 of them the interval excludes zero, where chance alone would give about 9. So some service-level effects are real. They go both ways, 10 better and 16 worse, and they are small.

The few patterns that repeat across windows are worth knowing:

| Service | Test requests | What longer windows do | Likely reason |
|---|---|---|---|
| Sidewalk Repair | 2,249 | worse by 0.4% to 0.7% in every window that trains on older rows, interval excludes zero each time | the service slowed steadily for a decade (section 4), so older cases describe a faster service than today's |
| Illegally Blocked Sidewalk, Construction Debris | 1,537 and 534 | worse by 0.4% to 1.0% | not established |
| Pruning Request | 1,071 | better by 0.4% to 0.8% | not established |
| Illegal Parking | 6,896 | `all_years` −1.6%, others within 1%, none distinguishable from zero | older legacy parking closed more like the new system than recent legacy parking does (section 4) |

### Calibration and ranges

`calibration.csv`, `ranges.csv`. The calibration gap is the average distance between forecast and observed share across ten bands of forecast. The slope is 1 when forecasts are as spread out as they should be, and below 1 when they are overconfident.

| Blend | Gap at 1 day | 3 days | 7 days | Slope at 1 day | 3 days | 7 days | 10%-to-90% range within 7 days: contains | claims |
|---|---|---|---|---|---|---|---|---|
| `new_only` | 0.008 | 0.012 | 0.016 | 0.99 | 0.94 | 0.90 | 85.7% | 84.0% |
| `from_2023` | 0.011 | 0.009 | 0.016 | 1.01 | 0.95 | 0.91 | 85.8% | 83.8% |
| `from_2020` | 0.008 | 0.008 | 0.014 | 1.02 | 0.95 | 0.92 | 86.1% | 83.9% |
| `from_2015` | 0.008 | 0.008 | 0.016 | 1.01 | 0.95 | 0.92 | 85.9% | 83.8% |
| `all_years` | 0.007 | 0.008 | 0.016 | 1.01 | 0.95 | 0.92 | 85.9% | 83.8% |
| `all_reliable` | 0.008 | 0.009 | 0.017 | 1.01 | 0.95 | 0.92 | 85.8% | 83.8% |
| `all_reliable_decay_2y` | 0.008 | 0.011 | 0.016 | 1.01 | 0.95 | 0.91 | 85.8% | 83.8% |

- Every window is inside the limits the release model was chosen under (gap at most 0.02, slope between 0.85 and 1.15).
- More history makes the trees alone a little less overconfident: their slope at 7 days goes from 0.82 with the release window to 0.84 or 0.85 with the longer ones, and it is 0.71 with no legacy history. In the blend the difference is one hundredth.
- The range shown to residents does not change with the window. It contains the outcome in 85.7% to 86.1% of cases and is 3.4 to 3.5 days wide within 7 days. At 30 days, for the windows with legacy history, it contains 86.4% to 86.7% and claims 83.6%.

### Counting models that start from legacy priors

A counting curve cannot train on legacy rows. It can start each service from its legacy curve and let the service's own cases take over. `run_counting.py` does that with each window (the legacy curve is shifted by the average change between the two systems first, as in the strategy comparison).

| Requests | Number | Prior from 2023 on (score) | from 2020 | from 2015 | all years | all reliable | weighted by age | years before 2023 only |
|---|---|---|---|---|---|---|---|---|
| All requests | 57,721 | 0.1153 | −0.2% | −0.2% | −0.1% | −0.2% | −0.2% * | −0.1% |
| Answered by the product | 45,827 | 0.1159 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| Unsupported | 1,856 | 0.2025 | −3.3% | −3.4% | −3.2% | −3.7% | −3.6% | −3.9% |
| Young services | 3,779 | 0.1398 | −0.6% | −0.3% | −0.0% | −0.5% | −0.9% | −1.1% |
| Rare services | 1,743 | 0.1792 | −3.3% | −3.8% | −3.8% | −3.7% | −3.0% | −3.3% |
| Seasonal services | 2,916 | 0.2101 | +0.1% | +0.4% | +0.5% * | +0.0% | −0.1% * | +0.1% * |

- **On answered requests the prior makes no difference at all**, to five decimals. A service with enough cases to be answered has long outgrown its starting point.
- **For rare and unsupported services a longer prior is 3% to 4% better**, with intervals that end just above zero (for example −0.0140 to +0.0004 for rare services under `from_2015`). This is the clearest sign in the whole study that older history holds something, and it is in the place one would expect: a service with few cases of its own leans on its prior, and a prior counted from more cases is steadier. It is not established, and it concerns 3% of requests, none of which the product answers.
- The last column uses the years before 2023 **only**. It does about as well as the release window's prior. For a prior, what the legacy system knew in 2015 is as good as what it knew in 2025.

### Seeds

`seeds.csv`. Three fits of the reference trees that differ only in the seed score 0.1142, 0.1143 and 0.1144, and their blends 0.1134 to 0.1136: a spread of 0.00013, about 0.1%. The intervals above are four to seven times wider than that, because they come from the 15 calendar weeks of test requests and not from the seed. More seeds would not have changed a verdict.

Averaging the three seeds is itself worth something: 0.1141 for the trees against 0.1143 for one. For `new_only` it is worth 0.5%. That is more than any history window bought, for the price of fitting the same model three times.

### Four things added afterwards

After the rule had given its verdicts I ran four things it did not call for. None of them can change a verdict: the rule and its two stages were fixed in advance, and `decision_rule.csv` lists these runs under their own role. They are here because a finding of no gain deserves an honest attempt to break it.

**More seeds for the weighted window.** Under the rule a window gets two more seeds only if it beats the reference by 0.5% at the first stage or its interval excludes zero. None did. The weighted window came closest, so I gave it the two seeds anyway. On three seeds it is 0.25% better than the three-seed reference (interval −0.0010 to +0.0004), better in 4 of 8 folds, and 0.09% better on answered requests with an interval that now includes zero (−0.0003 to +0.0001). The star it had on answered requests with one seed does not survive the other two.

**Other half-lives.** The two-year half-life was named in advance. One and four years were run to see whether the choice mattered.

| A case's weight halves every | Blend against the reference (95% interval) | Folds better | Trees alone |
|---|---|---|---|
| never (`all_reliable`) | +0.06% (−0.0008 to +0.0009) | 3 | −0.13% |
| 4 years | −0.20% (−0.0011 to +0.0006) | 4 | −0.63% |
| 2 years | −0.29% (−0.0009 to +0.0003) | 5 | −0.78% |
| 1 year | −0.33% (−0.0010 to +0.0002) | 7 | −0.71% |

The order is what one would expect if old cases were a mild burden: the faster they are turned down, the better the score. No interval leaves zero. With a one-year half-life a case from 2016 weighs 0.001 and a legacy case from January 2023 weighs 0.07, so this is no longer a way of using old history. It is a way of leaning on the most recent year, and it is the opposite of the question this study was asked.

**The age of a case as an input** (`all_reliable_age_input`). Plain pooling treats a 2012 case and a 2026 case of the same service as the same evidence, and weighting can only turn the old one down. So I gave the trees one more input, the age of each training case in years at the training date, with zero for a request being forecast. The model can then decide for itself what an old case still has to say: where old and new behave alike it can share them, where they differ it can split on age. Result: −0.07% for the blend (interval −0.0010 to +0.0009), better in 3 of 8 folds, and −0.49% for the trees alone (interval −0.0024 to +0.0012). Nothing.

**What the trees do with the extra inputs.** I refitted `older_as_priors` on the last fold and looked at which inputs the trees split on, weighted by how much each split improved the fit.

| Input | Share of what the trees learned |
|---|---|
| Which time interval the row describes | 24.2% |
| The service | 16.3% |
| The service's share closed within a day, over the last 56 days | 15.1% |
| Day of the week | 5.1% |
| The ten inputs taken from the older years, together | 5.0% (the four seasonal ones: 0.6%) |
| Which system a row came from | 0.01% |

This is the plainest explanation of the whole result. The model is already told, every day, how fast each service has been closing cases lately. A decade of history can only tell it the same thing with a delay. The trees do pick up the older-years inputs, they split on them, and the forecasts do not get better, because the information was already there. The last row is a finding about the release model itself: the input that says which system a row came from is almost never used. That agrees with the strategy comparison, where joint training with that input and without it scored 0.1141 and 0.1143.

## 7. Winter

**What cannot be measured.** The test windows run from 3 August to 22 November 2026. The new system holds one snow plowing request. The seasonal services that do appear in the test windows are few: student move-in (280 requests, all in its season), pothole (1,715, all outside its February-to-April peak), park groundskeeping (778), code enforcement collection (112) and 31 heat complaints. None of them shows an effect of the history window (`seasonal_services_in_and_out_of_season.csv`). So the question "would older history help winter services in the new system" has no answer in this data, and will have none until the new system has been through a winter.

**What can be measured instead.** The legacy system saw fifteen winters. `winter_backtest.py` fits a model on 1 December of each year from 2017 to 2024 with nothing but legacy history, as it was known that morning, and forecasts the winter-service requests opened from 1 December to 31 March. Winter services are those with at least 60% of their legacy requests opened from December to March: snow plowing, emergency-responder snow plowing and insufficient heat. As in the final evaluation, the trees are fitted once and held, and the counting curve is recounted every day. 13,600 requests are scored: 10,384 for snow plowing, 463 for emergency responders, 2,753 for heat.

The reference is a four-year history, the reach of the release window. From December 2019 on, a four-year history holds 7,000 to 15,000 winter-service cases and an all-years history 75,000 to 83,000, because it reaches back to the two great snow winters of 2013 and 2015.

| History before 1 December | Trees | Against 4 years | Counting curve | Against 4 years | Blend | Against 4 years |
|---|---|---|---|---|---|---|
| 1 year | 0.1657 | +6.3% (−0.0002 to +0.0191) | 0.1636 | −22.5% (−0.0737 to −0.0243) * | 0.1629 | −0.8% (−0.0190 to +0.0142) |
| 4 years | 0.1559 | reference | 0.2111 | reference | 0.1642 | reference |
| 7 years | 0.1571 | +0.8% (−0.0011 to +0.0045) | 0.2592 | +22.8% (+0.0214 to +0.0822) * | 0.1795 | +9.3% (+0.0082 to +0.0239) * |
| All years | 0.1555 | −0.3% (−0.0019 to +0.0009) | 0.2881 | +36.5% (+0.0425 to +0.1160) * | 0.1881 | +14.6% (+0.0139 to +0.0361) * |
| All years, weighted by age | 0.1599 | +2.6% (−0.0005 to +0.0096) | 0.2283 | +8.2% (−0.0045 to +0.0436) | 0.1719 | +4.7% (+0.0006 to +0.0163) * |
| 4 years, older years as priors | 0.1547 | −0.7% (−0.0031 to +0.0010) | | | | |

- **For the trees, history beyond four years changes nothing** (−0.3% with all years, not distinguishable from zero). One year is too little (+6.3%). Using the older years as priors and seasonal patterns gives −0.7% overall and −1.5% for snow plowing (interval −0.0042 to +0.0004), which is the right direction and not established.
- **For a counting curve, more history is harmful.** All years is 37% worse than four, and one year is 22% better. A counting curve is an average. The winters of 2013 and 2015 hold 50,000 of the 80,000 snow cases, and in those winters only 44% to 62% of requests were closed within a week, against about 90% in an ordinary one. Averaged in, they make the curve forecast a historic blizzard every winter.
- **Weighting by age does not rescue it**: +4.7% for the blend.

One winter request type is missing from all of this. "Unshoveled Sidewalk" has 57,493 legacy cases and no counterpart in the mapping, because the mapping was drawn from the services the new system had shown by November and no snow service had appeared yet. It will need a mapping decision before its first winter.

What this shows and what it does not. It shows that inside one system, more winters of history did not make the next winter easier to forecast, and that a model which averages over history is damaged by old extremes. It does not show how the new system will behave in a winter. The two systems close cases at different speeds in the first half day, and no winter request has gone through the new one.

There is one thing here for the product, though it is outside this study's question. The released counting curve weighs every new-system case equally, however old. That is right today, with at most sixteen months of history. The winter table says it will stop being right as years accumulate. The strategy comparison tested recency weighting on four months of data and rejected it, correctly for those months. It should be tested again once the new system has a second year.

## 8. Costs

`costs_measured.csv`, `data_handling.csv`. The fits of the comparison shared the PC with other work, so their timings say more about that evening than about the windows. Each window was therefore measured again afterwards: one fit at a time, each in a process of its own so that the memory peak belongs to that fit alone, on the last and largest fold, with the machine otherwise idle (under 5% busy and 21 GB free before every fit). The machine has 24 cores and 31 GB of memory.

| Window | Legacy cases | Training rows | Train time, 16 threads | Peak memory | Yearly files to read | Their size | Time to normalise them |
|---|---|---|---|---|---|---|---|
| `new_only` | 0 | 600,065 | 0.20 min | 3.4 GB | 0 | | |
| `from_2023` | 568,271 | 4,644,522 | 0.95 min | 5.1 GB | 4 | 0.63 GB | 23 s |
| `from_2020` | 1,116,196 | 8,435,255 | 1.70 min | 7.2 GB | 7 | 1.08 GB | 40 s |
| `from_2015` | 1,893,411 | 14,216,871 | 2.88 min | 10.1 GB | 12 | 1.71 GB | 65 s |
| `all_years` | 2,138,694 | 16,448,717 | 3.33 min | 11.1 GB | 16 | 1.93 GB | 73 s |
| `all_reliable` | 1,880,733 | 13,941,790 | 2.81 min | 10.0 GB | 16 | 1.93 GB | 73 s |
| `all_reliable_decay_2y` | 1,880,733 | 13,941,790 | 2.71 min | 10.2 GB | 16 | 1.93 GB | 73 s |
| `older_as_priors` | 568,271 | 4,644,522 | 1.10 min | 6.1 GB | 16 | 1.93 GB | 73 s |

A training row is one case in one time interval, which is why 2.1 million cases become 16 million rows.

- **Time grows in step with the rows, and it is not what rules a longer window out.** All years takes 3.5 times as long as the release window. On 4 threads the release window trains in 1.9 minutes and all years in 6.7. The evaluation plan allows a candidate 30 minutes on a 4-core machine.
- **Memory is the real cost.** 11.1 GB against 5.1 GB. A standard hosted runner for a public repository has 4 cores and 16 GB ([GitHub's documentation](https://docs.github.com/en/actions/reference/runners/github-hosted-runners), read on 23 December 2026). All years fits on one only with the memory-lean fit written for this study. The release code builds its training table twice over: it needs 6.6 GB for the release window, measured, and would need about 18 GB for all years, estimated from the size of the table.
- **A caution on the memory column.** The study's process keeps every legacy year loaded whatever the window, which is why `new_only` shows 3.4 GB for a table of a quarter of a gigabyte. A job that read only its own window would need less in every row. The differences between rows are what matter.
- **Data to read.** Sixteen yearly files and 73 seconds of normalising, against four files and 23 seconds. The refresh downloads and verifies all sixteen every day whatever the model uses, so this is a cost of the training job only.
- **Forecasting costs the same in every window.** The model is 1,200 trees whatever it was trained on: 8.5 to 8.7 MB as text, and 60 to 81 milliseconds for the trees' part of 1,000 forecasts. The serving budget is not touched by the choice of window.

The study itself took about 240 tree fits. The timings recorded while the comparison ran, with the main build working on the same PC, are in `costs.csv` and are one and a half to two times as long.

## 9. Decision

**H1. The legacy window stays where it is: January 2023.** No longer window passes the rule, the data rule out a gain of 1% for all of them, and they cost up to three and a half times as much to train. Rejected: `all_years`, on the argument that more data cannot hurt. On answered requests it is 0.25% worse with an interval that ends at zero, and in the winter backtest the same idea made a counting curve 37% worse. More data from a different regime can hurt.

**H2. Legacy history from 2023 stays in the training data for now.** Taking it out costs 1.4% overall and 17% for services in their first month, both supported. Rejected: dropping it because answered requests do not need it. That is true today (+0.1%, not distinguishable from zero), but the snow services have no new-system history at all, and a model without legacy history has nothing to say about them.

**H3. Test "no legacy history at all" again at every retraining, and drop the legacy rows when it stops costing anything.** The legacy system is closed, so its history can only age. The migrations are over, so no service is in its first month any more. The condition to drop it: on the fresh comparison window, `new_only` is not worse on any group, and the winter services have been through a winter in the new system. This is one extra model fit per retraining, about a quarter of a minute.

**H4. Weighting by age is not adopted.** It is the only variant with a consistent sign. Its gain is 0.25% to 0.33% depending on the seeds and the half-life, and every interval includes zero. A different recipe has to beat the model in service by 2% over eight weeks of shadow running (evaluation plan, section 7). This is a seventh of that.

**H5. If older years are ever used, use the checked set (`all_reliable`), not `all_years`.** The two score the same. The reason is not accuracy. It is that 258,245 of the older cases record something other than a resident waiting for the City, and a model should not be trained on a label nobody can explain.

**H6. The older yearly files stay in the snapshot store and out of training.** They are already downloaded and verified with every refresh, they cost 1.3 GB of disk, and they were what made sections 3, 4 and 7 possible. The training job reads four of them.

**H7. Nothing here is a reason to answer more requests.** The largest effects of older history are on young, rare and unsupported services, and none is established. The support rule is unchanged.

**What would change this decision.** A winter in the new system (first evidence in April 2027). A second year of new-system history, which would allow a real test of seasonal patterns. A better mapping: 1.18 million legacy cases are excluded by the mapping, and this study did not touch them.

## 10. Mistakes and surprises

Mistakes in this study's own work:

- **The memory-lean fit was a different model at first.** It built the training table before giving LightGBM its settings. LightGBM chooses its bin boundaries from a random sample of rows, and the sample depends on the seed, which is one of the settings. Same rows, other boundaries, other trees: 31% of the 7-day forecasts on the first fold moved by more than a point. The equivalence check caught it before any window was fitted, and the fit now returns the release forecasts exactly.
- **Four-byte numbers would have been a second way to get it wrong.** They halve the memory and move 38% of forecasts by more than a point, for the same reason. The study keeps eight-byte numbers, so its release-window model is the release model.
- **A commit message describes a change the commit does not contain.** `2e82f4f` says it corrects the unit of the forecast timing. That correction was already in `f0ed286`. History was not rewritten.
- **A sentence in the winter protocol was wrong.** It says heat complaints are scored from the winter of 2021-22. The rule as written and coded scores a request if its own record passes the safeguards, and heat records pass from January 2021. So 353 heat requests of January to March 2021 are scored as well. The rule was applied as coded. The sentence was the error.
- **Two of my runs had to be stopped.** While the main build fitted its staging model, free memory on the shared PC fell to 4 GB. I stopped my two smaller runs, and the fit now waits until the machine has room for its table.

What I expected and did not get:

- I expected older history to help rare services and winter services. It helps neither in a way that can be established, and for a counting curve in winter it does real damage.
- I expected the release window to be the legacy period most like the new system. At one day it is the least like it.
- I expected the recording checks to show up in accuracy. `all_years` and `all_reliable` score the same. The checks matter for what the labels mean, not for the score.
- I expected priors and seasonal patterns from the older years to be the clever way of using them. For the trees they change nothing (0.00%).
- I did not expect the release window's own legacy history to be undetectable on answered requests.

## 11. Limits

- **Fifteen weeks of test requests, from one late summer and autumn.** The intervals are honest about that. They can rule out a 1% gain. They cannot rule out a 0.5% one.
- **One seed per window except the reference and `new_only`.** Seed spread is about 0.1%, small beside the intervals.
- **The mapping was taken as given.** Whether the 1.18 million unmatched legacy cases hold information is a different study.
- **The reliability rule for 2024 onwards uses all development data to date a breakdown**, as in the main experiments. One request type in one fold is dated with hindsight.
- **The recording checks use two limits of 10%** chosen from the recording shares. Moving them would move a few type-years. Since the checked and unchecked sets score the same, no conclusion depends on them.
- **The winter backtest is the old system.** It says what more winters were worth there.
- **One model family.** The trees are the release design with its settings. A model built to use long histories, with trend or era terms, was not designed here.
