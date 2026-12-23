# Protocol for judging the request-signals findings on new requests

This document is committed before any request opened in its window exists in any file this project has read, and before any outcome of a request opened after 22 December 2026 has been scored. Its purpose is the same as the evaluation plan's: every choice that could be bent toward a good-looking result is fixed first.

It does not replace `evaluation_plan.md`. The release criteria, the promotion criteria and the reserved period's single evaluation stand as they are. This protocol adds one thing: a pre-registered comparison on fresh requests for what this research found on development data.

**Status of everything found so far.** Exploratory. The baselines, the splits and the trees were all scored on development requests, and several choices (which splits to try, the two-scale settings) were made on those same requests. Nothing below is a result until this protocol has been run.

**What residents wrote is not part of this protocol.** Work on descriptions and photographs is paused until permission is clarified with the City (`benchmarks/request_signals/pause.py`). No test below uses them, and none of its choices rests on the description pilot.

## 1. The window

| | |
|---|---|
| Requests | Every new-system request opened from **Monday 28 December 2026, 00:00** to **Sunday 21 February 2027, 23:59:59**, Boston time. Eight whole weeks |
| First eligible evaluation date | **Tuesday 2 March 2027**, on the City file published that morning. By its 08:30 cutoff every request of the window is at least 8 days old, so every 7-day answer is known |
| 30-day answers | On 2 March they are known for requests opened through 30 January. Reported as secondary, on those requests only |
| Run | Once. No look at any score before 2 March. A second run needs a written reason, recorded beside the first |

Why this window. Eight weeks is the evaluation plan's minimum for a change of recipe. It starts on a Monday so that whole calendar weeks can be resampled, and on the first Monday after this protocol was committed, so that no request of the window existed when its choices were fixed. Requests of 23 to 27 December were arriving while this research was running, and its intake watch, which ran for 77 minutes on 23 December, saw some of them. They are left out.

Requests opened from 23 November to 27 December are not scored by this protocol. They may be counted and trained on, as they would be in service.

What the window will contain that development did not: January and February, New Year's Day, and whatever the snow services do. It is the first winter at full volume in the new system, which was open last winter at about a thousand requests a month. Nothing is excluded for being hard.

## 2. What a forecast is, and when it could have been served

**Frozen recipes, replayed.** Every model below is a recipe: code at a named commit plus fixed settings. A counting curve is recounted each morning from what the City had published by then, exactly as in the experiments (`benchmarks/request_signals/counting.py`). Trees are fitted once on what was published by the start of the window and held for the eight weeks, as in the final evaluation. No recipe is changed after this commit, and none is fitted to anything in the window.

**The information rule is the product's own.** A request filed at or after noon uses the City file with the 08:30 cutoff of that day. A request filed before noon uses the previous day's. After a missed publication the last file published is used and the forecast is still scored. After 96 hours without a file the product gives no forecast, and those requests are counted as not answered.

**What this is and is not.** The forecasts are computed after the window from files as they stand then, by recipes fixed before it. That is a *frozen-recipe replay on fresh requests*. It is not a log of forecasts made live. Where the two can differ is in fields the City changes after first publishing them. To bound that, a copy of the City's new-system file is kept each day it is fetched (`city_file_changes.py fetch`), and the report states for how many days of the window a same-day copy exists and how many case fields differed between a day's copy and the final file. If the product's own monitoring loop is in service during the window, the forecasts it logged for the released model are used as logged, and labelled as live. Keeping the daily copy is not automatic and nothing in this protocol sets it up. Section 8 says what follows if the copies are missing.

**The 8-hour question.** With the City's daily file a request is first seen a median of 18 hours after filing, and 86% of requests are first seen more than 8 hours after filing (development figures). So an 8-hour forecast can only be an answer given *before* filing, from the issue type, the place and the clock. It is scored on every supportable request with 8 hours of follow-up, including the 65% already closed or handed off when the daily file first shows them. The report states that share for the window. No request first seen after its closure is called a live early prediction.

## 3. The models

Code revision for every recipe: the commit that adds this file.

| Name | What it is | Role |
|---|---|---|
| Reference | One closing curve per service, recounted daily | The product's own baseline |
| Simple, primary | The service curve on two scales: all history, and the last weeks (half-life 28 days) pulled toward it with the strength of 200 cases | Locked comparator for 1, 3 and 7 days (`baselines/selection.json`) |
| Simple, 8 hours | The curve by service, kind of day, part of the day and neighborhood | Locked comparator for 8 and 4 hours |
| Released blend | The released model as released | The champion |
| Place | "Simple, primary" split by whether the request's point lies in an open space. For 8 and 4 hours: "Simple, 8 hours" with the same split placed first | Challenger. Uses the City's Open Space layer as retrieved on 23 December 2026 (hash in `outputs/request_signals/layers/manifest.json`), for the whole window |
| Place, in the blend | The released blend with one change: its counting half is split by service, then place, then time slot, instead of service, then time slot. The trees are the released trees, untouched (`place_in_blend.py`) | Challenger: the place split in the released design |
| Released recipe, refitted | The released recipe with its trees fitted once on what the City had published by the start of the window | Comparator for the operational blend, so that both sides have trees of the same age |
| Operational blend | The same, with the trees given ten more inputs: inside an open space, filed in the app, and the eight recent-pace numbers of the service as the City's file shows them at the 08:30 cutoff (`tree_challenger.py`, variant `all_city_file`). The counting half is the released one | Challenger: every operational input that helped on development data, in the released design |

Not in the confirmatory set, and why:

- **The reporting channel as a split of its own.** It adds about 0.5% on development data. It enters only inside the operational blend, under the validity condition of section 8.
- **Anything a resident wrote.** Paused. See above.
- **The assigned team.** It is not known at filing.
- **Days until trash collection, rain, and the workload of the usual team and department.** Each was tried on development data and did not help. The team and department numbers are 96% or more explained by inputs the release already has.
- **Repeat incidents nearby.** They need a live feed.

## 4. Who is scored

- **Supportable requests**: the service had at least 100 cases of support for each of the 1-, 3- and 7-day questions on the day, from opening times alone. This is the released support rule without its month-old requirement, and it is the population of this protocol's tests. The reason is in the write-up: the month-old requirement kept the largest service out of the development comparison.
- **Answered requests**: the released support rule as it is. Every table is repeated on them.
- **All requests** with a known service: reported, so that nobody is dropped without a trace.

A request counts for a horizon if it was opened at least that long before the file's cutoff. Nothing about how it ended decides whether it counts. A hand-off counts as not closed at every horizon. Illegal Graffiti is scored like every other service here, and stays counts-only in the product whatever this shows.

Coverage (the share of the window's requests in each population, by week) is reported beside every score.

## 5. Measures

- **Primary**: the mean Brier score over the 1-, 3- and 7-day questions, on requests old enough for all three.
- **8-hour study**: the Brier score at 8 elapsed hours is primary, at 4 hours secondary. 1, 2, 12 and 24 hours are exploratory. Eight elapsed hours is not the end of the calendar day: the report states how often the two answers differ (3.7% in development, 6.7% for requests filed after 4 pm).
- **Differences** are paired on the same requests and given as absolute and relative differences with a 95% interval from 2,000 resamples of the eight calendar weeks. Eight blocks make a coarse interval, and the report says so beside each one.
- **Calibration** at 8 hours and 1, 3 and 7 days: the average forecast against the share closed, and the gap across ten bands.
- **Capped time**: mean absolute error of the middle estimate with time capped at 7 days, as in the duration benchmark.
- **Still open**: for requests still open after 1, 3, 5, 7 and 14 days, the chance of being closed by day 3, 7, 7, 14 and 30, computed as (closed by later − closed by age) / (still open at age) from the service curve of the day asked, with hand-offs counted as no longer open and a floor of 0.02 under the denominator.
- **How often an answer changes something**: the share of requests whose 1-day chance moves by 10 points or more under a challenger, and among forecasts of 90% or more and 10% or less, the share that were wrong.
- **Cost**: time to build each recipe's state, time per forecast, memory.

## 6. The tests, fixed now

Each test is one paired comparison on supportable requests. A challenger "passes" a test when the interval of the difference lies entirely below zero after the correction of section 7.

| | Test | Development evidence | What it decides |
|---|---|---|---|
| T1 | Place against "Simple, primary", primary metric | −0.44% at the current mix (−0.68 to −0.27) | Whether the place question has any measurable value on new requests |
| T2 | Place, in the blend, against the released blend, primary metric, answered requests | −0.39% (−0.46 to −0.32) | Whether the place split would help the released design. The test that matters for the product |
| T3 | Place against "Simple, primary" within Dead Animal General, Overflowing Trash and Litter & Debris, one test each | −6.0%, −2.7%, −1.8% | For which services the question is worth asking |
| T4 | "Simple, 8 hours" against the reference, Brier at 8 hours | −13.0% | Whether a same-day answer is better than a per-service average on new requests |
| T5 | Released blend against "Simple, 8 hours", Brier at 8 hours | +0.2% (−3.5 to +3.4) | Whether a same-day answer needs the trained model at all |
| T6 | Released blend against "Simple, primary", primary metric | −1.7% (−3.3 to +0.7) | Whether the released model beats the best simple model on today's mix |
| T7 | Operational blend against the released recipe refitted, primary metric | −0.81% (−1.25 to −0.47) on supportable requests, −0.93% (−1.33 to −0.52) at the current mix | Whether the operational inputs are worth a shadow run |

**Thresholds.**

| Outcome | Rule |
|---|---|
| Research target met | The challenger is at least 5% better than the strongest relevant simple method, and passes its test |
| Worth a shadow run | In T2 or T7 the challenger is at least 2% better than its comparator on answered requests and passes, and every tolerance below holds. This is the evaluation plan's bar for a new recipe. A replay cannot replace the shadow run in service that the plan requires. It can justify starting one. The development evidence for both is under 1%, so this protocol expects the answer to be no, and says so now |
| A question worth asking | T3 passes for a service, and that service's 1-day average forecast under "Place" is within 0.05 of the share closed, for requests in an open space and for the others separately |
| Simple is enough at 8 hours | In T5 the released blend is not at least 2% better with an interval below zero |
| Otherwise | The release stays as it is |

**Calibration tolerances**, the evaluation plan's: average forecast within 0.05 of the share closed and a band gap of at most 0.06, at each of 8 hours and 1, 3 and 7 days; no service with 200 or more requests more than 0.10 off at 7 days; still-open forecasts within 0.05 on each cohort of 500 or more requests.

**Subgroups reported, not tested**: every service with 200 or more supportable requests, app and phone, kind of day, inside and outside an open space, each week. A subgroup that does worse under a challenger than under its comparator by more than 5% is listed as a failure whatever the overall result.

## 7. Many tests, one conclusion

There are nine tests (T3 is three). They are corrected together by Holm's method at 5%: the tests are ordered by the share of resamples in which the challenger was not better, and each is held to a stricter bar than the next. Everything outside the nine is exploratory and is labelled so in the report.

## 8. What can go wrong, and what then

| If | Then |
|---|---|
| The City's file is missing for a day | The previous file is used, as in service. The day is listed |
| The file is missing for more than 96 hours | The requests filed in that time are "not answered" and stay in the coverage tables |
| A service's name changes or a new service appears | It is scored under the name the City gives it. A service with under 100 cases of support is not supportable, as always |
| The Open Space layer changes during the window | The copy of 23 December is used throughout. A later copy is compared with it and the number of requests whose label would differ is reported |
| A request has no point | It forms its own group in the place split, as in development |
| The reporting channel of a case differs between two daily copies for more than 0.1% of the cases open on the earlier day | T7 is reported as not valid and no conclusion is drawn from it. The channel would then be a field that is rewritten after filing, and a model given it could be reading the outcome |
| Fewer than 28 of the 56 days have a same-day copy of the file | The same: T7 is not valid, because the condition above could not be checked |
| The clock checks of the product fail on a file | The evaluation stops. Nothing is scored on a file whose clock is in doubt |
| Fewer than 3,000 supportable requests are old enough | No test is run. The window is extended by whole weeks until there are, and the report says so |

## 9. What stays out

- The reserved period, 23 November to 22 December 2026. It is not scored again by anything.
- What residents wrote.
- Any tuning. A setting of a recipe that turns out badly in the window stays as it was for the report.

**One thing no test here can see.** Every score in this protocol is computed from the City's file. On 14 sampled development days the file left out about one request in 25, and more often the ones that stayed open, so that the 7-day closing share counted from the file was 1.5 points above the share counted from both of the City's sources (`reports/request_signals/missing_requests/`). Two models compared on the same requests are compared fairly. A statement that a forecast "matches what happened" is a statement about the requests in the file. The report repeats that check only if reading through Open311 has been allowed again by then. Otherwise it carries the development figure as a stated limit.

## 10. What the report will contain

The nine tests with their intervals before and after correction, every table on the three populations, aggregate and per service kept apart, coverage by week, calibration, the still-open cohorts, the subgroup failures, the cost, the share of days with a same-day copy of the file, and a plain statement for each line of section 6's threshold table.
