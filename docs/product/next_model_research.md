# Research for the next model

The released model was chosen, evaluated once on reserved cases and approved as a release candidate. This document asks what a later model should do differently. It covers the six questions set for this research: why most of the model's gain sits at the one-day horizon, Illegal Parking, long-duration services, seasons, the use of historical data, and services with few observations.

Three rules hold throughout.

- **Development data only.** Every script cuts the data at 23 November 2026 before anything else sees it, and stops if it finds a later row. The reserved period has had its one evaluation. Nothing here is fitted to it or scored on it.
- **The released model does not change.** Its forecasts are read as they were stored when it was chosen.
- **A candidate from this research has earned a test on requests that do not exist yet, and nothing more.** The reserved period cannot be that test any longer. Its result is known and it shaped which questions were asked here.
- **Nothing here describes fewer than 11 requests.** A count from 1 to 10 is written as "under 11", and a share is left empty when its numerator, or what is left of its group, is from 1 to 10. This rule was strengthened on 23 December 2026, after these tables were first published. They were produced again through it on 24 December, and the few figures this page had quoted from cells that are now empty were taken out (section 11).

Everything can be regenerated. Each script writes aggregate tables to [`reports/next_model/`](../../reports/next_model/) and one line to `ledger.jsonl` there, with the data version and the code revision.

```bash
python benchmarks/next_model/horizon_gain.py            # where along the closing curve the model beats the reference
python benchmarks/next_model/input_ablation.py          # what the clock is worth to the trees, hour by hour
python benchmarks/next_model/illegal_parking.py         # the service, its weeks and days, and how often any service is 10 points off
python benchmarks/next_model/drift_tracking.py          # five legacy years replayed: which way of counting follows a moving service
python benchmarks/next_model/counting_candidates.py     # three changes to the counting half, on the development folds
python benchmarks/next_model/slow_services.py           # the seven long-duration services
python benchmarks/next_model/seasons.py                 # how seasonal closing is, and whether a forecast gains from knowing it
python benchmarks/next_model/little_history.py          # large services made to look new, and what a new service should start from
python benchmarks/next_model/little_history_legacy.py   # the same experiment on five legacy years
python benchmarks/next_model/tree_inputs.py             # the released trees without the state of the system
python benchmarks/next_model/filing_inputs.py           # counting curves split by other things known at filing
python benchmarks/next_model/combined_candidate.py      # everything that helped, stacked
python -m pytest tests/test_next_model.py tests/test_next_model_report_rule.py -q    # 94 tests
```

The studies print nothing. Each writes its tables and one ledger line through `benchmarks/next_model/report_rule.py`, where every column of every table is classified, and says only that it ran.

The two scripts that refit trees (`input_ablation.py`, `tree_inputs.py`) keep their forecasts in `outputs/next_model/`, outside Git, and reuse them. A first run takes about 10 and 20 minutes, a rerun seconds. Every other script takes between 5 seconds and 2 minutes.

The historical-data question has a study of its own, on the branch `research/history-ablation` (`docs/product/history_ablation.md` there). Section 8 says what this research adds to it and does not repeat its experiments.

## The short answer

1. **The gain sits at one day because the model's extra knowledge is about the first day.** On the requests the product answers, 67% of the improvement over the reference comes from the 1-day question, 20% from the 3-day and 13% from the 7-day one. What the model knows and the reference does not is mostly *when* a request was filed. That decides whether a crew sees it today or after the weekend, and it stops mattering once a working day has passed: closing shares differ by 21 points between time slots after 4 hours, by 5 points after 24 hours and by 1 point after 48. Measured along the whole curve, the model is 16% to 18% better than the reference at 4 to 8 hours and 2% better at 24 hours. The one-day question catches the end of the effect.
2. **Illegal Parking is a service in motion more than a miscalibrated one.** A parking request is closed within hours or not at all: the median closure takes 2.2 hours and 95% of closures come within a day. So its 7-day share is really a same-day share, and that moved between 84% and 97% from week to week in its six development weeks. Its largest error has a specific cause. The service's first weekend was slow and later weekends were not, and over the next five weekends the model forecast 67% to 75% on average for weekend requests, of which 86% to 95% were closed within a day. No change tried here repairs that, and none forecast its one bad development week any better.
3. **A flat 10-point limit per service is missed by some service in about half of all three-week windows.** In development the released model had at least one service more than 10 points off in 7 of 13 three-week windows. The check that set the limit used two-week windows, which let fewer and larger services in.
4. **Counting every case the same will stop being right within a year.** Replayed over five legacy years, a curve that weighs recent weeks more is 5% to 8% better than one that weighs all history equally, and better in each of the five. On a record of under six months the difference is under 1%, which is why the released model is right not to do it yet.
5. **Seasons are real and a forecast that follows recent weeks already has them.** Closing shares swing by a median of 9 points between the slowest and fastest month, but the pattern repeats from year to year for only 8 of 36 request types, and knowing it adds 0.1% to 0.3% on top of recency.
6. **Long-duration services are hard because the request does not say much.** For the seven slow services the forecasts explain 3% to 9% of what could be explained, against 13% to 32% elsewhere. Nothing known at filing separates their requests by more than a few percent.
7. **A service with little history should start from the all-services curve scaled to its own speed.** With one week of history a counting curve reaches 91% of its full-history accuracy under the released rule and 97% with the scaled start. In the legacy system the same change is better in 28 to 33 of 39 request types, depending on how much history is visible. A service's team, its legacy curve and its department all do less.
8. **Everything that helped, stacked, is 1.1% better than the released model on development data, and 0.7% without an input whose reliability is unverified.** The evaluation plan asks a new recipe for 2% in a shadow run. Nothing here reaches it.

What I recommend is in section 10. In one line: keep the released model, change nothing in the release, and put two things on the list for after the beta, recency weighting once the new system is a year old and the scaled start before the first new service arrives.

## Terms used below

- **Closing curve**: for one request, the chance that the City has recorded the case as closed by the end of each time interval. The chances at 1, 3, 7, 14 and 30 days are read off it.
- **Reference**: one closing curve per service, obtained by counting and recounted every day. It knows the service and nothing else.
- **Released model**: the average of two closing curves. The **counting half** is a curve per service and time slot (working hours, weekday off-hours, weekend or holiday), recounted daily. The **trees** are a trained model on new-system cases and 568,271 legacy cases, refitted every two weeks.
- **Answered requests**: requests of services the product has seen enough of to show a forecast. Other requests get counts or no number.
- **Brier score**: the squared gap between a forecast chance and what happened (1 or 0), averaged over requests. Lower is better. **Primary metric**: its mean over the 1-, 3- and 7-day questions.
- **Fold**: one imitation of a deployment. A model is fitted on what was known on a Monday and forecasts the requests of the next 14 days. There are eight, from 3 August to 22 November 2026: 63,012 requests, 57,721 of them old enough for a 7-day answer, 45,827 of those answered.
- **Interval**: a difference between two models is recomputed 2,000 times on resampled calendar weeks. The middle 95% of those values is the interval. If it includes zero the data cannot tell the two models apart.
- **Half-life**: when recent cases are weighted more, a case counts for 1 on the day it is opened and for one half after one half-life.
- **Starting curve**: what a service's curve is pulled toward while it has few cases of its own. The released rule adds 20 cases of the all-services curve to every service.
- **Legacy system** and **new system**: Boston replaced its 311 software between June 2025 and November 2026, one service at a time.

## 1. Why almost 70% of the gain comes from the one-day horizon

### The fact

`horizon_gain/gain_by_horizon.csv`. Released model against the reference, on the same requests.

| Requests | 1 day | 3 days | 7 days | Share of the gain from 1 day |
|---|---|---|---|---|
| Answered (45,827) | −0.0030 (−0.0038 to −0.0021) | −0.0009 (−0.0014 to −0.0003) | −0.0006 (−0.0010 to −0.0000) | 67% |
| Not answered (11,894) | −0.0136 | −0.0115 | −0.0070 | 42% |
| All (57,721) | −0.0051 | −0.0031 | −0.0019 | 51% |

The 70% is a fact about answered requests, and it holds in every fold: between 54% and 84% of each fold's gain comes from the 1-day question (`gain_by_fold.csv`). For requests the product does not answer the gain is larger and spread over all three horizons, for a different reason (section 6).

### Where along the curve the model is better

The product reports five horizons. The closing curve has twenty points, from one hour to ninety days, and every one of them can be scored. `gain_along_the_curve.csv` and `closing_share_by_slot.csv`, answered requests old enough for a 30-day answer (37,203):

| Time after filing | Share closed by then | Largest gap in that share between time slots | Released model against the reference |
|---|---|---|---|
| 1 hour | 13% | 7 points | 0.9% better |
| 2 hours | 25% | 15 points | 7.3% |
| 4 hours | 35% | 21 points | 15.7% |
| 8 hours | 42% | 16 points | 17.9% |
| 12 hours | 48% | 9 points | 13.6% |
| 1 day | 71% | 5 points | 2.2% |
| 2 days | 76% | 1 point | 1.3% |
| 3 days | 78% | 2 points | 0.7% |
| 7 days | 80% | 3 points | 0.5% |
| 30 days | 83% | 3 points | 0.5% |

Read the third column first. Four hours after filing, 43% of requests filed in working hours are closed, 29% of those filed at a weekend and 22% of those filed on a weekday evening or night. A day later the three groups are within 5 points of each other, and after two days within 1. A request filed at 11 pm has lost a night. It has not lost a week.

The fourth column follows the third. The model's advantage peaks where the time of filing matters most and is nearly gone by the time the first reported horizon arrives.

### What the model knows that the reference does not

`headroom.csv` splits the spread of outcomes into what the service explains and what the time slot adds.

| Answered requests | 1 day | 3 days | 7 days |
|---|---|---|---|
| Spread of the outcome (share closed × share not closed) | 0.2102 | 0.1769 | 0.1612 |
| Explained by the service | 0.0783 | 0.0680 | 0.0546 |
| Added by the time slot | 0.0024 | 0.0009 | 0.0006 |
| Gain of the released model over the reference | 0.0030 | 0.0009 | 0.0006 |

The last two rows are nearly the same numbers. On answered requests the released model's gain is what the time of filing is worth, and little else. The other things the trees know (neighborhood, the state of the system, legacy history) add up to the difference between 0.0024 and 0.0030 at one day and to nothing measurable after it.

### It is separation, not calibration

A Brier score can improve in two ways: forecasts that tell requests apart better, or forecasts whose "80%" is closer to 80%. `murphy.csv` separates the two. At one day on answered requests the released model's forecasts tell requests apart better than the reference's by 0.0028, and their calibration is the same to four decimals. So the gain is not a correction of the reference's level. It is knowledge about which requests will be quick.

`recalibration_ceiling.csv` asks the opposite question: how much would a model gain if its forecasts were recalibrated perfectly, with hindsight? For the released model, between 0.0005 and 0.0009 at every horizon from 1 to 30 days. There is no reserve of accuracy in recalibration.

### Which inputs

Round 1 of the product experiments removed "hour, weekday, holiday and season" from the trees as one group and found it the most valuable input after the service. `input_ablation.py` splits that group (trees on new-system cases, eight folds, refitted without each part).

| Removed from the trees | 4 hours | 8 hours | 1 day | 3 days | 7 days | 30 days |
|---|---|---|---|---|---|---|
| Month and day of the year | +0.6% | +0.2% | +0.5% | +0.1% | 0.0% | −0.4% |
| Time of filing (hour, weekday, weekend, holiday) | +29% | +34% | +13% | +10% | +9% | +5% |
| Time of filing, from trees with no state inputs | +26% | +30% | +9% | +5% | +4% | +2% |

Positive means the trees are worse without the input. All requests, requests old enough for a 30-day answer. The place in the year is worth nothing: with four months of data it is no season, and it does not even act as a way of trusting recent cases more, which I had expected.

The third row is a check on the second. Trees without the time of filing are 9% worse at 7 days, while a counting curve gains under 1% from the time slot at 7 days. Both cannot be the worth of the same knowledge. Trees that cannot see the clock lean harder on their 39 state inputs, which change every morning and can be fitted to the luck of single days. Without those inputs the trees are *better* (1.6% at 7 days, 3.7% at 30 days, intervals below zero), and the cost of losing the clock falls from 9% to 4% at 7 days. That is still more than the 0.6% a counting curve gets from three time slots, and a counting curve with 18 finer cells gets no more than with three (section 7). I cannot fully reconcile the two. The shape is the same either way: a peak at 4 to 12 hours, a third of it at one day, a tenth of it at a week.

### What follows

- **It is a property of the work, not a weakness of the model.** Nothing known when a request is filed says much about whether it will be closed on day 5 or day 9. On answered requests the service explains a third of the spread at 7 days, and everything else the model knows explains 0.5% of the rest.
- **The primary metric measures the model where its advantage is smallest.** The mean over 1, 3 and 7 days gives the released model 1.3% over the reference on answered requests. At 4 to 8 hours it is 16% to 18%. If the product ever asks a same-day question ("will this be handled today?"), that is where this model earns its place. For Illegal Parking it is the only question there is (section 2). This is a product decision and would need its own evaluation: no sub-day horizon was part of the final evaluation.
- **Report horizons separately.** A single averaged score hides that the three horizons behave differently. Every table in this research is by horizon for that reason.
- **Expect little from new inputs at 7 days and beyond.** The gains found in the rest of this document are also small there, and the reason is the same.

## 2. Illegal Parking

In the final evaluation Illegal Parking was a third of the answered requests. The published result: the model said 94.0% would close within a week and 84.5% did, a miss of 9.5 points against a limit of 10. The reserved cases are not reopened here. This section describes the service in its six development weeks, 14 October to 22 November 2026, 8,417 requests (`illegal_parking/`).

### Hours or never

| | |
|---|---|
| Median time to closure, of the closed | 2.2 hours |
| Nine in ten closures come within | 13.3 hours |
| Share of all closures that come within one day | 95.3% |
| Requests still open after one day | 764 of 6,895 a week old |
| Of those, closed by day seven | 38.9% |

A parking complaint is about a car that is there now. If nobody comes within hours the car leaves and the request has no purpose left. So the 7-day share of this service is its same-day share plus a small remainder, and its same-day share depends on who is on duty.

### One service, three regimes in six weeks

| Opening week | Requests | Closed within 4 hours | Within 1 day | Within 7 days | Handed off within 7 days | Released model's 7-day forecast, minus what happened |
|---|---|---|---|---|---|---|
| 12 October | 881 | 27% | 63% | 84.3% | under 11 requests | +0.7 points |
| 19 October | 1,468 | 51% | 90% | 93.8% | under 11 requests | −4.2 |
| 26 October | 1,661 | 58% | 96% | 96.0% | none | −0.8 |
| 2 November | 1,500 | 68% | 96% | 97.1% | 1.1% | −1.3 |
| 9 November | 1,385 | 70% | 88% | 90.8% | 3.0% | +4.4 |
| 16 November | 1,522 | 70% | 95% | not yet known | | |

- **The first week was a service settling in.** On its first weekend, 17 and 18 October, 34% and 27% of requests were closed within a day, and most of the rest later in the week. Every later weekend day closed between 78% and 100% within a day (`by_day.csv`).
- **Then three better weeks.** 93.8%, 96.0% and 97.1% of requests were closed within 7 days.
- **Then a worse week.** In the week of 9 November 3.0% of parking requests were closed as hand-offs, which the product counts as not closed. In the week before it was 1.1%, and earlier there were none or too few to report. Fewer were closed the same day as well: 88% within a day, against 96% in each of the two weeks before. The model, which averages over all six weeks equally, said 95.2% would be closed within 7 days and 90.8% were. That is half of the miss the final evaluation later measured, already present in the last complete development week.

### The first weekend stayed in the forecast for five weeks

The clearest miscalibration in development is at one day, not at seven, and it has a cause. `counting_candidates/illegal_parking_by_day.csv`, requests from the service's second week on:

| Filed on | Requests | Closed within 1 day | Reference said | Counting half (time slots) said | Released model said | Released model with recency weighting (section 3) |
|---|---|---|---|---|---|---|
| Monday to Thursday | 4,614 | 95.9% | 83.5% | 89.9% | 91.3% | 92.5% |
| Friday | 1,173 | 86.4% | 85.7% | 85.1% | 82.2% | 83.4% |
| Saturday | 965 | 86.3% | 86.6% | 67.4% | 66.7% | 68.3% |
| Sunday | 660 | 94.7% | 86.1% | 68.5% | 74.8% | 77.8% |

The released model splits its counting curve by time slot, and one slot is "weekend or holiday". From some 300 requests of the first weekend it learned that parking is slow at weekends. Every later weekend day closed 78% to 100% within a day, and over those five weekends the model's forecast averaged 67% for Saturdays and 75% for Sundays. On the last Saturday of development it still said 72%, and 93% were closed (`illegal_parking/by_day.csv`). A count that weighs all history the same forgets only as fast as new cases arrive. For Saturdays and Sundays the reference, which cannot see the day at all, had the better one-day forecasts (Brier score 0.117 against 0.160, and 0.062 against 0.100). From Monday to Thursday the released model was the better one (0.043 against 0.060).

Two lessons, neither specific to parking.

- **A split multiplies the cost of a change in a service.** Each cell has to unlearn the old behaviour from its own cases, and the weekend cell gets new ones two days a week.
- **Recency weighting tuned on years is too slow for a service in its first month.** The settings of section 3 follow the last four weeks. They moved the weekend forecast by 2 to 3 points.

At 7 days the same forecasts are within 2 to 5 points for every kind of day, because most of what is not closed on a weekend day is closed, or not, by the following week either way.

Two more patterns (`by_hour.csv`, `persistence.csv`, `other_services.csv`):

- **Friday nights are different.** Of the 105 requests filed on a Friday between 9 pm and midnight, 43% were closed within a day, against 94% of those filed at the same hours from Monday to Thursday.
- **Bad days come in runs.** After the day-of-week pattern is removed, a day's one-day closing share still varies by 14 points (standard deviation), and it carries over to the next day with a correlation of 0.63, to the day after with 0.29, and not to the next week.
- **Among nine large services it has the most variable one-day share from week to week** (`other_services.csv`): 13.6 points of standard deviation against 3 to 7 for the others.

### How often is any service 10 points off?

Release criterion R5 says that no service with at least 200 answered requests may have an average 7-day forecast more than 10 points from the share that closed. `three_week_windows.csv` applies that check to every three-week window of development, which is about the length of the final evaluation's 7-day cohort.

| Window length | Windows | Services checked per window | Checks more than 10 points off, released model | Windows with at least one such service |
|---|---|---|---|---|
| 2 weeks | 14 | 10.7 | 2.7% of 150 | 4 of 14 |
| 3 weeks | 13 | 16.3 | 5.2% of 212 | 7 of 13 |
| 4 weeks | 12 | 18.5 | 3.6% of 222 | 6 of 12 |

The evaluation plan took its evidence for R5 from two-week development folds, where one check in 77 failed for the reference model. A longer window does not make the check easier. It lets more services reach 200 requests, and the ones it adds are smaller and harder. Over three weeks the services that miss are Illegally Blocked Sidewalk, Illegal Graffiti, Other and Street Light Outage (2 windows each) and three more with one (`three_week_windows_by_service.csv`). Illegal Graffiti is also the service that missed R5 in the final evaluation.

This does not change the final evaluation or its criteria. It says how to read them: with sixteen services checked over three weeks, one service past the limit is the ordinary outcome for this model, not a sign that something broke. The plan gave R5 a mild consequence (the service shows counts instead of a forecast), which fits.

### Its predecessor in the legacy system

Parking Enforcement had 36,000 to 58,000 requests a year from 2017 to 2023 (`legacy_by_year.csv`, `legacy_weeks.csv`). From 2016 to 2022 its weekly 7-day share stayed within a standard deviation of 1.2 to 3.4 points. Its one-day share fell slowly, from 87% in 2016 to 73% in 2022, and then to 52% in 2023, before closure recording collapsed in 2024. So the legacy record says two things. This kind of service can be steady for years. And when it moves, it moves in the first day.

### What helps, and what cannot

| Change, on development folds | Effect on Illegal Parking (primary metric) | Elsewhere |
|---|---|---|
| Weigh the last days and weeks more ("three scales", section 3), counting half alone | 3.3% better | 0.5% better overall |
| The same, averaged with the trees | 1.3% better | 0.2% better |
| A finer split by time of filing (18 cells instead of 3), counting half alone | 2.0% better, all of it at 1 and 3 days | no gain overall |
| The same, averaged with the trees | 0.6% better | no gain |
| Split by neighborhood or by reporting channel | 2.6% and 3.1% worse | section 7 |
| Scaled start (section 6) | 0.9% worse | 0.5% better overall |

None of them is the answer. The largest error found, the weekend forecast, moves by 2 to 3 points under the recency variant. In the one down week development contains, the recency variant forecast 95.7% where the released model said 95.2% and 90.8% closed (`counting_candidates/illegal_parking.csv`). It gains its 1.3% in the weeks when the service was speeding up, not in the week it slowed. In the legacy replay, when Parking Enforcement's shares fell apart in late 2023, every way of counting was 12 to 16 points off per week on average (`drift_tracking/parking_weeks.csv`).

What cannot be forecast at filing: how many officers are on duty tomorrow, and whether the City changes how it closes these requests. A model learns of either from the closures that follow, a few days late for a service that changes by the day. What the product can do about it is already in the evaluation plan: watch this service first, alert when the 7-day forecast is more than 8 points off over a week, and limit the service if it stays off. I would add one thing to the monitoring: the daily one-day share for this service, since its 7-day outcome is decided on the first day and can be seen six days sooner.

## 3. Following a service that moves

The new system has fifteen weeks of development forecasts and one large service that moved. The legacy system has years. `drift_tracking.py` replays the reference model on every morning of 2019 to 2023 for the 39 legacy request types with 5,000 or more cases (1,236,328 requests), with history from 2017, exactly as the reference works: counts from what had been recorded by 08:30, small types pulled toward the all-types curve. Only the weighting of cases differs between variants.

The replay does not refit a model 1,828 times. Each case tells us something about each time interval at one known moment, so the counts at any morning are running totals (`tracking.py`). The replay returns the stored forecasts of the two released counting models for all 63,012 development requests to within 0.00000003, and a test checks it against the release code morning by morning.

| Variant | 1 day | 3 days | 7 days | 30 days |
|---|---|---|---|---|
| Every case since 2017 counts the same (the reference, grown old) | reference | | | |
| Half-life 28 days | −6.2% | −7.5% | −6.6% | −6.4% |
| Half-life 60 days | −6.2% | −7.5% | −6.5% | −6.4% |
| Half-life 365 days | −3.9% | −4.4% | −3.7% | −3.6% |
| Recent weeks (half-life 28 days) pulled toward the type's long run, strength 200 cases | −6.1% | −7.2% | −6.1% | −5.5% |
| The same with the last days (half-life 3 days, strength 100) on top: "three scales" | −5.2% | −7.8% | −6.8% | −5.5% |

Brier score against the first row, negative is better. Three readings.

- **Recency wins in every year**: by 1.4% to 2.4% in 2019, rising to 7% to 10% in 2021 to 2023 (`by_year.csv`). It wins in 35 of 39 request types at 7 days.
- **It needs a record long enough to be stale.** When the history is cut to start three months before the first forecast, the two-scale variant is 0.6% better at 7 days in months 3 to 6, 1.2% to 1.6% in months 6 to 12, and 2.1% after eighteen months (`by_history_length.csv`). At one day it does nothing in the first six months.
- **Pulling recent counts toward the long run is the safe form.** A plain half-life of 28 days is 0.3% *worse* in the first months, when there is little to forget and it only adds noise. The two-scale form is not worse at 7 days at any record length, averaged over three starting dates. The strategy comparison tested a plain half-life of 60 days on the new system's four months and rejected it (0.5% worse). That was the right call for that variant and that record.

On the development folds (`counting_candidates.py`), three scales averaged with the stored trees is 0.20% better than the released model (interval −0.0004 to −0.0001, better in 6 of 8 folds), and 0.07% on answered requests, which cannot be told from zero. That matches what the legacy replay predicts for a system this young.

The settings were not fixed blind. The 28-day half-life comes from the legacy replay. The 3-day half-life and both strengths were picked after exploratory runs on the same development folds, so these development scores flatter the variant somewhat.

Even the best variant leaves a type's week 3 points from its 7-day forecast on average, and more than 10 points off in one type-week in ten (`weekly_gap.csv`). Recency shortens the lag. It does not remove the surprise.

## 4. Long-duration services

Seven of the 33 services with 300 or more requests close fewer than 60% of them within 30 days: Sidewalk Repair, Street Light Outage, Street Light Other, Planting Request, Pruning Request, Illegal Graffiti and Utility Contractor Complaints. They are 12.3% of the requests forecast in development (`slow_services/`). For these the product shows chances by horizon and no typical duration.

| | 1 day | 7 days | 14 days | 30 days |
|---|---|---|---|---|
| Share closed, slow services | 19% | 33% | 38% | 44% |
| Skill of the released model, slow services | 3% | 4% | 6% | 9% |
| Skill of the released model, other services | 32% | 22% | 17% | 13% |

Skill is 1 minus the Brier score divided by the spread of the outcome: 0 is no better than quoting the overall share, 1 is perfect. Within a slow service the forecast is close to one number for every request.

**Why.** `what_separates.csv` measures how much of the difference between requests of the same service each thing known at filing explains, beyond what chance would show.

| Within a slow service, at 30 days | Share explained |
|---|---|
| Neighborhood | 0.5% to 5% (Planting Request 15%) |
| Month of filing | 0.2% to 5% (Planting Request 11%) |
| Time slot | at most 0.5% |
| Day of the week | under 1% (Planting Request 2%) |

A pruning request is done when a crew's route reaches the street. A sidewalk panel waits for a contract. None of that is in the request, and the published file does not carry it either.

**Three things that can be said.**

- **The reference over-forecasts slow services far out**, by 4.7 points at 60 days and 12 points at 90. For Sidewalk Repair it says 52% closed within 90 days and 19.5% were. The cause is the starting curve: a service a few months old has no cases old enough for the late intervals, so those come from the all-services curve, which is much faster. The trees cut the 90-day gap to 4 points. A scaled start (section 6) halves the counting half's gap, from 12 points to 6, and makes the released design 2.5% better for slow services at 90 days (interval below zero).
- **The state of the system misleads the trees here.** New-system trees are better for slow services *without* the 39 state inputs, by 0.010 at 14 days and 0.018 at 30 days (intervals below zero). Recent closing counts say little about a queue that takes months.
- **In three of them, phoned-in requests close more often.** For Sidewalk Repair 31% of phoned-in requests are closed within 7 days against 17% of those from the app, for Illegal Graffiti 64% against 42%, for Street Light Outage 36% against 26%. In the other slow services the two are within a few points. Section 7 says why this is not yet usable.

I expected to find an input that would lift these services. There is none in the file. What would help is information the City has and does not publish: whether a work order exists, and where the crew or contractor is in its schedule.

## 5. Seasons

The new system is at most sixteen months old and most services have been in it for under six. It cannot show a season. The legacy system can (`seasons/`).

**How seasonal is closing?** For 36 legacy request types and each calendar month of 2016 to 2022, the share closed within 7 days, measured against that type's own year. The median swing between a type's slowest and fastest month is 9.3 points. Graffiti removal swings by 28 points (slow in December, fast in June), tree maintenance by 20, street light outages by 15, pothole repair by 14.

**Does it repeat?** A pattern is only useful if next year resembles it. Comparing each type's pattern in even years with its pattern in odd years, 8 of 36 types repeat (correlation 0.5 or more): graffiti removal, unsatisfactory living conditions, tree maintenance, ground maintenance, street light outages, pothole repair, abandoned vehicles and one bulk-item type. For the others a month's deviation in one year says little about the same month in another.

**Does knowing the season help a forecast?** The five-year replay, with one more variant: the recent count is pulled toward what the same type did in the same part of the year in earlier years, instead of toward its record of all months.

| 1,236,328 legacy requests | 7 days, all types | 7 days, the seasonal types |
|---|---|---|
| Following recent weeks, against all history counted the same | −6.9% | −5.0% |
| Adding the season on top of that | −0.09% | −0.23% |

A forecast that follows the last four weeks is already in the season. The season adds a tenth of a percent.

**Does a legacy pattern carry into the new system?** Two services have ten or more months in the new system and a mapped legacy type with enough history. Street Light Outage's monthly shares follow its legacy pattern (correlation 0.74 over 14 months). Fallen Tree or Branches does not (0.19). Two services settle nothing.

So no seasonal input is proposed. Snow requests are a different matter. They do not slow down in winter. They do not exist outside it, and the new system has seen one. That is a service with no history, which is the next section.

## 6. Services with little history

### What happened in development

`little_history/by_own_cases.csv` groups every development request by how many cases of its service the new system had seen that morning. Primary metric, lower is better.

| Cases of the service seen so far | Requests | A forecast that knows nothing of the service | Reference | Trees alone | Released model | Released model with a scaled start (below) |
|---|---|---|---|---|---|---|
| under 30 | 1,326 | 0.287 | 0.241 | 0.197 | 0.208 | 0.190 |
| 30 to 99 | 1,253 | 0.295 | 0.152 | 0.139 | 0.135 | 0.125 |
| 100 to 299 | 2,394 | 0.251 | 0.134 | 0.137 | 0.133 | 0.133 |
| 300 to 999 | 8,162 | 0.226 | 0.150 | 0.145 | 0.144 | 0.144 |
| 1,000 to 2,999 | 24,614 | 0.188 | 0.109 | 0.107 | 0.107 | 0.107 |
| 3,000 or more | 19,972 | 0.153 | 0.100 | 0.100 | 0.099 | 0.099 |

- **A starting point matters below about 100 cases and not above.** From 100 cases on, every model in the table is within 4% of every other.
- **Under 30 cases the trees alone beat the released model.** They carry what the legacy system knew about the service. The counting half knows only the all-services curve, and averaging the two pulls the forecast the wrong way.
- The first two rows are 2,579 requests, and the product answers none of them. That is too few to choose a starting point on. The next step makes the question larger.

### A controlled experiment

A large, long-established service is made to look new. Only the cases it opened in the last D days are visible, everything else in the system stays as it was, and the forecast for its real requests is compared with the forecast from its full history. Nineteen services qualify (500 or more scored requests arriving when the service was at least 90 days old): 21,243 requests instead of a few hundred. The experiment is about the counting curve only. Refitting the trees for every condition would take many hours on a shared PC.

Starting points compared (`little_history.py`):

- **Released rule**: the service's own count, pulled toward the all-services curve.
- **Scaled start**: pulled toward the all-services curve *scaled to the service's own speed*. If a service has closed half as many cases as the all-services curve would have closed, given how long each of its cases has been watched, the curve it starts from is slowed to half speed. Five closures of evidence for "average speed" are added, so a handful of cases barely moves the scale.
- **Two speeds**: the same, with one speed for the first three days and one for everything later.
- **Team start**: pulled toward the curve of the team that usually handles the service.

`made_young.csv`: share of the gain from full history that each starting point recovers (primary metric; 0% is a forecast that knows nothing of the service, 100% is the full-history curve).

| History visible | Cases visible, on average | Released rule | Scaled start | Two speeds | Team start |
|---|---|---|---|---|---|
| 1 day | 17 | 31% | 67% | 66% | 40% |
| 3 days | 53 | 71% | 87% | 88% | 74% |
| 7 days | 125 | 91% | 96% | 97% | 92% |
| 14 days | 254 | 97% | 98% | 98% | 97% |
| 28 days | 539 | 99.5% | 100% | 100% | 99.6% |

With the scaled start a service three days old is forecast nearly as well as a service a week old under the released rule. The differences from the released rule have intervals below zero up to 14 days.

The same holds when a service is made rare instead of young (`made_rare.csv`: one case in 100 visible over its whole history, 29 cases on average): 72% under the released rule, 93% with the scaled start. With one case in 30 visible (100 cases) it is 94% against 98%, and with more nothing is left to gain.

### One speed or two

The first run of this experiment used four services and showed the scaled start *hurting* the 30-day question for services with 3 to 14 days of history. So I measured the assumption behind it: that a service twice as fast as average on its first day is twice as fast in every later interval. `speed_carry_over.csv` gives, across services, how much of the speed measured in one stretch of the curve shows up in a later one (1 = all of it, 0 = none).

| Speed measured on the first day, applied to | Legacy, 39 request types | New system, 33 services |
|---|---|---|
| days 1 to 3 | 0.97 | 0.33 |
| days 3 to 7 | 0.64 | −0.09 |
| days 7 to 14 | 0.23 | −0.58 |
| days 14 to 30 | 0.09 | −0.59 |

In the legacy system a type's first-day speed says almost nothing about its speed after a week. In the new system it points the other way: services that close most requests on the first day are slower than average with what is left. Speed measured between days 3 and 7 does carry over to the intervals up to 30 days (0.5 to 1.0 in both systems). There are two regimes, the first days and the long wait, and one number cannot describe both.

Hence two speeds, split at three days. A service with no cases beyond three days yet starts its later intervals from the unscaled curve.

| 30-day question, against the released rule | 3 days of history | 7 days | 14 days |
|---|---|---|---|
| New system, one speed | −0.4% | +0.9% | −0.4% |
| New system, two speeds | **−4.7%** | **−2.1%** | **−1.4%** |
| Legacy, one speed | **−7.0%** | **+3.6%** | **+0.8%** |
| Legacy, two speeds | **−9.2%** | **−2.8%** | **−1.9%** |

Bold marks an interval that excludes zero. On nineteen services the one-speed start no longer hurts at 30 days, and it does not help either. In the legacy system it helps a type three days old and hurts one that is 7 or 14 days old. Two speeds help in both systems at every length, and match one speed on the primary metric everywhere.

A caution about how this was chosen. The split at three days was picked after seeing the four-service result and the table above. The legacy experiment in the last two rows had not been run when it was picked, and it came out the same way. That is the strongest evidence here, and it is still evidence from a different system.

### The same experiment in the legacy system

`little_history_legacy.py`: 39 large request types, every fifth morning of 2019 to 2023, 246,177 requests, none of which any setting above had seen.

| History visible | Cases visible | Released rule | Scaled start | Two speeds | "Reason" start |
|---|---|---|---|---|---|
| 1 day | 27 | 46% | 72% | 72% | 32% |
| 3 days | 76 | 78% | 93% | 92% | 74% |
| 7 days | 170 | 99% | 104% | 104% | 99% |
| 14 days | 319 | 104% | 106% | 106% | 105% |

The scaled start is 17% better than the released rule with one day of history, 12% with three, 5% with seven and 2% with fourteen, every interval below zero, and better in 28 to 33 of the 39 request types at every length. Values above 100% are not an error. In the legacy system the full-history curve counts five years the same, and a curve built from the last weeks is better than that (section 3).

The legacy files name a "reason" for each request type (Street Lights, Sanitation), which stands in for the new system's team. Starting from it is worse than the released rule on the first day.

### The team

The new system's file names the team that handles each case, and the team looks like a strong lead. A service's usual team explains 63% of the difference between services in the 7-day closing share (`teams.csv`), where the department explains 10%. The strategy comparison tried the department as a starting point and found nothing.

Most of that 63% is the service explaining itself: a large service is most of its own team. Measured from the *other* services of the team, which is all a new service can borrow, the team explains 45% of the difference for services under 300 cases and less than nothing for large ones. As a starting point on the real requests of young services it is worth 5.2%, against 6.8% for the scaled start and 7.6% for both together (`team_start.csv`). The two controlled experiments disagree about it. In the new system it adds nothing to the scaled start and makes the 30-day question worse. In the legacy system the reason makes the first days worse and the 30-day question better.

It is also a field I could not verify. The development table shows each case's team as it stood when the snapshot was taken, and 18% of services changed their usual team between the first and last development morning. I do not propose it.

### What the trees contribute

The released trees carry young services today. Two findings about how.

- **Through the state of the system.** `tree_inputs.py` refits the released trees (both systems, release settings) without the 39 state inputs. On answered requests nothing changes (0.4% better without them, interval includes zero). On requests the product does not answer the trees become 31% worse and the released model 8.7% worse. A service's recent closing shares are how the trees recognise a service they have few rows for. The legacy rows teach them how to read those shares.
- **A legacy curve as the counting half's starting point adds nothing once the trees are there** (+0.02% overall, −1.0% for young services, not distinguishable from zero). In the counting half alone it is worth 4.5% for services under 30 days old, less than half of the scaled start's 10.7% to 11.3%. A service's own first days say more about it than its predecessor's years.

### On the real requests

| Released model with the counting half started differently | All requests | Answered | Not answered | Service under 30 days old | Under 100 cases seen |
|---|---|---|---|---|---|
| Scaled start, two speeds | −0.54% | 0.00% | −2.8% | −6.8% | −8.3% |
| Scaled start, one speed | −0.53% | 0.00% | −2.7% | −6.9% | −8.4% |
| Team start | −0.43% | +0.02% | | −5.2% | −6.2% |
| Legacy curve as the start | +0.02% | +0.01% | | −1.0% | −0.8% |

Primary metric against the released model. The first two rows have intervals below zero for every group except answered requests, where there is nothing to gain: a service the product answers has long outgrown its starting point.

### What this means

- **Nothing changes for residents today.** The product does not answer for services with little history, whatever their forecast would have been.
- **It matters when the next new service arrives.** The first snow requests will come by the thousand to a system that has seen one. The trees will carry them on legacy history. The counting half will forecast them as an average service until it has a hundred or more cases, and with the scaled start it would need about half as many.
- **It is evidence about the support rule, and not enough to change it.** The rule waits until a service has 30 cases that are a month old. In this experiment a counting curve has 97% of its full-history accuracy after two weeks and 254 cases. But the experiment measures how fast a curve learns a service that behaves as it always has. It does not measure a service settling into a new system, and Illegal Parking's first week (84% closed within 7 days, against 94% to 97% in the three weeks after) shows that settling is real. The rule should be revisited with the next migration's data, not with this.

## 7. What else is known at filing

`filing_inputs.py` splits the counting curve by other things a request carries when it is filed. It is a cheap way to ask whether an input holds information before any model is trained on it. Primary metric against the released split (service and three time slots), then averaged with the stored trees against the released model.

| Split within a service | Counting half alone | With the trees | With the trees, answered requests |
|---|---|---|---|
| Time slot and reporting channel | −0.55% | **−0.42%** | **−0.39%** |
| Time slot and neighborhood | −0.56% | **−0.32%** | **−0.37%** |
| Reporting channel alone, in place of the time slot | −0.03% | **−0.27%** | **−0.27%** |
| Filing time in 18 cells (six parts of the day, three kinds of day) | +0.04% | +0.04% | −0.02% |

- **The reporting channel is the one new input with a signal**, and unlike the time of filing it is spread evenly over the horizons (0.3% to 0.5% at each of 1 to 30 days). Two thirds of requests come through the app or website and a third by phone. Phoned-in requests are closed more often in some services and less often in others (`shares.csv`).
- **It cannot be used yet.** In the legacy files the channel of the same case differs between two versions of the same file for 41% to 53% of cases, which is why the product does not use it. The new system's label has two clean values and may be sound, but only one snapshot of it has been examined. Its use needs several weeks of daily files showing that a case's label does not change after filing. The snapshot store keeps every day's file, so the check only needs time.
- **It is not advice.** Requests that people phone in may simply be different requests. Nothing here says a resident would be served sooner by phoning.
- **A finer clock adds nothing** beyond the three time slots, except for Illegal Parking (section 2).
- **The neighborhood is already in the trees**, and gives the counting half about what it gives them.

## 8. Historical data: what this adds to the history study

The history study (`research/history-ablation`) asked whether legacy cases older than January 2023 should be trained on. Its answer: no. Training the released design on legacy cases back to 2020, 2015 or 2011 moves its score by between +0.15% and −0.06%, a gain of 1% is ruled out for every window, and the older years cost three times as much to train on. Legacy history at all is worth 17% for a service in its first month and nothing measurable on answered requests. I take those results as given.

This research used the same history differently: not as more training rows, but as a place to learn how the system behaves, where the new system is too young to say.

| What the legacy years were asked | Answer | Section |
|---|---|---|
| Does a count that follows recent weeks beat one that weighs all history the same? | Yes: by 5% to 8% over five years, and by under 1% while a record is under six months old | 3 |
| Do seasons repeat, and does knowing them help? | For 8 of 36 types, and 0.1% to 0.3% | 5 |
| Does a service's early speed carry over to its later intervals? | Not beyond a week | 6 |
| What should a service with few cases start from? | The all-services curve scaled to its own speed | 6 |
| Was the predecessor of Illegal Parking steady? | For seven years, then not | 2 |
| Is a service's legacy curve a good starting point for its counting curve? | Less than half as good as its own first days, and nothing once the trees are there | 6 |

Two of the history study's findings and two of mine point the same way. Its age-weighted window (cases halve in weight every two years) was the only variant with a consistent sign. Its winter backtest found that a counting curve over all winters was 37% worse than one over four. Both say what section 3 says: for this data, old cases should count for less, and the question is only how fast.

## 9. Everything that helped, at once

`combined_candidate.py` stacks the three changes to the counting half that helped, in the order of how ready they are, and keeps the stored trees. Primary metric against the released model.

| Counting half | All requests | Interval | Folds better | Answered | Not answered |
|---|---|---|---|---|---|
| Scaled start with two speeds | −0.54% | −0.0012 to −0.0002 | 8 of 8 | 0.00% | −2.8% |
| and three scales | −0.71% | −0.0014 to −0.0004 | 7 of 8 | −0.07% | −3.4% |
| and the reporting channel | **−1.12%** | −0.0019 to −0.0009 | 8 of 8 | −0.51% | −3.7% |

Calibration stays inside the limits the released model was chosen under at every step (gap at most 0.015, slope 0.90 to 0.99 at 1, 3 and 7 days), though the 7-day slope moves from 0.91 to 0.90, toward the lower limit of 0.85. No step is worse at 30 days or on answered requests.

Each step was chosen on these folds, so 1.1% is the most these ideas can show there, and it flatters them. The evaluation plan asks a challenger with a different recipe to beat the model in service by 2% over at least eight weeks of shadow running. On the evidence here none would.

The released design is close to what four months of data can support. That is the main result of this research, and it is a result about the data more than about the model.

## 10. Decisions and recommendations

None of these changes the release candidate, and none should delay staging.

**N1. Keep the released model as it is.** No change found here reaches the 2% the evaluation plan requires, and most of what was found applies to requests the product does not answer. Rejected: promoting the stacked candidate on its development score. It was assembled on the folds it is scored on.

**N2. Put recency weighting on the list for the first retraining after the new system's oldest large services pass a year, and test it then.** The legacy replay says it is worth under 1% now and 2% to 3% by two years. The form to test is recent weeks pulled toward the long run, which did not lose at any record length. Rejected: adopting it now. It is 0.07% on answered requests today.

**N3. Decide whether the scaled start with two speeds may be adopted as a safeguard before the first new high-volume service arrives.** It is the best-supported finding here: two systems, 58 services and request types, intervals below zero. By the evaluation plan it is a recipe change, which must beat the model in service by 2% in a shadow run. It cannot: it leaves the forecasts of answered requests where they are (0.00%). Its case is the one that keeps legacy rows in the trees, protection for services with little history. Whether that is enough is Yash's decision. I recommend yes, with a shadow run that shows it does no harm (criteria P3 to P5 of the plan) in place of the 2%. Winter is the reason not to leave it for a year.

**N4. Do not add a seasonal input, a team input or a legacy starting curve.** Each was tested and each does less than something simpler.

**N5. Verify the reporting channel on a few weeks of daily snapshots.** If a case's label is stable after filing, the channel is worth about 0.4% on answered requests. If it is not, it joins the legacy channel on the list of fields that must not be used.

**N6. For the next evaluation plan, check thresholds on windows as long as the test window, and consider a per-service limit that reflects each service's own week-to-week spread.** A flat 10 points over three weeks is missed by some service about every second window. This is for a future plan. The final evaluation and its criteria stand as published.

**N7. Add the daily one-day closing share of Illegal Parking to monitoring.** Its 7-day outcome is decided on the first day, and the first-day share is known six days sooner.

**N8. Consider a same-day question for the product.** The model's advantage over a per-service average is 16% to 18% at 4 to 8 hours and 0.5% at 7 days. For hours-or-never services it is the natural question. It would need its own evaluation on new data.

**What would change these.** A winter in the new system. A second year of new-system history. A published field that says where a request is in the City's own process.

## 11. Mistakes and surprises

Mistakes in this research's own work:

- **The tables were published before the stricter small-group rule, and this page quoted from cells the rule holds back.** Yash's rule of 23 December 2026 also covers a share whose numerator, or what is left of its group, is from 1 to 10. Applied to this branch on 24 December it held back 364 cells in 16 of the 71 tables: closing shares of single days and of small windows, one service with a single scored request, and average counts under 11. Five columns were taken out because each was one week's or one request's own number: the lowest and the highest week of a year, the range between them, the largest gap of a service, and the day of a service's first case. Four more were redundant and went with them. No other number changed, apart from two shares of a service's requests by channel, which moved slightly because the service's total now includes a channel that used to be left out. This page had quoted five such figures about Illegal Parking's hand-offs and single days. They are replaced by weekly figures that the rule allows. One ledger line had recorded the share of a reporting channel with a single request, and that field was removed. Earlier commits still hold the tables as they were: history is not rewritten in this project.

- **The replay counted two closures a morning early.** It first kept moments as fractions of a day. Two closures in the development data were recorded at exactly 08:30:00, the daily cutoff, and rounding put them before it. The check against the stored forecasts caught it (two mornings off by up to 0.0007). Moments are now whole nanoseconds and compared exactly.
- **I described settings as fixed in advance when they were not.** The half-lives and strengths of the counting candidates were explored on the development folds. The script's own description says so now, and so does section 3.
- **The first controlled experiment used four services and told a different story.** With four, the team start looked best and the scaled start hurt at 30 days. Two of the four share a team and are close siblings. With nineteen the team adds nothing. I had set the bar for "long-established" by a date and not by the request, which left out every service that migrated after early May.
- **The first ledger lines were written before their code was committed.** Every study was rerun from committed code, one at a time, so each line names the revision that produced its tables.
- **A refactor changed three committed tables in the 14th decimal place.** The scaled start now adds up the intervals stretch by stretch. The tables were regenerated and the commit says why.

What I expected and did not get:

- I expected the Illegal Parking miss to be a calibration problem with a fix. It is a service that changes by the day, and no change tried here forecast its one bad development week better.
- I expected the team to be the best starting point for a new service. It explains most of the difference between services only because large services are most of their own teams.
- I expected seasons to matter. The swings are large, they mostly do not repeat, and recency already follows them.
- I expected month and day of the year to be doing recency's work inside the trees. They are worth nothing.
- I expected the state of the system to help the trees everywhere. It helps only for services with little history, and new-system trees are better without it.
- I expected a service's first-day speed to describe the service. Beyond a week it does not, and in the new system it points the wrong way.
- I expected to find 2%.

## 12. Limits

- **Fifteen weeks of test requests from one late summer and autumn**, and the same weeks were used to explore settings. Development scores of the candidates are optimistic. The legacy experiments do not share that problem and have their own: a different system.
- **The legacy system is not the new one.** Its closures were often entered at the end of the day, its request types are not today's services, and its first hours close at different speeds. It can say how a system of this kind behaves. It cannot say how much the new one will move.
- **The trees were not refitted for the counting candidates.** Every candidate is the stored trees averaged with a different counting half. A model trained jointly with a new counting half could differ.
- **The controlled experiments measure learning, not settling.** A large service made to look new behaves as it always has. A service that is new to a system does not.
- **One snapshot.** The team and the reporting channel are shown as they stood when the snapshot was taken. Whether they change after filing is unknown.
- **One seed for every tree model.** The history study measured the spread between seeds at about 0.1% for the blend.
- **The three-week windows overlap**, so their count overstates the number of independent episodes. The eleven checks over the limit come from eight or nine distinct episodes in seven services.
- **Sub-day horizons were scored on development data only.** They were not part of the final evaluation.
