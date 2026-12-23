# Request signals on new requests: a rehearsal on six weeks of development

Requests opened from 2026-09-28 00:00:00 to 2026-11-08 23:59:59, scored on the City's file with the cutoff 2026-11-23 00:00:00.
**This is a rehearsal on development requests.** It shows that the evaluation runs end to end. Its numbers are not results of the protocol.

- Requests in the window: 24,364
- Supportable, with all three answers known: 20,727
- Calendar weeks resampled: 6. With so few blocks every interval is coarse.
- Enough requests for the tests (3,000): yes
- Days of the window with a same-day copy of the City's file: 0 of 42 (at least 28 are needed for T7)
- A case's channel changed between two daily copies for at most 0.1% of the cases open on the earlier day: not checked
- T7 valid: no

## The nine tests

A negative difference means the challenger is better. A test passes when its interval lies entirely below zero after Holm's correction over all nine: the tests are ordered by how often the challenger was not better in the resamples, and the test of each rank gets a wider interval than the next.

| Test | Challenger against comparator | Requests | Difference | 95% interval | Interval after correction (coverage) | Passes |
|---|---|---|---|---|---|---|
| T1 | place against simple_primary, primary, supportable | 20,727 | -0.36% | -0.64 to -0.15 | -0.73 to -0.10 (99.4%) | yes |
| T2 | place_in_blend against released_blend, primary, answered | 15,852 | -0.36% | -0.45 to -0.27 | -0.48 to -0.23 (99.4%) | yes |
| T3 Dead Animal General | place against simple_primary, primary, supportable | 989 | -4.82% | -6.74 to -3.05 | -7.39 to -2.67 (99.3%) | yes |
| T3 Overflowing Trash | place against simple_primary, primary, supportable | 672 | -2.93% | -5.98 to -0.66 | -7.14 to -0.33 (99.0%) | yes |
| T3 Litter & Debris | place against simple_primary, primary, supportable | 2,701 | -1.31% | -2.59 to -0.16 | -2.89 to +0.17 (98.8%) | no |
| T4 | simple_8h against reference, 8 hours, supportable | 20,727 | -12.61% | -17.22 to -9.30 | -18.99 to -8.45 (99.2%) | yes |
| T5 | released_blend against simple_8h, 8 hours, supportable | 20,727 | +6.06% | +4.47 to +7.29 | +4.24 to +7.45 (97.5%) | no |
| T6 | released_blend against simple_primary, primary, supportable | 20,727 | +1.00% | +0.01 to +1.86 | -0.29 to +2.07 (98.3%) | no |
| T7 | operational_blend against released_refit, primary, supportable | 20,727 | -1.21% | -1.49 to -0.92 | not tested | not valid: the daily copies do not show that the channel is fixed at filing |

## What follows, line by line

- **Research target met**: no. Rule: a challenger is at least 5% better than the strongest relevant simple method, and passes its test. best passing challenger against the strongest simple method for its question: -4.82% (T3 Dead Animal General)
- **Worth a shadow run**: no. Rule: in T2 or T7 the challenger is at least 2% better than its comparator on answered requests and passes, and every tolerance holds. T2: -0.36% on answered requests, passes, tolerances do not hold; T7: -0.67% on answered requests, does not pass, tolerances do not hold
- **A question worth asking**: no. Rule: T3 passes for a service, and its 1-day average forecast under Place is within 0.05 of the share closed, inside an open space and outside. Dead Animal General: T3 passes; 1-day forecast in an open space: off by 0.273, elsewhere: off by 0.030 (no). Overflowing Trash: T3 passes; 1-day forecast in an open space: off by 0.139, elsewhere: off by 0.027 (no). Litter & Debris: T3 does not pass; 1-day forecast in an open space: off by 0.126, elsewhere: off by 0.060 (no)
- **Simple is enough at 8 hours**: yes. Rule: in T5 the released blend is not at least 2% better with an interval below zero. T5: +6.06%, does not pass
- **Otherwise**: yes. Rule: the release stays as it is. No result of this evaluation changes the release. A change of recipe needs the shadow run the evaluation plan requires.

## Tolerances, recipe by recipe

Average forecast within 0.05 of the share closed and a gap across ten bands of at most 0.06 at 8 hours and 1, 3 and 7 days, on supportable and on answered requests. No service with 200 or more requests more than 0.10 off at 7 days. Still-open forecasts within 0.05 on each cohort of 500 or more.

- reference: do not hold
- simple_primary: do not hold
- simple_8h: do not hold
- place: do not hold
- place_in_blend: do not hold
- released_blend: do not hold
- released_refit: do not hold
- operational_blend: do not hold

## Calibration on supportable requests

| Recipe | Horizon | Requests | Share closed | Average forecast | Gap across ten bands | Within tolerance |
|---|---|---|---|---|---|---|
| reference | 8 hours | 20,727 | 0.474 | 0.466 | 0.032 | yes |
| reference | 1 day | 20,727 | 0.706 | 0.710 | 0.015 | yes |
| reference | 3 days | 20,727 | 0.762 | 0.776 | 0.036 | yes |
| reference | 7 days | 20,727 | 0.787 | 0.810 | 0.026 | yes |
| simple_primary | 8 hours | 20,727 | 0.474 | 0.468 | 0.030 | yes |
| simple_primary | 1 day | 20,727 | 0.706 | 0.711 | 0.014 | yes |
| simple_primary | 3 days | 20,727 | 0.762 | 0.776 | 0.029 | yes |
| simple_primary | 7 days | 20,727 | 0.787 | 0.811 | 0.024 | yes |
| simple_8h | 8 hours | 20,727 | 0.474 | 0.462 | 0.022 | yes |
| simple_8h | 1 day | 20,727 | 0.706 | 0.709 | 0.038 | yes |
| simple_8h | 3 days | 20,727 | 0.762 | 0.772 | 0.034 | yes |
| simple_8h | 7 days | 20,727 | 0.787 | 0.807 | 0.027 | yes |
| place | 8 hours | 20,727 | 0.474 | 0.462 | 0.020 | yes |
| place | 1 day | 20,727 | 0.706 | 0.712 | 0.013 | yes |
| place | 3 days | 20,727 | 0.762 | 0.777 | 0.027 | yes |
| place | 7 days | 20,727 | 0.787 | 0.811 | 0.027 | yes |
| place_in_blend | 8 hours | 20,727 | 0.474 | 0.466 | 0.033 | yes |
| place_in_blend | 1 day | 20,727 | 0.706 | 0.704 | 0.032 | yes |
| place_in_blend | 3 days | 20,727 | 0.762 | 0.778 | 0.027 | yes |
| place_in_blend | 7 days | 20,727 | 0.787 | 0.817 | 0.033 | yes |
| released_blend | 8 hours | 20,727 | 0.474 | 0.466 | 0.033 | yes |
| released_blend | 1 day | 20,727 | 0.706 | 0.703 | 0.034 | yes |
| released_blend | 3 days | 20,727 | 0.762 | 0.778 | 0.027 | yes |
| released_blend | 7 days | 20,727 | 0.787 | 0.817 | 0.033 | yes |
| released_refit | 8 hours | 20,727 | 0.474 | 0.460 | 0.045 | yes |
| released_refit | 1 day | 20,727 | 0.706 | 0.701 | 0.033 | yes |
| released_refit | 3 days | 20,727 | 0.762 | 0.777 | 0.030 | yes |
| released_refit | 7 days | 20,727 | 0.787 | 0.815 | 0.028 | yes |
| operational_blend | 8 hours | 20,727 | 0.474 | 0.461 | 0.038 | yes |
| operational_blend | 1 day | 20,727 | 0.706 | 0.707 | 0.025 | yes |
| operational_blend | 3 days | 20,727 | 0.762 | 0.781 | 0.027 | yes |
| operational_blend | 7 days | 20,727 | 0.787 | 0.818 | 0.031 | yes |

## Requests still open

| Still open after (days) | Closed by day | Requests | Share closed | Average forecast | Tolerance applies | Within it |
|---|---|---|---|---|---|---|
| 1 | 3 | 5,597 | 0.205 | 0.283 | yes | no |
| 3 | 7 | 4,377 | 0.121 | 0.166 | yes | yes |
| 5 | 7 | 4,016 | 0.045 | 0.060 | yes | yes |
| 7 | 14 | 3,828 | 0.086 | 0.125 | yes | yes |
| 14 | 30 | 2,004 | 0.086 | 0.109 | yes | yes |

## Subgroups that did worse under a challenger by more than 5%

- T4, service: Illegal Parking (+5.1%, 3,898 requests)
- T5, service: Illegal Parking (+10.0%, 3,898 requests)
- T5, service: Litter & Debris (+9.6%, 2,701 requests)
- T5, service: Missed Waste Pick-up (+11.4%, 1,304 requests)
- T5, service: Trash Placed Out Early (+8.7%, 900 requests)
- T5, service: Improper Trash Storage (+6.2%, 818 requests)
- T5, service: Illegal Dumping or Disposal (+12.9%, 791 requests)
- T5, service: Overflowing Trash (+6.2%, 672 requests)
- T5, service: Fallen Tree or Branches (+6.8%, 290 requests)
- T5, channel: filed in the app (+7.3%, 14,744 requests)
- T5, kind of day: Monday to Thursday (+5.8%, 12,663 requests)
- T5, kind of day: Friday or the eve of a holiday (+13.9%, 3,097 requests)
- T5, place: on a street or sidewalk (+6.0%, 19,524 requests)
- T5, place: in an open space (+7.3%, 1,203 requests)
- T5, week: 2026-10-26 (+5.8%, 4,479 requests)
- T5, week: 2026-11-02 (+8.5%, 4,400 requests)
- T5, week: 2026-10-19 (+6.0%, 3,379 requests)
- T5, week: 2026-09-28 (+7.4%, 3,157 requests)
- T5, week: 2026-10-12 (+5.2%, 2,580 requests)
- T6, service: Illegal Parking (+12.7%, 3,898 requests)
- T6, kind of day: Sunday or a holiday (+5.7%, 2,581 requests)

## Coverage by week

| Week of | Requests | Supportable | Answered | Filed after 96 hours without a file |
|---|---|---|---|---|
| 2026-09-28 | 3,443 | 0.917 | 0.857 | 0.000 |
| 2026-10-05 | 3,144 | 0.869 | 0.821 | 0.000 |
| 2026-10-12 | 3,797 | 0.679 | 0.658 | 0.000 |
| 2026-10-19 | 4,496 | 0.752 | 0.553 | 0.000 |
| 2026-10-26 | 4,700 | 0.953 | 0.548 | 0.000 |
| 2026-11-02 | 4,784 | 0.920 | 0.576 | 0.000 |

## The 8-hour question

An 8-hour forecast is an answer given before filing. The City's daily file shows most requests too late for anything else.

| Of supportable requests | Requests | Share |
|---|---|---|
| first shown by the daily file more than 8 hours after filing | 20,727 | 0.867 |
| already closed or handed off when the daily file first shows it | 20,727 | 0.643 |
| closed within 8 elapsed hours | 20,727 | 0.474 |
| closed by the end of the day of filing | 20,727 | 0.467 |
| the two answers differ | 20,727 | 0.042 |
| the two answers differ, among requests filed after 4 pm | 6,648 | 0.078 |

## Days that were not ordinary

A day is ordinary when the City published a file, a copy was made the same day, and the file had the expected columns. 0 of the 43 days listed were ordinary.

- City published: not known: no check got through that day; same-day copy: no; columns: no copy. 2026-09-27 to 2026-11-08, 43 days

## What changed between a case's first daily copy and the final file

| Field | Cases compared | Cases whose value differs |
|---|---|---|
| service_name | 24,364 | 0 |
| case_topic | 24,364 | 0 |
| assigned_department | 24,364 | 0 |
| assigned_team | 24,364 | 0 |
| report_source | 24,364 | 0 |
| neighborhood | 24,364 | 0 |
| open_date | 24,364 | 0 |
| target_close_date | 24,364 | 0 |

## Cost

| Step | Amount | Unit |
|---|---|---|
| fit_operational: time | 210.0 | seconds |
| fit_operational: most memory held | 5,806.0 | megabytes |
| fit_refit: time | 186.5 | seconds |
| fit_refit: most memory held | 4,942.0 | megabytes |
| fit_released: time | 179.9 | seconds |
| fit_released: most memory held | 4,801.0 | megabytes |
| forecast: time | 6.0 | seconds |
| forecast: most memory held | 738.0 | megabytes |
| frames_operational: time | 9.5 | seconds |
| frames_operational: most memory held | 1,595.0 | megabytes |
| frames_refit: time | 9.1 | seconds |
| frames_refit: most memory held | 1,582.0 | megabytes |
| frames_released: time | 8.9 | seconds |
| frames_released: most memory held | 1,560.0 | megabytes |
| prepare: time | 18.7 | seconds |
| prepare: most memory held | 1,899.0 | megabytes |
| tables: time | 51.7 | seconds |
| tables: most memory held | 2,290.0 | megabytes |

## What no test here can see

Every score is computed from the City's file. On 14 sampled development days the file left out about one request in 25, and more often the ones that stayed open, so that the 7-day closing share counted from the file was 1.5 points above the share counted from both of the City's sources.

The forecasts were computed after the window by recipes fixed before it. They are a replay, not a log of forecasts made live.

This evaluation promotes nothing. A change of recipe needs the shadow run in service that the evaluation plan requires.
