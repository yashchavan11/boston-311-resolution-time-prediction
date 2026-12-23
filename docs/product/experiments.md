# Experiments on new-system data

This is the record of every model comparison run for the product. All of it uses development data only: cases opened before 23 November 2026, with every later closure hidden. Nothing here has seen the final holdout.

```bash
python benchmarks/new_system/run_experiments.py     # round 1: model families and what each input is worth
python benchmarks/new_system/run_pooled.py          # round 2: does legacy history help?
python benchmarks/new_system/run_strategies.py      # round 3: every way of learning, on the same requests
python benchmarks/new_system/threshold_evidence.py  # the release criteria applied to each development fold
python benchmarks/new_system/coverage.py            # which requests can be answered (opening times only)
python benchmarks/new_system/support_evidence.py    # evidence behind the support rule
python benchmarks/new_system/clock_sensitivity.py   # cost of a wrong clock reading
```

Tables are in [`reports/experiments/`](../../reports/experiments/). Every run is appended to `ledger.jsonl` with its data version, code version, seed, score and cost. Per-case forecasts stay outside Git in `outputs/experiments/`.

Rounds 1 and 2 below were run while the harness was still being written, and the ledger marks them as run from uncommitted code. The models that reach the final comparison are run again from committed code before anything is selected.

## 1. How an experiment is run

**The question each forecast answers.** A resident reports an issue. What is the chance the City records the case as closed within 1, 3, 7, 14 and 30 days?

**Rolling folds.** A fold imitates one real deployment. Pick a Monday, say 12 October. Training sees the data exactly as it stood that morning: later cases are absent, and a case opened on 9 October that closed on 15 October is in training as "open for three days so far". The model is fitted once and frozen, then forecasts every case opened in the next 14 days. Each forecast may use only what the City had published before that request arrived. The forecasts are scored on what really happened.

There are eight folds, two weeks apart, from 3 August to 9 November 2026. Together they forecast 63,012 requests. Repeating the exercise matters here more than usual because the data is not stable: services kept moving into the new system during these months.

**Brier score.** The forecast is a probability and the outcome is yes (1) or no (0). The Brier score is the squared gap between them, averaged over cases. Forecasting 80% for a case that closes costs 0.04; for one that stays open it costs 0.64. Lower is better. A forecast of 50% for everything scores 0.25. It rewards being right and punishes being confidently wrong.

**Primary metric.** The mean Brier score over the 1-, 3- and 7-day questions, on the 57,721 requests whose answers to all three are known. It was fixed before round 1 was run. The 14- and 30-day questions are reported but kept out of the primary metric because fewer cases have waited that long (42,751 for 30 days).

**Who counts for a horizon.** A request counts for the 7-day question if it was opened at least 7 days before the end of development, whatever happened to it. The rule looks at the calendar only. Keeping "the cases whose answer is known" instead would keep every quick closure and drop the slow ones.

**Calibration.** When the model says 80%, about 80% should close. Two summaries are reported. The calibration gap (ECE) is the average distance between forecast and observed share across ten bands of forecast. The calibration slope is 1 when forecasts are as spread out as they should be; below 1 means overconfident, with forecasts pushed too far toward 0 and 100%.

**Is a difference real?** Two models are compared on the same requests. The difference is recomputed 2,000 times on resampled calendar weeks (15 weeks here), which gives a 95% interval. Weeks are resampled, not cases, because cases in the same week share weather, backlog and staffing and are not independent. An interval that includes zero means the data cannot tell the two models apart.

## 2. Which requests can be answered

A forecast for a service with almost no history is a guess with a decimal point. The product needs a rule for when to answer, and the rule has to be checked against how many residents it leaves out.

### The audit's tiers overstated coverage

The data audit grouped services by how much history each had accumulated. Measured against what residents file now, those tiers look very different (`coverage/tiers_all_cases_vs_recent_intake.csv`; opening times only, so the reserved period can be counted without touching an outcome):

| Tier | Services | Share of all new-system cases | Share of the 17,535 requests since 23 November |
|---|---|---|---|
| Established | 23 | 72.6% | 45.9% (8,047) |
| Developing | 18 | 10.2% | 10.4% (1,822) |
| New | 25 | 16.4% | 41.5% (7,276) |
| Sparse | 39 | 0.8% | 2.2% (389) |

Two rows differ by one from the audit's table: requests with no service recorded are a group of their own here (in "New"), and one service first seen after 23 November belongs to no tier.

Established plus developing covers 56.3% of recent requests. Illegal parking alone is 29.7% of them (5,216) and sits in the "new" tier, because it moved to the new system on 14 October. Totals over the whole file reward services that migrated early, and say little about today's mix.

### The support rule

Support is counted per service, per horizon and per day:

> For the 7-day question, a service's **support** today is the number of its cases opened in the last 56 days that have already been waited on for 7 days.

It uses opening times only, so it is known when a request arrives and cannot be influenced by any outcome.

| Status | Rule | What the resident gets |
|---|---|---|
| Supported | Support of at least 100 for each of the 1-, 3- and 7-day questions, and at least 30 cases a month old | The forecast |
| Limited | Support of at least 30 for the 1-day question | No forecast. A plain count of what has happened so far |
| Unsupported | Less than that | No number |

The thresholds come from how wrong the daily counting model was on development folds at each level of support (`coverage/support_vs_calibration.csv`). "Gap" is the distance between a service's average forecast and the share of its cases that really closed, averaged over services.

| Support when the request arrived | Requests (7-day question) | Gap, by horizon |
|---|---|---|
| 300 or more | 48,848 | 0.02 at every horizon |
| 100 to 299 | 3,344 | 0.04 to 0.06 |
| 30 to 99 | 1,402 | 0.06 to 0.11 |
| Under 30 | 4,127 | 0.09 to 0.19, up to 0.6 for a single service |

**The month-old requirement** exists because a service can be busy and still new. Six services had 100 or more cases of support for the 7-day question but fewer than 30 cases a month old (`coverage/young_services.csv`). Their gap was twice the usual one (0.036 against 0.017). Abandoned Vehicles was forecast at 45% when 9% closed within 7 days: its first weeks in the new system did not look like the weeks that followed.

This rule is cautious and its evidence is thin. Six services is a small sample, and the largest of them, Illegal Parking with 5,026 test requests, was forecast well in its first month (93% forecast, 95% observed) and is held back all the same. I kept the rule because being confidently wrong about a service's first month is worse for a resident than a month of "not enough history yet", and because the cost falls mainly on migration periods, which are over.

### Coverage under the rule

| | Supported | Limited | Unsupported |
|---|---|---|---|
| Requests since 23 November (17,535) | 90.3% | 8.1% | 1.5% |
| Same, without the month-old requirement | 93.0% | 5.5% | 1.5% |

By horizon, 90.3% of recent requests get a 1-, 3- and 7-day forecast, 89.8% a 14-day forecast and 88.2% a 30-day forecast. The requests left out are mostly Inspectional Services, which moved on 5 November: rat activity, living conditions, building permits, heat complaints (`coverage/recent_intake_not_covered.csv`).

Coverage is not constant, and the average hides the bad weeks (`coverage/coverage_by_week.csv`):

- After the large public works migration of 24 June 2026, coverage fell to between 20% and 29% for five weeks, then returned to above 90%.
- After parking moved on 14 October, it stayed between 55% and 66% for five weeks.
- Across the eight development folds it was 97%, 96%, 93%, 92%, 84%, 60%, 56% and 74%.

So every accuracy figure below comes with a coverage figure, and accuracy is reported separately for supported requests where that changes the picture.

## 3. Round 1: model families

Everything in this table was scored on the same 57,721 requests (`e1_model_families/`).

| Model | What it is | Primary metric | Against the daily service curve (95% interval) |
|---|---|---|---|
| Overall curve | One closing curve for every request | 0.1894 | +0.0727 (+0.0676 to +0.0770) |
| Service curve | One curve per service, by counting, fixed at the fold start | 0.1203 | +0.0036 (+0.0006 to +0.0076) |
| **Service curve, refreshed daily** | The same, recomputed whenever the City publishes | **0.1167** | reference |
| Same, last 90 days only | | 0.1175 | +0.0007 (+0.0002 to +0.0013) |
| Boosted trees, time to event | All 51 inputs, fixed at the fold start | 0.1206 (seeds 0.1202 to 0.1206) | +0.0039 (−0.0006 to +0.0103) |
| Boosted trees, one model per horizon | | 0.1283 | +0.0116 (+0.0015 to +0.0257) |

**Counting** means: among cases of this service that were still open at the start of an interval, what share closed during it? Chain the intervals and you have the curve. A case still open contributes to every interval it has been watched through, so nothing is thrown away. A service with few cases is pulled toward the overall curve.

What the round showed:

- **Knowing the service is most of the signal.** Going from one curve for everything to one curve per service removes more than a third of the error (0.189 to 0.120). Nothing else comes close.
- **Refreshing daily beats a smarter model fitted once.** The daily curve improves on the frozen one by 3%, and the interval excludes zero. During a migration, a service's first cases arrive after the fold started, and a frozen model has never seen them.
- **The boosted model did not beat counting.** Its score is slightly worse, though the interval includes zero. It is also overconfident: calibration slope 0.84 at 1 day falling to 0.67 at 30 days, against 1.04 to 0.93 for the daily curve. Its worst fold is the one starting 28 September, when traffic signs and signals arrived: 0.18 against 0.15.
- **A single duration number is the wrong output.** A model that predicts one duration had the lowest error on cases that closed (1.38 days against 2.25) and the highest when every case is counted, with time capped at 7 days (1.62 against 1.15). It learns from closed cases only and so never expects a case to stay open.

Calibration of the daily curve, by horizon:

| Horizon | Requests | Share that closed | Brier | Calibration gap | Slope |
|---|---|---|---|---|---|
| 1 day | 62,522 | 69.8% | 0.1286 | 0.011 | 1.04 |
| 3 days | 61,062 | 76.5% | 0.1104 | 0.008 | 1.00 |
| 7 days | 57,721 | 79.6% | 0.1085 | 0.009 | 0.96 |
| 14 days | 53,200 | 81.6% | 0.1069 | 0.013 | 0.94 |
| 30 days | 42,751 | 83.2% | 0.1031 | 0.015 | 0.93 |

Its 10%-to-90% range for time to closure (capped at 7 days) promised to contain 83.9% of cases and contained 84.6%.

Where it is weakest (`segments_service_curve_daily_*.csv`): October, where it forecast 78.7% and 75.3% closed, the month with two migrations. By service, the largest gap among the 18 biggest is Illegally Blocked Sidewalk at +5 points.

### What each kind of input is worth

Measured by removing one group from the boosted model (`paired_comparisons.csv`, against the full boosted model):

| Removed | Primary metric | Change (95% interval) | Reading |
|---|---|---|---|
| Nothing | 0.1206 | | |
| Hour, weekday, holiday, season | 0.1344 | +0.0138 (+0.0089 to +0.0194) | Time of filing matters: +11% error without it |
| Neighborhood | 0.1224 | +0.0018 (+0.0007 to +0.0028) | Small but real |
| Older history (train on last 90 days) | 0.1233 | +0.0027 (+0.0017 to +0.0040) | More history helps the boosted model |
| System state (open cases, recent arrivals and closures) | 0.1197 | −0.0009 (−0.0029 to +0.0013) | No measurable value |
| The service name itself | 0.1180 | −0.0026 (−0.0083 to +0.0017) | No worse without it |

Two of these changed the plan. The backlog and workload inputs I built add nothing the model can use, which matches what the original study's ablations showed for its own versions. And the counting model, which ignores the hour entirely, is the best model so far while the hour is the most valuable input after the service. That points at the next step: keep counting, and count within service and time of day.

One attempt failed outright. Correcting the boosted model's overconfidence with a per-horizon adjustment learned on earlier folds made it slightly worse on the 43,800 requests where it could be tested (+0.0003, interval −0.0005 to +0.0012), because the adjustment learned before a migration does not fit the weeks after it.

## 4. Round 2: does legacy history help?

The legacy system holds years of outcomes. The audit set conditions for using them, all enforced in `b311/pooled.py`:

- a legacy request type enters only if the mapping gives it a new-system service with high or medium confidence;
- transfers, duplicates and invalid cases are never closures;
- a legacy case is watched only until its service moved to the new system, or until its request type stopped having closures recorded normally, whichever comes first;
- a flag tells the model which system a row came from, and live requests always carry the new-system value.

That leaves 568,271 legacy cases from January 2023 on. Results on the same 57,721 new-system requests (`e2_pooled_legacy/`):

| Model | Primary metric | Against the same model without legacy data |
|---|---|---|
| Service curve, new system only | 0.1203 | |
| Service curve, pooled | 0.1254 | +0.0050 (−0.0006 to +0.0114): worse |
| Boosted trees, new system only | 0.1206 | |
| **Boosted trees, pooled, with the source flag** | **0.1141** | −0.0065 (−0.0122 to −0.0026): 5.4% better |
| Same, legacy limited to the last year | 0.1166 | −0.0040 (−0.0094 to +0.0009) |

- **Pooling by counting hurts.** Adding legacy cases to a service's counts assumes the two systems close cases at the same speed. They do not: the new system records closures from the field as work is done.
- **Pooling with a model that can tell the systems apart helps.** The boosted model treats "came from the legacy system" as an input, so it can learn what carries over (which services are slow, how weekends differ) and correct for what does not.
- **Almost all of the gain is in services that have just arrived** (`pooling_by_service_history.csv`):

| New-system history of the service when the request arrived | Requests | New system only | Pooled | Change (95% interval) |
|---|---|---|---|---|
| Under 30 days | 3,779 | 0.1943 | 0.1343 | −0.0600 (−0.1128 to −0.0136) |
| 30 to 90 days | 29,449 | 0.0873 | 0.0842 | −0.0031 (−0.0054 to −0.0010) |
| Over 90 days | 24,493 | 0.1492 | 0.1469 | −0.0023 (−0.0050 to −0.0001) |

For a service in its first month, legacy history cuts the error by 31%. That is exactly the group the support rule declines to answer, so this result bears directly on coverage: a pooled model might justify answering some "limited" requests. Whether its forecasts for those requests are calibrated well enough has not been tested yet and is part of the strategy comparison.

This table does not yet say which model to ship. The pooled boosted model (0.1141) and the daily service curve (0.1167) have not been compared on paired cases, and neither has been combined with the other's advantage. Section 5 does that.

## 5. Round 3: every way of learning, on the same requests

Seventeen models, the reference and sixteen challengers, forecast the same 57,721 requests, each using only what the City had published before the request arrived (`e4_strategies/`). Counting models are refitted at every daily publication, as in service. Tree models are fitted once per fold and held for two weeks.

**The rule that picks the model was committed before the script produced a result** (commit `b654ea5`). The reference is the daily service curve. A challenger is eligible only if it

1. beats the reference by at least 2% with a week-block interval entirely below zero;
2. is better in at least 6 of the 8 folds;
3. keeps its calibration gap at or under 0.02 and its slope between 0.85 and 1.15 at 1, 3 and 7 days;
4. is not worse at 30 days;
5. is not worse on the requests the product answers.

Ties within 0.5% go to the simpler model.

### Results

| Model | Legacy history | Primary metric | Against the reference | Folds better | Eligible |
|---|---|---|---|---|---|
| **Average of the time-slot curve and the joint trees** | joint, with source input | **0.1134** | −2.9% (−0.0046 to −0.0022) | 8 | **yes** |
| Joint trees, refitted weekly | joint, with source input | 0.1137 | −2.6% (−0.0045 to −0.0014) | 7 | no: calibration |
| Joint trees | joint, with source input | 0.1141 | −2.3% (−0.0043 to −0.0009) | 7 | no: calibration |
| Pooled trees | pooled, no source input | 0.1143 | −2.0% (−0.0040 to −0.0008) | 8 | no: calibration |
| Time-slot curve on translated legacy priors | prior, translated | 0.1153 | −1.2% (−0.0022 to −0.0006) | 6 | no: under 2% |
| Time-slot curve | none | 0.1156 | −1.0% (−0.0016 to −0.0006) | 7 | no: under 2% |
| One model per horizon, joint | joint, with source input | 0.1158 | −0.8% (−0.0030 to +0.0013) | 5 | no: no curve |
| Service and neighborhood curve | none | 0.1159 | −0.7% (−0.0012 to −0.0005) | 8 | no: under 2% |
| Service curve on legacy priors as recorded | prior, as recorded | 0.1163 | −0.4% (−0.0011 to +0.0002) | 6 | no |
| Service curve on translated legacy priors | prior, translated | 0.1164 | −0.3% (−0.0011 to +0.0003) | 5 | no |
| Trees pretrained on legacy, then adapted | pretrain, then adapt | 0.1164 | −0.3% (−0.0026 to +0.0023) | 5 | no |
| **Service curve, refreshed daily (reference)** | none | 0.1167 | | | |
| Service curve pulled toward its department's curve | none | 0.1169 | +0.1% (−0.0018 to +0.0029) | 5 | no |
| Service curve, recent cases weighted more | none | 0.1173 | +0.5% (+0.0002 to +0.0010) | 2 | no |
| Trees starting from the daily curve | none | 0.1174 | +0.6% (−0.0013 to +0.0028) | 4 | no |
| Trees, new system only | none | 0.1206 | +3.3% (−0.0006 to +0.0103) | 3 | no |
| One model per horizon, new system only | none | 0.1283 | +9.9% (+0.0016 to +0.0257) | 2 | no |

**The rule picks the average of the time-slot curve and the joint trees.** It is the only eligible model: 2.9% better, better in every fold, calibration gap 0.010, 0.008 and 0.014 at 1, 3 and 7 days with slopes of 1.02, 0.96 and 0.91, and better at 30 days as well (−0.0012, interval −0.0022 to −0.0003).

What each part contributes, in plain terms. The counting curve is refreshed daily and is well calibrated, and it knows nothing but the service and the time of filing. The trees know the neighborhood, the calendar, the state of the system and what legacy history says about services the new system has barely seen, and they are overconfident on their own (slope 0.83 at 7 days). Averaging the two closing curves keeps most of the trees' accuracy and pulls their forecasts back toward the middle, which is exactly what an overconfident model needs.

### The five ways of using legacy history

Yash asked for these five to be compared on identical cases.

| Approach | Best version | Primary metric | Verdict |
|---|---|---|---|
| New-system data only | Time-slot curve | 0.1156 | The strong simple baseline. Trees on new-system data alone are worse than counting |
| Legacy and new pooled as if one system | Pooled trees | 0.1143 | Helps by 2.0%, slightly less than with a source input |
| Pretrain on legacy, then adapt on new | | 0.1164 | No reliable gain, overconfident (slope 0.73 at 7 days), and worse at 30 days |
| Joint training with a source-system input | Joint trees | 0.1141 | Best single model: −2.3%. −2.6% when refitted weekly |
| New-system model with priors from legacy | Time-slot curve on translated priors | 0.1153 | Helps new services, small overall: −1.2% |

- **Joint training beats pretraining.** Pretraining fits 300 rounds to legacy data and then 200 to new data. The second stage has to undo what does not carry over, and it overfits the small new-system set while doing so.
- **The source input is worth little on average** (0.1141 against 0.1143) but it is the honest design: without it the model must assume the two systems close cases at the same speed, which the audit and the next table contradict.
- **How different are the two systems?** Averaged over the services with enough history in both, the odds that a still-open case is closed within its first hour are half as high in the new system as in the legacy one (log-odds −0.70), and about a fifth lower through the rest of the first half day (`legacy_to_new_shift_by_interval.csv`). After that the two are close. The data cannot say why. The new system also records far fewer hand-offs and administrative closures, which matches the audit.
- **Legacy priors as recorded and translated priors do equally well.** The translation is correct on average and a service's own first cases quickly outweigh either prior.

### Where the gain is: new services

Difference from the reference by how the request would have been treated on the day (`by_status_and_service_history.csv`). The reference's own score is in the last row.

| Model | Answered (45,827) | Limited (10,038) | Unsupported (1,856) | Service under 30 days old (3,779) |
|---|---|---|---|---|
| Average of time-slot curve and joint trees | −0.0015 | −0.0077 | −0.0265 | −0.0160 |
| Joint trees | −0.0005 | −0.0065 | −0.0335 | −0.0172 |
| Time-slot curve on translated priors | −0.0005 | −0.0029 | −0.0155 | −0.0116 |
| Time-slot curve | −0.0005 | −0.0030 | −0.0055 | −0.0051 |
| Trees, new system only | +0.0021 | +0.0061 | +0.0350 | +0.0429 |
| Reference: score | 0.1165 | 0.0992 | 0.2180 | 0.1514 |

Three readings.

- On the requests the product answers, the chosen model is 1.3% better than the reference and the other legacy-based models under 1%. Most of the 2.9% comes from requests the product declines.
- For unsupported requests legacy history takes the error from 0.218 to between 0.18 and 0.19. That is better and still far worse than the 0.117 of an answered request. **It does not justify answering them**, and the support rule stays as it is.
- Trees without legacy history are at their worst exactly where data is thin (+0.043 for services under 30 days old). A flexible model with nothing to learn from invents patterns.

One number in this table questions my own rule. Limited requests score 0.099 under the reference, better than answered ones. Most of them are illegal parking in its first month, which closes fast and predictably. The month-old requirement holds back a service that was in fact easy. I have left the rule alone because it was fixed before this was known and the evidence for it (section 2) was about other services, but it is the first thing to revisit with more migrations behind us.

### Retraining cadence

The joint trees refitted every week score 0.1137 against 0.1141 when refitted every two weeks: 0.3% better, and most of that in the fold of 28 September (0.1438 against 0.1480), when traffic services had just arrived. Weekly refitting is cheap, about a minute. The plan in production is a weekly challenger compared with the model in service, promoted with approval.

### Ranges and calibrated quantiles

A model that predicts quantiles of the time to closure directly, with its range adjusted on recent cases to cover what it promises (conformalized quantile regression), was compared with ranges read off the closing curves. Time is capped at 30 days, on the 42,751 requests old enough (`ranges_capped_at_30_days.csv`).

| | Share of outcomes inside an 80% range | Average width | Error of the middle estimate | Loss, upper end |
|---|---|---|---|---|
| Quantile model, adjusted | 75.1% | 13.1 days | 5.15 days | 2.06 |
| Read off the daily service curve | 85.1% | 12.7 days | 4.61 days | 1.57 |
| Read off the time-slot curve | 85.4% | 12.4 days | 4.59 days | 1.54 |
| Read off the joint trees | 85.2% | 11.5 days | 4.64 days | 1.56 |
| Read off the chosen average | 86.5% | 12.0 days | 4.54 days | 1.54 |

The quantile model loses on every measure and covers 75% where it promises 80%. (The curve ranges claim about 84% on average, because a curve moves in steps, and cover 85% to 87%.) Two reasons. It can only learn from cases that are at least 30 days old, so the most recent month teaches it nothing, while a closing curve learns from a case's first day. And its adjustment is fitted on cases from before a fold begins, which is where the migrations make the past a poor guide. Ranges in the product are read off the closing curve.

The first version of the quantile model reported "30 days" as the upper estimate for every request. More than a tenth of all cases are still open at 30 days, so the overall 90% point is the cap itself. Starting there, every case pulls the estimate the same way with the same force and no split can tell cases apart. It now starts from the median, and a test covers the case (`test_high_estimate_moves_when_many_cases_sit_at_the_cap`).

### Long cases, missing outcomes, and what closure means

- **Long cases.** At 30 days the chosen model's Brier score is 0.1019 against 0.1031, its calibration gap is 0.018, and its 80% range covers 86.5%. Durations beyond 30 days are not forecast. For services where fewer than half of cases close within 30 days (sidewalk repair, where about three in four are still open after 30 days), the product shows no typical duration and says so.
- **Missing outcomes.** No case is dropped for being open. A case open for four days counts as "not closed" for every interval it has been watched through and says nothing about later ones. Section 5 of the benchmark shows what happens otherwise: a model trained on closed cases says 95% close within 30 days when 70% do.
- **Closure is not resolution.** 17% of new-system cases end as "Noted": acknowledged, no work recorded. The product reports closure, shows each service's share of Noted closures next to the estimate, and never says a problem will be fixed. Whether a closed case was resolved cannot be measured from this data. Reopenings are rare in the published file, and following a problem across cases would need matching by address, which is ruled out.

### Limits of this round

- One seed per tree model. Round 1 found seed-to-seed differences of 0.0004 for this model family, small against the 0.0034 gain of the chosen model.
- `primary_metric_by_fold.csv` averages each horizon's score on its own cohort, while the headline number and the intervals use requests whose 1-, 3- and 7-day answers are all known. The two agree in every fold but the last, whose requests are too young for some horizons. On the stricter definition the last fold reads 0.1113 for the chosen model against 0.1167 for the reference, so the count of folds won does not change.
- The reliability rule that dates when a legacy request type stopped recording closures uses all development data. Checked fold by fold, one request type in one fold is dated with hindsight.
- The ledger marks these runs as having uncommitted changes in the checkout. The experiment code itself was committed in `b654ea5` before the first result. The uncommitted files were the web service, which the experiments do not import.
