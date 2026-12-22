# Experiments on new-system data

This is the record of every model comparison run for the product. All of it uses development data only: cases opened before 23 November 2026, with every later closure hidden. Nothing here has seen the final holdout.

```bash
python benchmarks/new_system/run_experiments.py     # round 1: model families and what each input is worth
python benchmarks/new_system/run_pooled.py          # does legacy history help?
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
