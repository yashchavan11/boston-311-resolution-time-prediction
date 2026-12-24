# M1. Waiting for complete intervals did not meaningfully improve filing forecasts

**Keep the existing recipe and coverage policy.** On 45,827 initially supported development requests, waiting for full follow-up before adding an interval to the service curve improved primary Brier loss by **0.0033% relative**. Four of eight chronological folds improved. The paired interval crosses zero, and the effect falls far short of the 1% research screen. No method tested achieved a 5% reduction against the strongest simple control.

This is development evidence about the counting component. There was no fit or comparison of the ensemble or its trees, no new evaluation of reserved or prospective forecasts and no product change.

## Why test it?

Imagine two equally sized groups that have reached day 7, each with 1,000 requests. By day 10 the fully observed group records 400 qualifying closures and 100 transfers. The other group is only eight days old, with 200 qualifying closures and 50 transfers already recorded. The current rule adds the 250 early exits to the fully observed observations. The estimated chance of a qualifying closure during this interval, given a request is still open at day 7, rises from 400/1,000 (40%) to 600/1,250 (48%). This is an invented illustration without smoothing.

The concern is real. Within an incomplete interval only exits can enter the counts. Waiting for maturity removes that asymmetry, but also delays learning from recent closures. A lower estimated exit rate need not improve prediction when operating conditions are changing. The experiment changes only when the observation enters each interval. It keeps causes, time bins, smoothing, population and publication schedule fixed.

## Paired evidence

The outcome is a recorded non-handoff closure, including a case marked Noted. A transfer is a competing exit. The primary measure is the mean of three squared probability errors per request at 1, 3 and 7 days, on the same seven-day-mature cohort. Lower is better. Each row below compares a method with itself under the two rules. Negative changes favor waiting.

| Development comparison | Requests | Current rule | Complete intervals | Relative change | Paired 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| Service with recency, initially supported, primary | 45,827 | 0.1164194 | 0.1164156 | −0.0033% | −0.0186% to +0.0135% |
| Same method, all eligible, primary | 57,721 | 0.1163862 | 0.1165299 | +0.1235% | −0.0460% to +0.3810% |
| Time slot, neighborhood and recency, initially supported, primary | 45,827 | 0.1150603 | 0.1150629 | +0.0023% | −0.0088% to +0.0147% |
| Kind of day, part of day and neighborhood, initially supported, 8 hours | 50,328 | 0.1561689 | 0.1561704 | +0.0010% | −0.0065% to +0.0093% |
| Time slot, neighborhood and recency, initially supported, 30 days | 37,203 | 0.0996372 | 0.0996173 | −0.0200% | −0.0668% to +0.0336% |

The primary comparison was fixed on the service curve with a 28-day half-life, shrunk toward all its history with strength 200. Its absolute change was −0.00000379, with a paired weekly interval of −0.00002271 to +0.00001532. Using 14-day blocks gives a relative interval of −0.0148% to +0.0076%. Delaying every data update by a publication, with the same requests, changes the relative effect to −0.0027% (−0.0220% to +0.0174%).

The service curve with recency was the previous study's choice at a different service mix. Here the strongest observed primary control used time slot, neighborhood and recency. The mature version of the predeclared service-with-recency method still scored 1.18% worse than that control. This cross-method ranking is descriptive. The better simple method for 8 hours divided the week more finely. Eight hours has no released coverage.

**Calibration.** On the fixed supported cohort the service-with-recency forecast exceeded observed closure by 0.33, 0.74 and 0.92 percentage points at 1, 3 and 7 days. Waiting reduced these gaps to 0.22, 0.65 and 0.84 points. Ten-band expected calibration error also declined slightly at these horizons. Better average agreement can coincide with negligible or worse Brier loss because the latter also rewards telling faster requests apart from slower ones. At 30 days on all eligible requests, for instance, the average gap fell from 1.08 to 0.73 points while the Brier score worsened by 0.37% relative. The evidence does not isolate why.

**Coverage.** Both methods scored all 57,721 eligible primary requests, and exactly 45,827 (79.4%) met the historical support rule before restrictions. Age and opening volumes alone set support. The 8-hour and 30-day diagnostics use their own mature cohorts. The initial support rows include services the current policy can withhold. The [disclosure amendment](maturity_reporting.md) excludes all comparisons on post-restriction subsets to avoid disclosing small overlapping groups. No figure here measures the accuracy of answers actually shown in production.

## How to reproduce and challenge the result

The [plan](maturity_plan.md) was committed at `cfa1c6c`. The original implementation at `dcc2b84` stopped at its disclosure guard. The publication change at `112008e` left scoring unchanged. The successful run took 5.69 seconds through report generation on the local machine. [Provenance](../../reports/new_modeling/maturity/provenance.csv) records the build, source fingerprint, dependency versions, seed and time.

With the verified local December cache and the pinned development environment, run from the worktree root. The default report location is ignored. Existing results are never overwritten.

```powershell
python -B -m pytest -q tests/test_maturity.py tests/test_maturity_data.py tests/test_maturity_replay.py tests/test_maturity_reports.py
python -B -m benchmarks.new_modeling.maturity --development
```

The [input guard](../../benchmarks/new_modeling/maturity_data.py) filters for new-system openings before 23 November 2026, Boston midnight, inside an Arrow scan. It masks later exits in that projection and validates both clocks. No identifier or stored prediction enters the analysis. The [replay](../../benchmarks/new_modeling/maturity_replay.py) accumulates risks and exits by the first morning when each is observable. At a tie between an exit, its interval edge and the exclusive cutoff the control sees a survivor until the next update. Under the alternative, both risk and exit wait until the edge has passed.

The pilot reproduced both historical counting controls for the first window. All 36 original aggregate scores in the six methods, two populations and three scoring questions matched the [earlier baseline table](../../reports/request_signals/baselines/scores.csv) to within 0.000000001. Weighting the published [fold scores](../../reports/new_modeling/maturity/folds.csv) by the number of requests reproduces the supported primary comparison to the same tolerance. See [all comparisons](../../reports/new_modeling/maturity/comparisons.csv) and [calibration](../../reports/new_modeling/maturity/calibration.csv).

**Limits.** The rolling windows span one migration season. A single later file and a fixed daily publication schedule approximate the information available at each filing. They cannot verify actual delays, revisions, reassignments or missing records. The 4,000 paired bootstrap draws preserve whole opening weeks and recompute the relative denominator each time, but the primary sample contains only 15 weeks. The other comparisons are exploratory, with no multiplicity-adjusted claims. This result tests a strict maturity rule. A continuous-time estimator using actual partial exposure would answer a different question.
