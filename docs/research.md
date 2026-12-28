# How much does the model add beyond counting?

**Keep the equal-weight blend for the main filing question.** It reduced average probability error by 3.49% against service-only counts in a one-time historical evaluation. Stronger baselines made the gain much smaller in development. Modeling the clock throughout a wait helped at eight hours, but it worsened the main score. No challenger established the target 5% reduction against the strongest comparable simple method.

## Why the target changed

An earlier CatBoost model had a mean absolute error of 2.669 days on 409,130 selected closed cases. That selection uses a future fact. At filing, we cannot identify which cases will close during follow-up. Long unresolved waits disappear from a closed-only sample.

A separate classification exercise illustrates the risk. On 614,547 legacy filings, a classifier trained on closed cases predicted 95.4% closure within 30 days. The observed share was 69.7%. This comparison concerns a different estimator from the duration regression.

The [current model](model-card.md) estimates the probability that the City records a qualifying closure by a deadline. The evaluation keeps open cases and competing exits. It requires enough follow-up for **every** deadline in the primary comparison, even when a case closed quickly.

For filing $i$ and horizon $h$ in elapsed days, let $Y_{ih}=1$ if a qualifying closure occurred by $h$, and zero otherwise. With $N$ common filings, the primary Brier loss is

$$
B = \frac{1}{3N}\sum_{i=1}^N\sum_{h\in\{1,3,7\}}(p_{ih}-Y_{ih})^2.
$$

Lower is better. Predicting 70% costs 0.09 for a closure and 0.49 for a miss. The relative reduction is $100(B_{\text{control}}-B_{\text{candidate}})/B_{\text{control}}$. It compares probability errors. It says nothing about days of work saved.

## One historical evaluation

The reserved intake period ran from November 23 through the December 22, 2026 observation. The table uses only filings with seven days of follow-up. Initial support refers to the model's history requirements before policy restrictions.

| Population | Filings | Pooled counts | Service counts | Blend |
|---|---:|---:|---:|---:|
| Initially supported | 11,905 | 0.185461 | 0.114464 | **0.110474** |
| All mature | 13,411 | 0.197257 | 0.123340 | **0.118193** |

On initially supported filings, blend minus service loss was −0.003989, with a reported 95% interval of −0.007193 to −0.001303. Differences use unrounded scores. The interval resampled 23 opening days. Adjacent days can share storms, holidays and staffing changes, so there may be considerably fewer independent observations.

The largest absolute average calibration gap across the three deadlines was 1.98 percentage points. A service-level check nevertheless found a gap as large as 16.4 points. A prespecified exception permitted a restricted release with Illegal Graffiti withheld. The resulting policy covered 88.7% of all 17,535 intake filings. That percentage has a different denominator from either score above. There was no separate score after the restriction.

An unrestricted reference bundle was briefly created before scoring and reported discarded. Independent evidence could not establish its deletion, absence of influence or a completed pre-run review. Treat this as one historical result with those limitations. The public example contains no reserved cases and cannot reproduce that result.

## Comparing the models in days

The original study processed 2,550,536 records from 2015–2024. Filtering left 1,823,856 selected closed cases. Its 99 features and GPU CatBoost result belong to that population. Historical feature review also found a rolling-statistic alignment error, same-day information leaking into some inputs and categories encoded using their own training outcomes. The clock and feature boundary needed independent checks even where the change in average error was small.

A separate development replay asked a different question. How long did each request remain without a qualifying closure during the first seven or thirty days? A request still unresolved at the limit contributes the full cap. Every model was scored on the same filings at a given cap.

| Development comparison, MAE in days | 7-day cap · 57,721 filings | 30-day cap · 42,751 filings |
| --- | ---: | ---: |
| Adapted closed-case CatBoost | 1.461 | 5.650 |
| Regression trained on all cases with capped labels | 1.163 | 4.663 |
| Daily service curve | 1.149 | 4.611 |
| Survival ensemble | **1.103** | **4.539** |

Against the adapted closed-case method the ensemble reduced seven-day capped MAE by about 24.5%. The paired weekly bootstrap estimated a 0.357-day improvement with a 95% interval of 0.310–0.403 days. Against the stronger regression that learned from all eligible filings, the improvement was only 0.060 days, with a 95% interval of 0.035–0.086. The training population explains much of the difference. The ensemble was selected on these development windows, so these figures are exploratory.

The earlier 2.669-day MAE cannot be compared directly with these capped durations. The historical probability comparison above uses a separate metric and population.

## What stronger comparisons revealed

The following development studies reused eight two-week windows from August 3 through November 22, 2026. They reconstructed the information available at filing. Each comparison used the same requests for both methods. The primary comparison included 45,827 initially supported filings. The separate eight-hour question had 50,328.

### How much does the comparator change the answer?

In the initial development comparison, primary Brier loss on the 45,827 initially supported filings was 0.116455 for service counts, 0.115925 for service and time-slot counts, 0.115121 after adding neighborhood and 0.114986 for the original blend. Against the neighborhood comparison the relative reduction was about 0.12%, with a paired interval including zero. Recency weighting narrowed the observed gap further. These comparisons predate the finer five-minute controls below. The one-time historical evaluation used a different period and a service-only benchmark.

### When do recorded closures happen?

The exposure model counts the time requests remain at risk across upcoming Boston hours. Two otherwise similar requests filed in the morning and late afternoon encounter different hours during their next eight hours. The model allows separate rates for closure and hand-off. Administrative batching can create the same pattern as field schedules.

The five-minute comparison (M5) added a strong simple control. It weighted nearby filing times within 90 minutes, matching service and kind of day, and adjusted local odds when a neighborhood was available.

| Question | Neighborhood | Best simple | Matched blend | Exposure model |
|---|---|---:|---:|---:|
| Eight hours | Recorded | 0.152340 | 0.160629 | **0.148655** |
| Eight hours | Omitted | 0.154634 | 0.162731 | **0.151539** |
| Primary | Recorded | **0.114918** | 0.114959 | 0.115916 |
| Primary | Omitted | **0.115602** | 0.115791 | 0.116765 |

At eight hours the exposure model beat the blend by 7.45% with area and 6.88% without. Against the best simple controls the reductions were **2.42%** (weekly 95% interval 1.17–3.70%) and **2.00%** (0.71–3.25%). It beat the simple controls in six of eight windows. On the primary score it lost by 0.87% and 1.01%, respectively. Eight hours remains a research question. A recorded area is an optimistic proxy for what a visitor might supply.

### Should the default model learn without geography?

The usual blank input takes a missing-category path. Averaging over the preceding geographic mix improved loss only marginally. A direct test (M8) instead removed the neighborhood category and all neighborhood statistics from both training sources and every query. The counting half stayed fixed.

The refit scored **0.115430** against **0.115602** for service, day-type and time-of-day counts and **0.115791** for the blank-input blend. Relative reductions were 0.15% (−0.13% to +0.40%) and 0.31% (−0.11% to +0.83%). It beat both in only three windows, below the required six. Calibration error rose slightly at all three horizons. With an extra publication of delay, the refit lost to the simple control. Broader service checks were incomplete. **Stop this change.**

Both studies resampled complete opening weeks 4,000 times, pairing the methods and recomputing denominators in every draw. Fortnight blocks checked sensitivity. There were only 15 primary weeks and 16 eight-hour weeks. The intervals condition on the selected controls and cannot account for repeated exploration.

## What does an extra release safeguard cost?

The beta requires enough past closures and non-closures at each primary deadline before offering any number for a service. In a separate development replay the additional loss of numerical answers was bounded by **0 to 10 percentage points** across all seven-day-mature filings. This is an outward-rounded disclosure bound. It gives no point estimate or sampling interval.

The comparison held ordinary service support, withheld categories and the display list fixed. It assumed a fresh scheduled update. The choice between a duration and a frequency can change with the forecast, while the presence of a fallback frequency depends on service eligibility. The replay measures only that eligibility change. It cannot establish the accuracy of the wording or the share of site visitors who receive an answer.

## What could a private training signal add?

The [historical after-filing study](product/after-filing-study.md) asks whether wording available to the predictor helps on eligible early reports. It includes matched availability and shuffled-language controls, paired intervals and an inconclusive image comparison. The [generated image study](product/visual-increment.md) isolates selective missing feedback and distribution change. Both address different questions from the original filing evaluation.

In [three controlled simulations](../benchmarks/training_signals/RESULTS.md), a model receiving invented text and images at prediction time could exploit cues deliberately placed in the generator. A separate experiment tested a student that received only structured features at inference. A more informed teacher did not improve on ordinary student training. These studies use synthetic populations and separate endpoints. They do not change the historical Boston score or the live filing model.

## What can be reproduced now?

Run `python -I -B benchmarks/compare.py --verify` from the project root. The [synthetic benchmark](../benchmarks/compare.py) uses eight invented weeks, four 40-round fits, omitted neighborhoods and daily counts. It compares pooled, service and time-slot counts, trees and their blend. With seed 311, it reports both study populations and resamples the blend-minus-slot difference by week and fortnight. The separate [service example](../benchmarks/service/invented_release.py) uses five training rounds to exercise delivery. Neither run estimates Boston performance.

A separate prospective extension covers December 28, 2026 through February 21, 2027. March 2, 2027 is the earliest planned evaluation, subject to evidence, maturity and sample checks. Its nine prespecified comparisons use Holm adjustment. They cannot retrospectively validate every development variant.
