# M7. Can a mix of neighborhoods improve the blank option?

**Stop the proposed change.** Use “No neighborhood selected” on the form. The blank path can differ from an average across requests, but this experiment found little evidence that the proposed average predicts better. Keep the optional area choice and the approved model unchanged.

The [plan](area_mixture_plan.md) was committed as `06d448e` before the [implementation](../../benchmarks/new_modeling/area_mixture_study.py) at `f71c306`. The eight development windows run from August 3 to the exclusive November 23 boundary. The same [M5](optional_area_results.md) eligibility rules, service support and clocks apply. This is a historical reconstruction on weeks used in other studies. It does not use a new test set or measure accuracy for visitors who actually decline a location question.

## What was compared

The current tree model takes its missing-category path when the area is omitted. The proposed method estimates a distribution over neighborhoods from openings available before the simulated publication, keeping missing and unspecified area mass. For each area it computes the same tree as before. It averages those probabilities, then blends with the same service and time-slot curve as the incumbent. Since the weights are shared, later cumulative probabilities cannot fall below earlier ones. The time-slot component is unchanged, so only half of the shift from averaging trees enters the blend.

The weights use 56 Boston calendar days ending just before the assumed 08:30 cutoff, available from noon. The area counts in a service and time slot receive 50 observations distributed according to the service mix, with a pooled fallback for a new service. All five simple controls reproduced their M5 results before fitting. The first refit included direct enumeration on two publication days. The missing-input path matched M5 afterward. This design can approximate the area mix of published filings. Selection into the form, changes since the last export, and misclassified areas remain unknown.

## Matched Brier scores

Lower scores are better. The primary measure gives each filing equal weight and averages its one-, three- and seven-day errors on a common seven-day-mature cohort. A qualifying closure is a recorded exit under the project's closure definition. A hand-off is a competing exit.

| Horizon and cohort | Filings | Proposed mix | Omitted area | Strongest simple | Reduction vs omitted | Reduction vs simple |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Primary, initially supported | 45,827 | 0.115571 | 0.115791 | 0.115602 | 0.19% | 0.026% |
| Primary, all eligible | 57,721 | 0.114235 | 0.114364 | 0.115462 | 0.11% | 1.06% |
| Eight hours, initially supported | 50,328 | 0.162106 | 0.162731 | 0.154634 | 0.38% | −4.83% |
| Eight hours, all eligible | 62,902 | 0.160789 | 0.160906 | 0.154950 | 0.07% | −3.77% |

The best simple control in both primary comparisons was the service, day-kind and time-of-day curve. At eight hours it was the 90-minute smoother. The population in each row includes the same requests for every method. The broader rows include requests that would be declined on the resident page. No post-restriction result follows.

## Why a slightly better average is insufficient

On initially supported filings the primary loss difference was −0.0000304 against the simple method and −0.0002201 against the matched incumbent. The paired weekly 95% intervals for the **relative reductions** were −0.30% to 0.34% and −0.19% to 0.60% respectively. With fortnight blocks they were −0.30% to 0.28% and −0.22% to 0.63%. The method improved in five folds against each, but in only three against both at once. Six simultaneous wins were required. Neither the narrower 1% research test nor the 5% primary ambition was met.

Scoring the primary probabilities at the midpoints of the verbal bands gave 0.116087. The advantages over the simple and omitted controls were 0.000039 and 0.000242. This measures wording at matched deadlines. It cannot validate the selected on-screen sentence or show that a duration is useful. The signed forecast-minus-outcome gaps were +0.03, +0.67 and +1.00 percentage points at one, three and seven days. Corresponding ten-band errors were 1.29, 1.55 and 1.69 points. The omitted path had smaller ten-band error at each deadline.

Using a geographic distribution one publication older changed the primary loss only to 0.115573. The pooled geographic control, which ignores service and time slot when estimating weights, actually did a little better at 0.115528. It still uses geographic information. It is a test of the added value of conditioning the weights. Choosing it afterward would create a new hypothesis.

The all-eligible primary gain over simple counts had a weekly interval of 0.16% to 1.89%, but the interval against the omitted incumbent spanned −0.28% to 0.53%. The all-eligible broad-service checks were incomplete. Missing clearance blocks advancement. At eight hours the mix beat omission in seven windows on the fixed supported cohort, but it lost to the stronger smoother in every window and triggered the service regression guard against it. The short horizon cannot rescue the primary decision.

Each interval uses 4,000 matched resamples of opening blocks and recalculates its denominator. The primary has 15 opening weeks, the early comparison 16, and both have eight fortnightly blocks. The small number of blocks, earlier comparator selection and repeated development use make this evidence exploratory. Do not interpret the nominal intervals as independent confirmation.

## Integrity and cost

The clock, support and aggregate checks ran before the expensive fits. All eight were shared across the area variants. The verified run took 1,125.805 seconds, including 905.677 seconds in the fit calls. Only protected aggregate panels were written. The report checks couple the two published populations, verify contrasts and possible simultaneous wins, and recompute the decision. They cannot reconstruct the original daily exports. Neither the holdout, prospective evaluation nor any release restriction changed.

[Scores](../../reports/area_mixture/scores.csv) · [Paired results](../../reports/area_mixture/paired.csv) · [Calibration](../../reports/area_mixture/calibration.csv) · [Decision](../../reports/area_mixture/decision.csv) · [Run identity](../../reports/area_mixture/provenance.csv)
