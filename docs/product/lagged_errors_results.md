# M6. Recent service errors were a poor guide to the next filing

**Stop the adjustment.** It made the primary loss 1.08% worse on initially supported requests. The paired weekly interval ranges from 0.30% to 1.85% worse. A service running behind its recent expected pace did not provide a reliable enough correction for the next filing.

## The question and the answer

Suppose 100 earlier requests of a service have just reached a full day of observation. If 70 were expected to close and 55 actually did, the tested adjustment subtracts (70 − 55) / (100 + 50), or 0.10, from each later probability for that service. The added 50 shrinks small samples toward no change. Every historical expectation is reconstructed from the file available at that earlier filing. An early closure is held back until its entire 24-hour follow-up is available, just like an open request.

[Plan](lagged_errors_plan.md) `00db3ee` and [source](../../benchmarks/new_modeling/lagged_errors.py) `a3a1cff` preceded the full development comparison. The first-window replay was unchanged when the later windows were added. All four M5 probability and wording controls reproduced. The run took 19.9 seconds locally and used no new tree fits. There were 45,827 initially supported mature requests for the primary metric and 50,328 for eight hours. These are overlapping historical cohorts.

| Population and question | Original smooth odds | Recent correction | Same weekdays a week earlier | M5 refit |
|---|---:|---:|---:|---:|
| Initial support, primary | 0.114918 | 0.116162 | 0.116283 | 0.114959 |
| All eligible, primary | 0.115775 | 0.117823 | 0.117850 | 0.113757 |
| Initial support, 8 hours | 0.152340 | 0.153867 | 0.153993 | 0.160629 |
| All eligible, 8 hours | 0.152885 | 0.155200 | 0.154731 | 0.159492 |

The primary score averages Brier loss at one, three and seven days over one seven-day-mature population. The M5 refit is a descriptive aggregate comparison only. The unadjusted method beat the recent correction in six of the eight primary windows and all eight short-horizon windows. The initially supported primary loss increased by 0.001244 with weekly interval 0.000372–0.002001 and fortnightly interval 0.000182–0.002113. Under a one-publication delay it increased by 0.001035, or 0.90%. The difference against the stale adjustment was −0.000121, with a weekly interval from −0.001025 to 0.000652.

## Why better calibration did not rescue the method

Average overprediction at one, three and seven days dropped from 0.85, 0.91 and 1.06 percentage points to 0.17, 0.14 and 0.25. The ten-band errors also fell slightly. But the extra day-to-day variation made individual probabilities worse. Two forecasts can be correct on average while one is much further off on the specific cases it was supposed to help. The wording comparison agreed. Rounding the primary probabilities raised loss from 0.115313 without the correction to 0.116668 with it.

For the fixed correction direction, the largest in-sample improvement possible by scaling it with hindsight was just 0.0000417, about 0.036% of primary loss. This diagnostic maximizes the reduction in squared error along the already clipped direction. It cannot bound different clock models or different information. There is no basis for a strength sweep here. The 5% primary ambition remains unmet.

The planned service-mix decomposition was withheld in full by the disclosure guard. The [mix file](../../reports/lagged_errors/mix.csv) contains headers only. No explanation of the observed changes in terms of service mix, staffing or operational interventions follows. The data come from a reconstructed development history and contain neither actual staffing nor a measured causal intervention. Repeated exploration, correlated weeks and the possibility of revised historical data limit interpretation.

[Scores](../../reports/lagged_errors/scores.csv) · [Paired time blocks](../../reports/lagged_errors/paired.csv) · [Calibration](../../reports/lagged_errors/calibration.csv) · [Falsification check](../../reports/lagged_errors/direction.csv) · [M5 comparison](../../reports/lagged_errors/prior.csv) · [Decision](../../reports/lagged_errors/decision.csv) · [Provenance](../../reports/lagged_errors/provenance.csv)
