# Do partial intervals make filing forecasts too optimistic?

**M1, development study.** This plan precedes the first score from the new accounting. Existing development scores were known when the question was chosen. No result can change the release, the frozen forecasts, the follow-up or the prospective study.

## Why a resident might care

Consider the interval from day 7 through day 10. At the morning refresh a request has only eight days of possible follow-up. If it closed yesterday, the current counting rule includes that exit. If it is still open, it contributes nothing to this interval. Among such requests the only observations that enter the interval are exits. This may inflate exit hazards, especially in new services and in the tail. A transfer is a competing exit, so fixing the denominator need not lower the probability of a qualifying closure in every cell. It may also discard useful early information.

Test one change. On each morning, enter any request still at risk at an interval's start **only once its entire interval could have been observed**, regardless of its outcome. Retain the original time grid, both exit causes and the original partial pooling. The question is whether this improves a resident's chance of getting a reliable estimate, with exactly the same coverage.

## Data and time

- Use the verified local normalized build `43de3fae260fbbf4-s1.0.0-mbf66bcef-all` of snapshot `20261222T165551Z`. Verify the complete manifest, source, build, clock, schema, mapping and local file fingerprints before scanning. Stop on any mismatch. No fallback to raw data, other builds, stored predictions, identifiers, text, location below neighborhood, or remote services.
- Filter the scan to the new system and openings strictly before 23 November 2026 00:00 Boston. Project only system, service, neighborhood, open and close clock pairs, closure flag and closure category. Hide closures at or after the same boundary in the projection. Verify the resulting development-only view before feature or label computation. Never infer service from eventual routing.
- Replay the original eight chronological windows, each 14 days, starting 3 August 2026 and ending before 23 November. Simulate the latest 08:30 Boston cutoff available by noon on each day. The cutoff is exclusive. Use actual elapsed UTC time for maturity, with Boston wall time for calendar features and the historical product support rule. This is a reconstruction from one later snapshot. It cannot reproduce publication outages, silent revisions, disappearances or earlier statuses.
- Labels follow the existing non-handoff closure definition. Resolved, Noted and unclassified closures count. Other exits stay negative through all horizons. A closure exactly on a horizon counts if observable. Score complete calendar cohorts only. For an exact tie between a horizon and the exclusive end of observation, omit that opening for every model. Check agreement with published development cohort sizes before interpreting any comparison.

## Comparisons and decision

The control at every split is the existing counting rule from `b311.target.person_periods`. The alternative uses a strict cutoff after the interval end for both exits and survivors. The only training change is when the observation becomes eligible. Use the same displayed features, dates, weights and fallback for each pair.

| Comparison | Fixed construction |
| --- | --- |
| Service | Service hazard shrunk toward all services with 20 at-risk requests |
| Service with recency | Same curve, with a 28-day half-life estimate shrunk toward the long run with strength 200 |
| Time slot | Service then working hours, weekday off-hours or weekend/holiday, with strength 50 |
| Time slot and neighborhood | As above, then neighborhood with strength 50 |
| Time slot and neighborhood with recency | Same final cells and the same 28-day and 200-request rule |
| Short-horizon comparator | Service, kind of day, part of day and neighborhood, strength 50 at each split, using the prior eight-hour study's calendar |

**Primary contrast.** Compare mature versus control for the service-with-recency pair on every initially supported request with seven days of follow-up. The loss per request is the mean squared probability error at 1, 3 and 7 days. A negative paired difference favors maturity. Report the actual Brier scores and compare with the strongest observed simple control on the same cases. That last comparison is descriptive. The service-with-recency baseline was selected in an earlier study using a different service mix.

**Advance criterion.** Pursue a separate challenger only for a reduction of at least 1% relative to the matched primary control, with a paired week-block interval entirely below zero and improvement in at least six of the eight windows. Require unchanged coverage, no worsening of absolute mean calibration error by more than one percentage point at any primary horizon, and no greater than 1% relative increase in primary loss on all eligible cases. Report whether any method beats the strongest simple control by 5%. No tuning, subgroup search or revised cutoff if this fails. This is a research screen, separate from deployment and promotion rules.

**Diagnostics.** Show primary results on all eligible, initially supported and currently permitted requests under the existing Illegal Graffiti restriction. For the primary comparison show each fold on the seven-day cohort. Also show 8-hour and 30-day Brier scores on their own calendar cohorts. A 30-day served estimate additionally needs 100 recent month-old requests. Eight hours is exploratory and has no released coverage. Show signed mean calibration gaps and ten-band calibration error, by horizon where safe. Check the primary comparison under a one-publication delay, keeping the population fixed to isolate the effect of late updates. No comparison to trees, stored forecasts or live outcomes in this study.

Use equal request weights. Resample paired sums over whole Monday-starting filing weeks, 4,000 draws with seed 20261224. Recompute both loss difference and relative gain in each draw. Use the middle 95% as exploratory intervals and check sensitivity to two-week blocks for the primary comparison. A short history and correlated weeks limit inference. The single primary comparison is fixed. Other splits, horizons, populations and sensitivities are descriptive and cannot independently qualify the change.

## Integrity and reporting

1. Before using the local study input, run synthetic tests for access restrictions, delayed availability, daylight saving, censoring, transfers, ties, future-event invariance, probability coherence, alignment with the existing counting code and report suppression.
2. First check an early chronological window for common-case alignment and agreement of service and slot control scores with previously published aggregates. Stop on a mismatch. Then complete the fixed walk-forward comparison. Record wall time, dependencies and fingerprints. Do not adjust settings after seeing results.
3. Publish only preclassified aggregate tables through the project disclosure checks. Omit identifying fields, per-request outputs, small groups, small numerators or complements and recoverable cells. Do not release service or neighborhood breakdowns. Validate the output field set and eligible groups before writing any file. Use generic errors without source values.
4. The evidence is exploratory, from development weeks already used extensively for model selection. No conclusion here can establish prospective performance or justify changing the frozen recipe.
