# D1. What the filing page could say in development

The audit reproduced the earlier six-service coverage table. The current five-service coverage, pooled duration results and paired comparisons did not pass the joint disclosure screen. Those values remain withheld. **The old coverage percentages cannot be quoted as verified figures for the current page.**

The most actionable check concerns the phrase **“under an hour.”** Of 647 displayed examples with complete follow-up, 49.0% closed in strictly less than one hour. A resident could interpret that phrase as a reliable upper limit. In this development replay the observed fraction was about half. The phrase came from a modeled median. It should be explained as a middle value with substantial variation. No wording or eligibility rule changed in this study.

## Released evidence

The [28-day coverage table](../../reports/resident_display/coverage.csv) uses requests supported after the Illegal Graffiti restriction, including openings too recent to score. The automatic six-service policy issued 3,460 durations, 7,945 frequencies and 959 answers without a number among 12,364 requests. That is 28.0%, 64.3% and 7.8%, respectively, after rounding. The actual policy puts Illegal Dumping or Disposal on the frequency list. The mechanical rule places it on the duration list.

For [Improper Trash Storage](../../reports/resident_display/duration.csv), among 2,985 scored durations, 49.2% closed by the stated time, 51.7% closed after half and by twice that time, and 13.8% had no recorded closure by three times that time. The point estimates met the descriptive thresholds, with little margin on the factor-of-two measure. This result cannot be generalized to every service or season. The [under-an-hour result](../../reports/resident_display/under_hour.csv) pools eligible services.

Every row below is a seven-day frequency shown after the decline and duration rules. For each row the observed share gave the same words when passed through the primary display function. The table covers only the rows whose request and outcome partitions could be released.

| Displayed frequency | Requests | Closed within a week | Observed minus stated |
|---|---:|---:|---:|
| About 2 in 10 | 2,219 | 19.5% | −0.5 points |
| About 3 in 10 | 1,224 | 31.3% | +1.3 points |
| About 6 in 10 | 2,241 | 62.5% | +2.5 points |
| About 7 in 10 | 765 | 71.8% | +1.8 points |

A point match does not establish calibration by service or season. The [frequency output](../../reports/resident_display/phrases.csv) includes each band’s decision boundaries. The share of all frequency answers covered by these rows was withheld. Empty output tables carry headers for their declared schema. They do not mean zero observations or zero effect.

## Interpretation and verification

This is a historical replay of filing examples, using the recorded neighborhood and opening time in eight development folds and a policy chosen after looking at those weeks. It cannot validate the default citywide input, the five-minute serving clock, a resident’s remaining wait, or future performance. The endpoint is a recorded closure. A transfer or case that remains open by a deadline is a miss for that deadline.

The [pre-analysis plan](display_replay_plan.md) was committed at `fdb0239`. The [implementation](../../benchmarks/resident_display/run.py) at `4af2435` checked the pinned service code from `6bf9cf7`, the development projection and all model/row/fold positions, then verified that the full incumbent curve was the average of the time-slot and tree curves. The 38 synthetic checks passed before the historical run. The [provenance record](../../reports/resident_display/provenance.json) fixes the source, script and payload digests.

The release check partitions request membership against prior maturity, initial-support, fold and six-service coverage totals. It tests the countable outcome splits across D1 outputs jointly. A new split that could isolate a nonzero group below 11 causes the proposed row to be withheld, including its derived fields. This conservative partition check can reject a table even when no exact recovery has been demonstrated. A separate disclosure plan is needed for any coarser statement.

For a source-only check, set `DISPLAY_REPLAY_UI` to the local checkout containing the pinned Git revision and run `python -B -m pytest -p no:cacheprovider tests/test_display_replay.py -q`. The default command `python -B -m benchmarks.resident_display.run --ui-repo <checkout>` verifies only sources and synthetic cases. A development run additionally requires `--development`, the exact approved private inputs and an absent output directory. The runner refuses to overwrite this completed run.
