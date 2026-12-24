# M2. A better early estimate, with a small change to the primary score

**Keep the current release. Investigate the eight-hour question separately.** In development, replacing the coarser counting half of the blend improved the eight-hour Brier score by 5.49% against the incumbent and 2.69% against the strongest simple method tested for that horizon. The 5% ambition against a simple baseline was missed at both endpoints.

The resident question is whether a case filed now is likely to be marked closed within eight elapsed hours. The answer can differ from closure by the end of today. It refers to a recorded closure, which may be an acknowledgment. A hand-off stays a competing event.

## Results

Each pair uses identical requests, with 4,000 resamples of whole opening weeks. Lower scores are better. The change columns give percentage reductions in loss. A range crossing zero leaves the direction uncertain. The original support rule was applied before service restrictions.

| Endpoint and population | Requests | Simple | Incumbent | Fixed clock blend | Reduction vs simple, 95% interval | Reduction vs incumbent, 95% interval |
|---|---:|---:|---:|---:|---:|---:|
| Mean of 1, 3, 7 days, initial support | 45,827 | 0.115060 | 0.114986 | 0.114601 | 0.40% (−0.09 to 0.84) | 0.34% (0.18 to 0.52) |
| Same, all eligible | 57,721 | 0.114921 | 0.113365 | 0.113096 | 1.59% (0.60 to 2.46) | 0.24% (0.09 to 0.41) |
| Eight hours, initial support | 50,328 | 0.156169 | 0.160810 | 0.151974 | 2.69% (1.64 to 3.72) | 5.49% (4.79 to 6.26) |
| Eight hours, all eligible | 62,902 | 0.157013 | 0.158423 | 0.151504 | 3.51% (2.12 to 4.70) | 4.37% (3.58 to 5.24) |

**Why the difference?** For eight hours and one day the challenger averages the original trees with a curve split by service, kind of day, part of day and neighborhood. For three and seven days it uses a slot, neighborhood and recency curve instead. A least-squares projection keeps the chance of closure from decreasing as the horizon lengthens. Using the longer-horizon comparator for all four questions worsened the eight-hour loss by 2.07% against the fine-clock simple comparator. The short-horizon split matters.

On initially supported requests the primary difference was −0.000460 against the simple method and −0.000385 against the incumbent. All eight windows improved against the incumbent and seven against the simple method. The two-week block interval against the simple method still crossed zero. Fitting weights from earlier windows gave 0.114475 on this primary cohort. That was a secondary comparison, with many past explorations on these same weeks. No primary change cleared the decision rule.

**Rounding and optimism.** At eight hours the fixed blend's ten-band calibration error fell from 4.68 to 2.72 percentage points against the incumbent. Rounding each estimate to the nearest tenth gave loss 0.152753 versus 0.157152 for the simple comparator and 0.161849 for the incumbent. When an unresolved case counted twice, the fixed blend scored 0.226427 against 0.229550 and 0.239430. This last sensitivity rewards conservative answers and cannot replace the proper score. These are hypothetical rounded answers. The resident site does not provide an eight-hour forecast. At seven days the fixed blend overstated closure by 1.07 points on average, compared with 1.00 for the incumbent.

## What to trust

This is a reconstruction from a later version of the file. It reuses the E4 development tree predictions and their limitations, including midnight training cutoffs. The [plan](clock_blend_plan.md) was committed at `6d20f30` before fitting the new combinations. The controls were known. The runner at `620c5da` verified the projection, early chronological window, cached development file hash, exact fold membership, curve identities and original primary scores. All 32 comparable aggregate controls match earlier results within 0.000000001. The primary results are drawn from 15 weeks. Repeated exploration and time dependence limit the intervals. No current or prospective performance claim follows.

The fixed comparisons use the strongest of the six simple M1 controls for each question. The service regression check covered only sufficiently supported groups. Neither method adds or removes an answer. The [M1 disclosure decision](maturity_reporting.md) remains in force. No numerical result for a new post-restriction cross-section is released. Linked incidents cannot be identified in the permitted projection. No individual forecasts were saved.

**Next test.** Refit each tree component using information within the publication schedule and recompute eligibility for legacy cases on each training date. Repeat the early comparison with the same release rules and without using the designated winter window. A separate forward study would still be needed. The nine tests in the registered study remain as written.

## Reproduction

With the pinned local inputs, run `python -B -m benchmarks.new_modeling.clock_blend_study --development`. It writes to an ignored location and refuses an existing directory. The original completed in 4.6 seconds excluding the previous tree fits. Verify the evidence without any case input with `python -B -m pytest tests/test_clock_blend.py tests/test_clock_blend_reports.py -q`.

[Scores](../../reports/new_modeling/clock_blend/scores.csv) · [Paired comparisons](../../reports/new_modeling/clock_blend/pairs.csv) · [Folds](../../reports/new_modeling/clock_blend/folds.csv) · [Calibration](../../reports/new_modeling/clock_blend/calibration.csv) · [Decisions](../../reports/new_modeling/clock_blend/decision.csv) · [Provenance](../../reports/new_modeling/clock_blend/provenance.csv)
