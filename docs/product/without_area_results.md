# M8 · Should the default estimator be trained without neighborhood data?

**Keep the incumbent.** Direct training without geography improved the average primary score by 0.15% over the strongest simple curve and 0.31% over the existing model with neighborhood left blank. Neither advantage was stable enough to justify a change. The earlier [five-minute comparison](optional_area_results.md) remains the reference for the optional field. No product or evaluation policy changed.

[Fixed plan](without_area_plan.md) · [Model](../../benchmarks/new_modeling/without_area.py) · [Paired comparisons](../../benchmarks/new_modeling/without_area_measure.py) · [Entry checks](../../benchmarks/new_modeling/without_area_study.py)

## What was learned

A resident can ask about a new issue without entering a neighborhood. There are several ways to handle this omission. A model trained on geography can take the category it learned for unknown areas. The [earlier mixture study](area_mixture_results.md) averaged across possible areas instead. Here, one fresh joint fit in each window omitted the area category and every neighborhood state variable from both source systems. Its paired control used those fields in training and took a blank area at inference. Each retained the same 50% service and time-slot curve. Removing fields changes what a predictor can learn. It cannot establish which residents will supply their area or the effect of making that choice optional.

## Same filings, different information

Each primary score averages Brier loss at one, three and seven days per filing. Each method faced the same filing and five-minute prediction clock, daily state and actual elapsed deadlines. The early question has its own mature population. The simple primary winner used service, day type and part of day. A 90-minute smoother won the eight-hour comparison. Lower loss is better.

| Question and historical population | Filings | Best simple | Incumbent with blank area | Fit without geography |
| --- | ---: | ---: | ---: | ---: |
| Primary, initially supported | 45,827 | 0.115602 | 0.115791 | 0.115430 |
| Primary, all eligible | 57,721 | 0.115462 | 0.114364 | 0.114056 |
| Eight hours, initially supported | 50,328 | 0.154634 | 0.162731 | 0.161688 |
| Eight hours, all eligible | 62,902 | 0.154950 | 0.160906 | 0.160222 |

On initially supported filings the paired primary difference versus the simple control was −0.000171. The 95% weekly block interval ran from −0.000448 to +0.000148. The relative reduction interval was −0.13% to +0.40%. Against the incumbent the difference was −0.000361, with a reduction interval of −0.11% to +0.83%. Both fortnightly sensitivities also crossed zero. The new fit won against the simple curve in six windows and against the incumbent in five, but against both at once in only three of eight. Its ten-band calibration error was slightly worse than the incumbent at all three primary horizons. After verbal rounding, its primary loss was 0.116103 versus 0.116126 for the simple method. This comparison at fixed deadlines cannot establish reliability of the one rule-selected headline.

Across all eligible primary filings the gain over the simple curve was 1.22%, with weekly interval 0.45% to 1.88%. That includes filings the service could decline. The corresponding 0.27% gain over the incumbent had an interval crossing zero and the broad-service checks were incomplete. Selecting the wider population for a headline would answer a different question. With the prior day's state and the fitted trees held fixed, the new model lost on initial support by 0.055% versus the delayed simple curve. At eight hours it lost every window against the scheduled smoother, by 4.56% in aggregate, despite beating the incumbent by 0.64%.

These results miss both the 5% ambition and the narrower lead requirements. Stop this direction. All eight development periods share a season, and earlier exploration used the same weeks. The intervals describe paired variation within this reconstruction. They do not account for baseline selection, repeated experiments or future shifts.

## Verification

The [plan revision](https://github.com/yashchavan11/boston-311-resolution-time-prediction/commit/924d726dec3517698a47309bd8f5c7383ca5a0cf) predates the [implementation](https://github.com/yashchavan11/boston-311-resolution-time-prediction/commit/99bfaaade8ec5a002d8f774ead230f05aad23f7e). The eight two-week windows started on August 3 through November 9, 2026. All observations end strictly before November 23 in Boston. The previous validation and winter records were outside this study.

There was one attempt. Synthetic checks included an eight-fold rehearsal, geography perturbations, clock changes, future-event masking and disclosure failures. All scheduled simple panels and the matched incumbent reproduced the earlier reference within their fixed tolerances. Sixteen fits took 1,453.551 seconds inside 1,640.238 seconds total. The separate receipt review verified the unchanged source, input fingerprints, order of the three stages, arithmetic, reports and decision. No individual records or forecasts were retained by this experiment.

[Scores](../../reports/without_area/scores.csv) · [Calibration](../../reports/without_area/calibration.csv) · [Paired intervals](../../reports/without_area/paired.csv) · [Decision](../../reports/without_area/decision.csv) · [Provenance](../../reports/without_area/provenance.csv)
