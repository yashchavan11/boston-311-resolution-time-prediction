# Can a resident get a useful answer sooner?

A report that has remained open for four days poses a different question from a new filing. So does a report likely to close by the end of the week. A resident who expects a rapid response may care much more about tomorrow. This research track measures whether the model can answer those questions accurately.

The [replay](../../benchmarks/landmark_replay.py) generates every request, outcome and neighborhood code in memory. It calls the actual experimental history, probability and deadline routines. Its numbers demonstrate software behavior. The [live service](cloud-guide.md) has separate release requirements.

## Run it offline

Use the [development dependencies](../../requirements/dev.txt) on Python 3.11. Run from the repository root.

```sh
python -I -B benchmarks/landmark_replay.py
python -I -B benchmarks/episode_clocks.py
python -B -m pytest -q tests/test_landmark_history.py tests/test_landmark_models.py tests/test_deadlines.py tests/test_paired_time.py tests/test_episode_clocks.py
```

The first run prints two comparisons. The second explores [reopenings and transfers](episode_clocks.md), including what happens if a new queue inherits a difficult case.

## What is the model estimating?

| Question | Eligible observation | End of the forecast |
| --- | --- | --- |
| How quickly might my new report close? | Still open at the five-minute check | One, three or seven days after filing |
| I am still waiting. What happens next? | Still open at the assigned observation age | One, three or seven additional days after checking |

A qualifying administrative closure is the event. An exit to a different queue ends the original wait without a qualifying closure. A request still open at the end of the forecast contributes a negative example when the full deadline has been observed. A record with too little follow-up never enters a supervised fit.

The later question uses [landmark prediction](https://pubmed.ncbi.nlm.nih.gov/18836831/). An earlier report can help answer a four-day wait only if it also made it to four days. The demonstration assigns one check per original filing without consulting the outcome. This avoids letting long waits dominate the sample by appearing once every day. The generated age distribution is a stress test.

## How the comparison works

1. [Rebuild histories](../../benchmarks/landmark_history.py) strictly before each publication. Count earlier reports of the same type still open at a fixed age. Narrow groups borrow information from their broader service family and the citywide rate. These are fixed smoothing choices, open to future comparison.
2. Fit [three binary LightGBM models](../../benchmarks/landmark_models.py) to adjust the earlier service probabilities. Each model starts at the service's log odds. Add that starting value back to the raw tree output at inference, then project the three probabilities into chronological order.
3. Compare the same cases with and without a coarse neighborhood. The geographic model also receives historical local queue size and arrival counts. Missing or unseen areas use the exact no-area calculation. [Research on 311 reporting patterns](https://pmc.ncbi.nlm.nih.gov/articles/PMC5645100/) motivates this check. An area that predicts the mix of reports may add little once we already know the issue.
4. Learn nonnegative mixture weights from earlier forecasts whose full labels have matured. Every window gets a fresh fit. Each report has a single evaluation opportunity per task. The first window uses the reference forecast while evidence accumulates.
5. Apply the [deadline selector](../../b311/resident_lab/deadlines.py) after service eligibility and evidence checks. Preserve an acceptable seven-day answer. If it exceeds the display ceiling, check three days first and one day next. A missing weekly route cannot be activated by switching horizons. Each shorter answer needs its own support.
6. Compare coverage and [paired losses](../../benchmarks/paired_time.py). A lower Brier score means a smaller average squared probability error. An improvement in answer rate alone says nothing about prediction error. This follows the risk and coverage distinction in [selective prediction](https://proceedings.mlr.press/v97/geifman19a.html).

The synthetic example uses its own evidence rule. For remaining waits, count only reports still open past the upper edge of the one-hour age band. A positive must close by the earliest possible deadline, and a negative must have no qualifying closure by the latest possible deadline. This avoids using a generous interpolation to manufacture support. The existing public service has additional restrictions.

## How to read the output

- **Loss.** Intake averages squared errors over the three filing deadlines. The waiting task compares seven additional days. The two populations and targets differ.
- **Relative gain.** Compare the optional geographic model with its no-area counterpart on the same rows. Positive means lower loss. The printed range resamples eight chronological windows together for both models. The last window is shorter. Eight windows give limited evidence about changes across seasons.
- **Additional answers.** Only shorter deadlines selected after an excessive weekly estimate count. No one-day success is scored against a seven-day outcome.
- **New display gap.** Subtract the observed closure fraction from the average displayed probability on newly answered cases. A positive gap means overprediction. Also inspect errors within displayed groups because opposite errors can cancel.

The [tests](../../tests/test_landmark_history.py) compare the optimized counts with a direct scan, including exact deadline ties and competing outcomes. [Model tests](../../tests/test_landmark_models.py) perturb future labels and check that earlier forecasts remain unchanged. [Selector tests](../../tests/test_deadlines.py) check the batch implementation against individual answers. [Uncertainty tests](../../tests/test_paired_time.py) reproduce the resamples independently.
