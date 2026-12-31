# Model card · Boston 311 closure forecasts

**Intended use.** Help someone filing a non-emergency service request understand how long similar cases stayed open in City records. The filing model estimates a distribution over recorded closure times. The [hosted service](product/cloud-guide.md) also forecasts for reports known to be open. It uses a separate conditional model after one hour. Both open-report paths can use optional MiniLM text features. Local examples use invented cases.

A closure can mean acknowledgment without field work. Treat the estimate as context when deciding when to check back. It cannot confirm repairs, promise a deadline, prioritize work or determine eligibility for City services.

## Target and observation

The [target definition](../b311/target.py) distinguishes three states.

| State | Interpretation for the original record |
|---|---|
| Qualifying closure | Resolved, noted or unclassified. Counts as closed at deadlines on or after this exit. |
| Competing exit | Transferred, duplicate, invalid, referred or scheduled automation. Further work may occur elsewhere. The original request scores zero at every closure deadline. |
| Still open | No exit observed. The case contributes information up to the observation cutoff. Its eventual outcome remains unknown. |

The filing clock starts at the original opening. For the verified historical inputs, the [clock adapter](../b311/clock.py) reads the new-system digits as Boston wall time despite a UTC-looking suffix. A separate [operational check](https://github.com/yashchavan11/boston-311-resolution-time-prediction/blob/28d6f537cca99513d2c40e591153636e7333a9d1/docs/product/filing_clock.md) selected UTC for the December 31, 2026 export after the old reading produced future observations. The City has not confirmed that interpretation. A repeated fall hour without a reliable offset remains ambiguous. The [generated example](product/filing-batch.md#how-a-clock-shift-can-leak-future-information) shows why the wrong reading can change the information available to a forecast even when a duration looks correct.

The [historical feature schedule](../b311/features.py) assumes an 08:30 Boston cutoff available from noon. At 11:59 a filing still uses the preceding publication. The service uses its loaded bundle. A later reconstructed file cannot establish exactly when each earlier export arrived or which fields were subsequently corrected.

The reproducible build closes a replay edge case. A spring clock change can put a filing into the preceding calendar-day window before 24 hours have elapsed. A closure can then be quick enough to qualify but still be unknown at the cutoff. We require the actual exit to predate the cutoff, keep the original calendar support windows, measure feature age in elapsed hours and mask categories with no earlier observations. [Counterexamples](../tests/test_publication_time.py) compare the reconstructed features with a truncated source. No historical result was recalculated. The size of this effect on the earlier learned model is unknown.

## How a probability is built

The model divides elapsed time into 20 intervals, starting with the first hour. For each interval $j$, among cases still open at its start, let $c_j$ be the chance of a qualifying closure and $x_j$ the chance of a competing exit. The probability of remaining open is $S_j$ and the cumulative probability of qualifying closure is $F_j$.

$$
S_0=1,\qquad F_0=0,\qquad
S_j=S_{j-1}(1-c_j-x_j),\qquad
F_j=F_{j-1}+S_{j-1}c_j.
$$

If 60% of filings reach an interval and 20% of those close, that interval adds 12 percentage points. Hand-offs reduce the population that can close later. The cumulative chance of closure can only rise or remain constant, and it may never reach half.

The [two estimators](../b311/models.py) use the same event definition.

1. **Daily counts.** Count exits and survivors by service and filing slot. The slots cover working hours, weekday off-hours and weekends or holidays. For either cause, an interval with $e$ exits among $n$ contributing cases estimates $(e+m p_{\text{parent}})/(n+m)$. The service estimate borrows strength from pooled counts with $m=20$. A service-slot estimate borrows from its service with $m=50$. Sparse cells therefore move toward a broader estimate.
2. **Boosted trees.** A LightGBM multiclass model learns the three interval outcomes from service, optional neighborhood, filing calendar, interval, prior workload and closure summaries, and a source-system indicator. The indicator allows different behavior in the two reporting systems. At prediction time it selects the current system.

The [filing recipe](../b311/recipes.py) returns $F(t)=(F_{\text{counts}}(t)+F_{\text{trees}}(t))/2$. Averaging the two complete curves preserves their ordering across deadlines. The fixed weight also avoids estimating another parameter on a short development record.

Training uses a row for each observed interval. An observed exit counts even in an interval that has only partly elapsed. An open case censored inside that interval contributes no label there. This can overrepresent early exits in recent intervals. In development, waiting for complete intervals barely changed the primary score. Evaluation separately requires complete follow-up through all scored deadlines.

## Training inputs and limitations

The tree component combines current-system filings with [mapped legacy records](../b311/pooled.py) from January 2023, allowing 120 earlier days for feature construction. Legacy observation stops at the earliest applicable migration, unreliable recording period, source-file end or training cutoff. Mapping errors and different recording practices limit transfer. Historical comparisons found the most value for services with little current-system history.

The blank neighborhood option takes a missing-category path through the tree. It does not calculate an average over neighborhoods. Service-level rates and neighborhood histories can reflect reporting patterns, uneven access and policy changes. Accuracy for an area, a demographic group or a person who omits location cannot be inferred from pooled scores. Missing filings, reopened cases and revised service labels also limit interpretation.

## What the filing screen allows

- **History.** The [support rule](../b311/release.py) counts earlier openings in a 56-day window ending each deadline's length before the cutoff. A service needs at least 100 for each of days 1, 3 and 7, plus at least 30 for day 30. For a [published filing table](../benchmarks/service/filing_trial.py), each of the first three deadlines must also have at least 11 closures and 11 other outcomes. Initial support precedes those restrictions. Illegal Graffiti is withheld. The independent 30-day check is pending.
- **Timing.** The [hosted filing reader](../deploy/reader/filing.py) uses the start of a five-minute slot. It rejects a table ending more than 36 hours after the source time or outside its permitted window. The separate [local API](api.md) warns after 48 hours and withholds forecasts after 96 hours or for a future source.
- **Wording.** [Five service types](../b311/serving/filing.py) can show the rounded time at which the interpolated curve reaches 50%. “Under an hour” describes a middle estimate. An unavailable median or one depending on an unchecked deadline falls back to a frequency. Seventeen other types use frequencies directly.
- **Frequencies.** [Display rules](../b311/serving/display.py) select the first checked deadline of 1, 3 or 7 days reaching 65%, falling back to a week. At most 5% becomes “very few” and at least 95% becomes “almost all.” Intermediate shares round to the nearest tenth, ties upward. Other service types get no number.

The public filing table always leaves neighborhood blank. On a separate comparison of fresh, complete forecasts with all three deadlines checked, omitting area could change the form, timing or words of an answer while preserving numerical coverage. A historical score before restrictions cannot establish the accuracy of the particular sentence shown.

In one development replay, 49.0% of 647 “under an hour” examples closed strictly before one hour. The replay used recorded neighborhood and exact filing time. That finding supports explaining the median explicitly and leaves the current default path's accuracy uncertain.

## A request already open

The [hosted guide](product/cloud-guide.md) uses a separate two-clock MiniLM model. A confirmed open case can qualify immediately. During the first hour the target is seven days from filing, with a supported 24-hour alternative when the weekly result is above the display ceiling. The visitor can supply one of 25 coarse neighborhood labels in the first hour. Subsequent checks through 30 days use the conditional probability below. Selected words from a fixed 660-term vocabulary are optional on both clocks. If the user declines wording or no terms survive filtering, the [worker](../deploy/resident/worker.py) keeps the structured probability. An opted-in description with no usable terms also prevents switching to the first-day answer. An interrupted timeline, including a reopening or transfer, cannot use the original wait. Read the [matched development comparison](product/resident-model-review.md) and [coverage review](product/coverage.md) together.

In the first hour, elapsed wait selects the [intake path](../b311/resident_lab/mini_forecast.py). Holding the service, filing slot, words and area fixed, another minute alone does not refit or update that estimate. The area input changes the categorical tree feature. Open-report workload is fixed through November 22, 2026.

At one hour, the [conditional comparison](../b311/resident_lab/conditional.py) changes both the reference population and the start of the forecast. The screen requires a survival probability above 0.2, at least 100 estimated earlier survivors and support for that service at this age. The baseline uses a weekday curve or a pooled fallback and a historical adjustment. The optional language model can refine the baseline.

Let $a$ be elapsed days at the last known open status. For a counting curve with $S(a)>0$, the conditional chance of closing in the next week is

$$
\frac{F(a+7)-F(a)}{S(a)}.
$$

### Earlier local prototype

The [experimental method](../b311/open_method.py) uses weekday-specific curves with a pooled fallback, rescales using recent mature comparisons and clips to the unit interval. The [screen](../b311/open_screens.py) can withhold a weekly estimate for reopened, sparse, stale or unusually delayed cases. A very recent filing uses the new-request path. Age-dependent wording caps can conceal underprediction, so observed rates must be checked without those caps. These examples provide no live ticket lookup.

## Evidence

The [research summary](research.md) separates the historical evaluation, development comparisons and synthetic demonstrations. The public [benchmark](../benchmarks/compare.py) uses 40 training rounds over each of four fits spanning eight test weeks. The [service fixture](../benchmarks/service/invented_release.py) trains separately for five rounds per fit. Its purpose is to exercise the serving rules. Neither fixture is the historically evaluated model.
