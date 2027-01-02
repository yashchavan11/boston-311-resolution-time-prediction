# Observation boundaries for future experiments

The [follow-up utility](../../benchmarks/strict_followup.py) is an opt-in evaluation tool. Existing serving code, model inputs and registered analyses keep their current definitions. This tool has no file loader, release policy, model trainer or network client.

## Keep whole cohorts at a deadline

A report filed Monday at 10 a.m. reaches its one-day deadline Tuesday at 10 a.m. The target includes a closure exactly at that instant. An extract covering times strictly before 10 a.m. cannot establish the answer yet. Wait until the exclusive cutoff is **later** than the deadline. Apply that condition to all filings, even when some have already closed.

The example below assumes validated, point-in-time data with the original [closure definitions](../../b311/target.py). Use timezone-aware instants. Convert an existing Boston cutoff under its own approved clock policy before calling the utility. A series of per-row cutoffs must have exactly the same unique index in the same order.

```python
from datetime import timedelta

from benchmarks.strict_followup import FollowUp

at_filing = FollowUp(view, observed_until)
joint = at_filing.horizon_labels((1, 3, 7), common=True)
individual = at_filing.horizon_labels((1, 3, 7), common=False)
periods = at_filing.person_periods()

after_week = FollowUp(view, observed_until, age=timedelta(days=7))
next_week = after_week.states_at(timedelta(days=7))
```

The view needs only aware timestamps in `opened_at_utc` and `closed_at_utc`, a boolean `is_closed` and a canonical `closure_class`. An open report has a missing closing instant. A recorded ending at or after the cutoff is censored. This interface cannot tell when a later edit, service reassignment or reopening first became visible.

- **Joint comparison.** Set `common=True` to score all horizons on the same rows. With `common=False`, eligibility is separate at each deadline. Never count missing labels as negative outcomes.
- **Time already spent waiting.** Pass an age to require the original episode to remain open through that instant. Omitting age includes closures at the moment of filing. An explicit zero age instead means confirmed open at filing. Another seven days after a week means fourteen elapsed days from filing. Exits exactly at day seven are already out of the risk set.
- **Three outcomes.** A nonmissing state is qualifying closure, competing exit or still open. Only qualifying closure counts in the binary target. A competing exit prevents the record from being classified as still open. A missing state means insufficient follow-up or ineligibility.
- **Training intervals.** The output uses the same positional row and bin columns as the existing person-period table. Potential follow-up must pass the right edge for every contributor. A partial interval cannot supply just its early exits. Completely observed earlier intervals still count.

The complete-interval approach can discard recent, informative exposure. It is a sensitivity analysis for discrete-time estimation. If censoring is informative, complete cohorts can still be selective. Compare with a model that properly accounts for elapsed exposure and state both cohort definitions. Calling the existing model APIs directly still uses their original target routines.

## Audit the actual forecast path

The [sensitivity module](../../benchmarks/forecast_sensitivity.py) compares calendar features and mixture weighting without changing the live contract.

- `clock_error` accepts an invented, whole-second filing and check time. It reports lost seconds and whether a date, UTC offset or five-minute check slot changed. Separate ambiguity flags ask whether an unknown filing second in the same slot could change the local date or offset. The serving projection reconstructs the check from the floored filing slot plus elapsed seconds. An approximation shared by training and serving can lose information even when they agree.
- `compare_weighting` uses the existing [chronological solver](../../b311/resident_lab/ensemble.py). Inputs must be previously issued, out-of-time probabilities from the same fixed experts. The boolean mask means permitted, nonempty wording after filtering. Both policies use the baseline when wording cannot contribute. Only the population teaching the blend changes. Both losses use the same mature eligible rows, with the endpoint origin recorded in the supplied clock. Choose `weekly=True` for the next-week comparison and `weekly=False` for the joint score.
- `text_clock` creates the active-only clock. Use the same rule for chronological evaluation and any later candidate refit. The solver's support minimum can make it fall back entirely to the incumbent. The example tests deliberately include conditions where the alternative helps and where it hurts.

Run the focused checks in an environment with the project's existing development dependencies.

```sh
python -B -m pytest -q -p no:cacheprovider tests/test_strict_followup.py tests/test_forecast_sensitivity.py
```

These checks use invented data. No real accuracy change, eligibility expansion or authorization to publish an aggregate follows. Preserve the study-specific privacy and disclosure gates before reporting any research results.
