# Boston holiday study

**Decision on 24 December 2026.** Retain the results as historical evidence. Do not change the service calendar on their strength. The study measured how often the old system recorded a closure within 24 hours. It did not test whether a forecast improved on the current system.

## What finished

The predeclared script at `6c981a8` completed at 20:13 UTC on 24 December. Its ledger entry identifies a clean source revision, snapshot `20261222T165551Z`, 2015–2025, and controls one and two weeks either side. The output includes both [named days](../../reports/new_modeling/days_off/days.csv) and [holiday weeks](../../reports/new_modeling/days_off/holiday_weeks.csv).

The new verification reads only structured legacy observations from those years and checks the original contrasts against the cached build. It tests support in the disjoint 0–8 hour, 8–24 hour and remainder groups. That check needs exact counts because two rounded figures can give a misleading impression of how many requests are between them. It passed. No ledger entries were replayed. Run the check from this worktree with the verified cache in place.

```sh
python -m benchmarks.new_modeling.days_off_check
python -m pytest tests/test_new_modeling_days_off.py tests/test_days_off_record.py -q
```

## Interpretation

After matching weekdays and the mix of request types, the recorded share closed within a day was 7.4 percentage points lower on the federal holiday reference days. The prespecified screen also selected Patriots’ Day (−9.0 points), Christmas Eve (−27.5), New Year’s Eve (−10.7) and weekdays before federal holidays (−11.3). These groups overlap. Adding them together would count some dates twice.

A 24-hour window starting on an ordinary workday can extend into a holiday. That alone could explain an apparent effect on the eve. The missed-collection Friday contrast after Monday holidays was positive. Different pickup schedules could shift the mix of valid reports, even within the same type. A faster recorded closure does not demonstrate faster field work.

The [City holiday schedule](https://www.boston.gov/departments/311/city-boston-holidays) separates changes to office hours, street cleaning, parking and collections. [Street cleaning](https://www.boston.gov/departments/public-works/street-cleaning-boston) also has neighborhood-specific seasons. Neither source establishes which crews were available on a given day. The legacy study pools years affected by reporting changes. Its year bootstrap is small, the candidate dates are correlated, and its intervals are pointwise. The design cannot identify a causal effect or establish transfer across the software migration.

A forward test should compare the existing filing-day indicator with exposure to business hours over each prediction horizon, using only calendars published before the forecast, without counting overlapping dates twice. Compare like services on identical supported requests and report both the holiday subset and the overall loss. With too few independent events, report insufficient evidence and keep the existing recipe.
