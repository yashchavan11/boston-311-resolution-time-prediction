# M4. The clock during a wait improved the eight-hour forecast

**Advance the eight-hour question to an independent study. Keep the current release.** For initially supported requests, using the local hour throughout the wait reduced eight-hour Brier loss by **4.82%** against the strongest simple comparator tested. The improvement appeared in every chronological window. On the primary 1-, 3- and 7-day measure the same change raised loss by **0.74%**. The 5% primary ambition remains unmet.

The endpoint is a qualifying recorded closure within eight elapsed hours of filing. Acknowledgments count. Transfers end observation of the original record without counting as a qualifying closure. A closure does not establish that someone repaired the issue.

## Why the hour matters

Consider filings at 09:00 and 16:00 on an ordinary weekday. The next eight hours cover different parts of the day. The strong simple comparator already groups requests by service, kind of day, part of day and neighborhood at filing. M4 also estimates how quickly open cases tend to end **during each hour that follows**.

A request observed open for half an hour contributes half an hour of exposure. A request that closes after 15 minutes contributes a quarter-hour and one exit. The calculation stops at the first exit or the observation boundary and keeps a separate probability for exits at filing. Recorded times can reflect administrative routines and batching. The clock supplies no direct evidence about personnel or crew availability.

The [implementation](../../benchmarks/new_modeling/time_exposure.py) uses piecewise exponential rates for two causes. For an interval of length t hours with closure rate c and hand-off rate h, the chance of a closure during that interval, given the case is still open, is

```text
c / (c + h) × (1 − exp(−(c + h)t))
```

If both rates are zero, the chance is zero. Multiply by the chance of having reached the interval still open, then add across intervals. The remaining probability is carried forward. Rates borrow information across services and neighborhoods. Local calendar multipliers vary by service and cause. The same multiplier within a service and cause applies at every age, a simplifying assumption that may fit long waits less well.

## Matched results

Negative changes favor M4. The [paired intervals](../../reports/time_exposure/paired.csv) resample whole filing weeks, recomputing the relative denominator in each of 4,000 draws. The strongest of the six simple methods for each scheduled comparison agreed with the prespecified comparator.

| Endpoint and cohort | Requests | Strong simple | M4 | Relative change, 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Eight hours, initial support | 50,328 | 0.156169 | 0.148647 | −4.82% (−5.98% to −3.55%) |
| Eight hours, all eligible | 62,902 | 0.157013 | 0.150291 | −4.28% (−5.60% to −3.09%) |
| Primary, initial support | 45,827 | 0.115060 | 0.115906 | +0.74% (+0.02% to +1.49%) |
| Primary, all eligible | 57,721 | 0.114921 | 0.115726 | +0.70% (−0.09% to +1.54%) |

For eight hours the comparator used the finer calendar at filing. The primary comparator used service, time slot, neighborhood and recency. Support was fixed using the original rule before service restrictions. This is a development comparison with no coverage change. The product does not currently offer an eight-hour estimate.

**Eight-hour checks on initially supported requests**

- The absolute difference was −0.007522 (−0.009444 to −0.005483). Resampling two-week blocks instead gave a relative interval of −6.35% to −3.16%. M4 improved against both the simple comparator and the clock-free version in all eight windows. No safely assessable service with 200 or more observations crossed the prespecified 5% regression limit against the simple comparator.
- With the publication used for every method delayed by a day, loss was 0.148766 versus 0.156356, a 4.85% reduction (3.57% to 6.03%). Absolute M4 loss rose slightly. Holding membership fixed isolates the effect of stale inputs and does not simulate actual abstention during an outage.
- The average M4 forecast was 1.15 percentage points below the observed share, compared with 0.82 points below for the simple method. Ten-band calibration error was 1.89 points versus 2.10. Rounding to tenths gave Brier scores of 0.149598 versus 0.157152. No verbal frequency has been validated by this exercise.
- The same exposure model with all clock multipliers set to one scored 0.190838. Rotating the fitted prediction hour by twelve within each day kind scored 0.317915. These controls support the importance of alignment with the recorded daily cycle. The rotated clock is deliberately wrong and is unsuitable as the performance benchmark.

**Primary check.** The candidate lost to the strongest simple method in five of eight windows. A two-week block interval of −0.06% to +1.56% makes the direction less certain. The seven-day average forecast was 1.10 points too high. The secondary equal-weight combination scored 0.114854 on the primary metric and 0.149776 at eight hours. It was a diagnostic and could not qualify the method.

## What the comparison with M3 can support

The [aggregate comparison](../../reports/time_exposure/m3_aggregate_only.csv) uses only the previously published M3 means. On the same initially supported eight-hour cohort M4 scored 0.148647, compared with 0.160607 for the publication-aware incumbent and 0.151774 for the enhanced M3 blend. The differences are 7.45% and 2.06% lower respectively. At the primary horizons M4 was 0.82% and 1.16% worse. No M3 individual forecasts were available to this calculation. These differences have no paired intervals and cannot establish superiority over either model.

The [decision](../../reports/time_exposure/decision.csv) supports a separate, prospectively defined comparison at eight hours. The repeated use of these 16 early-horizon weeks, migration effects, reconstructed publication history and unknown linkage across filings limit inference. The federal holiday calendar is a proxy. Future work should evaluate the exact rounded answer, service-specific drift, abstention and the cost of an overly optimistic estimate on new requests. This study changes no release gate or winter protocol.

## Reproduce

The [plan](time_exposure_plan.md) was frozen at `7c612ba`, the [runner](../../benchmarks/new_modeling/time_exposure_study.py) at `328fd9f`. It used the verified nine-column M1 projection, strict publication cutoffs and elapsed UTC person-hours with Boston calendar features. The first window passed its controls before the rest of the replay proceeded. All 48 simple control scores and their rounded counterparts reproduced M3 within 0.000000001. The run took 19.626 seconds including 14.352 seconds in the exposure stage. [Provenance](../../reports/time_exposure/provenance.csv) records versions, seeds and fingerprints.

From this worktree with the pinned environment, the tests below need only invented examples and published aggregates. Reproduction requires the verified local cache. The default output is ignored and the runner refuses an existing directory.

```powershell
python -B -m pytest -q tests/test_time_exposure.py tests/test_time_exposure_study.py tests/test_time_exposure_reports.py
python -B -m benchmarks.new_modeling.time_exposure_study --development
```

[All scores](../../reports/time_exposure/scores.csv) · [Calibration by horizon](../../reports/time_exposure/calibration.csv)
