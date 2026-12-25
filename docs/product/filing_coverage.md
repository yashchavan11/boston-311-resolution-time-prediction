# When does a filing answer include a number?

With a fresh, working bundle and the current display rules, **leaving the neighborhood blank cannot by itself cost a resident a numerical answer**. A neighborhood or a different five-minute prediction step can change the duration, the frequency, the deadline, or even which kind of answer appears. This distinction matters when comparing the interface with a benchmark that scores model probabilities.

## Three distinct decisions

| Decision | What determines it | Where it is computed |
| --- | --- | --- |
| Initial model support | Enough earlier openings of the same service at the publication cutoff | [service_options](../../b311/release.py) before applying policy |
| Release permission | Initial support, permission to forecast, the service holds and the permitted horizons | [apply_policy](../../b311/release.py) and the [release checks](../../b311/serving/predictor.py) |
| A numerical answer | A permitted, usable estimate and an issue type on one of the two reviewed display lists | [Resident projection](../../b311/serving/filing.py) and [answer rules](../../b311/serving/display.py) |

For each horizon of *h* days, count openings in a 56-day window ending *h* days before the cutoff. Include the start and exclude the end, on the Boston wall clock. The current rule requires at least 100 openings in each of the one-, three- and seven-day windows and at least 30 in the 30-day window. The latter establishes history. It does not validate the pending 30-day prediction.

A held service can satisfy this rule while its release status is limited. An unlisted service can pass both the history and release checks while the public catalog still shows it as unsupported. Both belong in the initially supported denominator. The [invented rehearsal](../../benchmarks/service/check_filing_measurement.py) now derives this denominator from the bundle state before restrictions. It checks that the signed example actually exercises both paths.

## Why coverage stays the same under these conditions

Every released, supported service in this check has valid, checked probabilities at one, three and seven days. Five services may show a rounded median. When the median is missing or depends on a pending horizon, the display falls back to a frequency. Seventeen other services use a frequency directly.

The frequency rule chooses the first checked deadline at which the unrounded probability reaches 65%. If none reaches it, the checked weekly probability supplies the answer. This rule always selects a number when the above conditions hold. For example, a one-day probability just below 65% and a three-day probability of 80% select three days. Moving the first probability up to 65% selects one day. Both answers are numerical.

The historical schedule assumes an 08:30 cutoff available from noon in Boston. Flooring a filing time to the start of a five-minute step preserves which side of noon it falls on. The live service instead uses the bundle it has loaded. The example checks the default and every selectable area on both sides of a five-minute boundary using the same bundle. It also checks the shared projection against the ordinary API, with the experimental routes disabled.

The conclusion requires the same service, source availability, support, restrictions, checked horizons and display lists. This check uses a source between zero and 48 elapsed hours old. It excludes invalid requests, unavailable services, future or expired data, changes of publication and failed responses. If the weekly point itself is pending and the earlier points fall below 65%, the fallback can fail. The tests include that counterexample.

## What the rehearsal can establish

The numerator counts answers containing either a duration or a frequency. The denominators are all seven-day-mature invented opportunities and the initially supported subset of those opportunities. A confirmed absence of a number remains in the denominator. An unknown decision widens the possible range. The example also includes deliberately unobserved opportunities with assigned initial support. Only the coarse [measurement](../../b311/ops/filing_measurement.py) leaves the rehearsal.

The support windows above use opening dates. Follow-up for scoring uses elapsed time. Early exits confer no extra maturity. The rehearsal leaves a duration check unresolved when three times the rounded duration exceeds its seven-day observation budget.

This is a check of decision logic using invented histories. It provides no estimate of actual visitor coverage, reliability, delivery, deployment or outcomes. Transferring a historical no-number band requires matching the full policy and opportunity population, including the handling of unlisted and unavailable services. The split between durations and frequencies, the accuracy of the displayed words and the benefit of choosing an area each need separate evidence.

## Reproduce locally

From the integration checkout, use the project's pinned Python environment. The rehearsal uses a temporary signed example, an in-process test client and a fixed clock. It accepts no input files or command-line options.

```powershell
python -I -B benchmarks/service/check_filing_measurement.py
python -I -B -m pytest --noconftest -p no:cacheprovider -q tests/test_filing_coverage.py tests/test_filing_measurement.py tests/test_displayed_rehearsal.py
```

The [coverage tests](../../tests/test_filing_coverage.py) compare the opening-only support rule with bundle construction at both daylight-saving transitions. They exercise the 5/17 membership, missing medians, pending horizons, and monotone curves on either side of the median and frequency thresholds.
