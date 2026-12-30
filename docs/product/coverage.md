# When can the guide show a number?

A wait forecast needs a target, an observation time and a meaningful comparison group. An open pothole and a closed pothole share a service label. Only the first has an unresolved time to closure. A transfer may end the original record without finishing the work. A reopened case has a new episode whose start may be different.

## Four reasons a resident may see guidance

1. **The status already answers the question or the starting point is uncertain.** Closed, transferred, reopened and unclear cases go to status guidance. Missing or conflicting City records cannot establish uninterrupted waiting.
2. **The request falls outside the model.** The [browser](../../deploy/resident/lookup.js) checks the filing date, age and exact service. A confirmed open report can qualify immediately. The intake model applies before one hour, then the conditional model works through 30 days. Only 30 exact services are in the [after-filing contract](../../deploy/resident/protocol.py).
3. **The remaining group is unusual or too small.** The [waiting model](../../b311/resident_lab/conditional.py) requires more than 20% estimated survival in the original queue, a modeled survivor count of at least 100 and an independently fitted eligibility mask for the wait band.
4. **A computed probability falls outside the display policy.** The weekly forecast is rounded to tenths. The allowed range starts at 1 in 10. The upper bound is 9 in 10 before a day, 6 in 10 from one through three days and 3 in 10 after three days. During the first hour, a weekly result above the ceiling can trigger an independently supported first-day estimate. The guide names the deadline and never reduces a number to fit the ceiling. A low result or insufficient history still leads to guidance.

[Boston calls Other a category for requests without a listed match](https://www.boston.gov/departments/boston-311). It also appears under General in the [public service directory](https://311.boston.gov/open311/v2/services.json). The filing guide gives a broad comparison only for that explicit selection. It does not map a failed search to Other. After filing, generic Other is excluded by the [language eligibility rule](../../b311/resident_lab/language.py). Street Light Other is a distinct service.

## Which waits get an answer?

The [current grid](../../benchmarks/service/reported_grid.py) runs the released, structured-only path with invented reports. It tests 30 services, seven weekdays and four filing times, or 840 questions per row. Every issue type has equal weight. The grid uses no real outcomes.

| Age when checked | Weekly answer | First-day answer | Any number | Types with any answer (of 30) |
| --- | ---: | ---: | ---: | ---: |
| Just filed, 2, 5 or 30 minutes, each | 615 | 218 | 833 of 840 | 30 |
| 1 or 4 hours, each | 784 | 0 | 784 of 840 | 28 |
| 12 hours | 616 | 0 | 616 of 840 | 22 |
| 1 day | 340 | 0 | 340 of 840 | 13 |
| 7 days | 256 | 0 | 256 of 840 | 10 |
| 30 days | 36 | 0 | 36 of 840 | 2 |

The first-hour rate of 99.2% describes an equal-weight software test of listed services. A separate [historical comparison](resident-model-review.md) included unsupported requests, used a different distribution of filing times, and found approximately 73% numerical coverage on simulated first-hour checks without wording or location. Neither figure measures real visitor traffic or accuracy. The greatest remaining limitation is the sparse comparison group after a long wait.

## Earlier weekly-only diagnostic

The [audit](../../benchmarks/service/display_audit.py) supplied the fitted model with one structured, open report for every combination of 30 services, seven weekdays and four filing times on each day. It used invented Boston times at 02:05, 08:05, 14:05 and 20:05 on April 12–18, 2027, with wording off. Each of the eleven waits has 840 inputs. The model used the existing historical state. The requests, dates and issue mix are synthetic.

| Wait | Number shown | Unusual wait | Insufficient history | Rounded too low | Above upper limit |
| --- | ---: | ---: | ---: | ---: | ---: |
| 30 minutes | 615 | 0 | 0 | 0 | 225 |
| 1 hour | 784 | 0 | 56 | 0 | 0 |
| 4 hours | 784 | 0 | 56 | 0 | 0 |
| 12 hours | 616 | 56 | 168 | 0 | 0 |
| 1 day | 340 | 420 | 56 | 24 | 0 |
| 2 days | 336 | 420 | 56 | 28 | 0 |
| 3 days | 324 | 420 | 56 | 40 | 0 |
| 4 days | 312 | 420 | 56 | 48 | 4 |
| 7 days | 256 | 448 | 84 | 52 | 0 |
| 14 days | 180 | 476 | 112 | 72 | 0 |
| 30 days | 36 | 476 | 224 | 104 | 0 |

The diagnostic counts the first reason for withholding an answer. Frequent services and rare services have equal weight here. No request was retrieved, no outcome was used, and none of these percentages measures accuracy or visitor coverage. The change at one hour includes a change of target. A user should never pretend to have waited longer to get an estimate.

**What changed.** The earlier audit found 218 weekly refusals at 30 minutes whose one-day probabilities were in display range. That observation justified a separate validation study. The [new study](resident-model-review.md) checked whether the earlier deadline itself gave useful, calibrated answers on the additional cases.

We also tested whether a large absolute number of older reports could justify an estimate despite a low surviving fraction. The [same-service diagnostic](../../benchmarks/late_support.py) used a precision check over tightly defined age bands. We could not verify the new comparisons across time with adequate support. The existing later-wait rules remain in force.

## Could we support a historical comparison?

This [offline test](../../benchmarks/wait_direction.py) asks whether a broad historical statement would be defensible when the existing weekly calculation gives no number. The masked group includes both missing support and perfectly valid calculations outside the display range. Neither refusal implies that closure is likely or unlikely.

Use earlier same-service reports still in their original queue after a comparable wait. Require a full additional week of follow-up before the historical cutoff. This adapts [landmarking with competing events](https://onlinelibrary.wiley.com/doi/10.1002/sim.5665). A transfer counts as no recorded closure of the original case. It does not establish that a case remained open.

Require at least 100 survivors throughout an hour-wide wait band, at least 11 certain closures and 11 certain nonclosures. Conservative [Wilson bounds](https://repository.upenn.edu/bitstreams/c3690c8b-efaf-485b-a984-39cfc22aae13/download) account for ambiguity at either end of that hour. Use them to screen historical frequencies. Require width at most 20 points and either an upper bound below 40% or a lower bound above 60%. The bounds rely on a binomial approximation. Past evidence alone cannot establish performance under changes in City operations.

In the development replay, test both directions separately under two conditions, structured or optional wording. Require at least 500 evaluated observations and support in all 15 weeks. The lower confidence limit for agreement must exceed 60% under both week and window resampling with a four-comparison adjustment. Omitting any one window must also preserve that margin.

Only the **higher closure** direction cleared the checks under both input conditions. On the opportunities that qualified, this direction beat a majority rule learned from earlier reports. A constant prediction of closure on that selected group would give the same classifications. The share of unanswered reports reached by the statement could not be released jointly with earlier comparisons. This does not establish individual discrimination, any Brier gain or a higher numerical answer rate. The exercise reuses the historical calendar. Any change to the live guide would require fresh evidence, comprehension checks and a separate release decision.

## Demonstrations and real traffic

The original ten examples exercised software safeguards. Three displayed numbers. The updated picker separates ten open-report demonstrations from five situations where the guide should withhold an estimate. The open reports use the normal forecast route with a generated filing time. They can still be declined when the wait is changed. The alternative examples use fixed scenario labels and no real records.

A separate fitted-model run checked each of the ten examples across seven weekdays and all 24 clock hours. All 1,680 defaults, 1,680 wording opt-ins and 840 combined wording and neighborhood examples returned numbers. In 673 of the 1,680 matched pairs, wording changed the displayed value or deadline. The missed-pickup example starts at two minutes. Its original four-hour setting could legitimately withhold an estimate with wording. These examples were chosen for demonstration and cannot estimate the improvement for visitors.

The [earlier tests](../../tests/test_display_audit.py) and [current test](../../tests/test_reported_grid.py) verify the two versions with artificial models. Repeating the fitted run requires the protected model. The [client tests](../../tests/js/unified_guide.cjs) use the real catalog and in-memory responses to check user choices, timing boundaries, cancellation and payloads. The [historical study](after-filing-study.md) covers a different evaluation question.
