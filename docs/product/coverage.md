# When can the guide show a number?

A wait forecast needs a target, an observation time and a meaningful comparison group. An open pothole and a closed pothole share a service label. Only the first has an unresolved time to closure. A transfer may end the original record without finishing the work. A reopened case has a new episode whose start may be different.

## Four reasons a resident may see guidance

1. **The status already answers the question or the starting point is uncertain.** Closed, transferred, reopened and unclear cases go to status guidance. Missing or conflicting City records cannot establish uninterrupted waiting.
2. **The request falls outside the model.** The [browser](../../deploy/resident/lookup.js) checks the filing date, age and exact service. Numerical comparisons start at five minutes, use an intake model before one hour, then use the conditional model through 30 days. Only 30 exact services are in the [after-filing contract](../../deploy/resident/protocol.py).
3. **The remaining group is unusual or too small.** The [waiting model](../../b311/resident_lab/conditional.py) requires more than 20% estimated survival in the original queue, a modeled survivor count of at least 100 and an independently fitted eligibility mask for the wait band.
4. **A computed probability falls outside the display policy.** The weekly forecast is rounded to tenths. The allowed range starts at 1 in 10. The upper bound is 9 in 10 before a day, 6 in 10 from one through three days and 3 in 10 after three days. A number outside the range is withheld. These are conservative product choices that require evidence before revision. They do not turn a high probability into a lower one.

[Boston calls Other a category for requests without a listed match](https://www.boston.gov/departments/boston-311). It also appears under General in the [public service directory](https://311.boston.gov/open311/v2/services.json). The filing guide gives a broad comparison only for that explicit selection. It does not map a failed search to Other. After filing, generic Other is excluded by the [language eligibility rule](../../b311/resident_lab/language.py). Street Light Other is a distinct service.

## A diagnostic using generated clocks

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

**Change worth testing.** At 30 minutes, the model computed all 840 weekly probabilities. Of the 225 that rounded above the ceiling, 218 had a one-day output inside the same numerical range, 64 had a three-day output inside it, and 218 had at least one of the two. This is a check on the range only. The live guide does not switch deadlines automatically.

For a follow-up, fix the order of the proposed deadlines before scoring. Use only historical inputs available at the decision time. Evaluate the chosen deadline on later, fully observed periods, including the newly answered subset. Report service-level coverage, calibration, probability loss against the same-deadline baseline and the frequency of misleading extremes. A one-day forecast must be labeled as such. Keep the weekly target and its performance separate.

## Demonstrations and real traffic

The original ten examples exercised software safeguards. Three displayed numbers. The updated picker separates ten open-report demonstrations from seven situations where the guide should withhold an estimate. The open reports use the normal forecast route with a generated filing time. They can still be declined when the wait is changed. The alternative examples use fixed scenario labels and no real records.

A separate local check evaluated each default example across seven weekdays and 24 clock hours. The 1,680 default runs and 672 extra opt-in runs on eligible examples returned numbers. In 238 of the 672 matched pairs, enabling wording changed the displayed tenth. These examples were chosen for demonstration, so the result cannot predict how often wording helps visitors.

The [unit tests](../../tests/test_display_audit.py) verify the diagnostic with a synthetic model. Repeating the fitted run requires the protected model. The [client tests](../../tests/js/unified_guide.cjs) use the real catalog and in-memory responses to check user choices, timing boundaries, cancellation and payloads. The [historical study](after-filing-study.md) covers a different evaluation question.
