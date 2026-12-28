# Already-open requests · display contract 0.4.2

This guide describes the [local resident prototype](../../README.md#explore-the-full-resident-prototype). All examples are invented. The [current site](https://boston311waits.web.app/#reported) uses a [different after-filing policy](cloud-guide.md). Boston’s [official tracker](https://311.boston.gov/) remains the source of record.

## 1. The question

What is the chance that an original request will be recorded closed within the next seven days, given that it was still open when its status was last known? A report first filed today and a report already open for a week represent different populations.

## 2. The clock

Age runs from filing to the last reliable open-status observation. Treat a manual open declaration as current. For a snapshot, use its observation cutoff. A reopened report cannot be treated as a continuous wait.

## 3. The comparison group

The [counting method](../../b311/open_method.py) estimates closure and hand-off curves by issue type and filing weekday. It gives recent weeks more weight and pulls sparse estimates toward broader histories.

For age *a*, cumulative closure probability *F* and probability *S* of still being open, the weekly conditional estimate before calibration is

$$
\frac{F(a+7)-F(a)}{S(a)}.
$$

For an invented example, suppose 60% of requests have closed, 15% have left the original queue for another reason and 25% remain open. If another 10% of the original filings close during the following week, the conditional rate among those still waiting is 10/25, or 40%. A zero denominator cannot support an estimate.

## 4. Display rules

Resolve closed records, stale observations, unsupported services and reopened cases before giving a new number. For a just-filed request under one hour old, use the filing path. The [screen selector](../../b311/open_screens.py) applies age, rarity and history checks. The weekly estimate is withheld for waits beyond 30 days, unusually long waits, fewer than 100 comparable earlier waits or less than six weeks of adequate service history. The service restriction on Illegal Graffiti still applies.

## 5. Wording and validation

The prototype can explain how unusual a wait is without showing a weekly estimate. When it shows a number, it uses the versioned wording limits. These can conceal errors, so a review must compare both the probability and the actual phrase with mature outcomes. The [contract tests](../../tests/test_open_request_contract.py) check the display order, version and exact evaluated modules. The [response adapter](../../b311/serving/open_contract.py) adds follow-up guidance.

Past development checks alone do not establish accuracy on future reports. The experimental route has no access to an actual ticket service.
