# A technical walkthrough

## Start with one decision

A resident is about to file a pothole report. They want to know when to check back. If a dependable middle time is unavailable, a calibrated statement such as “About 4 in 10 requests like this are closed within a week” can be more useful than a precise-looking date. That sentence is an illustrative example. A real case belongs in the [official tracker](https://311.boston.gov/).

An already-open case poses another question. Suppose 70 of 100 invented cases closed within three days and ten were handed off. Of the 20 still open on day three, eight close over the following week. The conditional answer is 40%. Subtracting three days from the original median cannot recover it. The live examples show this distinction. A separate private computer supports one user-initiated lookup. Public case processing needs an independent release decision and trustworthy observation timestamps.

## Why not predict duration with ordinary regression?

The original study selected cases with observed closing times. This excludes people who are still waiting at the cutoff, particularly long waits. There is also no duration to observe for a case that moves to another team without the original record receiving the target outcome. The [current target](../b311/target.py) separates qualifying closure, competing exit and continued observation. A probability by a fixed deadline can be evaluated even for cases still open at that deadline.

A short interval contributes only while a case is at risk. If 80% of cases survive the first interval and a quarter of those close in the second, the second interval adds 20 percentage points. The cumulative probability cannot decrease. Summing the conditional percentages directly would overstate it.

## What makes the comparison fair?

- Fix the request population and the clock before comparing methods. At a one-week observation boundary, a filing from two days ago does not enter the primary score, even if it closed within minutes.
- Reconstruct the data available at each prediction. A 10 a.m. export that is available only at noon cannot inform an 11 a.m. decision. The filing time, time the data describe and time they were received are distinct.
- Make the simple method competitive. Recompute service counts on the same schedule as the model. Add time of day and geography where both competitors have those inputs. A pooled average alone is too weak.
- Compare paired losses. Draw opening weeks jointly for all methods and resample their request counts together. Increasing the number of bootstrap draws cannot create additional independent seasons.
- Keep the abstentions. A score can improve just by removing difficult services. Report coverage and loss on the same opportunities as well as the wider cohort.

## Why retain the current blend?

The evaluated recipe earned a restricted historical release against service-only counts. The service, calendar and area comparisons were much closer. A challenger trained directly for a missing neighborhood showed small gains with uncertainty spanning no change. Several eight-hour comparisons were promising, but the primary score deteriorated. Neither result authorizes a replacement.

A much simpler challenger could ultimately be preferable if rolling comparisons show comparable calibration and coverage at lower operating cost. The relevant test is the incremental benefit over strong controls, including the effect on the exact text shown to residents. The historical research does not establish a unique best model.

## What would make a deployment look healthy while failing?

A server can respond while serving an old fallback. A signed file can be intact but belong to yesterday. A dashboard can show a successful job before a browser has received any new answer. The [engineering guide](engineering.md) explains the independent checks. Delayed ground truth matters too. A source change should halt a publication even before a lagging accuracy report detects a problem.

The public site moves the small current-time computation into a private batch. An immediate tracker link still works when there is no usable estimate. Signed artifacts, static delivery, freshness and eventual statistical accuracy are separate acceptance tests.

## Suggested evidence to show

Start with the [live model](https://b311-demo-web-yqz5m2hfsq-uk.a.run.app/) while discussing the [architecture](product/cloud-guide.md). Run the pothole first. Show the streetlight next and explain the denominator change. Use the damaged light to explain a refusal. A static grid answers the before-filing question. A private worker runs the after-filing examples. The [study summary](product/after-filing-study.md) explains which evidence applies to each.

1. Open the [resident beta](https://yashchavan11.github.io/boston-311-state/). Show the official tracker and try an issue under **I’m about to report it**. Explain the source time or the refusal to estimate. Then use the [separate invented prototype](../README.md#explore-the-full-resident-prototype) to show why a reopened case loses its original wait estimate while the tracker remains available.
2. Walk through the [time cutoff](../b311/asof.py), [hazard estimators](../b311/models.py) and [coverage rules](../b311/release.py).
3. Run the [chronological comparison](../benchmarks/compare.py) and explain why its scores describe generated cases. Point out a method that loses as well as one that wins.
4. Show [signed release failures](../tests/test_invented_release.py) and [browser expiry tests](../tests/js/beta.test.js). Explain how the system refuses to answer.
5. Run the [monitoring exercise](monitoring.md). Explain how a change in service mix can hide an accuracy problem and why newly filed requests have to wait before they count toward accuracy.
6. End with the [study limitations](research.md) and how a separate prospective comparison could affect the next research decision.
