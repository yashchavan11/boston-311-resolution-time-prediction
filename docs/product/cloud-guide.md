# From a report to a wait estimate

[Check a report](https://boston311waits.web.app/#reported) · [Before I file](https://boston311waits.web.app/#planning) · [Official Boston tracker](https://311.boston.gov/)

The December 29, 2026 beta uses one web address. Filing answers come from a verified batch. An open report needs a status check, its filing clock and a comparison appropriate to its age. An on-demand model can start from zero without delaying the separate filing table.

```mermaid
flowchart TD
  Host[Firebase Hosting] -->|Page and illustrations| Browser[Resident browser]
  Browser -->|One reference on request| City[Boston Open311]
  City -->|Public record| Browser
  Browser -->|Same request for all filing choices| Reader[Public Cloud Run reader]
  Reader -->|Verify and briefly cache| Grid[Expiring filing decisions]
  Browser -->|Confirmed features or a fixed example| Reader
  Reader -->|Authenticated invocation| Model[Private Cloud Run worker]
  Model --> Early[First hour · structured features, optional words and neighborhood]
  Model --> Later[Longer wait · conditional curve and optional words]
  Model --> Refusal[No supported number]
  Model -->|Checked reply| Reader
  Reader -->|One answer or a next step| Browser
```

## What happens to a pothole?

1. **Check the report.** On an explicit lookup, the [browser](../../deploy/resident/lookup.js) requests the single reference from Boston. It matches the returned reference and checks timestamps, visibility and status. It discards the raw record after extracting the information it needs. Boston receives the reference and the network address. A reference never belongs in the guide’s own URL.
2. **Confirm the match.** Before a forecast, the page shows the service and filing time. The visitor must confirm that the report stayed open without transfer or reopening. The [manual form](../../deploy/resident/web/index.html) offers a path without contacting Boston. Its status is self-reported.
3. **Choose the inputs.** Service and time are the default. For an eligible open request up to 30 days old, a visitor can opt in to sending terms from a 660-word vocabulary. The sequence is meaningful and can reveal information. For a recent request the visitor can also select one of 25 neighborhoods, independently of the wording choice. A blank remains blank. The case number, address, coordinates, notes, raw description, images and the presence of an attachment stay out of the forecast request.
4. **Run the model.** The [reader](../../deploy/resident/app.py) checks the origin, body, version, service, filing slot, age and consent. It starts a new request to one [authenticated service](https://docs.cloud.google.com/run/docs/authenticating/service-to-service). The [worker](../../deploy/resident/worker.py) independently checks the [feature contract](../../deploy/resident/protocol.py), signed parameters and support. It can answer, abstain or report an unavailable estimate.
5. **Expire the answer.** The [client](../../deploy/resident/web/app.js) checks the response shape and method. It rejects a superseded result and checks elapsed time before and after inference. An answer lasts at most 90 seconds from the observation and expires sooner if an age limit changes. Retrieval time does not establish when a caseworker last updated the case.

### When does the comparison end?

| State | What the guide estimates |
| --- | --- |
| Open, before one hour | Closure by seven days **from filing**, or a separately supported answer by the end of the first 24 hours if a week is too broad |
| Still open at exactly one hour | The comparison changes to the following week, based on the time already spent waiting |
| Over one hour through 30 days | Closure in the week **after the check**, given a similar uninterrupted wait |
| Closed, transferred, reopened, unclear or unsupported | Status guidance or a next step without a forecast |

The predicted event is a qualifying recorded closure. It cannot establish that a crew arrived or completed a repair. The after-filing model uses a fixed historical workload through November 22, 2026. It cannot see today's work queue. The prediction service accepts only eligible filings from December 23, 2026 onward. The completed holdout remains excluded. The separate winter study never consumes traffic or outcomes from the site.

### Try it without a reference

Choose **Try an example**, select a wait and run the model. Each of the ten open reports uses the same feature endpoint as a confirmed request. Use the two-minute example with a neighborhood and selected words. Switch to a four-hour wait and opt in again. The area selector disappears when that feature is unavailable. Both estimates may round to the same number.

Choose **Change** and **Why no estimate?** to see five distinct [fictional scenarios](../../b311/resident_lab/examples.py) with a next step. The original ten fixed fingerprints remain a compatibility test. The [offline walkthrough](../../benchmarks/service/invented_guide.py) uses the current form controls with generated records and fixed replies. A visitor can change inputs without sending a request to Boston. Use [the public examples](https://boston311waits.web.app/#reported) for the fitted model.

## Release and isolation

The seven browser files are assembled [from a fixed inventory](../../deploy/resident/assemble.py). Every visitor downloads the same illustrations. Changing issues does not request an issue-specific image. Firebase Hosting routes three paths to the reader. Opening **Before I file** requests the complete decision table from the [filing relay](../../deploy/reader/filing.py). The script cancels pending reads and stops polling when that section is left or the page is hidden. A visitor who stays on the report screen can read the guide without starting either Cloud Run service. The two POST routes handle a fixed example label or a tightly bounded feature array. Nothing in those routes can request a Boston record on a visitor's behalf.

| Control | Public reader | Private worker |
| --- | --- | --- |
| Resources | 1 vCPU, 512 MiB, concurrency 8 | 2 vCPUs, 4 GiB, concurrency 1 |
| Scaling | Request billing, minimum zero and configured maximum one | Request billing, minimum zero and configured maximum one |
| Access | Public site, filing decisions, guarded requests and examples | Authenticated invocation |
| Service identity | Keyless, invocation on one worker | Keyless, read access to one model secret |
| Artifacts | Verified frontend, feature contract and response checks | Signed release purpose, encrypted parameters, frozen encoder and pinned secret version |
| Failure behavior | Bounded queue, time limits and no automatic request retries | Refuse concurrent computation and fail readiness on model errors |

The [container builder](../../deploy/resident/package.py) checks the inherited layers and enumerates each image's contents. The reader has no model, model key or City-record client. The private worker verifies the earlier release and an independently authorized [encrypted set of coefficients](../../deploy/resident/protected_heads.py). The new contract binds the encoder revision and file digests, category order, word list, service decisions, supported clocks and one-day permissions. Older tabs can continue using their original contract until reload. The reader rejects disabled features before dispatch. Both old revisions and the earlier hosting version remain available for rollback.

Cloud Run's [instance settings](https://docs.cloud.google.com/run/docs/configuring/max-instances) limit scaling. A local admission counter resets with a process. It cannot enforce a global request or monetary limit. The project uses a service-specific gross spend cap for Cloud Run and separate project alerts. Other services and delayed enforcement can add cost.

## What was verified

- Release checks cover the seven expected files, 23 filing choices and ten fixed worker cases. Generated inputs exercised the structured, language, missing-wording and remaining-wait branches. Invalid payloads and anonymous calls to the private worker were rejected.
- One command-line check against Boston’s Open311 endpoint verified the identifier, service, filing time, status handling and cross-origin response headers for a historical report. It retained only the pass result. Browser tests of the eligible lookup flow and live forecast tests used generated inputs. A current resident ticket was never submitted as an end-to-end test.
- An earlier BERT rehearsal compared 424 generated inputs. The [new review](resident-model-review.md) separates historical evidence from software tests. The new local model refit matched its independently reproduced coefficients exactly. The final Linux rehearsal passed 74 checks including both serving contracts. The separate [example grid](coverage.md) exercised 4,200 default and optional-input combinations.

### Rollout findings

The first new worker template had an unused secret reference in addition to the intended mount. The check rejected it and the previous worker kept the traffic. We staged a new revision of the same image with only the required mount. A subsequent test submitted an invented request to a temporary hostname excluded by the browser origin policy. The request was rejected. Both earlier revisions were restored and verified. The final release kept that restriction intact, tested the normal reader hostname and checked the public site after propagation.

The final acceptance covered code hashes, old and new response contracts, the earlier filing deadline, optional area and words, extended waits, no anonymous model access and no traffic tags. A browser smoke test used an invented two-minute pothole with words and a selected neighborhood, then a four-hour wait with words. The model marked the changed forecast origin correctly. Monitoring showed no server errors in the first observation. That short check provides no uptime or ongoing accuracy guarantee.

## Earlier example-only deployment measurements

All ten outputs matched the original Windows decisions. The public acceptance check also compared the fourteen web files byte-for-byte and verified seven rejection paths. The model endpoint rejected an unauthenticated caller before and after public release. Browser checks exercised a real model call, an unclear status, scenario selection, small screens and the original filing page.

| Measurement | Original worker and illustrated reader |
| --- | ---: |
| First BERT answer through the reader following a recorded zero-instance interval | 30.513 s |
| Median of the following 11 mixed checks from the operator's computer | 153 ms |
| Slowest of those 11 checks | 376 ms |
| Mean platform container startup across two private worker starts | 30.085 s |
| Public landing page on a warm reader during acceptance | 64 ms |

The first check missed the proposed 15-second target. The original page explained the delay and let a visitor use the tracker immediately. A [separate CPU study](cpu-parity.md) tested whether changing the inference implementation can improve initialization while retaining the model. The original numbers above stay labeled by release. They do not estimate general visitor experience, model accuracy or uptime.

## Monitoring and recovery

[Cloud Monitoring](https://docs.cloud.google.com/run/docs/monitoring) tracks response classes, instance count, utilization, latency, startup and billable time. Example requests can emit a fixed event name and elapsed milliseconds. The application suppresses these inference events for real-feature requests. HTTP request records for these two services have scoped exclusions in the default project sink. The hosting platform still processes connection and administrative information. There is no claim of anonymous infrastructure or independent uptime paging.

- **Page works, inference fails.** Check model readiness, startup time, revision digest, mounted version and invoker scope. Keep the refusal and official tracker. A successful static asset request proves nothing about inference.
- **A new worker changes an answer.** Keep or restore the earlier verified revision and its parameter contract. Check all examples and denial cases again. A new fingerprint requires explicit review of the underlying decision.
- **Public access is broader than intended.** Withdraw public invocation on the reader and verify the private model separately. Preserve audit events. The static shell still loads. Both dynamic features depend on the reader. Keep the official City links available.
- **Latency or cost rises.** Separate time spent starting the container from request time in a running instance. Check billing and [spend-cap state](https://docs.cloud.google.com/billing/docs/how-to/budgets-spend-caps) before changing capacity.
- **Prediction quality is uncertain.** Use paired forecasts and mature labels from a separately permitted evaluation. A healthy server cannot establish calibration. The guide collects no outcome labels and does not retrain itself.

[Original worker contract](private_trial.md) · [Reader–worker contract tests](../../tests/test_live_forecast.py) · [Filing relay tests](../../tests/test_filing_delivery.py) · [Client tests](../../tests/js/live_lookup.test.js) · [Privacy boundaries](../data-and-privacy.md)
