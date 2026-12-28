# From a click to a guarded estimate

[Run an example](https://b311-demo-web-yqz5m2hfsq-uk.a.run.app/) · [Check a filing estimate](https://yashchavan11.github.io/boston-311-state/#planning) · [Track a real report with Boston](https://311.boston.gov/)

The illustrated guide demonstrates a real fitted model on invented inputs. Opening the page loads the interface and illustration. Choosing **Run this example** or selecting a new scenario starts a check. The official tracker remains usable while the model starts or when an answer is unavailable.

```mermaid
flowchart LR
  A[Visitor] -->|Opens guide| B[Public reader]
  A -->|Chooses invented example| B
  B -->|One fixed label and service identity| C[Private inference worker]
  C --> D{Supported question?}
  D -->|Early| E[Structured features plus BERT]
  D -->|Longer wait| F[Conditional closure curve]
  D -->|No| G[Reason and next step]
  E --> H[Validate response]
  F --> H
  G --> H
  H --> B
  A -->|Before filing| I[Separate static estimator]
  A -->|Own case| J[Boston 311 tracker]
```

### What happens to a pothole?

The request body for this example is exactly `{"example":"road"}`. The public [reader](../../deploy/reader/gateway.py) checks the path, origin, length and payload. It constructs a new request for the private worker using a [service identity](https://docs.cloud.google.com/run/docs/authenticating/service-to-service). The worker receives only the authorized scenario label in a newly constructed payload. Browser credentials and visitor headers are discarded.

The [worker](../../b311/resident_lab/trial.py) constructs the [fictional observation](../../b311/resident_lab/examples.py) locally at a fixed historical time. It verifies the question, applies the relevant forecast and checks the allowed form of the answer. The pothole example uses the wording of a fictional report. The answer **About 5 in 10** describes first-week closure for comparable requests that were still open at minute five. A streetlight still open after 12 hours has a different start time and receives a conditional estimate. Other examples show how the guide handles interrupted or uncertain status.

For these ten deterministic cases the reader has response fingerprints. It obtains an actual response, drops internal fields and verifies the result before display. A fingerprint cannot produce the answer. An unavailable or changed model yields a refusal. The reader discards late replies from earlier selections and never substitutes an old forecast.

### Why two services?

The reader can serve the page without loading BERT. The separate model worker requires authenticated invocation. An anonymous visitor can run the ten named checks and cannot submit arbitrary descriptions or model vectors through the reader. The reader has no access to the decryption secret or the private container registry.

| Control | Public reader | Private worker |
| --- | --- | --- |
| Initial resources | 1 vCPU, 512 MiB, concurrency 8 | 2 vCPUs, 4 GiB, concurrency 1 |
| Scaling | Request billing, minimum zero and configured maximum one | Request billing, minimum zero and configured maximum one |
| Access | Public page and fixed example route | Authenticated service invocation and a separate operator path |
| Operating identity | Keyless, invocation on one service | Keyless, read access to one model secret |
| Sensitive material | No model parameters or secret | Encrypted parameter file, pinned verification material and a mounted numeric secret version |
| Operational failure | Bounded queue, time limit, no automatic retries, tracker available | Reject concurrent computation and fail readiness on a model error |

Cloud Run's [instance settings](https://docs.cloud.google.com/run/docs/configuring/max-instances) and per-process limits reduce exposure. A process counter resets when an instance is replaced. It cannot enforce an account-wide request or monetary limit. A service-specific gross spend cap and separate project budget alerts provide additional safeguards. Storage and delayed enforcement remain possible costs.

## First deployment measurements

All ten outputs matched the original Windows decisions. The public acceptance check also compared the fourteen web files byte-for-byte and verified seven rejection paths. The model endpoint rejected an unauthenticated caller before and after public release. Browser checks exercised a real model call, an unclear status, scenario selection, small screens and the independent filing page.

| Measurement | Original worker and illustrated reader |
| --- | ---: |
| First BERT answer through the reader following a recorded zero-instance interval | 30.513 s |
| Median of the following 11 mixed checks from the operator's computer | 153 ms |
| Slowest of those 11 checks | 376 ms |
| Mean platform container startup across two private worker starts | 30.085 s |
| Public landing page on a warm reader during acceptance | 64 ms |

The first check missed the proposed 15-second target. The page explains the delay and lets a visitor use the tracker immediately. A [separate CPU study](cpu-parity.md) tested whether changing the inference implementation can improve initialization while retaining the model. The original numbers above stay labeled by release. They do not estimate general visitor experience, model accuracy or uptime.

## Monitoring and recovery

[Cloud Monitoring](https://docs.cloud.google.com/run/docs/monitoring) tracks response classes, instance count, utilization, latency, startup and billable time. Application events carry a fixed event name and elapsed milliseconds. HTTP request records for these two services have scoped exclusions in the default project sink. The hosting platform still processes connection and administrative information. There is no claim of anonymous infrastructure or independent uptime paging.

- **Page works, inference fails.** Check model readiness, startup time, revision digest, mounted version and invoker scope. Keep the refusal and official tracker. A successful static asset request proves nothing about inference.
- **A new worker changes an answer.** Keep or restore the earlier verified revision and its parameter contract. Check all examples and denial cases again. A new fingerprint requires explicit review of the underlying decision.
- **Public access is broader than intended.** Withdraw public invocation on the reader and verify the private model separately. Preserve audit events. The static filing estimator can continue serving independently.
- **Latency or cost rises.** Separate time spent starting the container from request time in a running instance. Check billing and [spend-cap state](https://docs.cloud.google.com/billing/docs/how-to/budgets-spend-caps) before changing capacity.
- **Prediction quality is uncertain.** Use paired forecasts and mature labels from a separately permitted evaluation. A healthy server cannot establish calibration. The demo collects no outcome labels and does not retrain itself.

[Private worker contract](private_trial.md) · [Reader tests](../../tests/test_demo_gateway.py) · [Runtime tests](../../tests/test_guide_trial.py) · [Client tests](../../tests/js/guide_trial.test.js) · [Privacy boundaries](../data-and-privacy.md)
