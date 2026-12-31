# Boston 311 Wait Times

[**Try an example**](https://boston311waits.web.app/#reported) · [Before I file](https://boston311waits.web.app/#planning) · [Model card](docs/model-card.md) · [Architecture](docs/product/cloud-guide.md) · [Reproduce the work](docs/reproducing.md)

**How much longer might a Boston 311 report stay open?** This independent guide estimates when the City may mark a case closed. A recorded closure can still leave a repair unfinished. The guide explains when the available history cannot support a number and links to [Boston’s official tracker](https://311.boston.gov/).

![Boston Harbor at sunset with the question “How long might my request stay open?”](docs/assets/harbor.svg)

## Try it in a minute

1. Open [I already reported it](https://boston311waits.web.app/#reported) and choose **Try an example**. No case number is needed.
2. Choose a pothole open for two minutes. Optionally select a neighborhood and include the invented description. The model estimates closure by a deadline measured from filing.
3. Choose **Adjust this example**, change the wait to four hours, opt in to the words again and rerun. The model now compares reports still open after a similar wait and forecasts the following week.

[Before I file](https://boston311waits.web.app/#planning) covers 23 issue types. Choose a specific issue when possible. **Other** is a broad City category. The after-filing service supports 30 exact labels, and its ten open-report examples run the fitted model. A long wait, unsupported service or uncertain timeline can still lead to guidance without a number.

For a real lookup, the browser sends the reference directly to Boston. Confirm the report before asking for a forecast. The service receives the issue and timing, plus optional filtered words through day 30 and a neighborhood only when selected in the first hour. The application does not store report inputs, predictions or outcomes. Those features and connection metadata can still be identifying. [Data flow and limitations](docs/data-and-privacy.md)

## How well does it work?

The target is a qualifying administrative closure. A competing exit, such as transfer out of the original queue, is a separate event. A report still open at a fully observed deadline is a negative example at that deadline. The model can also learn from partial follow-up in earlier intervals.

**Brier loss** is the mean squared error of a probability. Lower is better. The filing and intake comparisons average one-, three- and seven-day losses. The later comparison uses the next seven days.

| Question and evaluation | Reference | Reference → model | Loss reduction |
| --- | --- | ---: | ---: |
| At filing, historical evaluation of 11,905 initially supported cases | Daily service counts | 0.114464 → **0.110474** | **3.49%** |
| At filing, all 13,411 cases with full follow-up | Daily service counts | 0.123340 → **0.118193** | **4.17%** |
| Still open at five minutes, chronological development replay | Best simple service and time-of-day model | 0.115652 → **0.112700** | **2.55%** |
| Same intake cases, optional inputs available | Earlier structured forecast | 0.114536 → **0.112700** | **1.60%** |
| Same intake cases, optional inputs available | Earlier filtered BERT route | 0.113215 → **0.112700** | **0.46%** |
| Already waiting, simulated check ages in development | Original conditional curve | 0.140669 → **0.139436** | **0.88%** |

The intake alternative includes MiniLM and the optional neighborhood category where available. It beat each listed reference in all eight chronological windows. Against the structured model, the exploratory 95% interval for loss reduction was 1.09% to 2.18% when resampling windows. The 5% research target remains unmet. Earlier descriptions could have changed since filing, and actual visitor uptake is unknown. These are separate comparisons on different populations. The gains cannot be added together.

**Answering more questions.** When a week is too broad, the guide can show a supported 24-hour estimate from filing. On checks simulated between five and 59 minutes, the structured path increased its answer rate from about **50% to 73%**. That measures reach. On the new answers, comparing the same case and deadline with a service-history rate matched to the elapsed wait reduced Brier loss by **3.21%**. The displayed probability averaged 0.61 percentage points below the observed closure rate. Coverage drops with longer waits.

[Historical filing evaluation](docs/research.md) · [Current model and intervals](docs/product/resident-model-review.md) · [Earlier language study](docs/product/after-filing-study.md) · [Who gets an answer?](docs/product/coverage.md)

## From filing to an answer

An early model learned only from closed cases. That excluded many of the people still waiting. The current pipeline treats each interval as a choice between closure, a competing exit and continued waiting. It rebuilds workload and history as they were known at each prediction cutoff.

| | Before filing | After filing |
| --- | --- | --- |
| Estimate | Typical duration or frequency from filing | First day or week from filing, then a conditional week from the check |
| Model | LightGBM interval hazards blended with partially pooled counts | Structured priors plus optional frozen MiniLM and regularized service-specific corrections |
| Delivery | Private batch publishes expiring rounded decisions. The choice stays in the browser | A public reader validates structured inputs and calls a private Cloud Run worker |
| Safeguards | Verify source, cutoff, publication freshness and service support | Verify status, feature version, deadline and evidence, then withhold uncertain answers |
| Verification | Signed artifact, controlled publication and independent readback | Pinned images, encrypted coefficients, CPU parity, release smoke tests and aggregate monitoring |

Firebase Hosting serves the page. Both Cloud Run services can scale to zero. The filing path can answer while the language model is idle. The system keeps the old browser contract compatible during a rollout. Photos, staff notes, case numbers and addresses do not enter prediction. Real visits never feed training or scoring.

In a [private Cloud Run Jobs comparison](docs/product/filing-batch.md), the filing model reproduced every displayed and withheld decision across all 23 issue types and every five-minute slot in one live publication. GitHub Actions still runs the daily refresh. This check measured consistency across systems. The scores above measure predictive performance.

[Technical walkthrough](docs/technical-walkthrough.md) · [Serving and rollback](docs/product/cloud-guide.md) · [Filing pipeline](docs/engineering.md) · [Monitoring](docs/monitoring.md) · [FastAPI example](docs/api.md)

## Run the demo

Use the [development environment](docs/reproducing.md#environment) and start the offline walkthrough from the project root.

```sh
python -I -B benchmarks/service/invented_guide.py --port 8771
```

Open [the local guide](http://127.0.0.1:8771/). Select **Recent pothole** and check the filing details. Try **Reopened sidewalk report** to see why a number disappears. This earlier interface uses generated records and fixed illustrative answers. It requires no cloud account, City connection or model weights. Use the [hosted guide](https://boston311waits.web.app/) for actual model inference.

### Explore the full resident prototype

The [earlier local prototype](docs/product/open_request_contract.md) and [filing-only walkthrough](docs/reproducing.md#choose-the-right-demonstration) illustrate intermediate designs. Their assumptions and data sources are documented separately.

### Reproduce a comparison

Use the development environment and Node.js 22 or later. The commands below use generated populations and require no City credentials.

```sh
python -I -B scripts/check_project.py
node --test tests/js/*.test.js
python -B -m pytest -q -p no:cacheprovider tests
python -I -B benchmarks/compare.py --verify
python -I -B benchmarks/monitor.py --verify
python -I -B benchmarks/after_filing.py
python -I -B benchmarks/mini_training.py
python -I -B benchmarks/landmark_replay.py
python -I -B benchmarks/episode_clocks.py
python -I -B benchmarks/visual_increment.py --verify
python -I -B benchmarks/visual_alarm.py
```

The first two benchmarks compare five methods and show how a change in service mix can hide worsening forecasts. The later experiments test language, waiting times, episode changes and visual inputs. One deliberately reports a failed research criterion even when all software checks pass. Reproducing the historical evidence would require restricted material.

## Explore the code

| Question | Start here |
| --- | --- |
| What counts as closure? | [Event definitions](b311/target.py) · [Observation cutoffs](b311/asof.py) · [Features](b311/features.py) |
| How does the model learn from still-open cases? | [Training](b311/training.py) · [Estimators](b311/models.py) · [Filing recipe](b311/recipes.py) |
| How does the guide use text? | [MiniLM](b311/resident_lab/mini.py) · [Forecast heads](b311/resident_lab/mini_forecast.py) · [Time-ordered ensemble](b311/resident_lab/ensemble.py) |
| Why might a resident get no number? | [Filing rules](b311/serving/filing.py) · [Deadline selector](b311/resident_lab/deadlines.py) · [Lookup logic tests](tests/js/live_lookup.test.js) |
| How is the service isolated? | [Reader](deploy/resident/app.py) · [Inference worker](deploy/resident/worker.py) · [Container assembly](deploy/resident/package.py) |
| How do daily counts change without retraining the trees? | [Initial batch](benchmarks/service/filing_trial.py) · [Next-day refresh](benchmarks/service/filing_recount.py) · [Browser checks](tests/js/filing_trial.cjs) |
| How do we catch regressions? | [Delayed performance monitoring](docs/monitoring.md) · [Reader–worker contract tests](tests/test_live_forecast.py) · [CI](.github/workflows/ci.yml) |
| How can I check the distributed files? | [Source verification](docs/source-verification.md) · [Documentation map](docs/README.md) |

## Data and research status

The guide is public. The current source tree uses generated examples and excludes real case exports, individual forecasts, fitted weights, secrets and private operational state. [Data sources and historical records](docs/data-and-privacy.md#data-licensing-and-repository-history)

A separate winter study preserves its original revision and nine prespecified comparisons. Its earliest evaluation date is **March 2, 2027**. It cannot validate the later language ensemble.

Independent project by Yash Chavan. For official assistance, use [Boston 311](https://www.boston.gov/departments/boston-311).
