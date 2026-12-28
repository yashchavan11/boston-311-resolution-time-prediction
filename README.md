# Boston 311 Wait Times

[**Try the live model**](https://b311-demo-web-yqz5m2hfsq-uk.a.run.app/) · [**Check a filing estimate**](https://yashchavan11.github.io/boston-311-state/#planning) · [Model card](docs/model-card.md) · [Technical walkthrough](docs/technical-walkthrough.md)

**How long might a request stay open?** This independent guide estimates when Boston may record a 311 case as closed. It gives a resident one answer and a next step, including when the evidence is too weak to give a number. A recorded closure can happen before the repair is complete.

![Boston Harbor at sunset with the question “How long might my request stay open?”](docs/assets/harbor.svg)

## Try three examples

Open the [illustrated guide](https://b311-demo-web-yqz5m2hfsq-uk.a.run.app/) and choose **Run this example**. The first check can take about 30 seconds after inactivity. Select **Change** to switch directly between ten invented reports.

| Try | What the guide does | Why |
| --- | --- | --- |
| **Pothole** · filed 30 minutes ago | Combines the example’s wording with issue type, filing time and historical workload | Estimates first-week closure for requests still open at five minutes |
| **Streetlight out** · open for 12 hours | Conditions on the request having stayed open this long | Answers a different question about the next seven days |
| **Damaged light** · unclear status | Withholds the estimate and offers a next step | An uncertain starting state makes a deadline misleading |

For **a new filing**, the [resident estimator](https://yashchavan11.github.io/boston-311-state/#planning) uses the issue and current Boston time. For **a real case**, use [Boston's own tracker](https://311.boston.gov/). Neither public tool asks for a ticket number, narrative, photo or street address.

## How well does it work?

The studies use mean Brier loss, the average squared error of probabilities at one, three and seven days. Lower is better. A model that gives an event an 80% chance incurs a loss of 0.04 if it happens and 0.64 otherwise.

| Question | Evidence | Comparison | Mean Brier loss | Relative reduction |
| --- | --- | --- | --- | ---: |
| At filing | One historical evaluation, 11,905 initially supported filings | Daily counts by service → filing model | 0.114464 → **0.110474** | **3.49%** |
| At filing | All 13,411 filings with seven-day follow-up | Daily counts by service → filing model | 0.123340 → **0.118193** | **4.17%** |
| Still open at five minutes | Eight chronological development windows, about 57,100 eligible filings | Existing intake model → language ensemble | 0.1145363 → **0.1127702** | **1.54%** |
| Same five-minute comparison | Same windows, same cases | Best simple service and time-of-day baseline → language ensemble | 0.1156517 → **0.1127702** | **2.49%** |

These percentages have different denominators. The intake boost cannot be added to the filing result. The comparisons do not measure performance for live visitors.

- **A stronger baseline changed the conclusion.** In a filing development comparison, counting by time and neighborhood as well as service narrowed the lead to 0.12%, with uncertainty spanning zero. A later service check led to withholding Illegal Graffiti. The historical table predates that rule.
- **Language helped modestly.** The intake ensemble missed its 5% target. Its advantage over the existing intake model ranged from 0.66% to 2.69% in an adjusted interval resampling whole evaluation windows. Historical wording may have been edited after filing. A separate, age-aware challenger had an interval spanning zero, so the guide retained the existing waiting model.
- **Photos did not earn a forecasting role.** The live model uses no photo or photo-presence feature. A [generated picture experiment](docs/product/visual-increment.md) shows why an apparently useful signal can fail when outcomes disappear or the relationship changes.

[Historical study and stronger baselines](docs/research.md) · [Reported-request study and uncertainty](docs/product/after-filing-study.md) · [Data and privacy](docs/data-and-privacy.md)

## From filing to an answer

My first duration model trained on closed requests. That excluded many of the people still waiting. I rebuilt the target around three possible transitions in each time interval. A report can close, leave the original queue through a competing event or remain open. A request still open at the observation cutoff contributes the time we can verify.

1. **Reconstruct available information.** Align the City's two reporting systems and Boston's local clock. Build workload and closure history from information available before the prediction cutoff.
2. **Forecast competing outcomes.** Blend LightGBM interval probabilities with partially pooled counts. For eligible early reports, combine this reference with time-of-day estimates and regularized corrections using frozen BERT embeddings. Fit ensemble weights only on earlier forecasts whose labels have matured.
3. **Decide whether to answer.** The filing policy allows five issue types to qualify for typical durations, seventeen for frequencies and one for neither. Sparse support, stale inputs and unreliable comparisons can suppress more answers.

## Two live products

| | Filing estimator | Illustrated model demo |
| --- | --- | --- |
| Delivery | GitHub Actions prepares a small, expiring decision grid for GitHub Pages | Google Cloud Run serves an illustrated reader and a private, authenticated inference worker |
| Inputs | Service choice stays in the browser. The grid uses five-minute filing slots | The reader sends only a fixed example label. The worker creates the invented report |
| Failure behavior | Clear stale estimates. Keep the City links | Reject invalid requests, discard superseded replies and leave the tracker available |
| Verification | Signed model checks, publication gates and external readback | Pinned container images, encrypted parameters, per-service identities, health probes and aggregate timing and error signals |

The public reader can scale to zero without making the filing site depend on model startup. It has no decryption key. [Cloud deployment and measurements](docs/product/cloud-guide.md) · [Filing pipeline](docs/engineering.md) · [Separate FastAPI engineering example](docs/api.md)

## Run the demo

From the repository root, use Python 3.11 for a standard-library filing walkthrough with invented decisions.

```sh
python -I -B benchmarks/service/invented_beta.py --port 8768
```

Open [the local filing screen](http://127.0.0.1:8768/#planning). Compare **Missed Waste Pick-up**, **Pothole** and **Illegal Graffiti** for a duration, a frequency and a withheld estimate. Click the selected issue to switch. Stop the server with Ctrl+C.

### Explore the full resident prototype

Follow the [environment instructions](docs/reproducing.md#environment) first. The [earlier local prototype](docs/product/open_request_contract.md) includes synthetic histories, a manual form and reopened cases. Its early-report rules differ from the hosted guide.

```sh
python -I -B benchmarks/service/invented_city.py serve --port 8765
```

Open [the local prototype](http://127.0.0.1:8765/). For a separate [offline walkthrough with fixed answers](docs/product/private_resident.md), run `python -B -m b311.resident_lab.http_site --port 8769` and visit [port 8769](http://127.0.0.1:8769/).

### Reproduce a comparison

Use the development environment and Node.js 22 or later. The commands below use generated populations and require no City credentials.

```sh
python -I -B scripts/check_project.py
node --test tests/js/*.test.js
python -B -m pytest -q -p no:cacheprovider tests
python -I -B benchmarks/compare.py --verify
python -I -B benchmarks/monitor.py --verify
python -I -B benchmarks/after_filing.py
python -I -B benchmarks/visual_increment.py --verify
python -I -B benchmarks/visual_alarm.py
```

The first two benchmarks compare five methods and show how a change in service mix can hide worsening forecasts. The later experiments study the effect of an extra input. One deliberately reports a failed research criterion even when all software checks pass. Reproducing the historical evidence would require restricted material.

## Explore the code

| Question | Start here |
| --- | --- |
| What counts as closure? | [Event definitions](b311/target.py) · [Observation cutoffs](b311/asof.py) · [Features](b311/features.py) |
| How does the model learn from still-open cases? | [Training](b311/training.py) · [Estimators](b311/models.py) · [Filing recipe](b311/recipes.py) |
| How does the guide use text? | [Time-ordered ensemble](b311/resident_lab/ensemble.py) · [Eligibility and timing](b311/resident_lab/answers.py) · [CPU equivalence](docs/product/cpu-parity.md) |
| Why might a resident get no number? | [Filing rules](b311/serving/filing.py) · [Display policy](b311/serving/display.py) · [Browser tests](tests/js/guide_trial.test.js) |
| How is the service isolated? | [Reader](deploy/reader/gateway.py) · [Inference worker](b311/resident_lab/trial.py) · [Container assembly](deploy/guide/image.py) |
| How do we catch regressions? | [Delayed performance monitoring](docs/monitoring.md) · [Failure tests](tests/test_demo_gateway.py) · [CI](.github/workflows/ci.yml) |
| How can I check the distributed files? | [Source verification](docs/source-verification.md) · [Documentation map](docs/README.md) |

## Data and research status

The repository remains private because earlier history contains real sample exports and individual evaluation forecasts. The current source edition excludes those records, training data, fitted weights, secrets and private operational state. A separate winter study preserves its original revision and nine prespecified comparisons. Its earliest evaluation date is **March 2, 2027**. It cannot validate the later language ensemble.

Independent project by Yash Chavan. For official assistance, use [Boston 311](https://www.boston.gov/departments/boston-311).
