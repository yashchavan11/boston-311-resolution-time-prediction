# Boston 311 Wait Times

[**Try the live estimator**](https://yashchavan11.github.io/boston-311-state/#planning) · [Run the demo locally](#run-the-demo) · [Review the model](docs/model-card.md)

**If I report a pothole on Friday evening, how likely is Boston to close the case by Monday?** This independent project estimates when the City may record a request as closed. Residents can see a typical wait, a frequency in plain English or an explanation of why the evidence is too weak. A case can close before a repair is complete.

![Boston Harbor at sunset with the question “How long might my request stay open?”](docs/assets/harbor.svg)

I started with a regression model trained on closed cases. That left out many people still waiting. I rebuilt the forecast around closing, leaving the system for another reason and remaining open. A private batch job now produces the estimates for a static website. Visitors can explore issue types without submitting an address or ticket number.

## How well does it work?

On **11,905 initially supported historical filings** with seven days of follow-up, the model reduced mean Brier loss by **3.49%** against daily service-only counts. Brier loss measures squared probability error, averaged here across days 1, 3 and 7. Lower is better.

| Historical evaluation | Filings | Pooled counts | Service counts | Model |
| --- | ---: | ---: | ---: | ---: |
| Initially supported | 11,905 | 0.185461 | 0.114464 | **0.110474** |
| All with seven days of follow-up | 13,411 | 0.197257 | 0.123340 | **0.118193** |

The comparison changed when the baseline had more information. In development, adding filing time and neighborhood to the counts narrowed the model's lead to **0.12%**, with uncertainty spanning zero. A separate service-level check led to withholding Illegal Graffiti. The table predates that restriction. Accuracy for website visitors remains unmeasured.

[See the paired intervals, duration comparison and limitations](docs/research.md) · [Review an experiment that improved eight-hour forecasts but missed the main goal](docs/research.md#when-do-recorded-closures-happen)

## From filing to an answer

1. **Reconstruct the past.** Align the two reporting systems, interpret Boston's clock and build workload features using only information available at the forecast cutoff.
2. **Estimate competing outcomes.** A multiclass LightGBM model learns interval probabilities of closure, hand-off and continued waiting. The filing model averages its cumulative closure curve with partially pooled counts by service and time slot.
3. **Choose what to show.** Five issue types can qualify for a typical duration, seventeen use frequencies and one is held back. Sparse or stale inputs can suppress additional answers.
4. **Publish a small result.** The job verifies a signed model and computes approved phrases in five-minute slots. Only HTML, CSS, JavaScript and a decision file reach GitHub Pages. Estimates expire within 36 hours of the source cutoff. [Already filed? Check the official tracker.](https://311.boston.gov/)

The public site uses batch inference. The [FastAPI service](docs/api.md) is a separate, runnable engineering example with a verified model bundle. The [deployment guide](docs/engineering.md) covers Docker, freshness, readback, failure handling and rollback.

## Run the demo

From the project root, use Python 3.11. The filing example runs locally with the standard library and invented decisions.

```sh
python -I -B benchmarks/service/invented_beta.py --port 8768
```

Open [the local filing screen](http://127.0.0.1:8768/#planning). Compare **Missed Waste Pick-up**, **Pothole** and **Illegal Graffiti** to see a duration, a frequency and a withheld estimate. Click the selected issue to switch. Stop the server with Ctrl+C.

### Explore the full resident prototype

Follow the [environment instructions](docs/reproducing.md#environment) for the Python dependencies and Node.js. The local prototype includes invented existing requests, a manual path and an illustrated gallery. Try an open case and a reopened case. The [conditional wait method](docs/product/open_request_contract.md) uses the last reliable open status. The public site links to the City for existing requests.

```sh
python -I -B benchmarks/service/invented_city.py serve --port 8765
```

Open [the local prototype](http://127.0.0.1:8765/). To explore the experiment, monitoring and tests, stop the server and run these commands from the same environment.

```sh
python -I -B scripts/check_project.py
python -I -B benchmarks/compare.py --verify
python -I -B benchmarks/monitor.py --verify
python -B -m pytest -q tests
```

The first benchmark compares five methods on generated histories. The second shows how a change in service mix can hide worsening forecasts. The checks are reproducible without Boston case files. The historical scores above come from a separate one-time evaluation.

### Try the reported-request guide

For the full model’s private, generated-input serving path, see the [Linux trial](docs/product/private_trial.md). It uses a separate server, verified parameters and an illustrated interface. Access to the public filing estimator is independent of the trial.

The [offline walkthrough](docs/product/private_resident.md) shows how the answer changes as a report ages. Try a pothole at 30 minutes, a streetlight at 12 hours and a reopened request. This command uses invented examples and illustrative numbers. It can’t retrieve a real ticket.

```sh
python -B -m b311.resident_lab.http_site --port 8769
```

Open [the local walkthrough](http://127.0.0.1:8769/). The separate private installation can check a single user-entered report and use a local text model. Its weights, training inputs and live configuration stay outside this distribution. The [public site](https://yashchavan11.github.io/boston-311-state/) continues to use the City tracker for existing reports.

Run `python -I -B benchmarks/after_filing.py` to [train an ensemble on a CPU](docs/product/private_resident.md#train-the-example). Compare stable and changing signals across eight time blocks. Keep an eye on the last two blocks, where the overall average can conceal a reversal.

## Explore the code

| Question | Start here |
| --- | --- |
| What counts as closure? | [Event definitions](b311/target.py) · [Observation cutoffs](b311/asof.py) · [Features](b311/features.py) |
| How does a model learn from still-open cases? | [Training](b311/training.py) · [Estimators](b311/models.py) · [Filing recipe](b311/recipes.py) |
| Why does a resident sometimes get no number? | [Filing rules](b311/serving/filing.py) · [Display policy](b311/serving/display.py) · [Reader tests](tests/js/beta.test.js) |
| How is a release verified? | [Bundle checks](b311/bundle.py) · [Container](Dockerfile) · [CI](.github/workflows/ci.yml) |
| What if richer inputs exist only in training? | [Synthetic experiments with text, pixels and model distillation](benchmarks/training_signals/README.md) |
| Where does text help after filing? | [Time-ordered ensemble](b311/resident_lab/ensemble.py) · [Eligibility and timing](b311/resident_lab/answers.py) · [Boundary tests](tests/test_local_resident.py) |
| How do I reproduce the examples? | [Setup and commands](docs/reproducing.md) · [Technical walkthrough](docs/technical-walkthrough.md) · [Documentation index](docs/README.md) |

## Data and research status

The live beta launched in December 2026. A separate winter study has nine prespecified comparisons and an earliest evaluation date of March 2, 2027. No prospective result is claimed.

This source edition excludes individual forecasts, private operational state and trained production weights. The repository stays private to protect the earlier evaluation records and preserve the exact revision needed by the prospective study. See [data sources and privacy](docs/data-and-privacy.md) for the boundary.

Independent project by Yash Chavan. For official assistance, use [Boston 311](https://www.boston.gov/departments/boston-311).
