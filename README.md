# Boston 311 Wait Times

[**Open the guide**](https://boston311waits.web.app/) · [Try an example](https://boston311waits.web.app/#reported) · [Model card](docs/model-card.md) · [Architecture](docs/product/cloud-guide.md) · [Reproduce the experiments](docs/reproducing.md) · [Documentation](docs/README.md)

![Boston Harbor at sunset with the question “How long might my request stay open?”](docs/assets/harbor.svg)

A pothole reported two minutes ago and one still open after a week call for different forecasts. This independent guide estimates when Boston may **record a 311 case as closed**. A repair can still be outstanding. Use [Boston 311](https://311.boston.gov/) for official updates.

## Try it in a minute

1. Open [I already reported it](https://boston311waits.web.app/#reported) and choose **Try an example**. The ten open-report examples run the deployed model. No reference number is needed.
2. On the pothole example, change the default **30 minutes** to **2 minutes**. Optionally select a neighborhood and include the invented description. Choose **Run this example**. Read the deadline, which starts at filing.
3. Choose **Adjust this example**, switch to **4 hours** and run it again. The guide now estimates closure over the following week, given that the request is still open. Even if the rounded numbers match, the two deadlines differ.

[Before I file](https://boston311waits.web.app/#planning) covers 23 issue types. The open-report service recognizes 30 exact labels. Sparse history, an interrupted timeline or an unreliable comparison can produce guidance without a number. [See which requests get an estimate](docs/product/coverage.md).

## What the model learned

Training only on closed cases excluded people who were still waiting. The filing model now learns from observed intervals, distinguishing a qualifying closure, a competing exit such as a transfer, and continued waiting. A later check uses a different comparison group. [Follow one example through the math](docs/technical-walkthrough.md).

**Brier loss** measures squared probability error. Lower is better. Filing and early intake scores average one-, three- and seven-day losses. A later check covers seven additional days.

| Question | Evidence and comparison | Reference → model | Relative reduction |
| --- | --- | ---: | ---: |
| At filing | One historical evaluation, 11,905 initially supported filings, service-only counts | 0.114464 → **0.110474** | **3.49%** |
| At filing against a stronger control | Separate development comparison, 45,827 filings, service, time slot and neighborhood counts | 0.115121 → **0.114986** | **0.12%**, interval includes zero |
| Open at five minutes | Eight development windows, best simple service and time-of-day model | 0.115652 → **0.112700** | **2.55%** |
| Already waiting | Simulated check times on historical cases, earlier conditional forecast | 0.140669 → **0.139436** | **0.88%** |

The model’s advantage depends on the baseline and who is eligible. The historical score predates a service restriction. The open-report comparisons reuse development weeks and assume optional features when available. The 5% research goal remains unmet. These figures cannot establish future visitor accuracy or time saved.

**How often did the guide give a number?** In historical replay with simulated checks 5–59 minutes after filing, a separately supported 24-hour alternative raised numerical coverage from about **50% to 73%** without optional inputs. With both optional inputs available, coverage was about **69%**. A better probability can move outside the range suitable for display.

[Historical study and uncertainty](docs/research.md) · [MiniLM results and controls](docs/product/resident-model-review.md) · [Why photos stayed offline](docs/product/photo-replay.md)

## How the guide works

| When | Model | How the answer reaches the browser |
| --- | --- | --- |
| Before filing | LightGBM competing risks blended equally with partially pooled counts | A scheduled batch refreshes counts and publishes expiring five-minute decisions. The issue selection stays in the browser. |
| First hour after filing | Structured forecast with optional MiniLM text corrections and a user-selected neighborhood | A public reader calls a private Cloud Run worker. The deadline is a week from filing, with a supported first-day alternative. |
| One hour through day 30 | Conditional curve with optional MiniLM corrections | The worker compares earlier reports still open after a similar wait. The answer covers the week after the check. |

Firebase Hosting serves the site. For a real lookup, the browser asks Boston directly for the entered reference. The prediction service receives issue and timing features plus any selected optional inputs. It receives no case number, street address, raw description, photos or City notes. The application does not save individual inputs, answers or outcomes. [Data flow and limits](docs/data-and-privacy.md)

The open-report model uses historical workload through November 22, 2026. GitHub Actions refreshes the separate filing table. Private Cloud Run checks reproduced the rounded answers on three published editions. The [January 1 test](docs/product/filing-batch.md) matched **8,326 filing decisions**, including withheld estimates. It also exposed a startup bug and verified the fix with an independent reader. This tests delivery consistency. [Try the clock example](docs/product/filing-batch.md#how-a-clock-shift-can-leak-future-information) to see how the wrong time zone can leak future information.

## Run locally

Use Python 3.11 in a fresh [virtual environment](docs/reproducing.md#environment). From the project root, install the pinned development packages and start the walkthrough.

```sh
python -m pip install -r requirements/dev.txt
python -I -B benchmarks/service/invented_guide.py --port 8771
```

Open [the local guide](http://127.0.0.1:8771/). Select **Recent pothole**, then try **Reopened sidewalk report**. The walkthrough uses invented records and fixed answers. After installation it needs no network, credentials or model weights. Stop it with Ctrl+C.

To fit and compare five methods on generated histories, test delayed outcome monitoring and run the suite, use the following commands. Install Node.js 22 or later for the browser-logic tests.

```sh
python -I -B benchmarks/compare.py --verify
python -I -B benchmarks/monitor.py --verify
python -I -B scripts/check_project.py
python -B -m pytest -q -p no:cacheprovider tests
```

[![Test suite](https://github.com/yashchavan11/boston-311-resolution-time-prediction/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/yashchavan11/boston-311-resolution-time-prediction/actions/workflows/ci.yml) · [Docker and API](docs/api.md) · [More experiments](docs/reproducing.md#choose-the-right-demonstration)

## Explore the repository

| Directory | Start here |
| --- | --- |
| [`b311/`](b311/) | [Events](b311/target.py), [point-in-time features](b311/features.py), [training](b311/training.py), [estimators](b311/models.py), [open-report heads](b311/resident_lab/mini_forecast.py) |
| [`benchmarks/`](benchmarks/) | [Chronological replay](benchmarks/compare.py), [synthetic language training](benchmarks/mini_training.py), [daily recount](benchmarks/service/filing_recount.py) |
| [`deploy/`](deploy/) | [Browser lookup](deploy/resident/lookup.js), [reader](deploy/resident/app.py), [worker](deploy/resident/worker.py) |
| [`tests/`](tests/) | [Time boundaries](tests/test_publication_time.py), [interface contract](tests/test_live_forecast.py), [browser checks](tests/js/live_lookup.test.js) |
| [`docs/`](docs/) | [Engineering guide](docs/README.md), [monitoring](docs/monitoring.md), [release and rollback](docs/product/cloud-guide.md#monitoring-and-recovery) |

The default source tree uses generated examples. [Earlier repository history](docs/data-and-privacy.md#data-licensing-and-repository-history) includes public City samples and earlier research artifacts. The private operating state, fitted production weights and prospective outcomes are separate. The original filing study has nine prespecified comparisons and an earliest evaluation date of **March 2, 2027**. It cannot validate the newer language model.

Independent project by Yash Chavan.
