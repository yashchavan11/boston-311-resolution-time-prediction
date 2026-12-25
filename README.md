# Boston 311 Wait Times

[**Open the live resident beta**](https://yashchavan11.github.io/boston-311-state/) · [Estimate a new filing](https://yashchavan11.github.io/boston-311-state/#planning) · [Use an offline example](#run-the-demo)

![Boston Harbor and the question “How long might my request stay open?”](docs/assets/harbor.svg)

**A resident tool for understanding when Boston may record a 311 case as closed.** Choose an issue before filing to see a typical wait, a frequency in plain English, or an explanation of why an estimate would be unreliable. If you already filed, follow the link to Boston 311 and use the status guide. The City may close a case before work is complete.

[Read the evidence](docs/research.md) · [Explore the model](docs/model-card.md) · [See the architecture](docs/engineering.md) · [Check the deployment](docs/engineering.md#first-public-delivery) · [Review the safeguards](docs/data-and-privacy.md)

## The result

The filing model averages two estimates of the probability of recorded closure. One counts outcomes by service and filing time. A LightGBM model learns how the chance of closure and hand-off changes over a wait. The primary metric averages the **Brier score at one, three and seven days** on the same fully observed filings. Lower is better.

| Historical test population | Pooled baseline | Service-only baseline | Combined model |
| --- | ---: | ---: | ---: |
| Initially supported, 11,905 filings | 0.185461 | 0.114464 | **0.110474** |
| All 13,411 mature filings | 0.197257 | 0.123340 | **0.118193** |

On the first row, the model reduced loss by roughly **3.5%** against service-only counts. The paired difference was −0.003989, with a reported 95% interval of −0.007193 to −0.001303. A service-level accuracy check led to withholding Illegal Graffiti. There is no separate score for the restricted policy or the exact beta audience.

**A stronger baseline changed the conclusion.** In development, the margin over counts by service, time slot and neighborhood was only 0.12%. With recorded neighborhood, a new model of the hours ahead reduced *eight-hour* loss by 2.42% against a stronger simple comparison, but increased primary loss by 0.87%. With neighborhood omitted, as in the beta, eight-hour loss fell by 2.00% and primary loss rose by 1.01%. The eight-hour estimate stays experimental. The [research note](docs/research.md) covers the time splits, uncertainty, unsuccessful trials and limitations of the original evaluation.

## Run the demo

**Try the filing screen with just Python 3.11.** From the repository root, run `python -I -B benchmarks/service/invented_beta.py --port 8768` and open [the local beta example](http://127.0.0.1:8768/#planning). Try *Missed Waste Pick-up*, *Pothole* and *Illegal Graffiti* for a duration, a frequency and a withheld answer. The reader uses invented answers. The City links open the real Boston 311 website.

### Explore the full resident prototype

Use Python 3.11 and Node.js 22 or newer. The examples generate their own histories. They need no City download, account, access token or existing model.

```sh
python -m venv .venv
```

Activate with `.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in Bash. Then run these commands from the repository root.

```sh
python -m pip install -r requirements/dev.txt
python -m pip check
python -I -B benchmarks/service/invented_city.py serve --port 8765
```

Open [the private preview](http://127.0.0.1:8765/). Try **Pothole**, a reopened street light, or one of the 14 additional issue types under **More examples**. Switch to **I’m about to report it**, select an issue and reopen the field to change it. All of these examples are invented. No real case lookup is offered.

| To examine | Run |
| --- | --- |
| A signed five-round fit through the filing-only FastAPI service | `python -I -B benchmarks/service/invented_release.py --port 8767` |
| Five methods in a chronological benchmark with paired intervals | `python -I -B benchmarks/compare.py --verify` |
| Why an improving average can hide worsening service forecasts | `python -I -B benchmarks/monitor.py` |
| The Python and JavaScript regression suites | `python -B -m pytest -q tests` |
| An offline interactive example in a new directory | `python -I -B benchmarks/service/invented_city.py portable demo --now 2026-12-25T17:00` |

The [generated benchmark](benchmarks/invented.json) checks software behavior. The historical figures above come from one previously completed evaluation. Its individual forecasts and outcomes remain private. [Reproduction details](docs/reproducing.md) explain what can be checked independently.

## Delivery

The [public beta](https://yashchavan11.github.io/boston-311-state/) uses **batch inference**. A private job verifies a signed model, applies the release restrictions and computes five-minute filing answers. Only a small vocabulary of rounded answers reaches the browser. The [reader](b311/serving/static/beta.js) selects locally. No case number or address is needed. If the data age out, numbers disappear and the official tracker remains available.

The first public delivery on December 25, 2026 passed two independent checks of all four files. A desktop and mobile browser review confirmed the tracker destination, eligible duration, frequency and accuracy hold. This establishes delivery at observation time. The historical scores above do not establish accuracy among website visitors.

The FastAPI path provides a separate deployment exercise with readiness, model integrity, policy enforcement and recovery checks. The Docker example uses ephemeral generated data.

```sh
docker build -t b311-example .
docker run --rm --read-only --tmpfs /tmp:rw,nosuid,nodev,size=128m -p 127.0.0.1:7860:7860 b311-example
```

Open [the filing example](http://127.0.0.1:7860/). See [deployment and recovery](docs/engineering.md) for the runtime boundary, operational checks and rollback procedure.

## Where to look

- [Event definitions](b311/target.py) and [feature timing](b311/features.py) show what the system can know at filing.
- [Training](b311/training.py), [estimators](b311/models.py) and [recipes](b311/recipes.py) implement the forecast.
- [Filing decisions](b311/serving/filing.py) and [display rules](b311/serving/display.py) determine what a resident can see.
- [API guide](docs/api.md) and [service tests](tests/test_invented_release.py) cover signed startup, response boundaries and recovery.
- [Technical walkthrough](docs/technical-walkthrough.md) gives a worked conditional example and a short demonstration sequence.
- [Monitoring exercise](docs/monitoring.md) separates an accuracy change from a shift in the mix of requests.
- [Research extension](docs/research.md#what-can-be-reproduced-now) separates this project from the prospective winter comparison. March 2, 2027 is its earliest eligible evaluation date.

Independent project by Yash Chavan. For official assistance, use [Boston 311](https://www.boston.gov/departments/boston-311).
