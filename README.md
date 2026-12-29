# Boston 311 Wait Times

[**Open the wait guide**](https://boston311waits.web.app/) · [Before I file](https://boston311waits.web.app/#planning) · [Model card](docs/model-card.md) · [Deployment](docs/product/cloud-guide.md) · [Reproduce the work](docs/reproducing.md)

**How much longer might my 311 report stay open?** This independent guide estimates when Boston may mark a report closed. It explains when the evidence is too weak to give a number and points residents to the official next step. A closed case can still need a repair.

![Boston Harbor at sunset with the question “How long might my request stay open?”](docs/assets/harbor.svg)

## Use the guide

- **Before I file** covers 23 issue types. Choose an issue to see a typical duration, a rounded frequency or why no estimate is available. Select the field again to switch issues. Boston’s **Other** category combines unrelated issues, so a more specific category is preferable.
- **I already reported it** checks one reference directly with Boston. Confirm the issue, filing time and uninterrupted open status before requesting an estimate. You can also enter details manually.
- **Try an example** starts with an invented open report. Change the wait, choose whether to include sample wording at 30 minutes and run the model. **Change** opens ten report types. **Why no estimate?** has seven separate cases that show when guidance is more useful. The first response after inactivity can take several seconds.

| Try | Question | How the guide answers |
| --- | --- | --- |
| Pothole · filed 30 minutes ago | Will it close in the first week after filing? | Uses the five-minute forecast for comparable reports still open then |
| Streetlight out · open for 12 hours | Will it close in the next seven days? | Compares reports still open after a similar wait |
| Damaged light · unclear status | Is a wait estimate meaningful? | Withholds a number and recommends checking the status |

Your browser sends a reference only to Boston. For an eligible estimate, the model receives issue type and timing. For eligible reports 5–59 minutes old you can choose to include selected words and review that choice before sending. The application retains no case inputs, predictions or outcomes. Connection metadata and combinations of features can still be identifying. [Data handling and limitations](docs/data-and-privacy.md) · [Official Boston tracker](https://311.boston.gov/)

## How well does it work?

The studies use mean Brier loss, the average squared error of probabilities at one, three and seven days. Lower is better. A model that gives an event an 80% chance incurs a loss of 0.04 if it happens and 0.64 otherwise.

| Question | Evidence | Comparison | Mean Brier loss | Relative reduction |
| --- | --- | --- | --- | ---: |
| At filing | One historical evaluation, 11,905 initially supported filings | Daily counts by service → filing model | 0.114464 → **0.110474** | **3.49%** |
| At filing | All 13,411 filings with seven-day follow-up | Daily counts by service → filing model | 0.123340 → **0.118193** | **4.17%** |
| Still open at five minutes | Eight chronological development windows, about 57,100 eligible filings | Existing intake model → language ensemble | 0.1145363 → **0.1127702** | **1.54%** |
| Same five-minute comparison | Same windows, same cases | Best simple service and time-of-day baseline → language ensemble | 0.1156517 → **0.1127702** | **2.49%** |

These percentages have different denominators. The intake boost cannot be added to the filing result. The [coverage audit](docs/product/coverage.md) distinguishes the ability to give a number from the accuracy of that number. The public guide limits the vocabulary and asks for consent. Its exact text pathway has no separate measured accuracy gain yet.

- **A stronger baseline changed the conclusion.** In a filing development comparison, counting by time and neighborhood as well as service narrowed the lead to 0.12%, with uncertainty spanning zero. A later service check led to withholding Illegal Graffiti. The historical table predates that rule.
- **Language helped modestly.** The intake ensemble missed its 5% target. Its advantage over the existing intake model ranged from 0.66% to 2.69% in an adjusted interval resampling whole evaluation windows. Historical wording may have been edited after filing. A separate, age-aware challenger had an interval spanning zero, so the guide retained the existing waiting model.
- **Photos did not earn a forecasting role.** The live model uses no photo or photo-presence feature. A [generated picture experiment](docs/product/visual-increment.md) shows why an apparently useful signal can fail when outcomes disappear or the relationship changes.

[Historical study and stronger baselines](docs/research.md) · [Reported-request study and uncertainty](docs/product/after-filing-study.md) · [Data and privacy](docs/data-and-privacy.md)

## From filing to an answer

My first duration model trained on closed requests. That excluded many of the people still waiting. I rebuilt the target around three possible transitions in each time interval. A report can close, leave the original queue through a competing event or remain open. A request still open at the observation cutoff contributes the time we can verify.

1. **Reconstruct available information.** Align the City's two reporting systems and Boston's local clock. Build workload and closure history from information available before the prediction cutoff.
2. **Forecast competing outcomes.** Blend LightGBM interval probabilities with partially pooled counts. For eligible early reports, combine this reference with time-of-day estimates and regularized corrections using frozen BERT embeddings. Fit ensemble weights only on earlier forecasts whose labels have matured.
3. **Decide whether to answer.** The filing policy allows five issue types to qualify for typical durations, seventeen for frequencies and one for neither. Sparse support, stale inputs and unreliable comparisons can suppress more answers.

## One website, two prediction questions

Firebase Hosting serves one page. A public Cloud Run service handles requests to the same address. The filing calculation runs in a private batch. The after-filing model runs on demand in a separate Cloud Run service that requires authenticated invocation.

| | Before filing | After filing |
| --- | --- | --- |
| Inputs | Issue choice stays in the browser. The current Boston clock selects a five-minute slot | The browser checks one public record or accepts manually supplied details. Only eligible requests proceed |
| Model | LightGBM and partially pooled counts generate an expiring table of rounded answers | Structured inputs by default. Optional filtered BERT features at intake. Conditional closure curves for longer waits |
| Controls | Check source time, publication history, evidence and freshness | Match the returned reference in the browser, confirm status, bound the inputs, reject late answers and withhold weak estimates |
| Verification | Signed package, checked publication and independent readback | Pinned container images, encrypted parameters, scoped identities, parity checks and aggregate health metrics |

Filing estimates work without starting BERT. Neither path uses live photos. Visitor lookups are separate from training and evaluation.

[System walkthrough](docs/technical-walkthrough.md) · [Service boundaries and measurements](docs/product/cloud-guide.md) · [Filing pipeline](docs/engineering.md) · [FastAPI example](docs/api.md)

## Run the demo

Use the [development environment](docs/reproducing.md#environment) and start the unified walkthrough from the project root.

```sh
python -I -B benchmarks/service/invented_guide.py --port 8771
```

Open [the local guide](http://127.0.0.1:8771/). Select **Recent pothole** and check the filing details. Try **Reopened sidewalk report** to see why a number disappears. The walkthrough uses generated records and fixed illustrative answers. It requires no cloud account, City connection or model weights. Use the [hosted guide](https://boston311waits.web.app/) for actual model inference.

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
python -I -B benchmarks/visual_increment.py --verify
python -I -B benchmarks/visual_alarm.py
```

The first two benchmarks compare five methods and show how a change in service mix can hide worsening forecasts. The later experiments study the effect of an extra input. One deliberately reports a failed research criterion even when all software checks pass. Reproducing the historical evidence would require restricted material.

## Explore the code

| Question | Start here |
| --- | --- |
| What counts as closure? | [Event definitions](b311/target.py) · [Observation cutoffs](b311/asof.py) · [Features](b311/features.py) |
| How does the model learn from still-open cases? | [Training](b311/training.py) · [Estimators](b311/models.py) · [Filing recipe](b311/recipes.py) |
| How does the guide use text? | [Time-ordered ensemble](b311/resident_lab/ensemble.py) · [Eligibility and timing](deploy/resident/lookup.js) · [CPU equivalence](docs/product/cpu-parity.md) |
| Why might a resident get no number? | [Filing rules](b311/serving/filing.py) · [Display policy](b311/serving/display.py) · [Lookup logic tests](tests/js/live_lookup.test.js) |
| How is the service isolated? | [Reader](deploy/resident/app.py) · [Inference worker](deploy/resident/worker.py) · [Container assembly](deploy/resident/package.py) |
| How do we catch regressions? | [Delayed performance monitoring](docs/monitoring.md) · [Reader–worker contract tests](tests/test_live_forecast.py) · [CI](.github/workflows/ci.yml) |
| How can I check the distributed files? | [Source verification](docs/source-verification.md) · [Documentation map](docs/README.md) |

## Data and research status

The repository remains private because earlier history contains real sample exports and individual evaluation forecasts. The current source edition excludes those records, training data, fitted weights, secrets and private operational state. A separate winter study preserves its original revision and nine prespecified comparisons. Its earliest evaluation date is **March 2, 2027**. It cannot validate the later language ensemble.

Independent project by Yash Chavan. For official assistance, use [Boston 311](https://www.boston.gov/departments/boston-311).
