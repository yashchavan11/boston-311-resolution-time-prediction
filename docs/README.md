# Boston 311 engineering guide

Start with the [live guide](https://boston311waits.web.app/). The same page can check a report, estimate a new filing or run an invented example. Follow a prediction from the source data to the decision rules and the resident’s screen.

- **A quick tour.** The [technical walkthrough](technical-walkthrough.md) links a worked probability example to reproducible screens and failure modes.
- **A local run.** [Environment and commands](reproducing.md) cover the standard-library filing demo, the Python model and the optional container.
- **A research review.** Start with [historical evaluation](research.md#one-historical-evaluation), then compare [development controls](research.md#what-stronger-comparisons-revealed). The generated benchmark checks the implementation on artificial inputs. It has no access to the historical outcomes.

## Resident guide and operation

| If you want to… | Read | Inspect or run |
| --- | --- | --- |
| Trace a report from browser to model | [Hosted guide](product/cloud-guide.md) | [Lookup](../deploy/resident/lookup.js), [public reader](../deploy/resident/app.py) and [private worker](../deploy/resident/worker.py) |
| Rehearse a successful match without a real report | [Local instructions](reproducing.md#choose-the-right-demonstration) | [Invented reports](../benchmarks/service/invented_guide.py) and [cross-service tests](../tests/test_live_forecast.py) |
| Understand missing predictions | [Coverage and forecast limits](product/coverage.md) | [Browser routing](../deploy/resident/lookup.js) and [model checks](../b311/resident_lab/conditional.py) |
| Trace an estimate into a browser | [Architecture and release process](engineering.md) | [Static reader](../b311/serving/static/beta.js), [expiry tests](../tests/js/beta.test.js) |
| Audit a private daily refresh | [Signed recount and release checks](product/filing-batch.md) | [Generated batch](../benchmarks/service/filing_trial.py) and [next-day refresh](../benchmarks/service/filing_recount.py) |
| Diagnose a change in accuracy | [Delayed outcomes and service mix](monitoring.md) | [Monitoring experiment](../benchmarks/monitor.py) |
| Check what can be distributed | [Data sources and privacy](data-and-privacy.md) | [Distribution checks](../scripts/check_project.py) and [archive verification](source-verification.md) |

## Methods and evidence

| If you want to… | Read | Inspect or run |
| --- | --- | --- |
| Understand the prediction | [Model card](model-card.md) | [Target](../b311/target.py), [competing-risk model](../b311/models.py) |
| Audit a performance claim | [Research results and limitations](research.md) | [Paired benchmark on invented histories](../benchmarks/compare.py) |
| Inspect the new open-report model | [Matched historical comparison](product/resident-model-review.md) | [MiniLM and remaining-time heads](../b311/resident_lab/mini_forecast.py) |
| Test optional neighborhood and shorter deadlines | [Landmark experiment](product/landmark-replay.md) | [Generated history and replay](../benchmarks/landmark_replay.py) |
| Assess what description content added | [Historical intake comparisons](product/after-filing-study.md) | [Ensemble](../b311/resident_lab/ensemble.py) and [CPU parity](product/cpu-parity.md) |
| Separate photo content from availability | [Matched photo results and limitations](product/photo-replay.md) | [Synthetic paired replay](../benchmarks/photo_replay.py) and [fixed reference](../benchmarks/photo_offset.py) |
| Test how a photo correction can fail | [Missing labels and reversals](product/visual-increment.md) | [Synthetic comparison](../benchmarks/visual_increment.py) and [monitoring counterexample](../benchmarks/visual_alarm.py) |
| Decide when a new clock is needed | [Reopening and transfer study](product/episode_clocks.md) | [Synthetic episode benchmark](../benchmarks/episode_clocks.py) |
| Investigate richer inputs | [Synthetic research protocols](../benchmarks/training_signals/README.md) | [Measurements and negative controls](../benchmarks/training_signals/RESULTS.md) |

## Earlier prototypes and standalone tools

| If you want to… | Read | Inspect or run |
| --- | --- | --- |
| Exercise model serving | [HTTP interface](api.md) | [Signed example service](../benchmarks/service/invented_release.py), [container check](../benchmarks/service/check_public_contract.py) |
| Separate an old report from a new filing | [Conditional wait contract](product/open_request_contract.md) | [Invented resident prototype](../benchmarks/service/invented_city.py) |
| Follow a status check from consent to a possible estimate | [Private companion](product/private_resident.md) | [Status controller](../b311/resident_lab/service.py), [synthetic tests](../tests/test_local_resident.py) |
| Review a status-only design without a network | [Disconnected status rehearsal](product/status-policy.md) | [Shared transaction tests](../tests/test_status_policy.py) |

## Repository boundaries

- [`b311/`](../b311/) contains shared event definitions, clock handling, feature construction, training and serving.
- [`benchmarks/`](../benchmarks/) contains executable studies and synthetic examples. Production data never belongs in this directory.
- [`tests/`](../tests/) exercises the models, privacy controls, client and API. [Continuous integration](../.github/workflows/ci.yml) also verifies a signed Docker example.
- [`deploy/`](../deploy/) contains isolated build routines, the public reader and the separate authenticated forecast worker. Cloud identities and release state stay outside this tree.
- [`requirements/`](../requirements/) separates serving from development dependencies. [`scripts/`](../scripts/) contains source and archive checks.

[Back to the project](../README.md)
