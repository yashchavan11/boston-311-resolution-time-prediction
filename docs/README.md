# Boston 311 engineering guide

Start with the [live filing estimator](https://yashchavan11.github.io/boston-311-state/#planning). The site offers a resident one answer and a next step. This guide connects that answer to the model, the underlying evidence and the checks that can suppress it.

| If you want to… | Read | Inspect or run |
| --- | --- | --- |
| Understand the prediction | [Model card](model-card.md) | [Target](../b311/target.py), [competing-risk model](../b311/models.py) |
| Audit a performance claim | [Research results and limitations](research.md) | [Paired benchmark on invented histories](../benchmarks/compare.py) |
| Separate an old report from a new filing | [Conditional wait contract](product/open_request_contract.md) | [Invented resident prototype](../benchmarks/service/invented_city.py) |
| Follow a status check from consent to a possible estimate | [Private companion](product/private_resident.md) | [Status controller](../b311/resident_lab/service.py), [synthetic tests](../tests/test_local_resident.py) |
| Trace an estimate into a browser | [Architecture and release process](engineering.md) | [Static reader](../b311/serving/static/beta.js), [expiry tests](../tests/js/beta.test.js) |
| Exercise model serving | [HTTP interface](api.md) | [Signed example service](../benchmarks/service/invented_release.py), [container check](../benchmarks/service/check_public_contract.py) |
| Diagnose a change in accuracy | [Delayed outcomes and service mix](monitoring.md) | [Monitoring experiment](../benchmarks/monitor.py) |
| Investigate richer inputs | [Synthetic research protocols](../benchmarks/training_signals/README.md) | [Measurements and negative controls](../benchmarks/training_signals/RESULTS.md) |
| Check what can be distributed | [Data sources and privacy](data-and-privacy.md) | [Distribution checks](../scripts/check_project.py) |

## Three useful starting points

- **A quick tour.** The [technical walkthrough](technical-walkthrough.md) links a worked probability example to reproducible screens and failure modes.
- **A local run.** [Environment and commands](reproducing.md) cover the standard-library filing demo, the Python model and the optional container.
- **A research review.** Start with [historical evaluation](research.md#one-historical-evaluation), then compare [development controls](research.md#what-stronger-comparisons-revealed). The generated benchmark checks the implementation on artificial inputs. It has no access to the historical outcomes.

## Repository boundaries

- [`b311/`](../b311/) contains shared event definitions, clock handling, feature construction, training and serving.
- [`benchmarks/`](../benchmarks/) contains executable studies and synthetic examples. Production data never belongs in this directory.
- [`tests/`](../tests/) exercises the models, privacy controls, client and API. [Continuous integration](../.github/workflows/ci.yml) also verifies a signed Docker example.
- [`deploy/`](../deploy/) contains local example builds. The operational system has a separate access boundary.
- [`requirements/`](../requirements/) separates serving from development dependencies. [`scripts/`](../scripts/) contains the distribution verifier.

[Back to the project](../README.md)
