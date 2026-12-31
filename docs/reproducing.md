# Reproduce the engineering results

The local walkthrough and benchmarks use generated inputs. You can fit example models, test the reader and explore failure cases without network access after installing dependencies. The [public guide](https://boston311waits.web.app/#reported) runs the deployed model. It contacts Boston for a report only after a visitor explicitly requests a lookup.

## Environment

Start from the repository root containing `b311/`, `benchmarks/` and `requirements/`. For a ZIP from the [project exporter](source-verification.md), verify the archive before extraction. GitHub’s own **Download ZIP** uses a different format. For that download, enter the extracted project folder directly. Create your virtual environment outside that source folder and use `-B` and `-p no:cacheprovider` for a clean repeat of the tests. The archive check examines the complete extracted directory. In a Git checkout the verifier compares the worktree with the index. Review any mismatches before treating a build as reproducible.

Use CPython 3.11 in a fresh virtual environment. Node 22 or newer runs the browser-independent interface checks. Docker is optional. LightGBM may require an OpenMP runtime on the machine. The container installs the Linux runtime. The [development pins](../requirements/dev.txt) include the [serving pins](../requirements/serving.txt).

```sh
python -m venv ../boston311-venv
```

On Windows use `..\boston311-venv\Scripts\Activate.ps1` in PowerShell. On macOS or Linux use `source ../boston311-venv/bin/activate` in Bash. Keep the working directory at the project root. You can also call the environment’s Python executable directly in place of `python` below.

```sh
python -m pip install -r requirements/dev.txt
python -m pip check
node --version
python -I -B scripts/check_project.py
python -I -B benchmarks/compare.py --verify
python -B -m pytest -q -p no:cacheprovider tests
```

The local verifier checks the tracked file inventory, documentation links, release-policy fingerprints, display membership and benchmark identity. The JavaScript suite runs inside pytest when Node is installed. Review skips before citing a result. To run it separately, use `node --test tests/js/*.test.js` in a shell that expands globs or a current Node release.

## Choose the right demonstration

| Question | Command | Expected result |
| --- | --- | --- |
| How do I try the deployed model? | [Open the guide](https://boston311waits.web.app/) and choose **Try an example** then **Run this example** | A fresh inference on an invented report or a clear refusal |
| Can I rehearse both sections locally? | `python -I -B benchmarks/service/invented_guide.py --port 8771` | [Choose an invented report](http://127.0.0.1:8771/), review its status, try the optional inputs and compare the deadlines at two minutes and four hours. The fixed answers are independent of words and area. There is no live City lookup or trained model. |
| How did the earlier private guide work? | `python -B -m b311.resident_lab.http_site --port 8769` | A [walkthrough](http://127.0.0.1:8769/) using fixed illustrative answers |
| Do pixels add anything beyond the attachment flag? | `python -I -B benchmarks/photo_replay.py` | [Matched controls and feature timing](product/photo-replay.md) on generated vectors at two forecast clocks |
| Can a time-zone error leak future information? | `python -I -B benchmarks/service/filing_clock.py` | [Two invented seasons and two daylight-saving boundaries](product/filing-batch.md#how-a-clock-shift-can-leak-future-information) |
| Can I verify a cloud batch locally? | `python -I -B benchmarks/service/filing_trial.py` | An [invented 23-service publication](product/filing-batch.md) with digest, retry and readback checks |
| Can I update counts without retraining? | `python -I -B benchmarks/service/filing_recount.py` | [Generated signed release, frozen trees and a verified next-day table](product/filing-batch.md) |
| Does a visual correction survive missing follow-up? | `python -I -B benchmarks/visual_increment.py --verify` | Three design criteria passed and one failed in the [simulation](product/visual-increment.md) |
| Can a change stay invisible to a drift monitor? | `python -I -B benchmarks/visual_alarm.py` | An analytical counterexample with identical observable distributions |
| Can I train both language heads? | `python -I -B benchmarks/mini_training.py` | Two chronological training exercises using synthetic numerical signals and the same forecast math as the MiniLM worker. No pretrained files or real reports are involved. |
| How does neighborhood availability affect the result? | `python -I -B benchmarks/landmark_replay.py` | [Optional area, gate and paired uncertainty checks](product/landmark-replay.md) |
| Can a reopening reset the clock? | `python -I -B benchmarks/episode_clocks.py` | [Three artificial mechanisms](product/episode_clocks.md) that can favor different clocks |
| Can I check BERT parity separately? | [CPU instructions](product/cpu-parity.md) | A deterministic encoder comparison requiring a separate Linux environment and local pretrained files |
| How does the static reader work? | `python -I -B benchmarks/service/invented_beta.py --port 8768` | Open [the filing screen](http://127.0.0.1:8768/#planning) with invented answers. Only Python is required. |
| What could an already-open service look like? | `python -I -B benchmarks/service/invented_city.py serve --port 8765` | A private, invented example directory, manual form and new-filing page |
| How is a model loaded? | `python -I -B benchmarks/service/invented_release.py --port 8767` | A signed, locally fitted example on the ordinary filing-only API |
| Can I use the examples without a server? | `python -I -B benchmarks/service/invented_city.py portable demo --now 2026-12-25T17:00` | A new directory with an offline `index.html` and local assets |
| Do the offline answers match the allowed questions? | `node tests/js/saved_preview.cjs demo` | Synthetic requests checked with network access disabled |
| Could the overall score hide a problem? | `python -I -B benchmarks/monitor.py --verify` | A [generated monitoring panel](monitoring.md) checks maturity, coverage, mix and service calibration |

Use an unused loopback port. Each server stays in the foreground until stopped. Press Ctrl+C in its own terminal when finished. The portable builder refuses a nonempty destination. The original prototype uses a fixed clock. The unified walkthrough generates report ages relative to the local session. Ordinary question responses use only the time the service permits. The official City links leave the demonstration.

## Recompute a chronological comparison

```sh
python -I -B benchmarks/compare.py --verify
python -I -B benchmarks/compare.py
```

[The experiment](../benchmarks/compare.py) generates two source systems. The current system includes a late-arriving category, fast and slow cases, competing exits, a weekend effect and a service that changes speed. Dates, outcomes, locations and service frequencies come from a deterministic program. They are not a Boston sample.

Four expanding fits cover eight test weeks. Each tree fit uses only earlier data. Counts and workload features update at the daily publication cutoff. Neighborhood is omitted at prediction. All arms forecast the same five-minute filing steps before scoring at the original filing times. The entire cohort has more than seven days of observation, including requests with early exits.

The demonstration rounds numerical model inputs to nine decimal places in training and serving. This keeps mathematically tied clock features together across common math libraries. The reference compares the published six-decimal score summaries and interval endpoints. It cannot establish bitwise equality of fitted trees. The historical evaluation and its inputs are unchanged.

Each run compares pooled counts, service counts, service and time-slot counts, joint hazard trees, and their equal-weight blend. The [reference output](../benchmarks/invented.json) includes all eligible and initially supported opportunity populations, calibration gaps and the paired difference against the time-slot control. It never lists individual requests. Four thousand resamples move all the requests from a week together. A second analysis moves pairs of weeks together. Four fortnight blocks provide a small demonstration of dependence. Do not treat them as a basis for precise statistical inference.

The automated checks include truncating future records and comparing the earlier forecasts, rejecting duplicate and incomplete cohorts, verifying the noon boundary, comparing time-block resampling with direct enumeration of the drawn requests, and testing monotone curves. The generated fits use one CPU thread, deterministic mode and column-wise histograms. [LightGBM’s parameter guide](https://lightgbm.readthedocs.io/en/v4.6.0/Parameters.html#deterministic) explains why seeds alone cannot guarantee identical scores across different operating systems and compilers. Investigate differences before accepting a new fingerprint.

## What you can verify

The software checks reproduce the generated benchmarks and validate the display rules. The [historical results](research.md) came from fixed observation windows and separate data snapshots. Some [earlier exports and evaluation artifacts](data-and-privacy.md#data-licensing-and-repository-history) remain in Git history. None of the commands above uses them. The complete operational snapshots, fitted serving model and prospective observations are outside this checkout. A synthetic run cannot establish calibration for today’s visitors.
