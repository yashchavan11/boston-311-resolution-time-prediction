# A report is open. What can we tell the resident?

The resident needs a trustworthy status, an idea of how much longer to wait and a useful next step. They may need different answers five minutes and five days after filing. A closure in the City's system may reflect administrative action even when the physical issue remains.

## Try the guide

For current reports or real inference on invented examples, use the [hosted guide](https://boston311waits.web.app/). The instructions below start the separate offline walkthrough.

Install the [development environment](../reproducing.md#environment) and run these commands from the repository root.

```sh
python -B -m pytest -q tests/test_local_resident.py
python -B -m b311.resident_lab.http_site --port 8769
```

Open [the offline guide](http://127.0.0.1:8769/). Try **Pothole**, **Streetlight** and **More examples → Sidewalk**. The first two demonstrate different start times. A reopened case receives follow-up guidance. **Check another request** clears the result. Stop the guide with Ctrl+C.

This earlier walkthrough uses fixed answers for ten invented examples. The command starts on loopback with both outbound readers disabled. The owner’s private installation has a separate model and manual launcher. The unified [local rehearsal](../reproducing.md#choose-the-right-demonstration) demonstrates the current interface.

## Which question is answerable?

| Observation | What the private edition can show |
| --- | --- |
| Preparing to file | The public estimator's shared, expiring table. Search and selection stay local. |
| First five minutes | Acknowledge the filing delay and suggest checking the confirmation. |
| Five minutes to under an hour | A retrospective estimate of closure by day seven from the filing time. It uses the earlier five-minute question. |
| One hour through 30 days | A historical comparison conditional on staying open this long. The next seven days start at the observation. |
| Closed, transferred, reopened, interrupted or ambiguous history | A status-specific next step. No forecast. |
| Missing support, withheld category, long wait, stale response or unreliable probability | Explain the limitation and offer the official tracker. |

A single status snapshot cannot prove continuous waiting. The person checking the request must confirm that history before seeing a number. The [decision function](../../b311/resident_lab/answers.py) gives status precedence. The manual route uses the status the person enters. It does not contact the City.

## Two models and two clocks

The [intake ensemble](../../b311/resident_lab/ensemble.py) predicts recorded closure within one, three and seven days of filing. It combines a tree and count reference, a service and time-of-day estimate, and regularized corrections for structured features, usable wording and a locally encoded description. No image or attachment flag enters these corrections. The historical research process used a frozen BERT encoder and fitted prediction heads. The public filing grid has no text input.

Weights are nonnegative and sum to one. Each time block learns them from earlier predictions with fully observed seven-day labels. A penalty favors the original reference. Unsupported rows and the first evaluation block retain that reference in the experiment. In the guide, weak history can suppress a number altogether. A missing description maps the BERT correction to the availability-only correction. A service without a reviewed release remains withheld. Descriptions collected later may differ from what was present at filing.

There are two reasons why words may be missing. If a person declines processing or leaves the manual description empty, the local guide uses its established structured reference. If someone opts in and a public description happens to be unavailable, the ensemble can use its trained missing-word behavior. An offline sensitivity check motivated this distinction. Its results do not establish how people who opt out will fare. On the unified site, a direct lookup without any recognized terms defaults to structured features. The historical study also removed later copies of identical long descriptions. The guide deliberately keeps no cross-request text or fingerprint history, so it cannot reproduce that filter for a new lookup.

For an older case, let F(t) be cumulative recorded closure by elapsed time t and S(t) the chance of no exit from the original queue. At age a the unadjusted conditional probability of closure within another week is

```text
[F(a + 7 days) − F(a)] / S(a)
```

The [conditional comparison](../../b311/resident_lab/conditional.py) accounts for competing exits and applies the historical recency adjustment. It requires both modeled survival and adequate earlier, still-open support. High or unsupported frequencies are withheld. The private reference uses a November 22, 2026 snapshot. A simulated daily publication clock supplies the time-of-day feature while the underlying workload stays fixed. The model has no live queue feed.

## Train the example

```sh
python -I -B benchmarks/after_filing.py
python -B -m pytest -q tests/test_after_filing.py
```

[The CPU experiment](../../benchmarks/after_filing.py) generates a warm-up history and eight two-week scoring blocks. The two reference probabilities are simulated. The 768-dimensional input carries a numerical signal invented for this demonstration. Running it requires no resident messages, pretrained encoder, API key or GPU.

Each correction learns shared coefficients and service adjustments to the baseline log odds at each deadline. L2 regularization penalizes both. Sparse services share an adjustment. The compact SciPy implementation minimizes the same penalized objective used for the private PyTorch heads. The full study groups rows by service to avoid constructing the expanded design matrix. The offline walkthrough excludes those fitted parameters.

The script reports mean squared probability error, or Brier loss, first for all scoring blocks and then for the final two. In the second scenario it keeps every outcome and structured input fixed and reverses one informative coordinate only in those final blocks. Earlier forecasts must be identical. The learned mixture is slow to react because each new weight depends on earlier, mature outcomes. The example illustrates why a rolling check matters even when average performance looks reasonable.

[The tests](../../tests/test_after_filing.py) check the analytic gradient, pooling, absence of future-label leakage, unchanged structured predictions, one shared weight vector across deadlines and fallback for sparse history. These generated numbers are software checks. They cannot measure the usefulness of BERT in Boston.

## Privacy and evidence

[Review the Linux trial and its verification boundaries](private_trial.md) before using a hosted environment.

The original Linux trial used the [portable model loader](../../b311/resident_lab/portable.py) with named fictional requests. It verifies an independently pinned package and signature before decrypting. It accepts only the reviewed numeric arrays and metadata. The [offline packaging routine](../../deploy/guide/package.py) never participates in web requests. The private installation and the prospective study keep their separate evidence, access controls and clocks. The [current reader](../../deploy/resident/app.py) receives a restricted feature request after the browser checks a report. The example-only trial had a separate approval and no live feature path.

The CPU port uses the same full BERT weights, token limits, pooling, structured trees and display decisions. The [port tests](../../tests/test_guide_port.py) exercise the arithmetic contract and rejection behavior without private assets. Authorization for serving real reports is separate from successful execution of examples.

- The [single-report reader](../../b311/resident_lab/sources.py) accepts a confirmation number and a Boston filing date. Each explicit check issues at most one GET to the [Boston Open311 request service](https://311.boston.gov/open311/docs). There is no listing, retry, attachment fetch or redirect. The City receives the reference and network address. A reference alone does not prove ownership.
- The reader checks the declared date locally and compares the response's identity and Boston filing date before using status or wording. A mistaken number can still cause a response to arrive in memory before rejection. The original evaluation and winter study filing dates are excluded.
- Description use requires an additional choice for a recent eligible report. The text worker runs locally. Neither the public page nor the offline walkthrough gets a case feed. The [loopback server](../../b311/resident_lab/http_site.py) permits only named resources and same-origin form submissions. It has no case logs, persistent user state or analytics. A browser, device or the City may have its own logs.
- The [tests](../../tests/test_local_resident.py) exercise transport with generated responses, time boundaries, consent, continuity, no-contact behavior, history requirements, feature shapes and future-label isolation. Upstream records, embeddings and fitted parameters stay outside the distributed source and the local filing image. Only the restricted hosted worker receives the signed, encrypted inference package.
- A historical improvement, a working lookup and a successful prospective study answer different questions. This local research path makes no claim of future accuracy or City endorsement. The frozen winter comparison does not evaluate this text model.
