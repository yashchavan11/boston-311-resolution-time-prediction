# Architecture and operations

A filing forecast has a small public input space. The resident chooses one service. The current Boston clock supplies the filing time. When optional geography is omitted, the private job can calculate the same rounded answer for every allowed service in each five-minute interval. The [unified guide](https://boston311waits.web.app/) retrieves these decisions through a same-origin relay, keeping model parameters and case histories private.

```mermaid
flowchart LR
  A[Structured City export] --> B[Validate clock and schema]
  B --> C[Count past outcomes]
  D[Verified fitted trees] --> E[Combine closure curves]
  C --> E
  E --> F[Enforce holds and display rules]
  F --> G[Publish four checked files]
  G --> R[Verify decision file in the public reader]
  R --> H[Select answer in the browser]
  H --> I[Boston 311 follow-up]
```

## Filing delivery and the local review API

The [resident guide](product/cloud-guide.md) combines a browser, Firebase Hosting and two Cloud Run services. Both questions use the public reader. Only the after-filing path calls the private model worker. The filing job publishes data independently. The browser needs a working relay to obtain that data.

| Concern | Resident site | Review service |
| --- | --- | --- |
| Runtime | Browser, static files and a checked relay | [FastAPI](../b311/serving/app.py) and a signed model |
| Input | Issue selection and current time | Service, clock and optional neighborhood |
| Output | One approved phrase or a refusal | The same decision rules plus details and source metadata |
| Privacy | A fixed download for every visitor | Loopback for the examples. No reference lookup on the signed service. |
| Freshness | The response expires within 36 hours of the source, with conservative rounding | Separate liveness, readiness and freshness. Local API limits differ from the stricter static deadline. |
| Failure | Clear the number. Keep the tracker and official filing link. | Refuse unknown, damaged or unverified inputs. A separate generated exercise tests recovery. |

The ordinary filing path and the static page share the target and phrase vocabulary. Their delivery, coverage policies and available inputs differ. A demonstration of one cannot be used to certify the other.

## From private state to public answers

1. Check the immutable source revision, exact byte digest and explicit list of allowed code files before importing the model code. Verify the identity of the private operations repository. Restore the encrypted state on a temporary runner and confirm it is the latest stored version.
2. Check the signed active announcement, archive digest, individual file fingerprints, fitted recipe, policy floor and operator restrictions. A successful download alone cannot authorize a release. A missing predecessor, changed input, active pause or critical quality failure stops publication.
3. A recount refreshes the service curves and model inputs from the approved new-system projection. The job must preserve the fitted trees and their identity. It has no model-selection step. The historical evaluation and any real prospective study are separate.
4. Compute the no-neighborhood decisions and compare selected grid positions with the ordinary model path. The reviewed list has five possible duration services and seventeen possible frequency services. The static policy adds minimum numerator and complement requirements, withholds Illegal Graffiti, and exposes no location-specific results.
5. Verify the HTML, script, styles and canonical decision file against independent hashes. Only those four files can enter the delivery artifact. The publishing job has no private storage key, model, project checkout or raw input. A readback checks the content, release window and cache time.
6. When the filing screen is open, the [browser reader](../b311/serving/static/beta.js) retrieves all services together and rejects an invalid or over-age file. Leaving that screen cancels pending work. It recognizes a late response, a disallowed phrase, ambiguous time or a regression from a newer release it already observed. It cannot recall downloads or know what a new device has never seen. The [browser logic tests](../tests/js/beta.test.js) cover these cases.

The restricted job, cloud credentials, approvals, release state and individual forecast records are absent from the current source tree. [Earlier project history](data-and-privacy.md#data-licensing-and-repository-history) has different contents. The local demonstration exercises model and delivery behavior without production authority.

## Moving existing bookmarks

The private renewal pipeline still verifies the original four-file build. It substitutes a fixed notice, script and stylesheet in the delivery step, retaining the approved decision bytes and expiry. It verifies the final four hashes again. The script sends old bookmarks to the unified site and preserves only the three recognized section names. The browser on the new site switches sections in place. The protected model, original count, spending checks and filing schedule remain separate from this interface change.

## First public delivery

The original filing beta first reached GitHub Pages on December 25, 2026. At the time, the source repository was private. A read-only job verified the prior publication, exact code package, owner and release history before the first authorized recount. It issued no permission to publish. A separate owner action supplied the precise revision and run number.

The first release went through three distinct stages.

| Stage | Observed behavior |
| --- | --- |
| Prepare | The signed fitted model stayed fixed. The private runner validated the official export, updated the recent counting component and produced the constrained filing decisions. |
| Publish | Only `index.html`, `beta.css`, `beta.js` and `decisions.json` entered the static artifact. The deployment job had neither the model nor the source records. |
| Observe | The release job and an independent client verified the served bytes, expected fingerprints and clock. In Chrome, both example answer formats worked. Replacing a selected issue by typing cleared the previous result. The restricted category returned no estimate. |

The independent client checked the first release at 08:14 Eastern. Its source cutoff was December 24 at 11:31 Eastern. Its exclusive end was December 25 at 23:30 Eastern. These times describe the initial release only. Check the source label on the currently served answer. An older copy’s lifetime cannot be extended by republishing it.

Every update must match the last confirmed public fingerprint, revalidate input and holds, and verify delivery after release. An uncertain deployment requires review. A rejected build alone does not withdraw an already accessible site. The [official Boston tracker](https://311.boston.gov/) remains available for case follow-up.

## Observed automatic update

On December 26, 2026, Boston's new-system catalog entry advanced at 1:13 p.m. Eastern. The research collector verified its encrypted copy at 2:25 p.m. A separate scheduled website job verified a new public delivery at 6:01 p.m. The source cutoff shown to residents was 11:22 a.m. These clocks answer different questions. A new catalog timestamp alone cannot establish that a visitor received fresh decisions.

The public build replaced the decision file while preserving the approved HTML, CSS and JavaScript. All 23 service choices passed both boundaries of their five-minute intervals, a total of 8,096 service and time-slot combinations. The accuracy hold stayed in place and estimates disappeared at expiry. This is a tested release event. It does not measure traffic or guarantee when the next scheduled job will start.

## Container verification

The [Dockerfile](../Dockerfile) has two stages. The default `example` constructs a temporary generated history and two signed local releases. The separate `runtime` stage contains the service and inference dependencies. It requires an explicitly mounted verified release and a separate read-only verifier at startup. Never include secrets or model directories in the image context.

The [CI workflow](../.github/workflows/ci.yml) builds both stages, starts the demonstration as an unprivileged user with a read-only filesystem, one CPU and 512 MB, and runs a separate [HTTP probe](../benchmarks/service/check_public_contract.py) over container loopback. It does not publish a host port. The probe times 240 warmed answers with 20 workers and checks that at least 95% take at most 250 ms. This closed-loop test cannot establish internet latency or sustained capacity.

```sh
docker build --target example -t b311-example .
docker run --rm -d --name b311-review --network none --read-only --tmpfs /tmp:rw,nosuid,nodev,size=128m --cpus 1 --memory 512m b311-example
docker exec -i b311-review python -I -B - < benchmarks/service/check_public_contract.py
docker stop b311-review
```

These commands use Bash redirection. On PowerShell pipe `Get-Content -Raw benchmarks/service/check_public_contract.py` into `docker exec -i b311-review python -I -B -`. The probe is for the generated release only.

One earlier Linux CI run measured **50 ms at the 95th percentile** on those 240 warmed requests with 20 workers, one CPU and a 512 MiB memory limit. This is a loopback result on a generated fixture. Reruns vary with the host. It does not measure the latency of GitHub Pages.

## Monitoring and rollback

Run the [offline monitoring exercise](monitoring.md) with `python -I -B benchmarks/monitor.py`. Both invented services become less accurate, yet their combined score improves. It illustrates why a review needs coverage, individual services, delayed outcome maturity and a comparison at fixed service shares.

| Signal | Response |
| --- | --- |
| Input cannot be verified or its structure changes | Withhold publication. Review the source version, projection and clock before processing another file. |
| Hosted files differ from the reviewed build | Stop confirmation, check the deployment identity and cache, and withdraw if a privacy rule is at risk. |
| The data age out | Remove numerical answers. Keep the tracker available. A green process check cannot correct stale data. |
| A particular service drifts | Review mature outcomes, request mix, abstention and the evidence for its wording. Apply a hold if warranted. |
| A deployment fails | Keep the latest fully verified release within its valid window. Rebuild a compatible version under current holds. Do not extend old clocks or relax restrictions. |

An operating check can establish that an answer was available at a particular moment. It cannot measure who used it or when an issue was fixed. There is no real visitor accuracy claim. An alert path needs an independently observed alarm and recovery before it can be described as tested end to end.

## Retraining and the winter extension

Recounting updates counts. Retraining changes the learned model and needs separate authorization. When enough delayed outcomes are available, review data integrity, model age, the service mix, calibration gaps by horizon, coverage and unusually optimistic answers. Hold new training on a failed source check, changed support rule or incomplete outcome follow-up.

Freeze a challenger protocol and input version before fitting. Evaluate the incumbent and strongest simple baseline on identical forward windows. Check service regressions, calibration and coverage alongside loss. A candidate needs independent evidence, a shadow period, review of the serving budget and a reversible owner decision. No automatic model promotion is enabled. The planned winter study is independent of this mechanism. A favorable comparison there can support a later shadow evaluation only.
