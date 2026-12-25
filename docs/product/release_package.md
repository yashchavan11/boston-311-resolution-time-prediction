# Release package status

**The earlier package predates the current restrictions.** The prior API was suspended and the writer paused. Keep the repository, state, model releases and research material private. The project can be reviewed locally with invented examples. No release, live drill, credential change, external announcement or charge is authorized.

The current [candidate](resident_integration.md) and [runbook](runbook.md) describe what can be tested and the remaining gates. A future release decision must identify the specific source and workflow revisions, permissions, approved model and display policy, verification receipts, independent review, cost and fallback. Never distribute the historical forecast object. A public listing decision is separate from a deployment decision.

<details>
<summary>Earlier release package retained for history. The requests, public storage and rollback steps below are superseded.</summary>

> **Storage correction, 24 December 2026, review branch only.** The staged service is publicly reachable. The model must stay in verified private storage. Every current bundle contains internal counts. The previously proposed public model release and public-repository rehearsal instructions below are superseded. No production deployment is approved. The running service remains on 04cf983 until the owner approves a separate change.

What is proposed, what it costs, what was checked and how, what could go wrong, and how to undo it. This is the document to approve before anything becomes public.

**Status on 24 December 2026.** Nothing is public and `main` is unchanged. A staging copy exists since 23 December: the owner approved it and built it, in a private repository of its own (`deployment.md`). It refreshes itself on a schedule since 24 December. Production is not authorized. Section 9 says which claims rest on tests, which on rehearsals, which on the staging copy, and which are still open. Changes made after the release branch was frozen at `04cf983` are on the branch `product/staging-reliability`, waiting for review, and are marked as such below.

## 1. What is asked

Two approvals. They can be given together or one at a time.

1. **Staging. Given, and done.** The staging copy is reachable by anyone who has its address, but it is not linked from anywhere, it says "Staging copy" at the top, it asks search engines not to list it, and its model bundle stays on the private repository.
2. **The public beta. Not asked yet.** Merging into `main`, creating the public release `service-data` by hand, the first start, and the two public services. Before it is asked, the steps for production in `deployment.md` are to be rewritten to follow staging's arrangement, the branch `product/staging-reliability` reviewed, and the open rows of section 9 closed.

## 2. What a visitor gets

**Response boundary on the review branch.** The public API builds a new catalog, model description and forecast from named fields only. It never sends internal counts, small-group evidence, operator reasons or arbitrary evaluation records, including those in an older bundle. A held service remains limited. A visitor sees the reason for withholding a forecast without raw counts. The model endpoint retains the validated snapshot date for the staging check. Readiness distinguishes serving a bundle from confirming a new publication. With an expected bundle, the probe requires that exact ID, a successful refresh and no fallback or rollback. A healthy older process alone is insufficient.

A page that answers one question: if I report this issue in my neighborhood now, when is the City likely to close the case? It shows the chance that the case is closed within 1, 3, 7, 14 and 30 days, what happened to recent cases of that type, how old the data is, and a link to the City's own 311 service. It says at the top that it is an independent project, and it never files or looks up a case.

## 3. Proposed addresses

| What | Address | Note |
|---|---|---|
| The site | `https://boston-311.onrender.com` | Render gives this name if it is free, and otherwise adds a few letters to it |
| The estimate API | `https://boston-311-api.onrender.com` | same |
| Staging site and API | `https://b311-staging.onrender.com`, `https://b311-staging-api.onrender.com` | same |
| The model bundle | `https://github.com/<owner>/boston-311-resolution-time-prediction/releases/tag/service-data` | public files, signed |
| The jobs' state | release `service-state` of the private repository | the owner only |

No custom domain is proposed. One can be added later without changing anything else.

## 4. Monthly cost

**$0, and no payment method on any account.**

| Service | Plan | What is free | What would create a charge |
|---|---|---|---|
| Render | Hobby workspace, free web service, static site | 750 running hours a month, 5 GB of outbound traffic, static sites | adding a payment method. Without one, Render pauses the services when an allowance is used up |
| GitHub Actions, this repository | standard runners on a public repository | unlimited minutes | making this repository private, or choosing larger runners |
| GitHub Actions, the private staging repository | standard runners | about 2,000 minutes a month for the account's private repositories together. Staging uses 240 to 400 | adding a payment method. Without one, GitHub stops running workflows at that amount |
| GitHub release files | public and private repositories | no quota on release files (each under 2 GB) | nothing |
| Healthchecks.io | Hobbyist | 20 checks | nothing |

## 5. Quality

Full report: `final_evaluation.md`. Measured once, on 17,535 requests opened from 23 November 2026 that were never used to build or choose the model.

| | Released model | A simple count per issue type | Knowing nothing |
|---|---|---|---|
| Score on the 11,905 requests the site would answer (lower is better) | 0.1105 | 0.1145 | 0.1855 |

- At 1, 3 and 7 days the average forecast was within 2 points of the share of cases that were closed. The limit set in advance was 5.
- **Illegal Graffiti missed its accuracy check and shows counts only.** The service enforces this itself, whatever bundle it is handed.
- **The 30-day figure is not yet checked on reserved cases** and says so under its bar. It is checked on 20 January 2027. If it fails, the figure is removed.
- After those restrictions, 88.7% of the reserved requests get a forecast. On the four weeks before 22 December, 93.6% do.
- Illegal Parking, a third of answered requests, passed its check by half a point. It is the first thing to watch.

## 6. Security review

What was looked at, the control in place, and how it is checked.

| Risk | Control | Checked by |
|---|---|---|
| A key ends up in the repository | keys exist only in GitHub's and Render's secret stores. `.gitignore` covers local stores and `.env` | tests search tracked files for key files, for token patterns and for this PC's own key |
| A key ends up in a log | keys reach a step as environment variables only, never inside a script's text. No script echoes one. The passphrase goes to gpg on a pipe. What a command prints is kept out of the public log | tests read every workflow file for each of these |
| A key ends up in stored state or a release | key files are left out of the state. Only `bundle-*.tar.gz`, `ACTIVE.json` and `FALLBACK.json` can be uploaded to the public release | a test runs the loop with recognisable keys and searches every file written |
| A key ends up in the image | the image is built from the code and the package list only, with no build argument and no secret in its environment | tests read `Dockerfile` and `.dockerignore` |
| A token is misused | the jobs' token reaches one private repository, with one permission. The service's token can only read it. The step that runs the command holds neither the storage token nor the encryption key. The run's own token is given to the publishing step only | tests on the workflow file |
| Internal counts reach the public | current bundles require private storage, including drafts. The optional open-request module has no approved release format | tests for a public, a private and an unclear answer, unknown members and both pointers |
| Someone swaps the model | the service loads a bundle only if its pointer carries a signature made with the signing key, the archive matches the pointer's hash, every file matches the manifest, and only known file names are present | tests, and a forged bundle offered to a running service in the rehearsal |
| A faulty job publishes more than the evaluation allowed | the service has its own floor, shipped in its code, and refuses such a bundle | 19 tests, and CI, which starts the real container |
| Text typed into the "Run workflow" form runs as a command | each field reaches the job as one argument and never passes through a shell | tests |
| A stored state is lost or overwritten | a new name every run, six kept, checked after upload. Storage that cannot be read stops the run. A run never saves over a state newer than the one it loaded | tests, with real encryption |
| The public API is abused | read-only, no cookies, no accounts. 60 estimates a minute, input lengths capped, answers precomputed. Security headers on every answer. Other pages may read the public routes and never the operator's. **"Per visitor" is not true on staging today:** requests are counted per proxy address, so visitors share three limits of 60 (measured, section 9). The fix is on the review branch | tests, and a check from two machines |
| The operator page is opened by someone else | a 64-character token, compared in constant time. The page is not in the static site | tests |
| A dependency is replaced | every Python package is pinned to an exact version. Every GitHub Action is pinned to a commit | tests on the requirement and workflow files |

What is not covered, and should be known:

- **One account holds everything.** Whoever controls the owner's GitHub account controls the repository, the secrets and the private repository. Two-factor sign-in on that account is the control, and it is outside this project.
- **Two keys live in two places.** The signing key and the operator token are in GitHub and on Render. A leak at either is a leak.
- **The rate limit counts per instance and in memory.** A determined flood would not be stopped by it. Render's own protection and the free plan's limits are the backstop, and the worst outcome is a paused service.
- **No automatic notice of vulnerable packages is set up.** GitHub's Dependabot alerts can be switched on in the repository's settings at no cost.
- **Tokens expire after at most 366 days.** The daily job then stops with a clear message until the token is replaced.

## 7. Privacy review

| Data | Where it is | Who can read it |
|---|---|---|
| The City's public case records, as downloaded | on the runner while a job runs, then discarded | nobody |
| One row per case: a keyed hash of the case number, issue type, neighborhood, opening and closing times, and counts of later changes | the jobs' state, encrypted, on the private repository | the owner, with the encryption key |
| The forecast made for each new case, under the same keyed hash | same | same |
| Accuracy, alerts and run records (aggregates) | `monitoring.json` on the private repository, and the operator page | the owner |
| The model, closing curves and counts per issue type and neighborhood | the public bundle | everyone |

- **Never stored:** case numbers, addresses, coordinates, photographs, and free text from a case. They are dropped when the City's file is read.
- **Nothing about visitors is stored.** No cookies, no analytics, no accounts. The service's log holds the route, the status and the time taken, never the issue type or neighborhood that was asked for and never an address. A visitor's network address is used in memory, as a salted hash, to count requests for a minute. The browser keeps one thing, the public list of issue types, so that the form appears at once.
- **Render keeps its own request logs,** as any host does. They are outside this project's control.
- **The two streams stay apart.** A person trying the form may never file a case. The form is never matched to a case, and nothing a visitor does is used for training or for scoring.
- **Closed means the City recorded the case as closed.** The page says so. It does not mean fixed.

## 8. Operating limits

| Limit | What it means |
|---|---|
| The API sleeps after 15 minutes without a visitor | The pages appear at once. Measured on staging: ready 37 seconds after the first request, then 11.5 seconds for the first estimate, then under a tenth of a second. The page says it is waking up. The first visitor of every five-minute step waits those 11.5 seconds. The review branch computes each step's answers before the step begins |
| A small share of one CPU | On a tenth of a CPU, 95 in 100 answers came within 95 ms under light use, and within 200 to 400 ms with 20 requests at once, over four runs (CI, synthetic bundle). On one CPU it is 20 to 30 ms. How much CPU Render's free plan gives is not stated on its pages, so this is measured on staging |
| No uptime promise from the host | Render says its free services are not for production. This is a student project, and the page says what it is |
| Data is refreshed once a day, when the City publishes | Staging looks every four hours. The City skips about one day in ten. The page shows the data's date, warns after 48 hours and stops forecasting after 96 |
| A site outage between two daily runs is not noticed until the next run | at worst about twenty hours |
| One maintainer, two inboxes | GitHub emails a failed run. Healthchecks.io emails when a day passes without a completed run |
| The evaluation covers one month around Thanksgiving | Accuracy in other seasons is watched by the monitoring loop, not yet known |

## 9. Evidence

| Claim | Evidence | Kind |
|---|---|---|
| The model meets its release criteria | `final_evaluation.md`, run once on reserved cases | measured |
| The tests pass on Linux with the pinned packages | CI on GitHub, on every push to the release branch and to branches cut from it. 823 tests on the review branch | observed |
| The container builds, starts and answers within the serving budget on one CPU and 512 MB | CI, on every push: ready in 1.0 to 1.5 s, 95 in 100 answers within 20 to 31 ms at 20 at once, 95 MB (limits 15 s, 250 ms, 400 MB) | observed, synthetic bundle |
| The same with the real bundle | the rehearsal below: ready in 3.3 and 3.5 s, 95 in 100 answers within 20 and 25 ms, 102 MB | observed |
| The service refuses a bundle that shows more than the evaluation allows | 19 tests. CI failed for exactly this reason until its test bundle was built under the policy | observed |
| The whole hosted flow works on GitHub's machines with the City's real files, storage included | the rehearsal of 23 December 2026, passed twice (runs 51278936916 and 51281332788, commits `778906f` and `3a21d12`), nothing published. Details below | observed in a rehearsal |
| The separately hosted page works across origins in a real browser, and still appears while the API is down | Chrome on GitHub's machine in that rehearsal, and Chrome on the owner's PC | observed |
| Holding an issue type back, rolling back, and refusing a forged bundle all reach a running service | that rehearsal, and the same three checks against a local service | observed |
| State survives the trip to a second machine, encrypted, and the wrong key cannot open it | that rehearsal, and tests with real encryption on Windows and on Linux | observed |
| The staging copy works on Render | the owner's runs of 23 December in the private repository: the first build, then a check of the signed bundle, the protected operator page, the pages in Chrome and 300 paced requests | observed on staging |
| A cold start | from this PC on 24 December, with the page's own time limits: ready after 37 seconds, first estimate 11.5 seconds, the next five under 0.1 seconds, the page itself 0.3 seconds. From a real browser after a sleep: not yet | measured once, by script |
| Staging refreshes itself | the refresh ran in full by a push and by hand, and brought in the City's file of 24 December. The skip path ran by a push. **A run started by the schedule: not yet.** The first two, planned for 11:10 and 14:10 on 24 December, had not begun by 14:17 | observed, except the schedule |
| What is published can be loaded by a service that starts | **It could not, for a night.** On 24 December a refresh published the same bundle again and left a pointer naming contents that were not stored. Staging had no bundle from its next restart until the repair, at most from 23:44 to 04:27 Boston time. Every publish on staging is now followed by a start of the service's own code, which must load the bundle. The product fix is on the review branch with tests that fail on the code as it was. It also closes two more ways into the same state, which an independent review found: a publication may now stop at any point, and a starting service still finds a bundle | observed, and repaired |
| Each visitor has their own rate limit | **Not on staging today.** From three addresses on 24 December: one machine asking five times a second got 151 answers in a minute where the limit is 60, and two others asking once every two seconds were refused 12 and 19 times, only during that minute. The fix is on the review branch. That the host's header reaches the service is not shown until it is deployed | measured, fix not deployed |
| An alarm reaches the owner, and the watchdog is called | two failed runs on staging were GitHub's to email. The watchdog step reported "sent" twice, meaning the ping address answered with success. The check's own page has not been seen by me | partly |

**What the rehearsal did.** It used the same commands as the scheduled jobs. In place of the private repository and the public release it used two releases of this repository that were never published, which GitHub shows to the owner only, and it deleted both at the end.

1. A storage self-test created such a release, filled it from memory and from disk, read both back, replaced and removed a file, checked that a visitor without a token got nothing, and deleted it. GitHub's list showed the new release 2 seconds after it was created.
2. With nothing stored, the daily job was refused, for the stated reason. A first start was allowed.
3. An empty machine fetched every City file, trained the released recipe, registered every published case and built and signed the first bundle, in under 8 minutes.
4. The state was stored encrypted. Publishing was refused until the stand-in for the owner's public release existed. Then only the bundle and its pointer were uploaded there.
5. The machine was wiped. It loaded the stored state and ran the daily job from it.
6. On the two releases there were two encrypted states, the monitoring summary and two outputs on the private side, and the bundle and its pointer on the public side. The newest state opened with the store key and with no other. A visitor without a token got "not found" for every file.
7. The service container, on one CPU and 512 MB, given only the published folder and the signing key: ready in 3.3 seconds, 95 in 100 answers within 20 ms at 20 requests at once, 102 MB. 40 issue types with a forecast, 21 with counts only, 44 without. Illegal Graffiti held back. The 30-day figure labelled. The operator page showed the monitoring summary it had read from the private side with a read-only token.
8. In Chrome, the pages built as plain files and served from another address loaded their list from the API, under a policy that allows that one address. With the API stopped, the page still appeared, said the service was waking up, and kept the link to the City's own service.
9. Holding Pothole back reached the running service, which then showed counts only. A rollback brought the earlier bundle and the forecast back. A bundle signed with another key was refused, and the service kept answering.

What a rehearsal cannot show: a schedule firing, an alarm reaching an inbox, a token made by the owner, and Render's hosts.

## 10. What approval sets in motion

Each step can be stopped or undone.

1. Staging: done. What it has shown and not shown is in section 9.
2. Merge into `main`, after the steps for production are rewritten to follow staging's arrangement. Nothing runs yet: the jobs need their keys and their first command.
3. The owner creates the public release by hand. This is the decision to publish the model.
4. `start`, then the public services on Render.
5. Two days of watching: at least two scheduled runs, one `test-alert`, the first call to the watchdog, the data's date moving on the site.
6. Only then is the address put in the README and shared.

## 11. How to undo

| To | Do | Takes |
|---|---|---|
| Return to the previous model bundle | command `rollback`, with a reason | the service follows within ten minutes. The bundle that was left is never offered as a fallback |
| Stop showing forecasts for one issue type | command `limit`, then `daily` | one run, about ten minutes |
| Take the site offline | suspend the two services on Render | at once |
| Stop the jobs | command `pause`, or disable the workflow | at once |
| Withdraw the public model | delete the release `service-data` | at once. The service keeps answering from the bundle it has until it restarts |
| Remove everything | delete the Render services, the release, the private repository, the tokens and the secrets | minutes. The repository's code and history are unaffected |

## 12. Known gaps at release

- Illegal Graffiti shows counts only. Six smaller issue types were more than 10 points off, and no criterion judges issue types with fewer than 200 requests in the check.
- The 30-day figure is unchecked until 20 January 2027.
- The check of the evaluation code before its one run was by one reader.
- The City's file reached the catalog at 09:48 Boston time on 22 December and at 10:47 on 23 December. The City's own record of 615 days shows that it skips about one day in ten and that its hour moves (decision log, D95). Whether GitHub starts the scheduled looks dependably is not known yet.
- On staging, visitors share rate limits until the review branch is deployed (section 9).
- The page can show the answer for an earlier selection when the selection changes during a slow estimate. Found on staging, owned by the thread that works on the pages.
- The steps for production describe an arrangement that staging did not follow. They are to be rewritten before use.
- The raw City files of 22 December and the key behind the stored forecasts exist on one PC until the key is placed in the repository's secrets. Both should be backed up.
- A duration benchmark comparable with the original study, and research on a next model, are separate work and do not change this release.

</details>
