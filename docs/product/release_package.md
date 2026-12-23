# Release package

What is proposed, what it costs, what was checked and how, what could go wrong, and how to undo it. This is the document to approve before anything becomes public.

**Status on 23 December 2026.** Nothing is public. `main` is unchanged. No account, token, secret or service exists yet. Section 9 says which claims rest on tests, which on rehearsals on GitHub, and which cannot be shown before the owner's steps or before the merge.

## 1. What is asked

Two approvals. They can be given together or one at a time.

1. **Staging.** The owner's steps 1 to 6 of `deployment.md`. They create a private repository, two tokens, five secrets and two free services on Render. The staging copy is reachable by anyone who has its address, but it is not linked from anywhere, it says "Staging copy" at the top, it asks search engines not to list it, and its model bundle stays on the private repository. This is what the cold-start measurement needs.
2. **The public beta.** Merging `product/boston-311` into `main`, creating the public release `service-data` by hand, the first start, and the two public services (steps 7 to 12).

## 2. What a visitor gets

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
| GitHub Actions | standard runners on a public repository | unlimited minutes | making this repository private, or choosing larger runners |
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
| A key ends up in stored state or a release | key files are left out of the state. Only `bundle-*.tar.gz` and `ACTIVE.json` can be uploaded to the public release | a test runs the loop with recognisable keys and searches every file written |
| A key ends up in the image | the image is built from the code and the package list only, with no build argument and no secret in its environment | tests read `Dockerfile` and `.dockerignore` |
| A token is misused | the jobs' token reaches one private repository, with one permission. The service's token can only read it. The step that runs the command holds neither the storage token nor the encryption key. The run's own token is given to the publishing step only | tests on the workflow file |
| Someone swaps the model | the service loads a bundle only if its pointer carries a signature made with the signing key, the archive matches the pointer's hash, every file matches the manifest, and only known file names are present | tests, and a forged bundle offered to a running service in the rehearsal |
| A faulty job publishes more than the evaluation allowed | the service has its own floor, shipped in its code, and refuses such a bundle | 19 tests, and CI, which starts the real container |
| Text typed into the "Run workflow" form runs as a command | each field reaches the job as one argument and never passes through a shell | tests |
| A stored state is lost or overwritten | a new name every run, six kept, checked after upload. Storage that cannot be read stops the run. A run never saves over a state newer than the one it loaded | tests, with real encryption |
| The public API is abused | read-only, no cookies, no accounts. 60 estimates a minute per visitor, input lengths capped, answers precomputed. Security headers on every answer. Other pages may read the public routes and never the operator's | tests |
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
| The API sleeps after 15 minutes without a visitor | The pages appear at once. The first estimate after a quiet spell takes about a minute, and the page says why |
| A small share of one CPU | On a tenth of a CPU, 95 in 100 answers came within 95 ms under light use, and within 200 to 400 ms with 20 requests at once, over four runs (CI, synthetic bundle). On one CPU it is 20 to 30 ms. How much CPU Render's free plan gives is not stated on its pages, so this is measured on staging |
| No uptime promise from the host | Render says its free services are not for production. This is a student project, and the page says what it is |
| Data is refreshed twice a day at best | The page shows the data's date, warns after 48 hours and stops forecasting after 96 |
| A site outage between two daily runs is not noticed until the next run | at worst about twenty hours |
| One maintainer, two inboxes | GitHub emails a failed run. Healthchecks.io emails when a day passes without a completed run |
| The evaluation covers one month around Thanksgiving | Accuracy in other seasons is watched by the monitoring loop, not yet known |

## 9. Evidence

| Claim | Evidence | Kind |
|---|---|---|
| The model meets its release criteria | `final_evaluation.md`, run once on reserved cases | measured |
| The tests pass on Linux with the pinned packages | CI on GitHub, on every push. 689 tests | observed |
| The container builds, starts and answers within the serving budget on one CPU and 512 MB | CI, on every push: ready in 1.0 to 1.5 s, 95 in 100 answers within 20 to 31 ms at 20 at once, 95 MB (limits 15 s, 250 ms, 400 MB) | observed, synthetic bundle |
| The same with the real bundle | the rehearsal below: ready in 3.3 and 3.5 s, 95 in 100 answers within 20 and 25 ms, 102 MB | observed |
| The service refuses a bundle that shows more than the evaluation allows | 19 tests. CI failed for exactly this reason until its test bundle was built under the policy | observed |
| The whole hosted flow works on GitHub's machines with the City's real files, storage included | the rehearsal of 23 December 2026, passed twice (runs 51278936916 and 51281332788, commits `778906f` and `3a21d12`), nothing published. Details below | observed in a rehearsal |
| The separately hosted page works across origins in a real browser, and still appears while the API is down | Chrome on GitHub's machine in that rehearsal, and Chrome on the owner's PC | observed |
| Holding an issue type back, rolling back, and refusing a forged bundle all reach a running service | that rehearsal, and the same three checks against a local service | observed |
| State survives the trip to a second machine, encrypted, and the wrong key cannot open it | that rehearsal, and tests with real encryption on Windows and on Linux | observed |
| The staging copy works on Render, and a cold start measured from a real browser | | **not yet: needs the owner's steps 1 to 6** |
| A scheduled run has happened, an alarm has reached the owner, the watchdog has been called | | **not yet: possible only after the merge** |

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

1. Staging: owner's steps 1 to 6. I then measure the cold start from a real browser and add the numbers here.
2. Merge into `main`. Nothing runs yet: the jobs need the secrets, which are already set, and their first command.
3. The owner creates the public release by hand. This is the decision to publish the model.
4. `start`, then the public services on Render.
5. Two days of watching: at least two scheduled runs, one `test-alert`, the first call to the watchdog, the data's date moving on the site.
6. Only then is the address put in the README and shared.

## 11. How to undo

| To | Do | Takes |
|---|---|---|
| Return to the previous model bundle | command `rollback`, with a reason | the service follows within ten minutes |
| Stop showing forecasts for one issue type | command `limit`, then `daily` | one run, about ten minutes |
| Take the site offline | suspend the two services on Render | at once |
| Stop the jobs | command `pause`, or disable the workflow | at once |
| Withdraw the public model | delete the release `service-data` | at once. The service keeps answering from the bundle it has until it restarts |
| Remove everything | delete the Render services, the release, the private repository, the tokens and the secrets | minutes. The repository's code and history are unaffected |

## 12. Known gaps at release

- Illegal Graffiti shows counts only. Six smaller issue types were more than 10 points off, and no criterion judges issue types with fewer than 200 requests in the check.
- The 30-day figure is unchecked until 20 January 2027.
- The check of the evaluation code before its one run was by one reader.
- The City's publication time has been observed on a few days only. The schedule should be revisited after a week of runs.
- The raw City files of 22 December and the key behind the stored forecasts exist on one PC until the key is placed in the repository's secrets. Both should be backed up.
- A duration benchmark comparable with the original study, and research on a next model, are separate work and do not change this release.
