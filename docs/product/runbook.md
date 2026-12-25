# Operations runbook

**Review status, December 24, 2026 Boston time.** The staging API is suspended. The staging writer is disabled, including issue-triggered recovery. The separate research collector is active. No production release is authorized. Do not start another pipeline, run a drill, manufacture a ping, restore access or re-enable either staging component without a separate owner decision.

## Current review procedure

| Question | Evidence and response |
| --- | --- |
| Did research run? | Check the existing private job’s date guard, source day, accepted publication, restore receipt and original watchdog step separately. Preserve a missed day as a gap. Never launch an evaluation to test a signal. |
| Is a model in service? | The suspended API cannot be current. For a future authorized build, use [publication and activation checks](operator_evidence.md). A healthy fallback and a new writer selection each fall short of proving activation. |
| Is an answer safe? | Follow [resident integration](resident_integration.md). An ordinary release cannot offer a ticket lookup. Keep the floor, pending 30-day notice and checked display policy. Do not expose counts or internal evidence. |
| Can training or a promotion run? | The operational commands are locked. Only [invented rehearsals](training_safety.md) are available. The [review criteria](candidate_review.md) preserve the original thresholds. A daily recount does not fit new trees. |
| Is something broken? | Stop further changes to the affected component. Preserve the existing pointers, receipts and prior versions. Review [storage recovery](rotation_recovery.md) and [monitoring](monitoring_safety.md). A return must preserve every active restriction. Real remediation, alert drills and service changes require approval. |

The [intake policy](intake_safety.md) and [January safeguards](followup_checks.md) also remain in force. Keep the private repositories separate. Record dated evidence and verify the zero-cost limit before proposing an operational change. Neither an operator command nor a scheduled job authorizes contact with the City.

<details>
<summary>Earlier runbook retained for history only. Its schedule, commands and remedies are superseded.</summary>

> **Review branch update, 24 December 2026.** The [candidate and rollback procedure](candidate_review.md), [monitoring disclosure rules](monitoring_safety.md), [intake policy](intake_safety.md) and [January check](followup_checks.md) supersede conflicting instructions below. Current bundles require verified private storage. The old public upload, raw output retention and backfill procedures are retired. No owner approval for deployment or activation is implied.

How to run, check, change and undo things once the service is set up. Setting it up is in `deployment.md`.

**Status on 24 December 2026:** a staging copy is deployed and refreshes itself on a schedule. It is operated from the private repository `boston-311-state`, and the section "Staging" below says how. Production is not deployed and not authorized. Where this runbook names the workflow "Scheduled jobs" of this repository, that is the plan for production: on staging the same commands are run by "Refresh staging data" and "Operate staging" in the private repository.

## The parts

| Part | What it is | Where it runs | What it keeps |
|---|---|---|---|
| Pages | plain files, built by `deploy/build_static_site.sh` | a static host | nothing |
| API | `b311/serving`, one container | a web host | nothing. It loads a signed bundle and answers from memory |
| Daily job | `python -m b311.ops daily`: fetch the City's file, check it, register new cases, store their forecasts, score old ones, raise alerts, build and publish a bundle | GitHub Actions | the state |
| State | case registry, forecast log, bundles in service, alerts, run records | a release of the private repository, encrypted | everything the loop remembers |
| Bundle | hashed model files with signed active and fallback pointers | a verified private model release | internal state and small groups must stay private |

The API never talks to the City and never runs a job. The jobs never serve a request.

## Where to look

| To see | Look at |
|---|---|
| Whether the site answers, and how old its data is | `<API address>/readyz` and `<API address>/api/v1/freshness` |
| Alerts, accuracy by week, recent job runs, what is in service | the operator page, `<API address>/ops`, with the administrator token |
| Whether the last run passed | this repository, Actions, "Scheduled jobs" |
| Job receipts | the private state release keeps the command, exit code and failure class. Detailed output and traceback text are discarded. |
| Whether the daily job has been calling in | the check on Healthchecks.io |

A run's page in the Actions tab says only how a command ended. What it printed is kept on the private repository, because the run pages of a public repository are public.

## Commands

Everything is started the same way: Actions, "Scheduled jobs", Run workflow, pick a command, fill in the fields it names. A run takes the newest stored state, runs one command, and stores a new state. The daily job runs by itself at 09:40 and 13:40 Boston time.

| To do this | Command | Fields |
|---|---|---|
| Start the loop (once) | `start` | recipe |
| Refresh now | `daily` | |
| See what is in service, open alerts, recent runs | `status` | |
| Check that a failed run reaches you | `test-alert` | the run is marked failed on purpose |
| Read accuracy by opening week | `weekly-report` | |
| Show counts instead of a forecast for one issue type | `limit` | service, reason, by |
| Give it its forecast back | `restore` | service, reason, by |
| Train a challenger and compare it | `train-candidate` | name, recipe |
| Promote or decline a challenger | `approve` or `decline` | name, by, reason |
| Go back to the bundle that was in service before | `rollback` | reason |
| Put a named earlier bundle back | `activate` | bundle_id, reason |
| Stop and restart the scheduled runs | `pause`, `resume` | reason |

Three things a command cannot do, by design. It cannot bundle a recipe other than the one the final evaluation released. It cannot lift a hold the evaluation placed (Illegal Graffiti): `restore` lifts only a hold an operator added. And it cannot create the public release.

`limit` and `restore` take effect at the next daily run. To apply one now, run `daily`. To undo a hold use `restore`, not `rollback`: a hold is a standing instruction and the next daily run applies it again.

## When an alarm reaches you

There are two alarms. **GitHub emails you** when a run crashes or ends with a critical alert open. **Healthchecks.io emails you** when a day passes without a completed daily run.

| What arrived | What it means | First thing to do |
|---|---|---|
| Healthchecks.io: the check is down | no daily run completed for a day. The schedule was switched off, GitHub dropped the runs, the jobs are paused, or every run failed | Actions tab. If the workflow shows as disabled, enable it. If the jobs are paused, `resume`. Otherwise open the last run |
| GitHub: "The job failed" at "Load the stored state" | the private repository could not be read | in the plan for production, most often an expired token: make a new one and replace the secret `B311_STATE_TOKEN`. Staging has no such token, its runs use their own |
| GitHub: "The job failed" at "Check that the keys..." | a secret is missing, or the storage cannot be written to | the message names which |
| GitHub: "The job failed" at "Publish the signed bundle" | the public release is missing or cannot be written | the state is already saved. The next run publishes |
| GitHub: "The job failed" elsewhere | the command crashed | the run's page names the kind of error. The full text is in the newest `output-...` file on the private repository. The stored state was left as it was |
| GitHub: "Critical alert open" | the job ran, and one of the alerts below is open | the operator page lists it with its limit and what to do |

| Alert | What it means | First thing to do |
|---|---|---|
| `refresh_rejected` | the City's site could not be read, its file was incomplete, or its layout or clock changed. The run's output says which. Nothing was replaced | if the site was down, nothing: the next run tries again. Otherwise compare the file's header with `b311/raw_schema.py`. The service keeps its last bundle |
| `source_stale` | the newest event in the City's file is over 48 hours old | check Analyze Boston. The site shows a notice after 48 hours and stops forecasting after 96 |
| `job_failed` | the previous run crashed | read that run's output on the private repository |
| `release_check_failed` | a new bundle failed its checks and was not put in service | read the run's output. The previous bundle keeps serving |
| `service_unreachable` | the site did not become ready within four minutes | Render's dashboard. A sleeping service wakes in about a minute, so this is a real outage or a suspension |
| `service_behind` | the site answers from data more than 36 hours old: it has stopped loading new bundles | the operator page shows the reason. Usually the signing key on Render differs from the one in GitHub |
| `calibration_off` | over at least 1,000 requests, forecasts are more than 0.08 from what happened | read the weekly report by service. Consider `rollback`, which is your decision |
| `service_off` | one issue type with 200 or more requests is more than 0.10 off at 7 days | `limit` it until it settles. Illegal Parking is the one to watch |
| `coverage_drop` | fewer than 80% of the week's requests got a forecast | usually a service that moved, or a new one. No action unless it lasts |
| `forecast_drift`, `calibration_drifting`, `new_categories`, `missing_fields`, `outcomes_rewritten`, `service_slow`, `service_errors` | warnings | investigate. None of them changes the model |

Drift is a reason to look. It never replaces a model. A model changes only through `approve`.

## Undo

| Situation | Do |
|---|---|
| A bad bundle is in service | `rollback` with a reason. The API follows within ten minutes |
| The rollback target is also bad | `status` lists earlier bundles. `activate` one by id |
| Something must change on the running service this minute | `POST /admin/rollback` with the administrator token returns to the bundle in memory. It holds until the job publishes another bundle or the service restarts, so follow it with `rollback` above |
| `/readyz` says `answering_from_fallback` | nothing is wrong with the answers: the service could not use the newest publication when it started and uses the one before it. The operator page says why. Start the refresh by hand, which publishes again |
| An issue type should stop showing forecasts now | `limit`, then `daily` |
| The newest stored state is damaged | Preserve it. Verify the most recent intact copy in an isolated recovery location. Reconcile the missing interval before seeking owner approval for recovery. |
| The site must go offline now | suspend the two services on Render. The jobs can keep running |
| The jobs must stop | `pause` with a reason, or disable the workflow in the Actions tab. Healthchecks.io will remind you a day later that nothing is running |

## Keys and tokens

Where each one lives and what losing it costs is in `deployment.md`. To replace one:

| Replace | How |
|---|---|
| A token (they expire) | make a new one with the same settings, replace the secret (`B311_STATE_TOKEN` in GitHub, or `B311_STATE_READ_TOKEN` on Render), delete the old one on GitHub |
| `B311_BUNDLE_KEY` | set the new value in GitHub and on Render, then run `daily`. Between the two changes the API keeps serving the bundle it has, and refuses new ones |
| `B311_ADMIN_TOKEN` | set the new value in GitHub and on Render |
| `B311_STORE_KEY` | not replaceable in place. The stored states were written with the old key. Changing it means running `start` again and losing the forecast log |
| `B311_MATCH_SALT` | never. The stored forecasts of the final evaluation are matched to their cases with it |

To open a stored state on your own PC (you rarely need to): download the `state-...tar.gz.gpg` file from the private repository, then `gpg --decrypt --output state.tar.gz <file>` and type the store key when asked.

## Run it on your own machine

```
python -m pip install -r requirements/dev.txt
python -m pytest tests/ -q                                   # about four minutes
python -m b311.snapshot refresh                              # every City file, about 2 GB, into data/snapshots
python -m b311.ops start --recipe blend_slot_curve_joint_gbm # train, register every published case, first bundle
python -m b311.ops status
python -m b311.serving.app --bundle data/ops/bundles/<folder named by status>     # http://127.0.0.1:8000
python benchmarks/service/check_service.py --base http://127.0.0.1:8000
```

On Windows use `venv\Scripts\python.exe` for `python`. Each day after that: `python -m b311.ops daily`. Its exit status is 0 when all is well, 2 when a critical alert is open, 3 when the jobs are paused, and 1 when it failed.

## Retraining

Monthly, when at least 3,000 new requests have known 7-day answers:

1. `train-candidate` with a name (for example `2027-01`) and the released recipe. The challenger is fitted as of the start of the comparison window (requests opened 35 to 7 days ago), replayed on those requests, and compared with the forecasts the model in service actually logged, and with a simple baseline.
2. Read its report on the operator page, or in the run's output. It ends with a recommendation from six checks (`evaluation_plan.md`, section 7).
3. `approve` or `decline`, with your name and a reason. Nothing is promoted without this. A promoted bundle is checked again, and the previous one returns by itself if that check fails.

A different recipe cannot be promoted this way. It needs its own evaluation on cases opened after the reserved period.

## Staging

Staging is run from the private repository `boston-311-state`. Its README has the addresses. Everything below is in that repository's Actions tab.

| Workflow | What it is for |
|---|---|
| Refresh staging data | the daily refresh. Looks for a new City file every four hours, and can be started by hand |
| Operate staging | a form for one command: `status`, `weekly-report`, `test-alert`, `limit`, `restore`, `rollback`, `activate`, `pause`, `resume`, `train-candidate`, `approve`, `decline` |
| Check deployed staging | compares the model in service with the signed release, sends paced requests, checks the operator page and the pages in a browser. Trains nothing |
| Staging site | the first build. It starts staging over. **Never use it for a refresh** |

**A refresh is not a retraining.** A refresh fetches the City's current file, registers new cases, stores their forecasts, scores old ones and rebuilds the counts in the bundle. It reuses the trees of the model in service. A new model exists only after `train-candidate`, and it serves only after `approve` by a named person with a reason.

**What a look does.** It asks the City's catalog when its live file was last replaced and asks the staging service which file it answers from. It refreshes only when the City has a file that staging does not have, or when the staging service is running without a bundle. Otherwise it stops in seconds and downloads nothing. A run started by hand always refreshes. No rule asks what time it is, because GitHub can start a scheduled run hours late. Every rule goes by the age of the data in service.

**After every publish the run starts the service's own code** with the staging host's settings and requires it to load the bundle from the release, the way a starting service does. A check from outside is not enough: it can pass on a service that loaded its bundle earlier (this happened on 24 December 2026, see the decision log, C29).

| A staging run says | It means | Do |
|---|---|---|
| "Not published yet" | the City has no newer file, and the data is one day old | nothing. The next look tries again |
| "No new City file for a day and a half" (a warning) | the City skipped a day, as it does on about one day in ten | nothing. The page warns its visitors from 48 hours |
| "No new City file for two days" (the run fails, at most once a day) | the data is over 56 hours old, which no single skipped day explains | check Analyze Boston. The page withholds forecasts at 96 hours |
| "The City's catalog did not answer" (a warning) | Analyze Boston could not be read, so nothing can be downloaded | nothing. The next look tries again |
| "Staging has no bundle" | the service was running without a bundle, and the run published it again | read the run. If "Stored bundle verified" follows, it is repaired |
| "The stored bundle cannot be loaded" | what is on the release would be refused by a starting service | start "Refresh staging data" by hand. If it fails the same way, the signing key on Render and in the repository's secrets may differ |
| "Stored archive replaced" | the stored archive had other contents than the one about to be named. It was replaced | nothing. Until staging runs the product code with the reproducible archive, every publish of an unchanged bundle says this |
| "A critical alert is open" | the daily job ran and an alert of the table above is open | the operator page lists it |
| "The staging jobs are paused" | someone ran `pause` | `resume` in the form |

`.github/workflows/staging.yml` in this repository is a rehearsal that needs no secret and publishes nothing: it keeps its files on unpublished releases of this repository and deletes them when it ends. If a rehearsal is cancelled by hand, look under Releases for a draft named `rehearsal-...` and delete it. `.github/workflows/visitor-isolation.yml` checks from two machines that two visitors of staging do not share one rate limit. It sends 385 requests to staging and starts by hand only. GitHub offers that only for a workflow on the default branch, so until this file is there the check is started from the private repository. `.github/workflows/staging-site.yml` here is superseded by the private repository's workflow of the same name.

## Dates

- **20 January 2027: the 30-day check.** Take a snapshot (`python -m b311.snapshot refresh --only new_system`), then run `python benchmarks/new_system/thirty_day_check.py` on the PC that holds `data\ops\match_salt`. It refuses to run earlier, writes its result once, and applies the rule written in `final_evaluation.md`. If it passes, the 30-day label goes. If it fails, the 30-day figure goes. Then run `python -m b311.holdout`, which rewrites `b311/release_floor.json` from the result, and commit both files. The next bundle follows them.
- **23 March 2027: the read-only token that Render uses for staging expires.** Before then, make a new fine-grained token with the same settings (only the private repository, Contents read-only), set it as `B311_STATE_READ_TOKEN` on the staging API service on Render, and delete the old one. Until it is replaced the staging service keeps the bundle it has and cannot load a new one, and the operator page loses its private summary.
- **Weekly:** read `weekly-report`.
- **Before any other token's expiry date:** replace it. GitHub emails you first.

## Things that will bite

- **GitHub switches a schedule off after 60 days without activity in a public repository.** A scheduled run is not activity. Healthchecks.io tells you within a day. Re-enable the workflow in the Actions tab. Any push resets the clock. GitHub states this rule for public repositories, so it concerns production's schedule here and not staging's, which is in a private repository.
- **Scheduled runs can be hours late, or dropped.** On 24 December 2026 two began seven hours late and two had not begun after three hours. That is why staging looks every four hours and judges by the age of the data. If Healthchecks.io says that nothing ran for 30 hours, start "Refresh staging data" by hand.
- **A free web host sleeps.** The pages appear at once and say the estimate service is waking up. Measured on staging on 24 December 2026 from a PC: ready 37 seconds after the first request, then 11.5 seconds for the first estimate, then under a tenth of a second. The first visitor of every five-minute step waits those 11.5 seconds, not only the first after a sleep. The branch `product/staging-reliability` computes each step's answers before it begins. Not yet measured on Render.
- **A service that restarts fetches its bundle again.** A fault in what is stored shows only then. That is why the staging runs start the service's own code after publishing.
- **GitHub counts a missing value as equal to '0' in a workflow condition.** A condition that reads a step's exit status must also ask whether the step ran. A test holds every workflow here to that.
- **Two free services share 750 hours a month on Render.** Suspend staging when it is not in use.
- **The raw City files of 22 December 2026 exist on one PC.** They are what the final evaluation ran on, and the City's file changes daily. Back up `data\snapshots`.
- **`data\ops\match_salt` on that PC** is the only copy of the key behind the stored forecasts until it is in the repository's secrets. Back it up too.
- **GitHub retires old versions of its API.** The storage code names version 2026-03-10 and falls back to GitHub's default if that version is refused. If storage calls start failing with "410", the constant is in `b311/github_releases.py`.

</details>
