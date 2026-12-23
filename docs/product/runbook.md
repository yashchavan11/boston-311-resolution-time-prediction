# Operations runbook

How to run, check, change and undo things once the service is set up. Setting it up is in `deployment.md`.

**Status on 23 December 2026:** nothing is deployed and no scheduled job is registered. The commands below have run in tests, on this PC, and in rehearsals on GitHub.

## The parts

| Part | What it is | Where it runs | What it keeps |
|---|---|---|---|
| Pages | plain files, built by `deploy/build_static_site.sh` | a static host | nothing |
| API | `b311/serving`, one container | a web host | nothing. It loads a signed bundle and answers from memory |
| Daily job | `python -m b311.ops daily`: fetch the City's file, check it, register new cases, store their forecasts, score old ones, raise alerts, build and publish a bundle | GitHub Actions | the state |
| State | case registry, forecast log, bundles in service, alerts, run records | a release of the private repository, encrypted | everything the loop remembers |
| Bundle | all the API needs, as hashed text files with a signed pointer | a release of the public repository | a model and counts, no case rows |

The API never talks to the City and never runs a job. The jobs never serve a request.

## Where to look

| To see | Look at |
|---|---|
| Whether the site answers, and how old its data is | `<API address>/readyz` and `<API address>/api/v1/freshness` |
| Alerts, accuracy by week, recent job runs, what is in service | the operator page, `<API address>/ops`, with the administrator token |
| Whether the last run passed | this repository, Actions, "Scheduled jobs" |
| What a command printed (the weekly report, `status`, a crash) | the private repository, Releases, `service-state`, files named `output-<time>-<command>.txt`. The twenty newest are kept |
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
| GitHub: "The job failed" at "Load the stored state" | the private repository could not be read | most often the token expired. Make a new one (`deployment.md`, step 2) and replace the secret `B311_STATE_TOKEN` |
| GitHub: "The job failed" at "Check that the keys..." | a secret is missing, or the storage cannot be written to | the message names which |
| GitHub: "The job failed" at "Publish the signed bundle" | the public release is missing or cannot be written | the state is already saved. The next run publishes |
| GitHub: "The job failed" elsewhere | the command crashed | the run's page names the kind of error. The full text is in the newest `output-...` file on the private repository. The stored state was left as it was |
| GitHub: "Critical alert open" | the job ran, and one of the alerts below is open | the operator page lists it with its limit and what to do |

| Alert | What it means | First thing to do |
|---|---|---|
| `refresh_rejected` | the City's file was incomplete, or its layout or clock changed. Nothing was replaced | compare the file's header with `b311/raw_schema.py`. The service keeps its last bundle |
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
| An issue type should stop showing forecasts now | `limit`, then `daily` |
| The newest stored state is damaged | on the private repository, in the release `service-state`, delete the newest `state-...` file. The next run starts from the one before it. Six are kept, three days of runs |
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

`.github/workflows/staging-site.yml` rebuilds a staging copy from scratch on the private repository each time its file changes, and checks the staging services from outside when their addresses are set. `.github/workflows/staging.yml` is a rehearsal that needs no secret and publishes nothing: it keeps its files on unpublished releases of this repository and deletes them when it ends. If a rehearsal is cancelled by hand, look under Releases for a draft named `rehearsal-...` and delete it.

## Dates

- **20 January 2027: the 30-day check.** Take a snapshot (`python -m b311.snapshot refresh --only new_system`), then run `python benchmarks/new_system/thirty_day_check.py` on the PC that holds `data\ops\match_salt`. It refuses to run earlier, writes its result once, and applies the rule written in `final_evaluation.md`. If it passes, the 30-day label goes. If it fails, the 30-day figure goes. Then run `python -m b311.holdout`, which rewrites `b311/release_floor.json` from the result, and commit both files. The next bundle follows them.
- **Weekly:** read `weekly-report`.
- **Before a token's expiry date:** replace it. GitHub emails you first.

## Things that will bite

- **GitHub switches a schedule off after 60 days without activity in the repository.** A scheduled run is not activity. Healthchecks.io tells you within a day. Re-enable the workflow in the Actions tab. Any push resets the clock.
- **Scheduled runs can be late or dropped** when GitHub is busy. That is why there are two a day.
- **A free web host sleeps.** The pages appear at once and say the estimate service is waking up. The first estimate after a quiet spell takes about a minute.
- **Two free services share 750 hours a month on Render.** Suspend staging when it is not in use.
- **The raw City files of 22 December 2026 exist on one PC.** They are what the final evaluation ran on, and the City's file changes daily. Back up `data\snapshots`.
- **`data\ops\match_salt` on that PC** is the only copy of the key behind the stored forecasts until it is in the repository's secrets. Back it up too.
- **GitHub retires old versions of its API.** The storage code names version 2026-03-10 and falls back to GitHub's default if that version is refused. If storage calls start failing with "410", the constant is in `b311/github_releases.py`.
