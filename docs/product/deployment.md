# Deployment review

**No activation or production deployment is approved.** The project is private. The earlier staging API is suspended and the staging writer is paused. A separately hosted static page can remain reachable. An unlisted URL and a no-index setting do not restrict access. Never return the earlier build to service to test a connection.

- Check the [current runbook](runbook.md) first. The [integration candidate](resident_integration.md) requires a matching API, static page, reader and verification job. The current private review pin predates that candidate.
- The existing collector is independent. A future cross-repository checkout needs owner-reviewed read access to the project at its approved revision. Keep credentials scoped to their respective task. No new reader is provisioned here.
- Verify the latest encrypted state by independent restore and the two signed pointers by cold read. Require the [operational evidence](operator_evidence.md) before any real signal. Recheck host restrictions, cold and concurrent performance, visitor separation and the available free allowance. Do not buy capacity or expand retention.
- No setup, deletion, account change, live test or rollback is authorized by this document. Earlier host assumptions may have changed.

<details>
<summary>Earlier deployment proposal, retained for historical review only. Do not execute its setup or removal steps.</summary>

What runs where, and the steps only the owner can take. Nothing here costs money. No step asks for a payment method. The facts about GitHub, Render and Healthchecks.io were read on their own pages on 22 and 23 December 2026 and can change.

**Status on 24 December 2026.** A staging copy exists and runs. The owner set it up on 23 December, in a different and better way than the steps this document used to give, and the section "Staging, as it is set up" below describes what is there. Production does not exist and is not authorized: nothing is merged into `main`, no model is public, and the steps for it further down are a plan.

## The parts

| Part | Where | Who can read it | Cost |
|---|---|---|---|
| The pages | Render static site (plain files on a CDN) | everyone | $0 |
| The estimate API | Render free web service, built from `Dockerfile` | everyone, for the read-only routes. The operator's routes need a token | $0 |
| The daily job and operator commands | GitHub Actions in this repository (`.github/workflows/jobs.yml`) | run pages are public. What a command prints is not in them | $0 |
| The signed model bundle | release `service-data` of this repository | everyone. It holds a model and counts, no case rows | $0 |
| The jobs' state, the monitoring summary, each command's output | release `service-state` of a **private** repository | the owner. The state is also encrypted | $0 |
| A watchdog for runs that never start | Healthchecks.io, free plan | the owner | $0 |

The table is the plan for production. Two copies can exist. **Staging** is for trying everything on real hosts before anything is announced: its bundle stays on the private repository, its pages say "Staging copy", and both of its hosts ask search engines not to list them. **Production** is the public site.

## Staging, as it is set up

Staging differs from the table above in where its jobs run and what they write with.

| Part | Where | Note |
|---|---|---|
| The jobs | GitHub Actions in the **private** repository `boston-311-state`. Its workflows check out this repository at one reviewed commit | run pages and logs are private |
| What the jobs write with | the run's own token, which GitHub makes for each run and withdraws when it ends | nothing that can write outlives a run. There is no long-lived write token |
| The state and the signed bundle | two releases of that private repository, `staging-state` and `staging-data` | nothing of the model is public |
| The keys | secrets of the private repository. This repository holds no staging secret | staging has its own keys and its own key for case identifiers. They are never the evaluation's |
| The pages and the API | two free services on Render, made from `deploy/render.staging.yaml` on the branch `product/boston-311` | Render reads the private repository with a read-only token that reaches nothing else and **expires on 23 March 2027** |
| The watchdog | a check on Healthchecks.io that expects a call after each completed refresh | set up on 24 December 2026 |

How it runs day to day (the schedule, the operator form, what a failed run means) is in the private repository's README and in `runbook.md`. Three things to know when changing it:

- **Render was connected through the public address of this repository.** It does not learn of a push. After a change to the branch, deploy by hand in Render's dashboard and check which commit is running.
- **The workflows in the private repository name one commit of this repository.** A change to the jobs' code reaches staging only when that commit is changed there, after review.
- **`.github/workflows/staging-site.yml` in this repository is superseded.** It was written for the earlier plan, in which this repository held the staging secrets. It does nothing without them and is kept only until the plan for production is revised.

## Keys

Five secret values and where each one goes. Make each on your own PC and paste it straight into the settings page it belongs to. Never paste one into a chat, an email or a file in the repository.

| Name | What it does | Goes into | If it is lost |
|---|---|---|---|
| `B311_STATE_TOKEN` | lets the jobs write to the private repository | GitHub secrets of this repository | make a new token |
| `B311_STATE_READ_TOKEN` | lets the web service read the monitoring summary (and, on staging, the bundle) | Render | make a new token |
| `B311_STORE_KEY` | encrypts the jobs' state | GitHub secrets | the stored states cannot be opened. Run `start` again. The forecast log before that is gone |
| `B311_BUNDLE_KEY` | signs bundles. The web service refuses a bundle signed with anything else | GitHub secrets and Render, the same value | set a new one in both places, then run `daily` |
| `B311_ADMIN_TOKEN` | opens the operator page | GitHub secrets and Render, the same value | set a new one in both places |
| `B311_MATCH_SALT` | the key behind case identifiers. It must be the content of `data\ops\match_salt` on the PC that ran the final evaluation | GitHub secrets | the stored forecasts can no longer be matched to what happened, including the 30-day check of 20 January |

To make a random value without showing it on screen, in PowerShell:

```powershell
python -c "import secrets; print(secrets.token_hex(32))" | Set-Clipboard
```

It is now on the clipboard. Paste it where it goes, and into your password manager if you need it a second time. For the last key:

```powershell
Get-Content data\ops\match_salt | Set-Clipboard
```

## Steps for production, after the release package is approved

**Not authorized, and to be revised first.** These steps were written on 23 December for the earlier plan: the jobs in this public repository, the keys as its secrets, and a token made by hand that can write to the private repository for up to a year. Staging was then built without such a token, with the jobs in the private repository. Production should follow that arrangement, and these steps should be rewritten for it before anyone takes them. The step numbers are kept because other documents refer to them. Steps 1 to 6 were the earlier steps for staging and no longer exist.

**7. Merge `product/boston-311` into `main`.** GitHub runs a schedule only from the default branch.

**8. A watchdog.** At healthchecks.io: sign up, Add Check, name `Boston 311 daily job`, schedule Simple, Period 1 day, Grace 12 hours, because GitHub can start a scheduled run hours late. Copy the ping address into a sixth repository secret, `B311_HEARTBEAT_URL`. The job calls it after each completed daily run. If a whole day passes without a call, Healthchecks.io emails you. That is the only thing that can notice a schedule GitHub has switched off.

**9. The public release, by hand.** This is the decision to put the model in public, so no job can take it. On this repository: Releases, Draft a new release, tag `service-data`, title `Service data`, untick "Set as the latest release", Publish. It is empty for now. Without it the jobs refuse to publish and say so.

**10. The first start.** Actions, "Scheduled jobs", Run workflow, command `start`. It trains on the City's current files, registers every published case, stores the first state on the private repository, and attaches the signed bundle and its pointer to the release of step 9. About fifteen minutes.

**11. The public services.** On Render: New, Blueprint, this repository, branch `main`, Blueprint Path left empty (it uses `render.yaml`). Give the same four values as in step 5. Then set the repository variable `B311_SERVICE_URL` to the address of `boston-311-api`, so the daily job checks the site from outside.

**12. Check that an alarm reaches you.** Run the workflow with the command `test-alert`. The run is marked failed on purpose and GitHub emails you. On Healthchecks.io, the check shows its first ping after the next daily run.

## What the free plans mean in practice

| | Consequence |
|---|---|
| Render puts a free web service to sleep after 15 minutes without a visitor, and takes about a minute to wake it | The pages are on the static site, so they appear at once. The page says the estimate service is waking up and keeps trying for 100 seconds |
| Render allows 750 hours a month of free running time, for all free web services together | One service can run all month. Staging and production together cannot both be awake all month. Suspend staging once production is live |
| Render includes 5 GB of outbound traffic a month. Without a payment method it pauses the services for the rest of the month when that is used up | One visit with one estimate is 84 kB, or 19 kB if the host compresses it. That is between 60,000 and 260,000 visits a month |
| Render says free services are not for production | This is a student project with few visitors. The page says what it is |
| GitHub runs a schedule only from the default branch, can run it late, and can drop a run when it is busy | Staging looks every four hours, so that a late look is as good as a punctual one. A look that finds no newer City file stops in seconds and downloads nothing. **The production schedule in `jobs.yml` still assumes punctual runs and must be revised first** |
| GitHub switches a schedule off after 60 days without activity in a **public** repository. Its pages state this rule for public repositories only | Staging's schedule is in a private repository. For production, in this public one, the watchdog emails you within a day and re-enabling is one click in the Actions tab |
| GitHub includes about 2,000 minutes a month of standard runners for an account's **private** repositories, together. Without a payment method it stops running workflows at that amount and does not bill | Staging uses 240 to 400 of them. The research repository uses the same allowance. Both together had used 57 by the morning of 24 December, counted from the runs' own times. GitHub emails the account at 90% and at 100% if "Included usage alerts" is on in the billing settings |
| A failed run emails one person: whoever last changed the schedule in the workflow file | That is the owner |
| Fine-grained tokens expire | Render's read-only token for staging expires on 23 March 2027. GitHub emails you first. Make a new one with the same settings and replace it on Render |

## Taking it down

| To | Do |
|---|---|
| Take the site offline | suspend the two services in Render's dashboard. At once |
| Stop the jobs | run the command `pause` with a reason, or disable the workflow in the Actions tab |
| Remove what is public | delete the release `service-data` and the Render services |
| Remove everything | also delete the private repository, the read-only token, the repository secrets and the Healthchecks.io check. This repository's code and history are unaffected |

</details>
