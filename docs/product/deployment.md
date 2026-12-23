# Setting it up

What runs where, and the steps only the owner can take. Nothing here costs money. No step asks for a payment method. The facts about GitHub, Render and Healthchecks.io were read on their own pages on 22 and 23 December 2026 and can change.

**Status on 23 December 2026: nothing is set up.** No account, repository, token, secret or service described here exists yet. `release_package.md` says what has been shown without them.

## The parts

| Part | Where | Who can read it | Cost |
|---|---|---|---|
| The pages | Render static site (plain files on a CDN) | everyone | $0 |
| The estimate API | Render free web service, built from `Dockerfile` | everyone, for the read-only routes. The operator's routes need a token | $0 |
| The daily job and operator commands | GitHub Actions in this repository (`.github/workflows/jobs.yml`) | run pages are public. What a command prints is not in them | $0 |
| The signed model bundle | release `service-data` of this repository | everyone. It holds a model and counts, no case rows | $0 |
| The jobs' state, the monitoring summary, each command's output | release `service-state` of a **private** repository | the owner. The state is also encrypted | $0 |
| A watchdog for runs that never start | Healthchecks.io, free plan | the owner | $0 |

Two copies of this can exist. **Staging** is for trying everything on real hosts before anything is announced: its bundle stays on the private repository, its pages say "Staging copy", and both of its hosts ask search engines not to list them. **Production** is the public site.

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

## Steps for staging

About twenty minutes. Steps 1 to 4 can be done in one sitting, then the staging run takes about fifteen minutes by itself.

**1. A private repository.** On GitHub: New repository, name `boston-311-state`, **Private**, tick **Add a README file**, Create. The README matters: GitHub cannot attach a release to an empty repository.

**2. Two tokens that reach only that repository.** GitHub, your picture, Settings, Developer settings, Personal access tokens, Fine-grained tokens, Generate new token. Do this twice.

| | Token for the jobs | Token for the web service |
|---|---|---|
| Name | `b311 jobs` | `b311 service, read only` |
| Expiration | 366 days | 366 days |
| Repository access | Only select repositories, `boston-311-state` | Only select repositories, `boston-311-state` |
| Repository permissions, Contents | **Read and write** | **Read-only** |
| Everything else | leave as it is | leave as it is |

GitHub shows each token once. Paste the first into step 3 and keep the second for step 5. GitHub emails you before a token expires. An expired token stops the daily job with a clear message and loses nothing.

**3. Secrets and one variable in this repository.** Settings, Secrets and variables, Actions.

- Tab **Secrets**, New repository secret, five times: `B311_STATE_TOKEN` (the first token), `B311_STORE_KEY`, `B311_BUNDLE_KEY`, `B311_ADMIN_TOKEN` (three random values, made as shown above), `B311_MATCH_SALT` (the content of `data\ops\match_salt`). Keep `B311_BUNDLE_KEY` and `B311_ADMIN_TOKEN` at hand for step 5.
- Tab **Variables**, New repository variable: `B311_STATE_REPO` with the value `<your GitHub name>/boston-311-state`.

**4. The staging run.** The workflow "Staging site" runs when its file changes on the working branch. It checks that it can write to the private repository, trains on the City's current files, runs the daily job once, and stores the state and the signed bundle on the private repository as `staging-state` and `staging-data`. Nothing reaches this repository's releases.

**5. Two free services on Render.** Go to render.com and sign in with GitHub. When GitHub asks which repositories Render may see, choose only this one. Then: New, Blueprint, this repository, branch `product/boston-311`, and in **Blueprint Path** type `deploy/render.staging.yaml`. Render lists two services and asks for four values:

| Render asks for | Give it |
|---|---|
| `B311_STATE_REPO` | `<your GitHub name>/boston-311-state` |
| `B311_STATE_READ_TOKEN` | the second token |
| `B311_BUNDLE_KEY` | the same value as in step 3 |
| `B311_ADMIN_TOKEN` | the same value as in step 3 |

Deploy Blueprint. If Render offers to add a payment method, skip it: without one, Render pauses a service that goes over the free amounts instead of charging.

**6. Tell the repository where staging lives.** Render shows an address for each service, ending in `.onrender.com`. In this repository's variables add `B311_STAGING_API_URL` (the address of `b311-staging-api`) and `B311_STAGING_SITE_URL` (the address of `b311-staging`). The addresses are not secrets. From then on each staging run also waits for the service to load the new bundle and checks both from outside, the page in a real browser.

## Steps for production, after the release package is approved

**7. Merge `product/boston-311` into `main`.** GitHub runs a schedule only from the default branch.

**8. A watchdog.** At healthchecks.io: sign up, Add Check, name `Boston 311 daily job`, schedule Simple, Period 1 day, Grace 2 hours. Copy the ping address into a sixth repository secret, `B311_HEARTBEAT_URL`. The job calls it after each completed daily run. If a whole day passes without a call, Healthchecks.io emails you. That is the only thing that can notice a schedule GitHub has switched off.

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
| GitHub runs a schedule only from the default branch, can run it late, and can drop a run when it is busy | Two runs a day. A run that finds the same City file changes nothing |
| GitHub switches a schedule off after 60 days without activity in the repository. The jobs create none, because they never commit | The watchdog emails you within a day. Re-enabling is one click in the Actions tab |
| A failed run emails one person: whoever last changed the schedule in `jobs.yml` | That is the owner |
| Fine-grained tokens expire, at most after 366 days | GitHub emails you first. Step 2 again, then replace the secret |

## Taking it down

| To | Do |
|---|---|
| Take the site offline | suspend the two services in Render's dashboard. At once |
| Stop the jobs | run the command `pause` with a reason, or disable the workflow in the Actions tab |
| Remove what is public | delete the release `service-data` and the Render services |
| Remove everything | also delete the private repository, the two tokens, the repository secrets and the Healthchecks.io check. This repository's code and history are unaffected |
