# Project record

A running log of decisions, the evidence behind them, what was run, and what is still open. Newest milestone last. Each decision names the alternative that was rejected, so the reasoning can be challenged.

## Milestone 1: repository and data audit (22 December 2026)

### State found

- Branch `main` at `d89f424`, clean, in step with the remote. No CI, no hooks, no deployment triggers. Work happens on `product/boston-311`.
- 28 existing tests, all passing before any change.
- Local raw files for 2015 to 2024, downloaded 11 March 2026: 2,550,536 rows, the raw count in the README. Processed features and 19 saved models are present locally, so the original experiment can be re-run.
- `src/data_loader.py` hardcodes resource ids for 2015 to 2024, skips files that already exist and continues past failed downloads. `scripts/02_preprocessing.py` hardcodes `range(2015, 2025)`.
- Development machine: 24 CPU cores, 31 GB RAM, one 12 GB laptop GPU. Compute costs in later sections refer to this machine.

### Decisions

**D1. New code goes in a new package, `b311/`. `src/` and `scripts/` are left untouched.**
Why: the original study must stay reproducible exactly as published. Rejected: editing `src/features.py` in place, which would make the published numbers impossible to regenerate.

**D2. Raw data is kept as immutable, content-addressed snapshots outside Git.**
Each file is stored under its SHA-256 hash. A manifest records the source, retrieval time, size, hash, row count and header. A pointer to the latest good snapshot moves only after every file passes validation. Why: the City rewrites its files in place and re-issued every historical year in September 2026. Without the exact bytes, neither a model nor a later correction to an old case can be reproduced or detected. Rejected: overwriting `data/raw/` on each download, which is what silently destroyed nothing only because the old loader never re-downloads.

**D3. A refresh fails closed.** A truncated transfer, a missing column, a file with too few rows, or a file that lost more than 2% of its rows stops the refresh and leaves the previous snapshot in place. An operator can accept a shrink explicitly. Why: in August 2026 the City's 2026 file silently lost the migrated services for about two weeks. Rejected: accepting whatever downloads, as the old loader did.

**D4. All timestamps are read as Boston wall-clock time. The new system's `+00` label is ignored.**
Evidence: hour-of-day profile of 113,518 new-system cases (peak 8 am as written, 4 am if converted), calls peaking at 10 am as written, close times peaking 7 to 11 am as written, zero cases closed before they opened. Rejected: trusting the label. That is the mistake that put the March 2026 legacy files 4 to 5 hours early.

**D5. Durations are computed on the UTC timeline.** Why: a case that spans a daylight-saving change is otherwise off by an hour. Known limit: a wall-clock time in the repeated hour when clocks go back is ambiguous; it is read as the first occurrence.

**D6. Identity is source system plus case number. No matching across systems by address.**
Evidence: 3,494,678 legacy and 113,518 new-system numbers, all unique, no overlap, no legacy case in two files. The only cross-system link is a new-system case number cited in 1,687 legacy closure notes.

**D7. Closure is classified into kinds, and a transfer is never a resolution.**
Kinds: resolved, noted, invalid, duplicate, transferred, referred, scheduled automation, unclassified. Legacy kinds are read from the fixed, system-generated opening of the closure note. The staff text after it is never interpreted, stored or shown. Rejected: the original filter on the substring "Case Noted", which misses the same outcome written as "Noted".

**D8. Free text, addresses and coordinates are not carried into the normalised data.** The product asks a resident for an issue type and a neighborhood. Nothing more precise is needed, so nothing more precise is kept.

**D9. Department, team and legacy reporting channel are not prediction inputs.** Department and team are routing outcomes that can change after a case is opened, and only the final value is published. The legacy channel label differs between two versions of the same file for 41% to 53% of cases.

**D10. Final holdout: every case opened on or after Monday 23 November 2026, 00:00 Boston time.**
Fixed from intake counts before any outcome analysis. Development also hides closures recorded on or after that time. Rejected: an earlier start, which would leave the services that migrated on 5 November with no new-system history at all; and a later start, which would leave too few matured cases to test on.

**D11. The two systems share a schema. Their outcomes are not pooled in one model by default.**
Pooling is a hypothesis to test against a model trained on new-system data only, on identical new-system test cases. See the audit for the four reasons (closure process, category mismatch, label instability, neighborhood definitions).

**D12. The March 2026 files are preserved as an imported snapshot.** They are the only copy of the inputs the published results were computed from, and the City's current files for the same years differ in 133,000 cases added or removed and in every timestamp.

### What was run

| Command | Result |
|---|---|
| `python -m pytest tests/` before any change | 28 passed |
| `python -m b311.snapshot refresh` | snapshot `20261222T165551Z`, 17 files, 3,608,196 rows, no warnings |
| `python -m b311.snapshot verify` (both snapshots) | all hashes match |
| `python -m b311.dataset` | 3,608,196 rows normalised, schema validation passed, records hash `9cc3726424ab…` |
| `python -m b311.audit --baseline 20260311T000000Z-local-import` | 20 tables and a summary written |
| `python -m pytest tests/` | 117 passed (28 original, 89 new) |

### A test that earned its place

`test_later_events_cannot_change_the_earlier_view` builds the view of the data at 9 am, then changes everything that happens later (a different outcome for the 9 am case, a moved 4 pm arrival, a new closure) and requires the 9 am view to be identical. It failed on the first run: the view hid the later closure time but still showed the case's status as "Closed". The published status is a fact about the future. The view now derives status from what is visible at the cutoff.

### Open issues

- Source cadence is measured from one day only. Needs consecutive daily snapshots.
- The service mapping is a judgment from names and has not been validated.
- 55,405 older cases were removed by the City between March and December. The cause is not documented.
- Snow services have no history in the new system.

## Milestone 2: trustworthy benchmark and first experiments (22 December 2026)

Yash reviewed the audit, approved the direction and added seven requirements. This milestone records what each one produced. Results are in [benchmark.md](benchmark.md) and [experiments.md](experiments.md).

### Corrections to my own earlier work

Each of these was a mistake in code or text I had already written. They are listed because a record that only shows successes cannot be trusted.

**C1. Observation cutoff bug (reported by Yash).** `observed_days()` in `b311/asof.py` counted a closure as an observed event whenever it was visible in the overall view, even when it happened after that case's own `observed_until`. A case watched until day 5 that closed on day 9 was returned as "closed after 9 days". I wrote 20 tests first, covering closures before, exactly at and after both the overall cutoff and a per-case cutoff, with publication delay and both clock changes. 13 failed on the old code (`reports/engineering/observation_cutoff_bug_before_fix.txt`). The fix applies one rule everywhere: an event at time t is seen at a cutoff c only if t is strictly earlier than c, on the UTC timeline, after subtracting the publication delay. Fingerprints of every label, outcome and feature table used by the experiments were identical before and after, because the experiments always passed one overall cutoff. The bug would have bitten the legacy pooling work, which uses per-case cutoffs.

**C2. Horizon labels were biased toward quick closures.** My first labelling code kept every case whose answer was already known. Among cases opened three days ago, those that had closed had a known answer to the 7-day question and those still open did not. Whether a case counts for a horizon now depends on the calendar only.

**C3. The coverage claim in the audit was wrong in the way that matters.** I wrote that 23 established services were "ready for an estimate today" and gave their share of all cases (73%). Yash pointed out that they are 45.9% of recent requests. Verified exactly. The audit now says so, and coverage is measured on recent intake with a rule that looks at what is known on the day.

**C4. The first clock guard had a hole.** It checked the share of overnight requests and the busiest hour. A test showed that a file shifted by four hours passed. The guard now estimates the shift directly.

**C6. My all-case benchmark table leaked the outcome.** In experiment F, training cases the population rule kept got out-of-fold category statistics and the others got the plain training-set statistic. The two differ in the last digits, so a model could tell which cases had been kept, and being kept means having closed. The all-case classifiers stopped at their first tree and forecast 44% where 63% closed. The cue was a best round of zero and forecasts that fell as the horizon grew. Every training case now gets out-of-fold statistics, and a test fails if the two groups can be told apart by value.

**C7. The bundle builder could drop a day of events.** It set the data cutoff to the most recent 08:30 not later than the newest event in the file. When the newest event fell before 08:30, the cutoff slid back a whole day and everything since then was left out of the state. A check that forecasts logged in service equal a replay of the same days failed by 0.000003 and led to it. The cutoff is now the first whole minute after the newest event.

**C8. One commit message describes a change the commit does not contain.** Commit `8200dc8` says it amends the evaluation plan. The step that edited the plan had failed, and the commit went ahead with only the evidence script. The next commit, `a304706`, holds the amendment and says so. History was not rewritten.

**C5. The as-of view exposed the published status.** Recorded under Milestone 1. Repeated here because it is the same family of error as C1: a field that looks static and is in fact a fact about the future.

### Decisions

**D13. Experiments use rolling folds that imitate deployment.** Eight training dates two weeks apart, each followed by 14 days of forecasts made with only the information published at the time. Rejected: one train/test split, which cannot show how a method behaves while services are still arriving; and random splits, which let a model learn from the future.

**D14. The primary metric is the mean Brier score over the 1-, 3- and 7-day questions.** Fixed before the first comparison was run. Rejected: error in days on closed cases, the original study's metric, because it is undefined for cases that never close and rewards a model for ignoring them. Durations are still reported, capped at 7 and 30 days so that every case counts.

**D15. Differences are judged by a paired bootstrap over calendar weeks.** Cases in the same week share weather, backlog and staffing. Resampling cases one by one would make intervals too narrow and call noise a finding.

**D16. A request is answered only when its service has enough recent history on that day.** At least 100 cases old enough for each of the 1-, 3- and 7-day questions, and at least 30 cases a month old. Evidence: the gap between forecast and outcome is 0.02 with 300 or more cases of support, 0.04 to 0.06 with 100 to 299, 0.06 to 0.11 with 30 to 99, and 0.09 to 0.19 below 30. Rejected: the fixed tiers of the audit, which rewarded services for having migrated early; and answering everything, which is what a model does by default and is wrong by up to 0.6 for a single service. Limitation: the month-old requirement rests on six services and holds back one, Illegal Parking, that was in fact forecast well in its first month.

**D17. Coverage is reported next to accuracy, every time.** Under D16, 90.3% of requests since 23 November would be answered. In development the figure ranged from 56% to 97% by fold, and fell to about 20% for five weeks after the June 2026 migration. A model that looks accurate because it answers only the easy requests is not better.

**D18. A simple counting model refreshed daily is the baseline to beat.** One closing curve per service, recomputed whenever the City publishes. In round 1 it scored 0.1167 against 0.1206 for boosted trees fitted once per fold, and it was better calibrated (slope 0.93 to 1.04 against 0.67 to 0.84). Rejected as a conclusion: "the simple model wins". The boosted model was handicapped by being frozen for two weeks during migrations, and it has the one input, time of filing, that the counting model lacks and that the ablation shows is worth 11%.

**D19. Legacy history is used only through a model that knows which system a row came from.** Pooled by plain counting it makes forecasts worse (+0.0050). As rows with a source flag in the boosted model it improves them by 5.4% (interval −0.0122 to −0.0026), and by 31% for services in their first month in the new system. The restrictions from D11 are enforced in code and tested: mapped types only, no transfers as closures, and no legacy outcome after the service migrated or its closure recording broke.

**D20. The new-system clock reading stays an assumption, and the pipeline refuses data that contradicts it.** D4 rested on the hour-of-day profile alone. It now has two further checks that do not use that profile: 1,332 legacy cases closed with a note citing the new-system case that replaced them (the replacement was opened a median of 2.6 minutes before the legacy closing as written, four hours before it under a UTC reading, and in 37% of pairs before the original case existed), and online street light reports, which peak at 5 pm in winter and 9 pm in summer as written. The City's data dictionary shows `+00` and names no zone, so nothing published settles it. Rejected: treating the question as closed. A build now stops if a timestamp carries an unexpected offset label, if a file's hour-of-day profile fits the verified one best at a shift of more than two hours, or if legacy close times stop matching the times printed in closure notes. All 17 current files pass; all ten March 2026 copies, which were four hours early, are refused.

**D21. A wrong clock would be invisible in the accuracy numbers, which is why it is guarded instead of monitored.** Rebuilt under the UTC reading, the daily service curve scores 0.11679 against 0.11673 and the boosted model 0.1218 against 0.1206, both within noise. But 23.7% of the boosted model's 7-day forecasts move by more than five points. The damage is to individual forecasts and to what "8 am" means, not to an average.

**D22. The legacy timestamp error is explained exactly, not approximately.** Compared with no rounding, 99.98% of 2,495,131 opening times in the March files equal the re-issued value shifted by exactly the Boston-to-UTC offset for that date, to the microsecond or with a sub-second remainder that the March files had cut off. The 455 exceptions are all within one minute.

**D23. The benchmark ablations compare like with like.** Runs A to E are scored on the 403,795 test cases present under all three inputs, with three seeds each and a paired bootstrap over 106 weeks. The GPU is not bit-reproducible (the same configuration gave 2.669 and 2.673), so differences under about 0.01 days are treated as none. Rejected: comparing each run on its own test set, which mixes a change of cases with a change of method.

**D24. "Corrected" means the smallest change that removes the leak.** For category statistics that is an out-of-fold value for training rows, with the study's design otherwise untouched. Rebuilding the statistics in strict time order is reported as a separate variant, because it also changes the design and costs 0.05 to 0.08 days for a reason unrelated to leakage (thin history in the first training years). Rejected: calling the time-ordered version "the corrected implementation", which would have reported a 2% loss as the price of fixing a leak that in fact cost 0.2%.

**D25. A benchmark that cannot score an unclosed case is scored on capped time instead.** Time to closure capped at 30 or 90 days is defined for every case, as is "closed within h days". On all 614,547 cases opened in 2023 and 2024, the corrected closed-only model is off by 15.8 days capped at 90, against 3.2 on the cases its own rule keeps. Learning from every case cuts the capped error by 45% and the 7-day Brier score by 58%. This is the evidence for the product's target, measured on the study's own data and inputs.

**D26. The original implementation is preserved unchanged.** `src/` and `scripts/` are untouched. The ablations run the study's code as it is and compute corrected inputs beside its outputs. A re-implementation of its category statistics matches its saved values to 1e-13, which is what licenses the comparison.

**D27. The model taken to the final evaluation is the average of the time-slot counting curve and trees trained jointly on both systems.** Chosen by a rule committed before the comparison produced a result (`b654ea5`): at least 2% better than the daily service curve with a week-block interval below zero, better in 6 of 8 folds, calibrated at 1, 3 and 7 days, no worse at 30 days or on answered requests. It is the only one of sixteen challengers that passes: 0.1134 against 0.1167 (−2.9%, interval −0.0046 to −0.0022), better in all eight folds. Rejected: the joint trees alone (2.3% better and overconfident, slope 0.83 at 7 days), and the time-slot curve alone (1.0% better, under the bar).

**D28. Of five ways to use legacy history, joint training with a source input is used.** Pooled without the input it helps almost as much (2.0% against 2.3%) but has to assume both systems close cases at the same speed, which they do not in the first half day. Pretraining then adapting gives no reliable gain and is overconfident. Legacy curves as priors help new services and little overall. Rejected as a use of the result: answering unsupported requests. Legacy history takes their error from 0.218 to about 0.19, still far from the 0.117 of an answered request.

**D29. Ranges are read off the closing curve, not from a separate quantile model.** A conformalized quantile model covered 75% where it promised 80% and lost on every measure. It cannot learn from the most recent month, and its adjustment is fitted before the period it is used in.

**D30. A weekly challenger, promoted only with approval.** Refitting the trees weekly instead of every two weeks is worth 0.3%, most of it right after a migration, and costs about a minute.

### Things I expected and did not get

- I expected the leak corrections to raise the benchmark error and show that 2.669 was flattered. They lowered it slightly (2.635). The leak that could have inflated the score, department velocity, had been cancelled by an alignment bug in the same function.
- I expected statistics rebuilt in strict time order to do at least as well as the published ones. They are 2% worse on the common test cases, and better only where the test population itself changed.
- I expected trees that start from the counting baseline to combine the strengths of both. They are slightly worse than the baseline (0.1174). A plain average of two separately fitted models does better than the clever construction.
- I expected a quantile model to give the best ranges. Its first version said "30 days" as the upper estimate for everyone, because it started at a cap that more than a tenth of cases reach. After the fix it is still the worst option.
- The month-old requirement in the support rule holds back requests that turned out to be easy: limited requests score 0.099 under the reference against 0.117 for answered ones, mostly illegal parking in its first month. The rule was fixed before this was known and is left alone for the release.
- Correcting the boosted model's overconfidence with an adjustment learned on earlier folds made it slightly worse. An adjustment learned before a migration does not fit the weeks after it.
- System-state inputs (open cases, recent arrivals and closures) add nothing measurable to the boosted model. I had expected backlog to matter.
- The boosted model is no worse without the service name, because the state inputs already describe the service. That is a warning about redundancy, not a reason to drop the name.

### Open issues

- Rounds 1 and 2 were run before the harness was committed. The ledger marks them. Finalists are rerun from committed code.
- The reliability rule for legacy request types uses all development data to date the moment closure recording broke. Measured fold by fold: one mapped request type (Abandoned Bicycle) in one fold of eight is dated with hindsight, and no service start date is. The effect on the comparison is negligible, and in production the rule can only use the data that exists on the day.
- The service mapping is still a judgment from names.

## Milestone 3: the service, the monitoring loop and the reserved period (22 December 2026)

Code: `b311/recipes.py`, `b311/training.py`, `b311/bundle.py`, `b311/release.py`, `b311/serving/`, `b311/ops/`, `b311/holdout.py`, `benchmarks/new_system/final_evaluation.py`. Commits `efafcde` (service), `234a75a` (monitoring loop), `a68e8be` (evaluation script). Reports: `reports/simulation/`, `reports/final_evaluation_rehearsal/`.

### Incident I1: a trial run used reserved data

**What happened.** On 22 December 2026 at 15:36 Boston time I tried the operator commands (`python -m b311.ops start`, `daily`, `test-alert`, `status`) on the full latest snapshot, in a scratch folder under `outputs/`. `start` builds a bundle from the whole file. So for a few seconds a bundle existed whose closing counts included cases opened on or after 23 November and what happened to them. The final evaluation had not been run. D10 reserves those cases, and the plan says their outcomes are not used for anything before it.

**What was read.** The commands printed the number of cases registered (113,518), the bundle's identifier and hashes, the age of the data (7.1 hours), zero stored forecasts, no score and no alert. No closing rate, curve, score or comparison for the reserved period was displayed. I did not open the bundle's files.

**What was done.** Both scratch folders were deleted 11 seconds later, before any other command ran. The bundle was for the reference model (one closing curve per service), which has no fitted parts.

**What it could have influenced.** Nothing that decides the evaluation. The selection rule (`b654ea5`) and the release criteria (`f6b6a42`, `a304706`) had been committed about 50 minutes earlier. The strategy comparison that picked the model reads only records from before 23 November, because every fold hides later records first, and its table is produced by a script. One change was made afterwards: the fix to the quantile model (D29), which came from a diagnostic on a development fold. The quantile model was not selected.

**What it does break.** The statement "no outcome of the reserved period is used before the evaluation" is no longer literally true. Aggregates of those outcomes sat on disk for 11 seconds. I am recording it so that the final evaluation is read with that knowledge.

**What changed.** `b311/holdout.py` adds a lock. The commands that fit, forecast or score (`python -m b311.ops` and `python -m b311.release`) refuse data that reaches past 23 November until the final evaluation has written its unlock log, and the evaluation script writes that log before it reads a reserved outcome. With the lock in place the trial command stops with an explanation. Eight tests cover it (`tests/test_holdout_lock.py`). Limit: the lock guards the command line. Someone calling the library functions from a Python prompt is not stopped.

### Corrections to my own earlier work

**C9. A commit message misreads the split by kind of forecast.** Commit `234a75a` says that reporting forecasts made before the outcome was known together with those made after "would flatter the model". That is wrong. The City publishes once a day, so the job first sees a case about 20 hours after it was opened (median 20.5, 90th percentile 26.2 in the replay), and 55% are already closed by then. The cases still open at first sight are the slow ones, and the cases already closed are the quick ones. Scored apart they give 0.222 and 0.072, with one-day calibration gaps of about +0.2 and −0.13. Both are artefacts of splitting on something that depends on the outcome. **Neither is the model's accuracy. The combined figure (0.144 in that replay) is the fair one**, and it is fair only because every forecast is computed from the bundle that was in service when the case was opened, whose hash is stored with the forecast. The split is kept because it measures the selection, which the brief asks for, and because a forecast logged after its outcome was published must never be called a live prediction. Alerts use the combined figure.

**C10. A second rollback returned to the bundle just withdrawn.** Found in the first full replay. After a rollback, the pointer still named the withdrawn bundle as "previous". `rollback` now clears it and records what was withdrawn, and `activate` can return to any stored bundle by its identifier. A test covers it.

**C11. Drift was announced after two days of history.** The stability index compared the last 7 days of forecasts with a reference period that could be 2 days long. The rule now needs at least 14 reference days.

**C12. The form's error message could not be read.** It sat below the issue field, exactly where the suggestion list opens when the field gets focus. Found in the browser at phone width. It now sits above the field, with a test on the order.

**C13. Browsers kept old pages.** Pages and scripts were served without cache instructions, so a browser reused an old script after a change. They are now served as "check before reuse", and API answers as "never store".

### Decisions: the service

**D31. A bundle is text files with a manifest of hashes. Nothing pickled.** The state of the system, the closing curves, the list of issue types and the evidence shown beside an estimate are JSON. Trees are in LightGBM's text format. Loading checks every file's hash, the time bins and the list of inputs, and refuses a bundle on any mismatch (eight kinds of damage are tested). Why: a pickle can run code when it is loaded, and a bundle travels from a job to a public service. The original study's `models/` are pickles, which is fine on one laptop and not here. Cost: about one second to build and load.

**D32. A model is a recipe with two parts: one recounted every day, one trained less often.** The closing curves and the state of the system are recounted from each new City file. The trees are carried forward unchanged until a challenger is approved. Why: the daily service curve was the baseline to beat because it is fresh (D18), and freshness should not need a retraining. Consequence: "trained on" has two dates, and the methodology page shows both.

**D33. The data cutoff is the first whole minute after the newest event in the file** (C7). Rejected: the scheduled 08:30, which could drop most of a day when the file was late.

**D34. A live service uses the one state it holds for every request.** In replay, the publication schedule decides which day's file a request could have seen. The two agree whenever a file is put in service at the scheduled time. Why: a bundle activated before noon went looking for the previous day's state and found none.

**D35. Three answers, never a forced forecast.** An issue type with enough history gets chances by horizon and a range. One with some history gets counts of what has happened so far, labelled as not a forecast. One with too little gets no number. Why: D16 and the evidence behind it.

**D36. The answer is a set of chances, in everyday words, with no single date.** "About 3 in 10 cases like this are closed within 7 days", bars for 1, 3, 7, 14 and 30 days, and a range for 8 in 10 cases. A typical duration appears only when at least half of similar cases close within 30 days. Why: chances at fixed horizons are what the evaluation measures, and a date would promise something the data cannot support.

**D37. Stale data is announced after 48 hours, and no forecast is given after 96.** From the evaluation plan, section 7. The City's file is daily, so 48 hours means two missed updates.

**D38. Nothing a visitor chooses is stored.** Logs hold the route, the status and the time taken. Counters hold how many answers of each kind were given. The rate limit keys on a salted hash of the address, with a salt made at start and kept only in memory. Limit: the hosting company can keep its own access logs, and the request is a GET whose address carries the two choices. Both choices come from fixed public lists. The methodology page says this.

**D39. The service pulls its bundle and checks a signature.** The job writes an archive and a pointer signed with a key both sides hold. The service fetches the pointer over HTTPS, checks the signature, the size and the archive hash, unpacks only expected file names into a fresh folder, and loads it through the checks of D31. Any failure leaves the current bundle serving. Rejected: pushing files to the host, which would put host credentials in the job; and baking the model into the container image, which would turn a daily refresh into a daily deployment. Limit: the key is shared, so whoever holds it can sign.

**D40. Answers are precomputed for every issue type and neighborhood every five minutes.** With 20 requests at once, 95 in 100 answers took 1,159 ms when each was computed alone and 129 ms from the table. The budget is 250 ms. Cost: an answer can use a clock up to five minutes old, which matters only at the edge of a time slot.

**D41. Administrator routes are closed unless a token is configured, and the token is compared in constant time.** The operator page sends the token in a request header and never writes it to the browser's storage.

### Decisions: monitoring and retraining

**D42. Two streams of measurement that never meet.** Real cases from the City's file are forecast and later scored. Visits to the form are counted and timed, never stored, scored or trained on. Why: a person trying the form may never file a case, so a visit has no outcome.

**D43. Every case is forecast once, with the bundle that was in service when it was opened, and the forecast is never edited.** Forecasts are written once per day to a file with a recorded hash, under a keyed hash of the case identifier, never the City's case number. Each carries the bundle that made it and one of three kinds: before the outcome was known, outcome already recorded when first seen, or replay. See C9 for how to read them.

**D44. The first closure seen is the one that counts.** The registry keeps it, and counts later reopenings, rewritten closures and cases that disappear from the feed. Why: a score that changes when the City edits a record cannot be audited. In the 46-day replay none of the three occurred, which says the replay window was quiet, not that they cannot happen.

**D45. A forecast is scored at a horizon only when the case is old enough for it by the calendar.** Younger cases are shown as pending, and a group with nothing old enough shows "insufficient follow-up". Why: C2.

**D46. Fifteen alert rules, each with a limit, a minimum count, a severity and a written action.** `b311/ops/quality.py` holds the table and the operator page prints it. Drift opens a warning to investigate. It never replaces a model.

**D47. A model changes only with approval.** The daily refresh of counts is automatic and checked. A challenger is refitted, replayed on the same recent requests as the model in service, and judged by six checks. Promotion needs an explicit approval, is refused against a "reject" report unless a reason is written, is followed by a check of the promoted bundle, and is undone automatically if that check fails.

**D48. The store is plain files with atomic writes, a lock per job, a run log and a pause switch.** Why: it has to live in whatever cheap durable storage the hosting allows, be readable without tools, and survive a job that dies halfway. Rejected for now: a database, which would add a service to run and pay for.

### What the 46-day replay showed (`reports/simulation/`)

The real new-system file was cut back to what it held on each day from 1 October to 16 November 2026 and passed through snapshot validation, the adapter and the daily job. Every run is labelled "simulation". 27,383 cases were first seen, 6,986 of them were seen open and closed later (836 a week or more later). 27,208 forecasts were stored in 45 files, every file matched its hash, and no case had two forecasts from one model. A truncated file ("row count fell from 65,325 to 39,541") was rejected and the previous bundle kept. A snapshot delivered twice changed nothing. The pause switch stopped the job. A worse challenger (0.199 against 0.139) was rejected and its promotion refused. A promotion whose follow-up check failed was rolled back.

This is a simulation at high speed. It shows that the code path works on real history. It is not evidence that a scheduled job has run, and none has.

### Open issues

- A strictly prospective check that is free of the selection in C9 is possible: for a case still open when first seen, score the chance of closing by each horizon *given* that it was still open at that age. That needs the forecast log to keep one more number per forecast. It should be added before the loop's first real run, because the log is never rewritten. **Done on 23 December, before any real run: D82.**
- The source's publication time has been observed on one day. The daily job records the delay on every run, and the schedule should be set from a week of those records.
- Nothing is deployed. No scheduled job is registered. Alerts have been delivered to a local outbox only.

## Milestone 4: making the final evaluation safe to run once (22 December 2026, evening)

Code: `b311/holdout.py`, `benchmarks/new_system/final_evaluation.py`, `b311/ops/registry.py`, `b311/pooled.py`, `tests/test_holdout_lock.py`, `tests/test_final_evaluation.py`, `tests/test_recipes_and_training.py`, `tests/worlds.py`.

### Decisions

**D49. The lock opens on a finished and verified evaluation, never on a started one (required by Yash).** The first lock (incident I1) opened as soon as the evaluation had written its first log line. Had the evaluation then crashed, production could have trained on reserved data with no result to show for it. Now the evaluation writes `started` before it reads a reserved outcome, `failed` if it stops with an error or is interrupted, and `completed` only after it has written its report and forecasts, read them back from disk and checked them. The lock opens when the latest run is `completed` and every file that run recorded is still present with the same content. A missing report, an edited forecast file, or a later run that has not finished shuts it again. Any run after the first needs a written reason, whatever became of the earlier ones. Tests were written first.

**D50. "Verified" means four checks on what was read back from disk.** One row per reserved request, under keyed hashes only. Scoring the saved forecasts again reproduces the reported primary score of every model, on all requests and on answered requests, to twelve decimals. The report on disk states the decision, the criteria and the scores that were computed and names the forecast file by its hash. The tables by horizon and by service have the rows that were computed. Why the second check: it is the one that proves the file kept for the 30-day check holds the forecasts that were actually scored.

**D51. The saved forecasts go into Git, and carry nothing that points back to a case.** Each row is a keyed hash, the status the product would have given the request, and each model's chance of closure at each horizon. No case number, service, neighborhood or time. Why in Git: the lock can then be checked on any machine, including the one that will run scheduled jobs, and the push gives the 30-day forecasts a public date before any 30-day outcome exists. The first version of the script kept service, neighborhood and opening time in the file and kept the file out of Git, which made neither possible. The script refuses to record a run as finished if an identifying column is present. Cost: about 1.6 MB in the repository. Risk: the key behind the hashes (`data/ops/match_salt`, never in Git) must not be lost, or the stored forecasts cannot be matched to later outcomes. It is now kept as text so that the same value can be placed in a host's secret store.

**D52. Text result files are hashed with line endings made uniform.** Git on Windows checks text files out with Windows line endings and on Linux with Unix ones. A byte-for-byte hash would have locked the reserved period on one machine and opened it on another.

### Corrections to my own earlier work

**C14. The calibration criterion was computed on the wrong requests.** The plan says "answered requests" means supported requests in the 7-day cohort, and states R3 on answered requests. The script judged each horizon on its own cohort: every answered request a day old for the 1-day forecast, and so on. Those are larger and different sets. Found by reading the plan against the script line by line before the run. R3 now uses the 7-day cohort at all three horizons, a test pins it, and the report shows both groupings side by side.

**C15. The path that trains the chosen model had no tests.** `fit_recipe`, the trained trees, a bundle that contains trees and the daily carry-over were exercised only by experiments on real data. They now have 14 tests on a synthetic world with both source systems (`tests/worlds.py`), including the brief's leakage test for the trained model: every case open at the cutoff is rewritten to close a minute after it and a burst of new cases is added, and the refitted model's forecasts must be identical. Writing them found C16.

**C16. Legacy preparation crashed when no legacy request type was flagged as unreliable.** A column of missing values is not a column of dates, and the row-wise minimum failed. It could not happen on the real legacy files, where several types are flagged, so no result is affected. Fixed and tested.

**C17. The per-fold table in the strategy comparison uses a slightly different definition from the headline.** `primary_metric_by_fold.csv` averages each horizon's score on its own cohort. The headline number, the paired intervals and the selection rule's first check use requests whose three answers are all known. The two agree in seven folds. In the last one (9 to 22 November) they differ: 0.1050 against 0.1113 for the chosen model, and 0.1097 against 0.1167 for the reference. The chosen model is better under both, so "better in all eight folds" stands. Noted in `experiments.md`.

### What replaced the independent review

Four separate reviewers were started on the evaluation code (conformance with the plan, future information, whether the evaluated model is the selected model, statistics). A usage limit stopped all four before any of them reported, so there is no independent review of this code. What was done instead, by me:

- The last development fold was run through the final evaluation code and compared with the forecasts the strategy experiment had stored: 9,812 requests, both models, five horizons, largest difference under 0.000001. Repeated after the changes of this milestone with the same result.
- The plan was read against the script criterion by criterion. That found C14. The other criteria, the cohorts, the day-block interval and the decision rule match the plan, and the decision rule now has a test for each line of "What follows from each outcome".
- The whole procedure was rehearsed on development data with the chosen model, including the new start, failure and completion record.

### Known looseness, left as planned

- The plan fits the trees "as of 23 November", meaning midnight. Requests opened before noon on 23 November are forecast from the file published on 22 November, so for those twelve hours the trees have seen about fifteen hours of records that had not been published yet. The counting part and every model input are strict about publication. The same convention was used in every development fold, so the evaluation is consistent with the selection. The effect is on the order of a thousandth of the training rows.

## Milestone 5: the final evaluation (22 December 2026, 21:37 Boston time)

Full write-up: `docs/product/final_evaluation.md`. Results: `reports/final_evaluation/`. Run 1, from commit `1bc08c4`, started and completed, saved results verified.

**D53. The chosen model is released.** It passed R1 (40.4% better than no skill), R2 (3.5% better than the reference, interval −0.0072 to −0.0013), R3 (largest average gap 0.020, largest calibration gap 0.030), R4 (range covers 83.1%, claims 83.2%), R6 (90.3% supported) and the 14-day check (0.003 off). The decision is the plan's rule applied by a function with a test for each outcome, not a judgment made after seeing the numbers.

**D54. Illegal Graffiti is released as "limited".** Its average 7-day forecast was 38.6% and 55.0% closed: 0.164 off, against a limit of 0.10, on 240 answered requests. The plan's consequence is counts instead of a forecast for that service. It holds 2.0% of answered requests.

**D55. The 30-day figure is shown, labelled as unchecked on reserved cases, until 20 January 2027.** The rule for that check is written in the evaluation write-up, before any 30-day outcome exists: within 0.05 on answered requests, or the figure is removed.

**What I would not claim from this result.** Illegal Parking, a third of answered requests, passed its check by half a point (0.095 against 0.10) and the chosen model is slightly worse there than the reference. Six smaller services with 35 to 163 requests were more than 10 points off and are not judged by any criterion. The period is one month around Thanksgiving. The write-up lists these in full.

## Milestone 6: enforcing the evaluation's decision (22 December 2026, late evening)

Requested by Yash after the evaluation. Details and numbers: `docs/product/final_evaluation_addenda.md`.

**D56. The service enforces the decision itself, with a floor that ships in its code.** The job already applied the decision when building a bundle. That is one line of defence, and a job with a defect could build and sign a bundle without it. `b311/release_floor.json` is derived from the verified evaluation record, pinned to it by a test, and checked by the service and by every job before any bundle goes into service: no forecast for a held-back issue type, no unlabelled 30-day figure, no horizon beyond what was released, no other recipe. The check reads what the bundle would show, not what the bundle says about itself. Rejected: trusting the bundle's own policy field, which is what a defective job would get wrong.

**D57. An operator can add a hold and can lift only their own.** What the evaluation held back returns only through a new evaluation recorded in Git. The first version of the `restore` command could lift the evaluation's hold with a typed reason. That put a pre-registered consequence one form field away from being undone.

**D58. The 30-day label sits on the figure.** In the API the 30-day point carries a `validation` text, and on the page it is printed under the 30-day bar. A note at the bottom of the answer is easy to miss. After the check of 20 January the label goes or the figure goes, driven by the check's own result file.

**C18. The page told residents a held-back issue type was "too new".** It reused the wording for issue types with little history. Illegal Graffiti has 541 recent cases. The page now says its forecasts missed the last accuracy check. Found by looking at the actual bundle in a browser.

**Coverage after the decision.** 88.7% of reserved requests get a forecast, against 90.3% before Illegal Graffiti was held back. On the four weeks before 22 December, against the bundle that would be released today, 93.6%.

## Milestone 7: hosting that is free, private where it must be, and honest about waiting (22 to 23 December 2026)

Requested by Yash on 22 December after the hosting proposal: host the pages so that a visitor is not left looking at a blank wait, keep monitoring data out of public storage, keep every key out of the repository, the release files and the logs, notice a job that never ran, and leave the final evaluation as it is. The facts about GitHub, Render and Healthchecks.io were read on their own pages on 22 December 2026 and can change.

**D59. The pages can be served from a separate static host.** A free API host puts the service to sleep after 15 minutes without a visitor and takes about a minute to wake it. A visitor who opens the site then would look at the host's own waiting screen. Served as plain files from a static host, the page appears at once (0.1 s in a local trial), says what is happening and keeps trying. The files are the same ones the API serves. `deploy/build_static_site.sh` adds two things: the address of the API, and a content security policy that lets the page talk to that address and no other. Considered and rejected: calling the service every few minutes so that it never sleeps (it works against the terms the free plan is offered on and uses the whole monthly allowance), and a paid instance that never sleeps (a monthly charge, against the no-cost rule).

**D60. Any page may read the public API. Only the public API.** A page on another address needs the API's permission to read it. The API gives it to every page (`Access-Control-Allow-Origin: *`) for its read-only routes. Those routes use no cookie and no credential, so a page that reads them learns nothing it could not fetch itself. The operator's routes never give that permission. The list can be narrowed with `B311_ALLOWED_ORIGINS`.

**D61. How long the page waits.** Each request may take 15 seconds. The page keeps trying for 100 seconds, with a pause that grows from 2.5 to 6 seconds, then stops and offers a retry button and the City's own service. No answer, a 502, 503 or 504, and an answer that is not JSON (the host's waiting page) all count as "still waking". A device that is offline is told so at once. The list of issue types from the last visit is kept in the browser so that the form appears before the API answers. It is a public list. Nothing a visitor chooses is stored.

**D62. The jobs' state and the monitoring summary are kept on a private repository. Only the signed bundle is public.** Before this, the state sat on the public release, encrypted, and the monitoring summary sat next to it in the clear. Options weighed: release files of a private repository in the same GitHub account (chosen: no cost, no new provider, a token that reaches that one repository with one permission, Contents); a storage bucket at a cloud provider (a new account and a payment method); the Actions cache or artifacts (not durable, and artifacts of a public repository can be downloaded by any signed-in user). The state is still encrypted with a key only the owner holds, so a leaked token or a repository made public by mistake shows nothing. The summary and each command's output are kept as plain text in the private repository, because the operator page must read the summary and the owner must be able to read an output without tools.

**D63. A stored state is never replaced. A new one is added.** GitHub cannot replace a release file in place: the old one is deleted, then the new one uploaded. With one fixed name, an upload that failed after the delete would have lost the only state. Each run now stores the state under a new name that carries the time, checks that it is listed whole and newest, and only then removes all but the six newest. A failed upload leaves the earlier state as the one the next run loads.

**D64. Storage that cannot be read stops the run.** The first version treated any failed download as "no state stored yet". With an expired token that would have let a first start run over nothing, and its state would then have hidden the real one. Now an unreadable repository is an error of its own, and with nothing stored only the first start may run.

**D65. The job cannot create the public release.** Putting the model in public for the first time is the owner's decision. The owner makes it once, by creating the release `service-data` by hand. Until then the job refuses to publish and says why. Only two kinds of file are ever uploaded there: `bundle-*.tar.gz` and `ACTIVE.json`.

**D66. What a command prints stays out of the run's log.** The log of a public repository is public, and what the jobs print is monitoring data. The log now gets one line: the command, how it ended, and the kind of error if it crashed. The full text is stored on the private release as `output-<time>-<command>.txt`, twenty kept. The cost is one more place to look when a run fails.

**D67. An outside watchdog notices a run that never started.** A job cannot report its own absence, and GitHub switches a schedule off after 60 days without repository activity, which the jobs never create because they never commit. After each completed daily run (state saved, bundle published) the job calls an address at a service outside this project, which emails the owner when the calls stop. The address is a secret, since whoever holds it can make the call. Healthchecks.io is proposed: its free plan covers 20 such checks. A paused job does not call, on purpose, so a pause cannot be forgotten.

**D68. The service says whether its data is fresh, and the job checks it.** `/api/v1/freshness` answers 503 once the City data behind the estimates is older than 36 hours. That is the evening of a day whose refresh was missed, before residents see the stale-data notice at 48 hours. The daily job reads the site from outside and raises a new critical alert, `service_behind`, when the site answers from data older than that: the site has stopped loading bundles. An outside HTTP monitor can use the same address, but is not relied on, because every check would wake the sleeping API and can time out while it wakes.

**D69. The job waits for a sleeping service before calling it down.** The probe gave the site 60 seconds. A free host needs about that long to wake, so the alert "service unreachable" would have fired on many mornings. The probe now keeps asking for four minutes.

**D70. Each step of the workflow holds only the keys it needs.** The step that runs the command has the signing key and the case-identifier key, and neither the storage token nor the encryption key. Only the publishing step holds the run's own token. Checkout leaves no token on disk. Key files are left out of the state even though it is encrypted. A test runs the loop with recognisable keys and searches every file written for them.

**D71. The final evaluation is pinned by tests.** The plan, the record of the run, the four result files, the write-up and the disclosure of incident I1 are held to their fingerprints in `tests/test_final_evaluation_is_frozen.py`. A test that fails there is not asking for a new fingerprint. Later findings go to the addenda, and later models are judged on cases opened after the reserved period.

**C19. Two checks in the workflows could fail while their step passed.** First, the rehearsal ended two steps with `[ a ] && [ b ]`. Under the shell's stop-on-error rule a failing first test does not stop the script. The rehearsal of commit 43862ac printed "holding Pothole back reached the running service" when it had not. Second, CI piped the serving-budget check into `tee`, and GitHub's default shell does not fail a step when the first command of a pipe fails. The numbers reported from CI (ready in 1.02 s, 95 in 100 answers within 19.3 ms, 95 MB) were printed by the check itself and were inside the budget, so those reports were true. But a run outside the budget would also have shown green. Every workflow now uses a shell that fails on a failing pipe, the rehearsal's checks are scripts that raise, and `tests/test_workflows_and_keys.py` reads the workflow files for both patterns.

**C20. An operator's hold did nothing until the City published a new file.** Found when the rehearsal's rollback failed with "there is no earlier bundle to return to": the hold had never produced a bundle. The daily job stopped at "this file was already applied" before looking at what may be shown. It now rebuilds when that has changed. Fixed test-first in d664087. The command's own message, "to apply it now", had been promising something the code did not do.

**C21. A button marked hidden was showing.** The example button is hidden until the list of issue types says the example is supported. A style rule for buttons set its display and won over the hidden mark. Found in a browser with the API switched off. One rule now makes the hidden mark win everywhere.

**What this milestone has not shown.** The private repository, its tokens and the hosts do not exist yet. Everything above ran against a stand-in for GitHub in tests, with real encryption, and against a real local service. The rehearsal on GitHub uses unpublished releases of this repository in place of the private repository. A scheduled run cannot happen before the work is on the default branch.

## Milestone 8: what the first runs on GitHub showed (23 December 2026)

The push of 78378c5 started two runs on GitHub. Both failed. This is what they showed and what changed.

**C22. CI had been failing since commit 6ac257f, and I reported it as passing.** That commit made the service refuse any bundle that shows more than the final evaluation allows. CI starts the real container on a bundle made from invented cases, and that bundle was built without the release policy, so the service refused it and never became ready. The refusal is the rule working. The fault was in how the test bundle was made, and in my not reading the runs after pushing: the last run I had read was the one for 5950193, which passed. `make_fixture_bundle.py` now builds its bundle under the policy, as every real bundle is, and a test builds it and holds it to the floor. The test suite itself had passed throughout because it switches the floor off for unrelated tests.

**C23. The rehearsal failed at its first step that writes to GitHub, and I could not read why.** GitHub shows a step's log only to a signed-in user. What can be read by anyone who can see the run is its annotations, and the failing step had written none. The same commands, run here through the command line against a stand-in for GitHub with a real 18 MB state, pass. The reading half passes against GitHub itself. So the fault was in writing to the real GitHub. The self-test of D75 named it in under a minute: **GitHub's list of releases can be behind a change.** A release created by one call was missing from the list made right after it. In the failed run, the step that stored the command's output created the release, the next step did not find it in the list, created a second one, stored the state there, and then could not find its own state. That run may have left one or two unpublished releases named `rehearsal-state-...` behind, which only the owner can see. The rehearsal now deletes such leftovers when it starts (D80).

**D72. Every step says why it failed where it can be read.** Each command of the jobs and each check of the rehearsal now writes its reason as an annotation as well as to the log. The texts come from this project's own errors, which hold no key, no token and not the name of the private repository.

**D73. Every run writes to the private storage before it does any work.** A token that can read and not write would pass the loading of the state and fail only when the state is saved, after the whole command has run. The first step now writes a small file, reads it back and removes it.

**D74. An expected refusal counts only when it is the expected one.** The rehearsal checks that the daily job refuses to run with nothing stored, and that publishing refuses while the owner has not created the public release. Written as "this command must fail", any failure passed, which could hide a real fault behind an expected one. The check now requires the refusal's own words.

**D75. A storage self-test opens the rehearsal.** It creates an unpublished release, fills it from memory and from disk, reads both back, replaces, removes, checks that a visitor without a token gets nothing, and deletes it by its id. It runs before the training, so a storage fault shows in the first minute and names its stage.

**D76. Staging is a whole copy that publishes nothing.** `staging-site.yml` trains with the real keys and stores the state and the signed bundle on the private repository under names of their own. The staging services on Render (`deploy/render.staging.yaml`) read the bundle from there with the read-only token, say "Staging copy" on the page, and ask search engines not to list them. This gives a real address to try the product on, and to measure a cold start from, before the model is public. The workflow does nothing until the owner has set the keys.

**D77. Hosting details fixed in the blueprints.** Region Virginia, the nearest to Boston, since Render does not allow a region to be changed later. A service is redeployed only after the branch's checks have passed on GitHub, and only when its own files changed. The API's host asks not to be listed by search engines, because its pages duplicate the front end's.

**D78. The storage code does not take a listing for the truth of the moment.** After creating a release it waits until the list shows it, for up to a minute, and removes it again if the list never does: later steps and later runs find the release by that list, so a release they cannot see would be made twice. It remembers what it uploaded and removed itself. Before telling a command that nothing is stored, it looks again for a few seconds. A stand-in for GitHub that lags the same way is part of the tests.

**D79. A run saves only on top of the state it loaded.** Loading writes down which stored state the run started from. Saving refuses if a newer one has appeared since, because another run got in between or the list was behind when this run loaded. Saving anyway would silently discard that other run's work. Nothing is lost by refusing: the command is run again and starts from the newer state.

**D80. A rehearsal first removes what an earlier one left behind.** It deletes unpublished releases whose name starts with `rehearsal-`, from any earlier run, and nothing else. The script that creates and deletes stand-in releases refuses any name that does not start with `rehearsal-` or `staging-`.

**The rehearsal then passed end to end** (run 51278936916 on GitHub, commit 778906f, 23 December 2026, nothing published). An empty machine trained on the City's real files in under 8 minutes. The state was stored encrypted and opened with its key and with no other. A second, wiped machine loaded it and ran the daily job. Only the bundle and its pointer reached the public stand-in, and a visitor without a token got "not found" for every file. The real bundle in the container on one CPU and 512 MB was ready in 3.3 seconds, answered 95 in 100 requests within 20 ms at 20 at once, and used 102 MB. The operator page showed the summary read from private storage. In Chrome, the separately hosted pages loaded their list from the API across origins, and still appeared with a clear message while the API was stopped. A hold, a rollback and a forged bundle each behaved as they must. GitHub's list showed a new release 2 seconds after it was created. The sweep found no leftover of the earlier failed runs.

**C24. A failed check wrote its reason into the report the next step reads.** CI pipes the service check's JSON report into a file. The new failure annotation was printed on the same stream, so a failed check produced a file that was no longer JSON, and the step after it crashed. Seen in CI's information-only run on a tenth of a CPU, where going over the limit is expected. Annotations now go to the error stream, and that step does not write them at all.

**C25. A long-lived reader would have kept asking for a release that no longer exists.** The web service keeps one reader for days, and it remembered the release it had found. A staging run deletes its releases and makes them again under the same names. Found by reading the code before any staging copy existed. The reader now forgets a release that has gone and looks again.

**D81. A cold start is measured the way the page asks.** `benchmarks/service/measure_cold_start.py` sends one request at a time with the page's own time limit until the API is ready, and writes down every answer on the way: status, kind of content, time taken. The page's waiting logic rests on a guess about what a sleeping host sends, and this replaces the guess with a record. It says so when the service was not asleep, instead of reporting a cold start that was not one.

**D82. Every stored forecast keeps its whole curve, and a fourth view asks the one question the daily feed cannot distort.** This closes the issue left open in Milestone 3, and it had to come before the first real run, because the forecast log is never rewritten. Each forecast now stores the closing curve on the model's full time grid (20 points from one hour to 90 days) and the time of the newest event in the City file that first showed the case. With those, `scoring.conditional_check` compares, for requests not yet done when first seen, the chance of being done by each horizon *given that* with what happened: (curve at the horizon minus curve at the age of first sight) divided by (one minus curve at that age). Three choices in it:

- **Who is in it.** Requests whose closing as done had not been recorded at first sight. That is the requests still open then, and also the few already closed otherwise (transferred). The formula is exact only with those few in. On development cases (1 September to 22 November) 2.1% of requests are closed otherwise within 0.85 days, which is 6% of those not yet done. Leaving them out would make the forecasts read 6% too low. So the check is not purely "written before the outcome was known": about 6% of its requests already had an outcome, and the page says what share was still open.
- **Reading the curve between grid points.** The age at first sight falls between two points of the grid. The share not yet done is interpolated on a log scale, which is the constant closing rate within a step that the model itself assumes. A straight line put the curve too low and the check 0.5 points too hopeful in a simulation.
- **No alert uses it yet.** It is shown on the operator page next to the split by kind. Alerts stay on the combined figure, as decided in C9, until this view has been watched on real cases.

On simulated requests whose true curve is known, it is right to within 0.2 points at 1, 3 and 7 days, where the plain forecast for the same requests is off by 48, 13 and 6 points. Forecasts stored before this change have no curve and are left out of the check.

**The same check on real cases, in a replay.** The 46-day replay of development-period history (from 1 October 2026, counting recipe, not the released model) was run again with this code. In its last four-week window, 5,215 answered requests were not yet done when first seen, 95% of them still open, at a median age of 0.66 days. Given that, the forecast chance of being done was 33.3% by 1 day against 34.2% that were, 50.2% against 47.9% by 3 days, and 56.2% against 53.0% by 7 days: gaps of -0.010, +0.023 and +0.033. The combined figure for the same window has gaps of +0.024, +0.026 and +0.029. The two views agree on a model that is a little too hopeful in that window. The split by kind for the same window still reads 0.214 against 0.071, which is the selection and nothing else. This is a simulation and says nothing about the released model's accuracy.

**D83. The pages go to Render's static hosting, not to GitHub Pages.** Both are free. Three things decided it. First, one Blueprint creates the API and the pages together and hands the API's address to the pages' build, so the two cannot point at different places. Second, a GitHub Pages site for a repository lives under `/<repository name>/`, and the pages link to `/static/...` and `/methodology` from the root, which works there only with a custom domain. Third, Render lets the static site send its own response headers (no framing, no content sniffing, no listing by search engines on staging), and GitHub Pages sends none of the project's choosing. The cost of this choice is that the pages share Render's 5 GB of monthly traffic with the API.

**A second rehearsal passed on the next commit** (run 51281332788, commit 3a21d12): ready in 3.5 seconds, 95 in 100 answers within 25 ms, 102 MB, and the same results for storage, the browser checks and the three operator actions.

## Milestone 9: staging in operation, and a night it was down (23 to 24 December 2026)

The owner built the staging copy on 23 December, in a private repository of its own, and wrote new master instructions the same evening. My part under them: the automatic refresh of staging, the rate limit, and the operations work that applies to staging. Production, merging into `main` and any public release stay unauthorized. Product code changes go on a branch of their own, `product/staging-reliability`, cut from the release branch at `04cf983`, for the owner to review. This milestone has four faults of my own in it. One of them took staging down for a night.

### State found

**C26. The staging arrangement I had written was replaced by a better one.** My plan (D76) kept the staging keys as secrets of this public repository and had the owner make a token, valid for up to a year, that could write to the private one. The owner instead put the workflows into the private repository `boston-311-state`. They check out this repository at one reviewed commit and write with the run's own token, which GitHub makes for each run and withdraws when it ends. Nothing that can write outlives a run, and this repository holds no staging secret. Render reads the private repository with a read-only token that reaches nothing else and expires on 23 March 2027. Staging has its own keys and its own key for case identifiers, which is never the evaluation's. The six owner steps of `deployment.md` are obsolete, `.github/workflows/staging-site.yml` here is superseded, and the three documents that described the old plan are corrected.

### The refresh

**D84. Staging refreshes by itself, and downloads only when the City has a file it does not have.** (The hours, and the rule for a day without a file, were replaced by D95.) The workflow "Refresh staging data" in the private repository looks three times a day, at 11:10, 14:10 and 18:10 Boston time. A look asks two questions before it installs anything: when did the City's catalog last see its live file replaced, and which file does the staging service answer from (the service's model page names the snapshot, and a snapshot's name is the time it was taken). It goes on only when the City's file is newer. Otherwise it stops in seconds. Three looks, because GitHub can run a schedule late or drop it, and because the City's hour moves. If the catalog or the service cannot be read, the look refreshes, since the daily job checks everything itself. If the last look of a day still finds nothing new and the data in service is over a day old, the run fails with "No new City file today", which is the owner's signal on the day itself. A run started by hand always refreshes. Cost: a refresh takes one to two minutes of a standard runner and a look that finds nothing is billed as one, about 200 of the 2,000 minutes a month that GitHub includes for an account's private repositories, which the research repository shares.

**C27. I took the hour of the City's publication from the wrong clock.** The first version ran at 10:10 and 14:10, "because the City publishes at about nine". Nine is the time of the newest request inside a file. The file itself reached the catalog at 09:48 on 22 December and at 10:47 on 23 December. The 10:10 run would have come before the file on the second of those days and downloaded the previous day's file again. Found the same night, while writing the catalog check, before any scheduled run.

**D85. A refresh never trains, and a model changes only by a named person's approval.** The daily job reuses the trees of the model in service and rebuilds the counts around them. The private repository's form "Operate staging" offers `train-candidate`, which trains a challenger and promotes nothing, and `approve` or `decline`, which need a name and a reason. The form offers no way to start staging over, and no `daily`: the bootstrap workflow is never a refresh.

**C28. A step that never ran was taken for one that ended well.** The first look under D84 found nothing new and skipped the daily job, as intended. The step that stores the state ran anyway and failed, because nothing had been installed. It changed nothing. Its condition compared the daily job's exit status with '0', a skipped step has no exit status, and GitHub counts a missing value as equal to '0'. I had tested the deciding step on sixteen situations and not the conditions that hang on its decision. Conditions of that kind now also ask whether the step ran, in both private workflows and in `jobs.yml` here, and a test holds every workflow to that. The push of a workflow file starts one look for exactly this reason: the fault showed within a minute, not at the first scheduled run.

### The night staging was down

**C29. My first refresh left staging unable to start.** On 23 December at 23:25 Boston time the first version of the refresh ran in full, because its own file had changed. There was no new City file, so the daily job did nothing and published the bundle already in service again. From the service's first restart after that, staging answered "not ready". I found it at 04:13 the next morning, when I resumed. It was last seen working at 23:44. It was repaired at 04:27.

- **The cause.** The archive of a bundle was meant to be the same to the byte whenever it is made, and the docstring said so. The tar part was. The gzip part writes the current second into its header. So the archive made again had the same name and the same size and other bytes. My publishing code decided whether an archive was already stored by name and size. It kept the stored archive and replaced the pointer, and the pointer now named a hash that was not the stored file's.
- **Why the service was right.** A service loads a bundle only if the archive matches the hash in the signed pointer. It refused the pair. Nothing else could have told a swapped file from this.
- **Why nothing noticed.** The check from outside asks a running service which bundle it has. The running service had loaded that bundle hours earlier and answered correctly until it slept. The rehearsal of Milestone 8 started its service from the local publish folder, not from the release. The tests published twice within one second, with a made-up archive and a placeholder for its hash.
- **The repair.** The corrected workflow found the staging service without a bundle, refreshed, removed the stored archive whose contents were not the ones about to be named, uploaded the right one, and then started the service's own code in the run and had it load the bundle from the release (run 51554563278). That run is marked failed, and rightly: the daily job inside it had found the service unreachable and raised the critical alert before the repair. A run started by hand afterwards was clean and cleared the alert (run 51555833082).

**D86. After every publish, the service's own code must load the bundle from the release.** Both private workflows now start the service application in the run, with the settings the staging host has, and require that it comes up with a bundle. That is every check a starting service applies: the signature, the contents, the release floor. A check from outside stays, for what only it can show, and no longer stands in for this.

**D87. The archive is the same to the byte whenever it is made, and a stored archive is the same file only if its contents are.** The product fix, on the branch. gzip's header time is set to zero, so publishing the same bundle again changes nothing on the release. The publishing code compares the stored archive's contents with the hash the pointer is about to name, and replaces the archive before the pointer when they differ. A pointer that does not name the archive beside it is never published. Six tests, three of which fail on the code as it was: the archive packed on another day, the daily job on a day without a new file followed by a service start, and the repair of a release left in the broken state. Until staging runs this code, the private workflows compare contents themselves before publishing.

**D88. A look that finds staging without a bundle refreshes, whatever the catalog says.** The staging service says "not ready" itself when it runs without a bundle. A scheduled look treats that as a reason to publish again. Without this the catalog rule of D84 would have left staging down until the City's next file.

### The rate limit

**D89. Requests are counted per visitor, by the address the host's edge states. Not by a count of proxies.** The owner's burst test had 126 of 300 requests refused where 240 should have been, and a separate browser was refused too. What the evidence shows:

- The operator counters showed three addresses in the forwarding header on every request, and staging was set to trust one proxy. With that setting the service counts by the last address in the header, which is one of Render's own.
- A controlled test from three addresses on 24 December (two of GitHub's machines and this PC, `benchmarks/service/two_visitors.py`, run 51556745616). One machine asked five times a second for a minute. It got 151 answers where the limit is 60. The other machine, asking once every two seconds, was refused 12 times, all of them during that minute. The PC, asking at the same slow pace from a home connection, was refused 19 times, all of them during that minute, and never before or after in seven minutes. The three together got about 180 answers in the minute: three shared limits of 60.
- Render's own writing says its edge is Cloudflare and that a limiter keyed on the proxy address puts all traffic in one bucket. Cloudflare states the visitor's address in the header `CF-Connecting-IP`. A request that arrives with its own copy of that header is refused by Cloudflare before it reaches the service: checked on staging, HTTP 403, Cloudflare's error 1000. A forged forwarding header is passed through.

Setting the proxy count to three would have matched the header's length and been wrong in a quieter way. The count says how long the header was, not who wrote each entry. If Render adds a proxy, the third from the right becomes a Cloudflare address shared by many visitors. If it removes one, the third from the right is whatever the visitor wrote, and the limit can be walked around. Both would fail silently. So the service now takes the address from the one header a visitor cannot supply (`B311_CLIENT_ADDRESS_HEADER`, set to `cf-connecting-ip` in both blueprints), and only when it appears once and holds one valid address. Without it the earlier rule applies unchanged, which groups visitors and so errs on the strict side. The limit stays 60 a minute. An IPv6 visitor is counted per /64, because one visitor usually holds a whole one. The operator page gets counts of what arrived: which source was used, how many addresses were forwarded, and where the edge's address sits among them. No address is stored, logged or shown.

**Not shown yet:** that the header reaches the service on Render. Render's writing says it does. The new counts will show it within the first requests after the branch is deployed to staging, and the two-visitor check will then be run again. If the header does not arrive, the service behaves exactly as it does today.

**D90. A check that two visitors do not share one limit, from two machines.** (It now starts by hand only and reports less of the hash: D94.) `two_visitors.py` and the workflow `visitor-isolation.yml`. A bystander asks every two seconds, a burst asks five times a second for a minute, and a verdict reads both reports. Each machine asks the host which address it sees for it and reports a hash, so the verdict knows the two were different visitors, and no address is printed. The script caps itself at 10 requests a second and 600 in all and never makes up lost time by asking faster. The verdict says when it cannot tell: same address, windows that did not overlap, no refusal at all, or too many requests without any answer.

### The first answer after a sleep

**D91. The first answers are computed before anyone asks, and an estimate no longer holds up the health checks.** (The explanation below is wrong in one point: the slow answer is the first of every five-minute step, not only the first after a start. Corrected in C31.) Measured on staging on 24 December from this PC, with the page's own time limits: the sleeping service was ready 37 seconds after the first request, the first estimate then took 11.5 seconds, and the next five took under a tenth of a second each. The 11.5 seconds are the first table of answers for the current five-minute step. On the branch, that table is computed at start and after each new bundle, in its own thread, so the service is ready while it runs and a visitor who asks early waits for the same computation and not a second one. An estimate is computed in a worker thread, so a slow one no longer keeps the service from answering its host's health checks. Not measured on Render yet.

### What was run

- **Tests:** 758 pass locally on the branch, and CI passes on it. CI did not run for the branch's first push, because it watched two branch names only. It now runs on every branch under `product/`.
- **The private repository's runs, read with the owner's GitHub sign-in:** the first refresh in 64 seconds (run 51508941069). The skip path in 8 seconds (run 51511599889). The repair (run 51554563278). A clean refresh by hand in 80 seconds, with the stored bundle verified by a service started in the run (run 51555833082).
- **The deciding step of a look:** nineteen made-up situations, and once for real against the City's catalog and the live service for each kind of trigger.
- **The watchdog:** the step that calls it reported "sent" in the last two runs, which means the ping address answered with success. I have not seen the check's own page.

### Open

- The first scheduled look is at 11:10 on 24 December. Until it has run, "the schedule fires" is not shown.
- The City's publication hour is known for two days. Christmas and the weekend after it will show whether it publishes every day. If it does not, the 18:10 look will fail on such days and the rule should be changed.
- The branch needs the owner's review. Deploying it to staging needs the owner: Render does not learn of a push, and the private workflows name one commit.
- The page shows an answer for an earlier selection when the selection changes during a slow estimate. Another thread owns that fix.

## Milestone 10: an independent review, and schedules that start late (24 December 2026)

A separate reviewer read the branch `product/staging-reliability` at `6c6c35b`, changed nothing, and checked each finding by running something. The verdict: safe to deploy to staging, with four things to fix and five smaller points. I confirmed the four, and two of the smaller points, with tests that fail on the code as it was reviewed. All of them were right. The owner's rule for this work: a failed refresh must leave the last working version available whenever it is still safe to serve.

### What the review found

**C30. A publication that stopped halfway could still leave staging with nothing to load.** D87 fixed one way into that state. Two others were left. A file on a GitHub release cannot be overwritten, only removed and written again. A run that stopped between removing the old pointer and storing the new one left no pointer. And the first run of the new code over an archive of the old code had to remove that archive first, because both wanted the same name. A running service keeps its bundle, but the free host forgets it with every sleep, so the next visitor would have met a service without forecasts until the next run.

**D92. An archive is added and never replaced, and a second pointer names a bundle to fall back on.**

- An archive's name now carries the start of its own hash. Other contents never want the same name.
- The job publishes a second signed pointer, `FALLBACK.json`. The two are replaced in the order in which one of them is whole at every moment: the fallback first while the current one answers for it, then the current one. If the stored current pointer is already broken, it is repaired first. Both are read back, and no archive a pointer names is ever thinned.
- A service that starts and cannot use the newest publication loads the fallback under the same checks: signature, contents, release floor. `/readyz` says `answering_from_fallback`, the operator page says why, and the service moves to the newest publication as soon as it can. A service that already answers never moves to the fallback, because what it has is at least as new.

What the fallback may be is the part that needed thought. The bundle in service before the current one is not always safe. It may have been withdrawn by a rollback, it may show an issue type held back since, or it may be another model. So the earlier bundle is offered only when it is the same model and recipe, shows the same things, has older data and still passes the release check. In every other case the fallback is the current bundle itself, which still protects against a lost pointer. A rollback keeps no earlier bundle at all, so a withdrawn bundle can never come back this way.

How it was tested: the publishing step is stopped before every single call it makes to the storage, for an ordinary refresh, for a rollback and for the first run over a release the earlier code wrote. After each stop a service is started from what is left, and it must answer from the last bundle or the new one. A control shows that the same stops do leave nothing to load when there is one pointer. Also tested: a pointer or an archive that is missing, forged, cut short or swapped, a newest bundle that fails its release check, GitHub refusing one upload, and GitHub not reachable at all. In the last case a starting service has nothing until GitHub answers again, and asks every 20 seconds.

**D97. When the City's site is down, the job says so, and the bundle in service is published again.** Found here while trying the rule against unavailable dependencies, not by the review. The City's catalog was asked once. If it did not answer, the daily job crashed, which stores nothing and leaves no reason on the operator page. It is now asked four times, like a download, and then recorded as a refused refresh with its alert. A refused refresh also puts the bundle in service back on the release. On a release that is whole that writes nothing. On one that is not, a service without a bundle no longer has to wait for the City. A look that cannot read the City's catalog does not start a refresh, since the file's address is in it. It gives a warning, and the rule for old data still applies.

**D93. A visitor asks about now. Only the operator may ask about another time.** The public estimate route took a time of up to 36 hours either side of now. The page never sends it. Each five-minute step asked about needs a table of its own, computed one at a time, so one visitor inside the rate limit could queue minutes of work with every other visitor waiting behind it. And a question put 36 hours back got a forecast from data that is too old to show one for today, past the 96-hour rule. The parameter now needs the administrator token. Separately, a table that exists is handed out without waiting for one that is being computed.

**C31. D91 explained the slow answer wrongly.** I wrote that the 11.5 seconds were the first answer after a start. They are the first answer of every five-minute step, because each step has its own table. On a quiet site nearly every visitor is the first of their step, so computing one table at start helped only the visitor who woke the service. The service now computes the next step's table 90 seconds before the step begins, for as long as it is awake. That is one table every five minutes and nothing while the host has it asleep. The time on Render is not measured yet.

**D94. The two-visitor check starts by hand only.** It started on every push that changed it, and merging this branch would have been one: 385 requests to live staging, before the new code was deployed there. A rule in the workflow tests now holds any workflow that uses the script to a start by hand. It also reported 16 characters of a hash of each machine's address, and the reviewer turned such a hash back into the address by trying all of them. It now reports two characters, which sixteen million addresses share. Two different machines look alike in 1 case out of 256, and the check then says it cannot tell.

**C32. An operator's rollback inside the service was undone a minute later.** `/admin/rollback` returned to the bundle in memory, and the next check for a new bundle fetched the one just left, because the pointer still named it. The service now leaves that bundle alone until the job publishes another. The lasting rollback is still the job's own command.

### When GitHub starts a schedule, and when the City publishes

**C33. My refresh rules asked what time it was.** The looks of D84 were planned for 11:10, 14:10 and 18:10, and the rule for a day without a file applied to a look after 17:00. GitHub promises no starting time. On 24 December the first two looks had not begun by 14:17, and two scheduled runs of the research repository began seven hours late. A late look would have answered for the wrong hour or the wrong day. The City published at 12:49 that day, and staging had the file at 14:19 only because the refresh was started by hand.

**D95. Six evenly spaced looks a day, and every rule goes by the age of the data in service.** The City's catalog lists every change to its dataset. That gives 615 days up to 23 December 2026, in place of the two days C27 rested on. The City published nothing on 58 of them, Christmas Day 2025 among them, and once for five days in a row. The hour of a day's first change was before 10:03 on half of the days and before 14:16 on nine in ten. Late and dropped looks were then played against that record:

| Hours from the City's file to staging: typical, 9 in 10, longest | Three looks at the usual hours | Six looks, four hours apart |
|---|---|---|
| every look on time | 2.5, 3.8, 12.4 | 2.3, 3.5, 4.0 |
| every look 7 hours late | 8.5, 10.7, 12.2 | 1.7, 3.4, 4.0 |
| 0 to 14 hours late at random, one in three dropped | 8.2, 14.9, 46.2 | 3.6, 10.5, 25.5 |

With even spacing a constant delay makes no difference. A day without a file is a warning from 36 hours. The run fails at 56 hours, at most once a day. At 56 hours no single skipped day of the record would have raised the alarm, and ten longer gaps would have. At 48 hours, where the page starts warning its visitors, 19 of 29 alarms would have been for one skipped day.

**D96. Every look tells the outside watchdog, not only a refresh.** A day the City skipped looked like a stopped schedule. The watchdog now means one thing: no look has run to its end for 30 hours.

If GitHub's delays grow past a day, the only thing that could start a look from outside is a service holding a credential for the private repository. That is the owner's decision and is not proposed now.

### What was run

- **Tests:** 823 pass in `tests/`, on this PC. Of the 22 for D93 and C31, 15 fail on the code as it was reviewed.
- **The private repository's runs on 24 December:** a look that found nothing new and told the watchdog (run 51604471206, 12 seconds). The refresh that brought in the file of 24 December, started by hand (run 51651363242, 2 minutes 7 seconds). The first look under D95 (run 51652196368).
- **The deciding step of a look:** 26 made-up situations, and four for "has a run already failed within a day".
- **A drill on the live staging copy**, with the code it runs today, through the operator form. `rollback`: staging answered from the bundle before 2 minutes 8 seconds after the request (run 51653184049). `activate` of the newest again: 1 minute 51 seconds (run 51653580211). `activate` with a name that never existed: refused, nothing changed (run 51653876256, marked failed on purpose).

### Open

- **No scheduled run has started in the private staging repository yet.** Everything above was started by a push or by hand.
- The branch is not deployed. Whether the host's header reaches the service, and how long the first answer takes on Render, will show only then.
- After deployment: name the new commit in the private workflows, and have the step that starts the service's code require the newest publication and not the fallback.

## Milestone 11: after the second review (24 December 2026)

The reviewer checked `de9572b` and found it ready for the owner's approval. These follow-ups are on their own branch, `product/publication-safety`, so that the approved commit stays as it is.

**C34. A run that could not read a stored file removed it.** The reviewer broke a publication 467 times. In 461 cases a service started afterwards found a bundle. The other six had one cause: GitHub listed a file and did not hand it over, the publishing step took that for wrong contents, removed the file to upload it again, and the upload failed too. On most days yesterday's bundle was still there. On the first day, after a rollback, after a promotion and after a hold, both pointers name the same bundle, and nothing was left.

**D98. What cannot be read is not touched.** The publishing step now reads everything it needs from the release before it writes anything. If a file is listed there and cannot be read, the run stops with nothing changed, and the next run tries again. A file that is missing, or was read and holds something else, is still replaced. The price is one refresh, and the owner hears about it, because the run fails. The new test covers the archive and both pointers, with uploads that work and uploads that do not. On the approved code four of its six cases fail.

**D99. Numbers for requests that are already open can never reach a public release.** The owner allows them on staging, whose storage is private. The plan for production puts the bundle on a release of the public repository. So the publishing step opens the archive before it sends it. If it holds `remaining.json`, or any JSON file that says `"private": true` at its top, the step asks GitHub whether the target repository is private and stops unless the answer is a clear yes. An archive that cannot be opened is not published anywhere. The method itself is not in the bundle yet. Whoever adds it puts its numbers into `remaining.json` and nowhere else.

### Publication review, 24 December 2026

**D100. Every current bundle needs private storage.** This supersedes the storage assumption in D99. Even a filing-only bundle contains support counts and small cells. The two drafts for remaining time also use different filenames. The current packer refuses both. The uploader requires a private repository whose identity GitHub confirms and refuses the separate research destination. These checks also cover state, monitoring, command output and the storage probe. Only the state archive is encrypted. A public website still needs its own controls over response fields.

**D101. Preserve a working publication across an ambiguous response.** D98 missed an asset that disappears from the second listing. It now stops before writing. An upload with a lost response never removes a complete file to retry. A replacement is bound to the asset ID that was examined. The publisher validates the local manifest, content, identity and floor, sends the inspected bytes, then checks each upload before touching the next pointer. A single-pointer producer gets a fallback before the only valid pointer is replaced. Encrypted state is downloaded and compared before retention removes older versions.

The publishing step has no signing key. A newly started service must still verify the signature, load the expected bundle and report that it is serving the current pointer before anyone declares a refresh successful. A working fallback alone is insufficient. These changes are for review. They do not change the live pin or deploy the branch.
