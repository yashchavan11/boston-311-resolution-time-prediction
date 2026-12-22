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

