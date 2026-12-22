# Data audit: Boston 311 open data as of 22 December 2026

This is the first deliverable of the product work: what the City's data looks like today, what can safely be combined, and which services have enough history to support an estimate.

Everything here can be regenerated:

```bash
python -m b311.snapshot refresh                                   # download and verify the City's files
python -m b311.audit --baseline 20260311T000000Z-local-import     # write the tables
```

The tables are in [`reports/data_audit/20261222T165551Z/`](../../reports/data_audit/20261222T165551Z/). They hold counts, shares, dates and category labels only. No case numbers, addresses, coordinates or free text are stored in the repository.

| | |
|---|---|
| Snapshot | `20261222T165551Z`, retrieved 22 Dec 2026, 11:55 to 11:57 Boston time |
| Files | 17 CSV files: legacy system 2011 to 2026 (16 files), new system (1 file) |
| Rows | 3,608,196 (legacy 3,494,678; new system 113,518) |
| Content hash | `43de3fae260f…` (one hash over all 17 files) |
| Reuse terms | Open Data Commons Public Domain Dedication and License (PDDL), read from the catalog at run time |
| Publisher's stated update frequency | Daily |

## Terms used below

- **Legacy system** and **new system**: Boston replaced its 311 software between June 2025 and November 2026, one service at a time. Each system publishes its own file with its own columns.
- **Closure**: the City recorded the case as closed. This is the only outcome the data can show. It is not proof that a problem was fixed.
- **Censored case**: a case that is still open when we stop watching. If it has been open four days, we know it lasted at least four days. We do not know its real duration. Throwing such cases away makes the City look faster than it is.
- **Holdout**: recent cases set aside and not looked at, so the final test of the model is on data that could not have influenced any choice.
- **As-of view**: the data as it stood at a past moment. A case opened later does not appear, and a closure recorded later is hidden.

## What changed my mind

Three results contradicted what the documentation, the file labels or my first reading suggested. Each one would have produced wrong features if taken at face value.

**1. The new system labels its timestamps as UTC, and the label is wrong.** Every value ends in `+00`. If that were true, converting to Boston time would put the busiest hour for new requests at 4 am, with 25% of all requests arriving before 6 am. Read exactly as written, the busiest hour is 8 am and 3% arrive overnight, which is the same pattern as the legacy system. So the digits are already Boston time. The adapter drops the label and does not convert. The City does not document this, so it is an inference. Section 9 gives two further checks that do not depend on hour-of-day patterns, the cost of being wrong, and the guards that stop the pipeline if the City ever changes the format.

**2. The files the original study used had every timestamp 4 or 5 hours early.** The 2015 to 2024 files downloaded in March 2026 and the same files re-issued by the City in September 2026 disagree on the opening time of every case. Compared without any rounding, the gap is exactly 4 hours on summer dates and exactly 5 hours on winter dates, plus a fraction of a second that the March files had cut off, for 99.98% of the 2,495,131 opening times present in both versions. That is the gap between Boston time and UTC. Two independent tests say the March files were the wrong ones. In the March files the busiest hour was 4 to 5 am and the recorded close time was 4 or 5 hours before the time written inside the closure note in 100% of cases. In today's files the busiest hour is 9 am and the two agree in 99.93% to 100% of cases in every yearly file. Durations are almost unaffected, because both ends moved together. Time-of-day features were not: a request filed at 9 am was treated as filed at 4 or 5 am.

**3. A legacy case shown as "Open" often means the City stopped recording, not that the case is still waiting.** 33% of legacy cases opened in 2026, 25% from 2025 and 16% from 2024 are still open in the files, against 3% to 8% in earlier years. The transportation department (mostly parking enforcement, which used to close within hours) is the clearest case: about 1% of its cases stayed open through May 2024, then 32% of June 2024's cases, and more than half of every month's cases from March 2025 onwards, reaching 86% for October 2026. Legacy files also stop at different dates: nothing in the 2011 to 2025 files was closed after 16 September 2026, and nothing in the 2026 file after 10 November 2026.

## Findings

### 1. Identity is clean

- Every case number is unique within its file. No legacy case appears in two yearly files, and the opening year always matches the file.
- Legacy numbers are 12 digits. New-system numbers look like `BCS-00123456`. The two never overlap.
- The identity used everywhere is source system plus case number. Cases are never matched across systems by address.
- 1,687 legacy closure notes cite a new-system case number, almost all from the 311 call centre's own queue. 1,332 of the cited cases exist in the new-system file. Those legacy closures are transfers: the work continued under the new number. They are classed as `transferred`, not as resolved.

### 2. The migration followed the City's schedule

For every service family that could be matched by name, steady intake in the new system starts within about a week of the date in the City's transition guide. See `transition_schedule.csv`.

| Service family | City's date | Steady intake since |
|---|---|---|
| Animal Control | 25 Jun 2025 | 1 Aug 2025 |
| Street Lighting | 21 Oct 2025 | 20 Oct 2025 |
| Urban Forestry | 28 Oct 2025 | 27 Oct 2025 |
| Parks Maintenance | 11 Mar 2026 | 9 Mar 2026 |
| Highways, Waste Reduction, Code Enforcement | 24 Jun 2026 | 18 to 24 Jun 2026 |
| Sharps (needle pickup) | 9 Sep 2026 | 8 Sep 2026 |
| Signs, Signals, Pavement Markings | 30 Sep 2026 | 29 Sep 2026 |
| Parking | 14 Oct 2026 | 12 Oct 2026 |
| Inspectional Services | 5 Nov 2026 | 4 Nov 2026 |

"Steady intake" is the first week with at least 10 cases. A few services show stray cases weeks earlier (one parking case on 10 September, for example), which is why the first case alone is a poor marker.

- The one gap: Animal Control's first published record is 1 August 2025, 37 days after the stated date. Cases opened in between are in neither file.
- Legacy intake fell to 2 cases in the week of 9 November 2026 and to zero after that. The last legacy case was opened on 10 November 2026.
- Total weekly volume across both systems stays between about 4,300 and 7,700 from June 2026 onwards (3,776 in Thanksgiving week), so there is no sign of a large loss of cases. Two weeks in early 2026 show 14,799 and 10,692 cases. Those are snow weeks (snow plowing and unshoveled sidewalk requests).
- The City reported that migrated services were dropped from the 2026 legacy file in August 2026 and restored by 25 August. Volumes show no remaining hole.

### 3. Older records keep changing

Comparing the March 2026 and December 2026 versions of the 2015 to 2024 files (`revisions_by_year.csv`):

| Change | Cases |
|---|---|
| In March, gone in December | 55,405 (35% of them were open; about 8% of all cases were) |
| New in December | 77,593, of which about 74,400 are bulk item and mattress pickups from 2023 and 2024 |
| Open in March, closed by December | 22,892 |
| Closed in March, open in December | 4 |
| Request type changed | 0 |
| Department changed, beyond a renaming | 680 (0.03%) |
| Reporting channel label changed | 41% to 53% of cases in every year |

- Consequence for monitoring: a case can disappear from the feed, and an old case can close years later. The reconciliation step must record both instead of assuming files only grow.
- Consequence for features: request type is stable. Department is nearly stable but reflects later re-routing. The legacy reporting channel cannot be trusted, because the same case carries a different label in the two versions about half the time.
- The March files are preserved as snapshot `20260311T000000Z-local-import` (2,550,536 rows, the exact raw count in the original README), so the original study stays reproducible on its original inputs.

### 4. Closure is recorded differently in the two systems

Share of cases by kind of closure, development view (`closure_classes_development.csv`):

| | Resolved | Noted | Duplicate or invalid | Transferred | Automated or other | Not closed |
|---|---|---|---|---|---|---|
| Legacy, opened 2022 | 58.2% | 23.5% | 5.9% | 0.0% | 6.5% | 6.0% |
| Legacy, opened 2025 | 48.5% | 21.9% | 2.9% | 0.1% | 1.1% | 25.4% |
| New system, opened 2026 | 65.7% | 16.7% | 0.0% | 3.4% | 1.9% | 12.3% |

"Not closed" for the new system includes recent cases that simply have not had time to close.

- "Noted" means the City acknowledged the request and closed it without recording work. It is a large share everywhere, and it varies by service from under 1% (needle pickup) to 75% (unauthorized vending).
- The new system has no "duplicate" or "invalid" category. It has "Transitioned" instead, which the adapter classes as `transferred`.
- The City's own overview says field crews now close cases from mobile tools as they work, where the legacy workflow often relied on end-of-day entry. Close times in the two systems therefore do not measure quite the same thing even for the same service.
- The new system uses six status values. Only `Closed` counts as closed. A category the City adds later is reported by the adapter instead of being guessed.

### 5. Categories do not line up

- Legacy: 178 request types in 2024 to 2026. New system: 105 services. The City states there is no direct equivalent.
- I drafted a name-based mapping of 83 legacy types to new services, with a confidence for each (`b311/mappings/service_legacy_to_new.csv`). By case volume, 71% of legacy cases and 71% of new-system cases have a high or medium confidence counterpart. 13% of legacy volume and 14% of new-system volume have none.
- The mapping is a judgment from names. No shared key exists to check it. Several are one-to-many: the legacy type "Tree Maintenance Requests" became three new services.
- Neighborhoods also differ. The legacy value was typed in by the call taker (23 values, some covering two areas). The new value is derived from the location on the Planning Department's map (26 values). A coarser grouping common to both is in `b311/mappings/neighborhood.csv`.

### 6. How much new-system history each service has

History is counted from the first week with at least 10 cases, up to the start of the holdout (`new_system_services.csv`).

| Provisional tier | Rule | Services | Share of new-system cases | Examples |
|---|---|---|---|---|
| Established | 1,000+ cases and 120+ days | 23 | 73% | Litter and debris, street light outage, missed waste pickup, pothole, animal issues, tree requests |
| Developing | 200+ cases and 45+ days | 18 | 10% | Needle pickup, traffic signal request, sticker request |
| New | 50+ cases | 24 | 16% | Illegal parking (8,418 cases but only 42 days), rat activity and all other Inspectional Services (18 days) |
| Sparse | under 50 cases | 40 | 1% | Snow plowing (1 case: no winter yet in the new system) |

These tiers describe the data. They are not a statement of what the product can answer, for a reason found on review: **the tiers count every case in the file, but residents file today's mix, not last year's.** The 23 established services hold 72.6% of all new-system cases and only 45.9% of the 17,535 requests opened since 23 November (8,047). Adding the developing services gives 56.3%. Illegal parking alone is 5,216 of those requests, 29.7%, and it has been in the new system for six weeks. These figures use opening times and service names only (`reports/experiments/coverage/`).

So coverage is measured on recent intake, with a rule that asks what is known on the day of the request instead of how much has accumulated in total. See [experiments.md](experiments.md), section 2.

### 7. Source cadence and lag

- The new-system file was written at 09:48 Boston time and holds cases opened up to 08:30 the same morning. So the City exports once a day, about an hour and a quarter behind real time, and a prediction made later in the day works from data up to about a day old.
- A second snapshot taken an hour after the first (`20261222T175606Z`) was byte-for-byte identical in all 17 files, which fits one export per day.
- One day's observation cannot establish the cadence. Daily snapshots from here on will measure it before the refresh schedule is fixed.

### 8. Integrity

| Check | Result |
|---|---|
| Duplicate case numbers | 0 in every file and across files |
| Unparseable dates | 0 |
| Closed before opened | 962 legacy cases, 960 of them from 2015 to 2017 |
| Closed with no close time | 2 |
| Missing service | 0% legacy, at most 0.3% of a month's new-system cases |
| Missing neighborhood | 0.2% to 1.0% of a month's legacy cases, 0.1% to 1.7% in the new system |
| Missing ZIP code | 17% to 27% of a month's legacy cases, under 3% in the new system |
| Submitted photo | no usable field in either recent source |
| Schema | all 17 headers match the expected layouts; unknown CSV resources in the catalog: none |

### 9. Clock verification

Everything time-related in the product depends on reading the City's timestamps correctly, so this was checked three ways and then guarded.

**Legacy files: exact comparison of the two versions** (`reports/original_study/clock_shift_exact.csv`, script `benchmarks/original_study/verify_clock_shift.py`). For every case present in both the March and the re-issued files, the March value was converted back the way a wrong "this is UTC" conversion would have produced it, and compared to the re-issued value with no rounding.

| Field | Values compared | Identical to the microsecond | Differ by under one second | In a clock-change hour | Anything else |
|---|---|---|---|---|---|
| Opened | 2,495,131 | 1,213,638 | 1,280,984 | 54 | 455 |
| Closed | 2,311,837 | 8,402 | 2,303,345 | 55 | 35 |
| Target date | 2,192,244 | 2,140,834 | 51,339 | 10 | 61 |

- "Under one second" is not noise. The March files dropped the fraction of a second and the re-issued files keep it (largest fraction seen: 0.997 s). Not one March value has a fraction.
- "Clock-change hour" is the one hour a year that happens twice when clocks go back, where a wall-clock time cannot be converted back unambiguously.
- The 455 other opening times are all within one minute. The 35 other close times are cases the City closed again, hundreds of days later. So nothing contradicts the explanation, and 99.98% of opening times, 99.9985% of close times and 99.997% of target dates are accounted for exactly.
- Independently, in each re-issued yearly file the close time equals the time printed inside the closure note for 99.93% to 100% of the notes that carry one. From 2015 on that is 110,000 to 276,000 notes per file (`files.csv`).

**New system: three checks, two of which do not use hour-of-day patterns.**

| Check | Reading the digits as Boston time | Reading them as UTC |
|---|---|---|
| Hour-of-day profile of 113,518 cases | Busiest hour 8 am, 3.1% before 6 am | Busiest hour 4 am, 25% before 6 am |
| 1,332 legacy cases closed with a note citing the new-system case that replaced them. Legacy times are verified above. | The new case was opened within 10 minutes of the legacy closing in 92.1% of pairs and within an hour in 97.5%. Median: 2.6 minutes before. In 99.0% it was opened after the legacy case existed. | Never within an hour. Median: 4 hours before. In 37% of pairs the replacement would have been opened before the case it replaced existed. |
| Street light outages reported online, which people file when it gets dark | Busiest hour 5 pm in November to January (51.5% of reports between 4 and 8 pm) and 9 pm in May to July (53.0% between 8 pm and midnight). Sunset in Boston is about 4:15 pm in December and 8:25 pm in June. | The winter surge would fall at noon and the summer one at 5 pm, in daylight. |

The City's data dictionary for the new system shows `+00` in its examples and names no time zone. So the reading is supported by three independent kinds of evidence and documented by none. It stays listed as an assumption.

**What it would cost to be wrong** (`reports/experiments/clock_sensitivity/`, script `benchmarks/new_system/clock_sensitivity.py`). The whole development pipeline was rebuilt under the UTC reading and scored on the same 57,714 cases. Lower is better; the metric is defined in experiments.md.

| Model | Verified reading | UTC reading | Difference (95% interval) | 7-day forecasts that move by more than 5 points |
|---|---|---|---|---|
| Counting curve per service | 0.11673 | 0.11679 | +0.00006 (−0.00004 to +0.00019) | 0.8% |
| Counting curve per service and time of day | 0.11562 | 0.11595 | +0.00033 (+0.00014 to +0.00056) | 4.5% |
| Gradient-boosted model with hour and weekday inputs | 0.12060 | 0.12176 | +0.00116 (−0.00053 to +0.00318) | 23.7% |

Durations barely change, because both ends of a case move together, and the yes/no labels agree for more than 99.98% of cases at every horizon. The more a model relies on the hour, the more it moves: a wrong clock would change one in four of the boosted model's 7-day forecasts by more than five points while leaving its average score almost unchanged. An error like this does not show up in an accuracy number, which is the reason for the guards.

**Guards** (`b311/clock.py`, 38 tests in `tests/test_clock_guards.py`). A build stops, instead of producing shifted data, when:

1. a timestamp carries an offset label other than the one this code was verified against (none for legacy, `+00` for the new system);
2. a file's hour-of-day profile fits a verified reference profile best at a shift of more than two hours, or more than 12% of its requests fall before 6 am;
3. in a legacy file, the close time equals the time printed in the closure note for fewer than 99% of notes.

All 17 current files are estimated at a shift of 0 hours and pass. All ten March 2026 copies are estimated at −4 hours and are refused, as is the new-system file when read as UTC. My first version of rule 2 looked only at the overnight share and the busiest hour, and a test showed it let a four-hour shift through; it now estimates the shift directly.

## Decision

**Combine the two systems in one schema. Do not combine their outcomes in one model by default.**

1. **One shared schema, two adapters.** Both systems are normalised to the same columns with one clock, one closure vocabulary and one identity rule (`b311/schema.py`, `b311/adapters/`). This is safe and is done.
2. **The product is built on new-system data.** It is the only source that is current, it is the system residents now file into, and its closure recording is consistent.
3. **Legacy outcomes are a hypothesis to test, not a default.** Pooling legacy history could help services with little new-system data. It could also import a different closure process, unstable labels and non-matching categories. Whether it helps will be measured on identical new-system test cases against a model trained on new-system data only. If it is used, three restrictions apply: transfers are never counted as resolutions, legacy cases are censored when their file or department stopped recording, and department-periods with broken closure recording (transportation from June 2024) are excluded.
4. **Fields that are not prediction inputs.** Department and team (set by routing, can change after creation), legacy reporting channel (unstable), anything derived from the closure.
5. **Which requests get an estimate** is decided per service and per day from what is known that day, not from the tiers in section 6: a service needs at least 100 recent cases old enough to answer the question, and some that are a month old. Measured on recent intake, 90.3% of requests meet that rule, 8.1% get a limited answer and 1.5% get none. The rule, its evidence and its weak spots (coverage fell to 20% to 29% for five weeks after the June 2026 migration) are in [experiments.md](experiments.md).

## Holdout

Cases opened on or after **Monday 23 November 2026, 00:00 Boston time** are reserved for the single final evaluation. The date was chosen from intake counts only. It keeps the three most recent full weeks whose 7-day outcome was already known at the snapshot (about 12,600 cases) and leaves the services that moved on 5 November at least 18 days of history.

- 17,535 cases in this snapshot are in the holdout. For them, this audit reports counts, duplicates, missing fields and date validity. It reports no closure share, closure kind or duration.
- Development work also hides every closure recorded on or after that date (`b311.asof.as_of`), so nothing about the holdout period reaches a model.
- Disclosure: before the date was fixed, two whole-file tallies (status values and closure categories for the entire new-system file) were printed during profiling. They were not broken down by date or service.

## One case, start to finish

A street light outage in Dorchester, reported by phone (case number ending 335).

| Stage | What it looks like |
|---|---|
| Raw record | `open_date` `2026-10-06 15:46:51.591+00`, `close_date` `2026-10-19 10:47:28+00`, `case_status` Closed, `closure_reason` Resolved, `service_name` Street Light Outage, `report_source` Call, `neighborhood` Dorchester |
| Normalised | opened Tuesday 6 Oct 2026 at 3:46 pm Boston time (19:46 UTC), closed 19 Oct at 10:47 am, kind `resolved`, channel `phone` |
| As of two days later | open, has waited 2.00 days, event not yet seen |
| As of seven days later | open, has waited 7.00 days. For the question "closed within 7 days?" the answer is now known: no |
| As of the holdout start | closed, kind `resolved`, duration 12.79 days |

A model evaluated on 8 October may use only the second row. That rule, applied to every feature, is what the next phase enforces.

## What this means for the original study

These are established by the audit. Their effect on the published 2.669-day result is measured in the next phase, on the preserved March files.

- The time-of-day features were built from timestamps 4 or 5 hours early.
- The study kept closed cases only. With 6% to 8% of cases open in its years, and 16% to 33% in recent years, closed-only error is not what a resident would experience.
- The transportation department's closure recording broke in June 2024, inside the study's test period. The parking cases that remain closed in the second half of 2024 are a selected subset.
- The administrative-closure filter removed closures written as "Case Noted" but kept those written as "Noted", which is the same outcome recorded through a different route and is the more common form from 2021 onwards.
- About 75,000 bulk item and mattress pickup cases from 2023 and 2024, the test years, were missing from the March files and have since been added by the City.

## Open questions

- The new-system clock reading is an inference from three independent checks, not something the City documents. The guards in section 9 exist because of that.
- Whether a daily refresh is the right cadence: needs several consecutive daily snapshots.
- Why 55,405 older cases were removed. The removals are concentrated in open cases and in services that migrated first, which suggests the City purged cases it moved, but nothing published confirms it.
- Which version of the legacy reporting channel label is correct.
