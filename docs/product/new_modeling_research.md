# New modeling research

This is the record of the fourth workstream of the brief of 23 December 2026, as reordered by the decisions of 24 December: the City's target closure date, how good a displayed duration is for a new request, why some requests close quickly and others stay open very long, administrative closure against actual resolution, service-specific forecasting, missing data, operational information not tried before, and the life of a request across daily copies of the City's file. Newest part last. It is research. The released model, the approved release candidate and the registered prospective study are not touched by anything here.

**Rules every part follows.**

- Development data only. No outcome of a request opened on or after 23 November 2026 is read. Where a question can only be asked of a later copy of the City's file, the script names the columns it reads, and none of them says whether or when anything closed.
- Nothing is written or printed that describes fewer than 11 requests. Every table goes through the rule of `benchmarks/request_signals/report_fields.py`, with every column classified in `benchmarks/new_modeling/fields.py`. A share is written with only as many decimal places as its group size allows (one below 100 requests, two below 1,000, three below 10,000, four from there on), because a share written to many digits gives away the count it was computed from.
- No call to Open311, nothing a resident wrote, no photograph.
- Every result says whether it is exploratory or independently verified. Scores on the development folds are exploratory: those folds have been used many times.

Every run is a line in [`reports/new_modeling/ledger.jsonl`](../../reports/new_modeling/ledger.jsonl) with the data version and the code revision.

```bash
python benchmarks/new_modeling/target_dates.py        # section 1: what the City's target is, and how often it is met (16 seconds)
```

## 1. The City's target closure date: what it is

**The question.** The City's file carries a target closing date for almost every request. When is it set, does it change afterwards, how much does it vary, is it a commitment the City works to, and how often is it met? Section 2 then asks whether it improves a forecast.

**Why it might matter.** If the target were a case-by-case estimate made by someone who has seen the request, it would hold information no model of ours has. If it were filled in later, using it would leak the outcome. Both had to be settled before any forecast used it.

**Population and period.** All 95,983 requests of the new system opened before 23 November 2026 (August 2025 to November 2026), as the file of 22 December shows them. For the legacy system, 3.49 million requests of 2011 to 2026. For two questions, two daily copies of the City's file (22 and 23 December) and two versions of the legacy yearly files (March and December 2026). Tables are in [`reports/new_modeling/target_dates/`](../../reports/new_modeling/target_dates/).

**This part fits nothing and scores no model.** There is no comparator. Its numbers are counts and shares of all requests, not estimates from a sample, so they carry no interval. They are descriptive facts about development data, checked on two systems and on two copies of each file.

### 1.1 The target is the opening time plus a fixed number of days, per service

| | |
|---|---|
| Requests that carry a target, new system | 99.93% of 95,983 |
| Requests that carry a target, legacy system | 84.9% of 3,494,678 |
| Target is a whole number of 24-hour days after the opening, to the second | 86.9% |
| The same, and up to a minute more (the target sits on a whole minute) | 12.7% |
| Anything else | 0.4% (358 requests) |

The last three rows are for the services whose targets are whole days, which is all but three (`offsets.csv`). Days are 24 hours each, counted on the clock that does not jump: across a clock change the target is an hour off on the wall clock. They are calendar days: 27% of targets fall on a weekend (`working_day_rules.csv`, last row).

Which targets exist (`durations.csv`): 1 day for 54.1% of requests, 3 days for 35.2%, 2 days for 4.8%, 14 days for 3.5%, 180 days for 0.7%, 500 days for 0.7%, 30 days for 0.4%, 90 days for 0.2%.

**One target per service.** 96.5% of requests carry the most common target of their service. Of the 38 services with 300 or more requests, 33 have a single target that 11 or more requests carry (`by_service.csv`). The exceptions are three street-light services, whose target was changed in April 2026 (1.5 below), Dead Animal General (a second target on about 0.5% of its requests) and Missing / Knocked Down Sign.

**Three services follow a working-day rule instead** (`working_day_rules.csv`). Missing / Knocked Down Sign: every target falls on a working day at the same time of day (18:00 UTC), most often 10 working days after the opening. Two building services of Inspectional Services: most often 3 working days. These are 732 requests in all.

**The legacy system used working days throughout** (`legacy_by_year.csv`): 92% to 97% of its targets fall on a working day in every year, and a type's target in calendar days moves with weekends and holidays.

### 1.2 It is set at filing

Three facts say so.

- **It is computed from the opening time.** A target assigned when someone first handles the request would sit at an arbitrary distance from the opening. 99.6% sit at a whole number of days, to the second or the minute.
- **It is there when a request first appears.** Of the 607 requests that are in the copy of 23 December and not in the copy of 22 December, every one carries a target, and every one whose service has a current target carries exactly that one (`first_seen.csv`).
- **A change of policy is not applied backwards.** When the street-light targets changed in April 2026, requests opened before kept the old target, including those still open at the time: the new targets appear on requests opened from April on (`target_changes.csv`).

### 1.3 It almost never changes afterwards

- One day apart, 11 of 113,500 targets differ between the two copies, and fewer than 11 service names (`changed_between_copies.csv`).
- Nine months apart, the legacy files' targets are the same moment for all cases of 2015, differ for fewer than 11 cases in each year from 2016 to 2023, and for 34 of 258,000 in 2024 (`legacy_versions.csv`).
- In the services whose targets are whole days, 0.4% of targets are not a whole number of days after the opening. That is an upper bound on targets that were recomputed after filing, for instance when a request was moved to another service.

**What this means for leakage.** The target can be treated as known at filing. Two cautions remain. A request that is moved to another service can carry that service's target, as it carries that service's name: the file shows both as they stood on the day of the copy. And two daily copies are too few to follow a target over a request's whole life. The daily collection will answer that (section on the request lifecycle).

### 1.4 How often it is met

**70.7% of the 92,425 requests whose target moment lies inside development were closed by it.** A hand-off is not a closure. By service the share runs from 9% to 97% (`by_service.csv`, all services with 300 or more requests):

| Met for | Services (target) |
|---|---|
| 90% or more | Needle Pickup 97% (3 days), Dead Animal General 94% (1), Fallen Tree or Branches 93% (3), Improper Trash Storage 92% (1), Trash Placed Out Early 92% (1), Illegal Parking 92% (3), Overgrown Weeds 91% (1), Sticker Request 90% (1) |
| 75% to 89% | Wild Animal Issue 88% (3), Illegal Dumping 87% (1), Missed Waste Pick-up 86% (1), Litter & Debris 84% (1), Overflowing Trash 83% (1), Construction Debris 82% (1), Unauthorized Signage 82% (1), Domestic Animal Issue 78% (3), Illegally Blocked Sidewalk 76% (1) |
| 40% to 74% | Other 68% (1), Lost Pet 66% (3), Park Litter & Debris 63% (2), Street Light Knockdown 59% (1), Missing / Knocked Down Sign 57% (14), Park Groundskeeping 49% (2), Parks General Request 47% (2), Rat Activity 45% (3) |
| Under 40% | Tree or Stump Removal 38% (3), Pruning Request 35% (3), Illegal Graffiti 34% (3), Street Light Outage 32% (14), Street Light Other 28% (3, until April 2026), Pothole 26% (1), Planting Request 26% (3), Broken Park Equipment 23% (2), Utility Contractor Complaints 23% (1), Sidewalk Repair 13% (1), New / Modified Sign Request 12% (30), Abandoned Vehicles 9% (3) |

Nothing can be said yet about Traffic Signal Request (180 days) or about Street Light Other since April 2026 (500 days): no target of theirs has come due.

**By department** (`by_department.csv`): Public Works 73%, Parks & Recreation 51%, Transportation 76%, Animal Care & Control 81% to 82%, Inspectional Services 52%.

**Over time** (`by_month.csv`, `by_service_month.csv`): 51% to 83% by month of opening, which mostly follows the mix of services as they joined the new system. Within a service the record is steady from month to month. Litter & Debris stays between 77% and 88%, Sidewalk Repair between 7% and 16%, Domestic Animal Issue between 69% and 87% over 16 months. Street Light Outage is the one large service that moved: 12% to 28% under the 3-day target, 46% to 55% in the summer under the 14-day target, 30% to 36% in October and November.

**The legacy system** (`legacy_by_year.csv`): 60% to 77% in every year from 2011 to 2024, 62% in 2025 and 53% in 2026, when most services had left it.

### 1.5 It is a standard on paper, and the work does not follow it

- **The same target is met 13% of the time by one service and 92% by another.** Sidewalk Repair and Trash Placed Out Early both have one day.
- **Closures do not bunch before a deadline** (`around_the_deadline.csv`). Among requests still open, the chance of closing in the tenth of the time just before a mark is compared with the tenth just after. Requests with a 1-day target and requests with a 3-day target are each watched around 24 hours and around 72 hours, so that each is the other's comparison. Before-over-after is 1.81 at their own deadline for the 1-day requests and 1.44 for the 3-day requests at that same mark. At 72 hours it is 1.80 for the 3-day requests at their own deadline and 2.74 for the 1-day requests, for whom nothing is due. A deadline effect would make the own-deadline ratio the larger one at both marks. It is larger by a quarter at one and smaller by a third at the other: what the ratios show is the daily rhythm of each group of services.
- **When a target was lengthened, closing did not slow down** (`target_changes.csv`, `closing_by_stretch.csv`). Street Light Outage went from 3 days to 14 in April 2026. Under the longer target the chance per day of closing is the same or higher in every stretch of time but one: 0.036 against 0.039 on day 3, and 0.026 to 0.030 against 0.012 to 0.022 on days 4 to 10. Closed within 30 days: 56% against 40%. The teams the file names for these services change at the same date, so this is not the effect of the target. It shows that a deadline of 3 days was not what moved the work.
- **A target of 500 days** (Street Light Other since April 2026) is not a service standard in any practical sense.

### 1.6 After a missed target

For the requests still open at their target, the share closed within 7, 30 and 90 more days (`by_service.csv`):

| Service (target) | Still open at the target | Closed within 7 more days | 30 more | 90 more |
|---|---|---|---|---|
| Litter & Debris (1 day) | 13% | 67% | 72% | 84% |
| Missed Waste Pick-up (1) | 14% | 77% | 79% | |
| Pothole (1) | 70% | 51% | 66% | 69% |
| Park Groundskeeping (2) | 44% | 50% | 75% | 87% |
| Illegal Parking (3) | 7% | 31% | 58% | |
| Domestic Animal Issue (3) | 22% | 32% | 48% | 53% |
| Pruning Request (3) | 63% | 16% | 31% | 55% |
| Illegal Graffiti (3) | 63% | 19% | 29% | 46% |
| Street Light Outage (14) | 66% | 11% | 29% | 50% |
| Sidewalk Repair (1) | 82% | 9% | 12% | 16% |

Two patterns. In the fast waste services a late request is mostly closed within a week (two in three to three in four), and about a quarter are still not closed a month later. In the slow services the target says little: most requests pass it, and the wait after it is long.

**"Overdue by x days" is not a new signal.** Because the target is the opening time plus a number of days fixed by the service, the time until the target and the time past it are the request's age minus a constant. A forecast that knows the service and how long the request has been open already knows both. This is passed to the work on requests that are already open.

### 1.7 What follows for forecasting

1. **The target holds no information about a single request beyond its service.** It is a constant per service for 96.5% of requests. It cannot tell two requests of the same service apart, which is what the question of the request-signals research asked for.
2. **Three places remain where it could help**, and section 2 tests them:
   - a forecast of "closed by the City's target" for a new request, which is a forecast at a horizon the service sets;
   - a starting point for a service the system has barely seen, since a new service's target is known from its first request;
   - a visible change of policy on a date (the street lights), which is one event and cannot be tested.
3. **For the page.** The City's target read as a promise would be wrong for most requests of a third of the services. Read as a fact with its record ("the City aims for 3 days; about 8 in 10 of these are closed by then") it is honest where the record is steady, and it never implies that the City promises an outcome.

### 1.8 Limits

- "Closed" is the City's recorded closure. It says nothing about whether the problem was resolved.
- The comparison of the two street-light targets is before and after a date. It is not an experiment.
- Two daily copies show what changes in a day, not over a request's life.
- The file shows each request as it stood on 22 December. A target that had been changed before that day shows its last value.

**Cost.** 16 seconds on one core. **Status.** Descriptive, verified on two systems and two copies of each file. **For residents.** Nothing changes yet. **Decision recommended.** Treat the target as a per-service constant that is known at filing. Do not show it as a promise. Whether its record can be shown is decided by section 2 and by the evaluation of what a page displays.
