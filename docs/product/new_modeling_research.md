# New modeling research

This is the record of the fourth workstream of the brief of 23 December 2026, as reordered by the decisions of 24 December: the City's target closure date, how good a displayed duration is for a new request, why some requests close quickly and others stay open very long, administrative closure against actual resolution, service-specific forecasting, missing data, operational information not tried before, and the life of a request across daily copies of the City's file. Newest part last. It is research. The released model, the approved release candidate and the registered prospective study are not touched by anything here.

**Rules every part follows.**

- Development data only. No outcome of a request opened on or after 23 November 2026 is read. Where a question can only be asked of a later copy of the City's file, the script names the columns it reads, and none of them says whether or when anything closed.
- Nothing is written or printed that describes fewer than 11 requests. Every table goes through the rule of `benchmarks/request_signals/report_fields.py`, with every column classified in `benchmarks/new_modeling/fields.py`. A share is written with only as many decimal places as its group size allows (one below 100 requests, two below 1,000, three below 10,000, four from there on), because a share written to many digits gives away the count it was computed from. From section 2 on, the tables of a study are also compared with each other, so that no small group can be worked out by subtracting one from another (`benchmarks/new_modeling/recoverable.py`).
- No call to Open311, nothing a resident wrote, no photograph.
- Every result says whether it is exploratory or independently verified. Scores on the development folds are exploratory: those folds have been used many times.

Every run is a line in [`reports/new_modeling/ledger.jsonl`](../../reports/new_modeling/ledger.jsonl) with the data version and the code revision.

```bash
python benchmarks/new_modeling/target_dates.py        # section 1: what the City's target is, and how often it is met (16 seconds)
python benchmarks/new_modeling/displayed_duration.py  # section 2: which services may show one typical duration (9 seconds)
python benchmarks/new_modeling/target_forecasts.py    # section 3: does the City's target improve a forecast? (8 seconds)
python benchmarks/new_modeling/fast_and_slow.py       # section 4: quick and very long requests, and modeling them apart (41 seconds)
python benchmarks/new_modeling/closure_meaning.py     # section 5: what a closure means, and whether the record stays (30 seconds)
python benchmarks/new_modeling/lifecycle.py           # section 6: when each idea about the life of a request can be tested (1 second)
python benchmarks/new_modeling/service_policy.py      # section 7: a method for each service (7 seconds)
python benchmarks/new_modeling/headroom.py            # section 8: how much any forecast could still gain (39 seconds)
python benchmarks/new_modeling/missing_outcomes.py    # section 9: what the file does not say (11 seconds)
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

## 2. Which services may show a new request one typical duration

**The question.** Yash's decision of 24 December: "For new requests, retain a single typical duration only where its accuracy as displayed has been validated." Which services is that, by which rule, and does the rule hold on requests it has not seen? What should the page say for the others?

**Why it might fail.** The middle of a closing curve can be right on average and still mislead everyone who reads it. For requests that are already open that is what happened: a number of days was right as a middle, and only 21% of requests closed between half and twice the time it stated.

**What is scored is the wording.** The words come from the product's own code, copied character for character and compared with it by a test (`page_words.py`). The number behind them is the product's: the middle of the released model's curve, cut at the longest horizon the service supported that morning.

> **Corrected on 24 December after an independent review.** The rule of 2.1 let an hour pass that had been checked only to the day. **The list of twelve in 2.2 and points 1 and 2 of 2.7 are replaced by section 2.9:** five services may show a typical duration, and every other answered service shows a share in words.

### 2.1 The rule

It was written down, tested on invented requests, rehearsed on shuffled outcomes and pushed at `48243f8` before any service was scored. It has not been changed since.

A service may show a typical duration if, among its answered requests that would have been shown one and whose check fell in the last eight weeks:

| | Condition | Why this limit |
|---|---|---|
| Enough evidence | At least 200 requests | What the evaluation plan asks for one service (R5) |
| An honest middle | 40% to 60% were closed by the stated time | "Typical" promises half. Ten points is R5's limit |
| Right as read | At least half were closed between half and twice the stated time, or within a day of it | A number that describes most of the people who read it |
| Seldom badly late | At most one in five were still not closed after three times the stated time, and at least a day past it | The contract for open requests calls a wait unusual when at most one in five are still open. Otherwise the page would have to call a wait three times the stated one usual |

A request can be checked once it has been watched for three times the stated time. That depends on the calendar alone. One that is still open then counts as badly late and is never left out. A request handed to another queue counts as never closed.

### 2.2 The list on 23 November 2026

**Twelve services qualify:** Litter & Debris, Missed Waste Pick-up, Dead Animal General, Trash Placed Out Early, Needle Pickup, Improper Trash Storage, Illegal Dumping or Disposal, Overflowing Trash, Fallen Tree or Branches, Wild Animal Issue, Sticker Request, Construction Debris.

All twelve are usually told a time under a day. The measures per service are in `by_service.csv`.

**Why the others do not:**

| Reason | Services |
|---|---|
| Closed sooner than said | Illegal Parking: 64% by the stated time. The page says about 2 hours and the City is faster. It had been answered for under two weeks, all of them after 9 November |
| Too often badly late | Domestic Animal Issue (29%), Illegally Blocked Sidewalk (29%), Other (31%) |
| Not right as read | Pothole, Pruning Request, Utility Contractor Complaints, Park Groundskeeping, Street Light Outage, Tree or Stump Removal, Broken Park Equipment. Their durations are honest middles, and only 8% to 32% of requests close anywhere near them |
| Never reaches a middle | Sidewalk Repair, New / Modified Sign Request, Install New Signal: fewer than half close within the time the product looks ahead |
| Too few to check | Traffic Signal Request, Unauthorized Signage, Overgrown Weeds, Parks General Request, Street Light Knockdown, Street Light Other, Missing / Knocked Down Sign, Unauthorized Vending, Abandoned Vehicles |

Illegal Graffiti stays with counts only, by the final evaluation.

### 2.3 Does the rule hold on requests it has not seen?

The services were chosen at six dates from 31 August to 9 November with what was settled by each date, and checked on the requests of the two weeks that followed (`later_requests.csv`; 95% intervals from resampled weeks).

| Requests filed after the choice | Checked | Closed by the stated time | Closed about then | Badly late |
|---|---|---|---|---|
| Services that had qualified | 20,127 | 45.9% (42.8 to 48.7) | 88.4% (86.2 to 90.3) | 10.8% (8.9 to 13.0) |
| Services that had not | 11,069 | 53.5% (50.0 to 57.0) | 64.5% (56.3 to 73.6) | 22.2% (17.3 to 26.9) |

- **It holds where it matters most.** In none of the six windows were more than 15.1% of the qualifying services' requests badly late.
- **The stated time runs a little short.** 45.9% are closed by it instead of 50%, and 37% in the two weeks from 28 September, when the City slowed down. This is the weakest part.
- **Service by service it holds most of the time.** Of 49 times that a qualified service had 100 or more requests in the two weeks after, it still met all conditions 36 times. Ten times the middle was off, three times too many were badly late (`what_broke.csv`).
- **The list is steady.** Of the ten services that qualified on 28 September, nine still did on 23 November. The tenth, Overgrown Weeds, had become too rare to check.
- **It does not depend much on where the limits are drawn, except for the middle** (`variants.csv`). Asking for 45% to 55% leaves 6 services, asking that it hold in each half of the eight weeks leaves 6, and badly late at most 15% leaves 7. Every variant lands within a few points on later requests.

### 2.4 What "about 3 hours" is worth

**The day is right and the hour is not.** Of requests told less than 12 hours, 52% are closed by the stated time and 88% within a day of it. But only 40% are closed between half and twice the stated time: 30% sooner than half, and 29% later than twice (`by_statement.csv`). A resident may plan the day around it and not the afternoon.

**From two days on, a single number describes almost nobody.** Durations of 2 days or more are fair middles (48% to 54%), and only 15% to 26% of requests close anywhere near them. This is the pattern already found for open requests: one group is closed soon, another stays, and the middle lies between them where few requests are.

**Evenings and weekends are told too long, working hours too short:** 56% to 57% against 46% closed by the stated time (`by_part_of_day.csv`).

### 2.5 The strongest simple comparator

On the same requests, against the middle of the service's own counting curve, in the same words (`comparators.csv`):

| | Released model | Service's own curve | Difference (95% interval) |
|---|---|---|---|
| Average miss, capped at 7 days | 1.05 days | 1.09 days | −4.1% (−4.7% to −3.5%) |
| Average miss, capped at 30 days | 3.76 days | 3.81 days | −1.3% (−1.8% to −0.8%) |
| Closed about then | 80.1% | 79.6% | +0.5 points (0.3 to 0.7) |
| Badly late | 14.4% | 15.1% | −0.7 points (−1.0 to −0.5) |

The gain is steady and below the 5% ambition. A resident would not notice it: about an hour on a miss of a day.

The City's target read as a duration ("about 3 days") misses by 1.60 days where the model misses by 1.07, a third less for the model (−0.53 days, −0.58 to −0.50). 79% of requests are closed by the target, so it is an outer limit for most services and not a typical time.

### 2.6 What to say instead

**"About N in 10 requests like this are closed within a week" holds as worded** (`weekly_words.csv`). For services that had passed its check:

| Said | 2 in 10 | 3 in 10 | 4 in 10 | half | 6 in 10 | 7 in 10 | 8 in 10 | almost all |
|---|---|---|---|---|---|---|---|---|
| Happened | 20% | 30% | 42% | 49% | 61% | 73% | 78% | 96% |

Service by service it still held in 38 of 43 two-week windows.

**A week says too little about a service that closes in hours.** That was seen after the first run, so what follows was added later and is weaker evidence. The same sentence can be asked of a day, of 3 days or of a week. Taking the shortest by which at least "about 7 in 10" are said to close, Illegal Parking reads "about 9 in 10 within a day" (93% were), Domestic Animal Issue "about 7 in 10 within a day" (69%), Pothole "about 6 in 10 within a week" (62%), Sidewalk Repair "about 2 in 10 within a week" (21%). It holds for all ten services with enough requests to check (`sentence_by_service.csv`, `share_sentence.csv`).

**"More than a month" is the weakest line on the page** (`more_than.csv`). Of 2,383 requests told so, 29% were closed within the month and 23% within a week.

**"Most are closed in A to B" is honest and wide** (`range_words.csv`): 91% fall inside, where "most" stands for 8 in 10.

### 2.7 Recommendation for the page

1. **Qualifying services:** the typical duration as the headline, and one plain line that says what it is: "Half of requests like this are closed sooner, and half take longer." Not the hours as a promise.
2. **Every other answered service:** the sentence, for the shortest of a day, 3 days and a week by which most are closed. It replaces "More than a month" too.
3. **A service with fewer than 200 recent requests to check, or whose sentence missed by more than 10 points: no number.** For small services the weekly sentence said too little by 10 to 20 points in its lower range (73 and 361 requests told 3 and 4 in 10, of which about half were closed).
4. **Keep "closed" and "fixed" apart next to every number.** Of the closures of Construction Debris 47% are marked resolved, of Illegal Dumping 63% (`by_service.csv`).

On the requests of the four weeks before 23 November this shows a typical duration to 56%, the sentence to 36%, and no number to 8% (`coverage_now.csv`).

**Keeping the list current.** The list ages. Until the first independent check it should be a fixed list in the release policy, next to the services held to counts. The product's daily job already logs the typical duration it gives each request (`b311/ops/predictions.py`), so the same rule can be applied to that log later. `displayed_duration.choose` is the reference. Applying it reads outcomes of the registered study's period, so it should not start before that study has been evaluated on 2 March 2027.

### 2.8 Status and limits

- **Exploratory.** The eight development windows have been used many times. The services were chosen and tested on separate weeks, but the model and the wording were built on the same data.
- **The first independent check:** requests filed from 28 December 2026 to 21 February 2027, scored once with the rule as committed at `48243f8`, after the registered evaluation has run. Nothing about the rule may change before then.
- **No winter in it.** The windows run from August to November. Whether the list holds under snow is not known.
- **A month has passed** since the last request used here. The reserved weeks after 23 November were not looked at.

**Cost.** 9 seconds on one core, no training. **For residents.** Twelve kinds of request keep a single, honest time. The rest stop showing a number that fits one request in four. **Decision recommended.** Adopt the rule and the list, and replace the duration by the sentence everywhere else.

### 2.9 Correction: the hour held to the hour

**What the review found.** Eleven of the twelve services are usually told 4 hours or less, and only 40% of requests told less than 12 hours are closed between half and twice that time. They passed on the words "or within a day of it". So the day was checked and the displayed hour was not. **The review is right.** Section 2.4 had the number and drew no consequence from it.

**The strict rule** was committed at `e571a4a` before it was applied to any service: the same limits on the same requests, without the allowance of a day. At least 200 requests, 40% to 60% closed by the stated time, at least half closed between half and twice of it, at most one in five not closed after three times.

**What may be shown** (`strict_by_service.csv`, `strict_over_time.csv`):

| Service | Usually told | Closed between half and twice | Passed the strict rule | Show |
|---|---|---|---|---|
| Improper Trash Storage | about 3 hours | 53% | at 7 of 7 checks | the duration |
| Trash Placed Out Early | about 4 hours | 54% | 7 of 7 | the duration |
| Needle Pickup | under an hour | 60% | 3 of 3 | the duration |
| Missed Waste Pick-up | about 16 hours | 64% | 4 of 7 | the duration |
| Sticker Request | about 2 hours | 69% | 4 of 6 | the duration |
| Illegal Dumping or Disposal | about 4 hours | 53% | 1 of 7, the last | "About 9 in 10 within a day" |
| Litter & Debris | about 3 hours | 49% | 5 of 7, not on 23 November | "About 9 in 10 within a day" |
| Dead Animal General | about 2 hours | 51% | 2 of 7, not on 23 November | "About 9 in 10 within a day" |
| Fallen Tree or Branches | about 2 hours | 30% | never | "About 9 in 10 within a day" |
| Overflowing Trash | about 3 hours | 41% | never | "About 8 in 10 within a day" |
| Wild Animal Issue | about 3 hours | 33% | never | "About 8 in 10 within a day" |
| Construction Debris | about 3 hours | 43% | never | "About 8 in 10 within a day" |

Illegal Dumping passes on 23 November and did not at any of the six checks before. The rule would let it keep its hours. I recommend against it.

**Tested on later requests.** Of 13,398 requests of services that had passed, filed in the two weeks after each check, 46% were closed by the stated time, 54% between half and twice of it, and 18% not after three times. It holds, with little to spare. Service by service it still held 17 of 25 times (`strict_later.csv`, `strict_broke.csv`).

**The sentence is the sturdier of the two.** For every answered request of a service whose sentence had passed its check (`day_words.csv`):

| Said, within a day | 7 in 10 | 8 in 10 | 9 in 10 | almost all |
|---|---|---|---|---|
| Happened | 72% | 79% | 88% | 95% |
| Requests | 2,775 | 4,941 | 14,128 | 2,693 |

In the two weeks after, it was within 10 points in 85 of 95 service-windows and within 5 points in 55 (`day_words_later.csv`).

**For the page.** The five services keep a typical duration, with the line that half take longer. Every other answered service whose sentence holds shows the sentence: for a day where at least about 7 in 10 are said to close in one, else for 3 days or a week. The rest show no number. On the requests of the four weeks before 23 November that is 24%, 69% and 8%.

## 3. Does the City's target improve a forecast?

**The question.** Section 1 found that the target is a fixed number of days per service, set at filing. It cannot tell two requests of one service apart. Three uses are left: a forecast of whether the target will be met, a signal that a policy has changed, and a starting point for a service the system has barely seen.

**What would count as success** was committed at `168df43`, before the first run.

| Use | Success means | Result |
|---|---|---|
| The chance that the target is met | A lower squared error than the service's own record of the last eight weeks, with an interval that excludes zero | **Yes, by a little:** −2.1% (−2.7 to −1.5) |
| What the target adds to the released model | At least 2% better on the primary metric | **No:** −0.3% at best |
| A starting point for a new service | Recovers more of what full history would give than the scaled start does, in the first two weeks | **No** |

**Population and period.** Development requests of the eight two-week windows from 3 August to 22 November 2026: 47,183 answered requests whose target had come due for the first use, 57,721 requests for the second, 19 large services made to look new for the third. Intervals from resampled weeks. A service's target on a morning is the most common one among its requests of the four weeks before. No request's own target is used, because a resident asks before filing.

### 3.1 Will it be closed by the City's target?

| Forecast of "closed by the target" | Squared error | Against the service's record |
|---|---|---|
| The released model, read at the service's target | 0.1288 | −2.1% (−2.7 to −1.5) |
| The service's record: the share closed in time over the last eight weeks | 0.1316 | |
| The service's own counting curve | 0.1316 | 0.0% (−0.3 to 0.3) |
| A curve of all services with the same target | 0.1835 | +39% |
| The target at its word: always met | 0.2539 | +93% |

**As a sentence it holds.** "The City aims to close these within 3 days. About 9 in 10 are." After passing the check of section 2 (200 requests, within 10 points), it still held in 85 of 94 two-week windows. The words against what happened are within 6 points at every step (`target_met_words.csv`). On 23 November it holds for 22 services, from Sidewalk Repair (1 day, about 1 in 10) to Needle Pickup (3 days, almost all) (`target_met_by_service.csv`).

A page does not need the model for this. The service's own record says nearly the same.

### 3.2 What the target adds

**Nothing for answered requests:** every use of it is within 0.02% of the released model. Over all requests the best is −0.3%, and all of that comes from services with little history.

**That small gain is not the target's either.** This was checked after the first run, because one result looked too good: counting only cases under the current target was 4% better on services that are not answered, most of which have only ever had one target. The same method without the target does exactly as well (`target_itself.csv`).

| On services under 30 days old, counting alone | Against the released start | Against the same method without the target |
|---|---|---|
| Counting only the current target's cases | −8.8% | +0.2% (−0.2 to 0.7) |
| Starting from services with the same target | −8.1% | +1.0% (−3.8 to 4.6) |

What helped was leaning half as much on the all-services curve. That is a fault of the released starting point, already known from the earlier research, where the scaled start repairs it better (−13.2% on the same requests).

**The one change of policy.** Street Light Outage went from 3 days to 14 in April 2026. Counting only cases since then improves its 30-day forecast by 4.7% (1.3 to 8.5). Letting recent weeks count more does the same without knowing about the change (4.2%, 1.1 to 7.7). For the two smaller street-light services it does not help, and for one it is worse. One event is a description and not a test (`policy_change.csv`).

### 3.3 A starting point for a new service

Large services were made to look as if they had started 1, 3, 7, 14 or 28 days ago. Percent of the gain of full history that each start recovers (`made_young.csv`):

| Start | 1 day | 3 days | 7 days | 14 days | 28 days |
|---|---|---|---|---|---|
| Released: all services | 30.5 | 71.2 | 91.4 | 96.8 | 99.5 |
| Services with the same target | 31.8 | 69.6 | 90.6 | 96.6 | 99.5 |
| Scaled to the service's own speed | 67.2 | 87.4 | 96.4 | 98.1 | 100.0 |
| Same target, and scaled | 67.5 | 87.7 | 96.6 | 98.2 | 100.0 |

The target start is no better than the released one. Put under the scaled start it changes the score by −0.1% at one day of history (−1.2 to 0.9). Services with the same target are not alike: Sidewalk Repair and Trash Placed Out Early both have one day.

### 3.4 Conclusion

- **For forecasting, the City's target is closed as a source.** Every use was compared with the strongest method that does without it, and none is better.
- **For residents it can be a true sentence** where the check holds. It is a second number on a page that should have one, and for slow services it reads as a complaint about the City ("aims for 1 day, about 1 in 10 are"). Recommendation: at most in "More details", worded as an aim with its record and never as a promise. Not on the default screen.
- **For requests that are already open** the time until the target is the request's age minus a constant, so it adds nothing there either.

**Cost.** 8 seconds on one core. **Status.** Exploratory, on development windows used many times. The two negative results are the firmer ones: they had every chance to look good. **Decision recommended.** Do not add the target to the model.

## 4. Why some requests close quickly and others stay open very long

**The question.** What separates the two, and does it help to model them apart? Only what can be said at filing. Requests that are already open belong to the request-signals research.

**Population and period.** Part 1: requests watched for at least 30 days, in the 33 services with 300 or more of them. "Quick" is closed within a day, "long" is not closed within 30 days. Part 2: the eight development windows from 3 August to 22 November 2026, against the released model. The bar for part 2 was committed at `8418eda` before the first run: at least 2% better, with an interval that excludes zero.

### 4.1 Mostly it is the service, and the rest is not in the file

| Share of the difference that goes with | Quick | Long |
|---|---|---|
| The service itself | 39% | 27% |
| Inside a service, everything known at filing together (an upper limit) | 7% | 3% |
| and the date, so what became of others filed at the same time | 9% | 7% |
| and the team on record, known only afterwards | 14% | 12% |

The last three rows are of what is left once the service is known, from a trained model scored on requests held out at random (`predictable.csv`). It may learn from requests filed the same day, so no forecast can reach it. **With hindsight and everything the file records, about 86% or more of the difference between two requests of the same service stays unexplained.**

The largest single thing inside a service is the day: how other requests filed that day fared goes with 12% of "quick", of which the weekday pattern is about 5% (`what_explains.csv`). The same week gives 3%. So a service has good and bad days, and one day says little about the next.

### 4.2 "Exceptionally long" is three different things

Of all requests, 19% are not closed within 30 days (`what_becomes.csv`): 10% are still open, 5% were closed later, 4% were handed to another queue.

1. **Slow work.** Sidewalk Repair (68% still open), Planting Request, Street Light Outage, Pruning Request, Tree or Stump Removal, Broken Park Equipment. Many do close after more than a month (17% to 36%, Sidewalk Repair 2%).
2. **Hand-offs.** The record ends when it moves to another team or system, and the product counts it as never closed. This is over half of the long requests of Litter & Debris, and 28% of all requests filed as "Other".
3. **Records that are never closed.** In the quick services almost nothing is closed after 30 days: 0.1% of Litter & Debris, none of Missed Waste Pick-up, Improper Trash Storage, Illegal Dumping, Trash Placed Out Early or Sticker Request, while 2% to 3% are still open in the services where the number is large enough to show. My reading, which the file cannot prove, is that such a record was forgotten rather than that the work is still under way.

**How they end** (`how_closed.csv`, `clean_up_days.csv`). Of closures within an hour 27% are marked noted (acknowledged, no work recorded), against 19% within a day and 9% after more than 30 days. Of requests closed after more than 30 days, 29% were closed on one of 55 service-days when 11 or more old requests of the same service were closed together.

### 4.3 Modeling the two apart does not help

A forecast was split into its level (is it closed within 30 days at all) and its shape (how fast, if it is). Percent change against the released model, answered requests, negative is better (`apart.csv`; all requests are in the table and say the same):

| Level | Shape | Primary metric | 30 days |
|---|---|---|---|
| By neighborhood | By time slot | −0.1 (−0.2 to 0.0) | −0.2 (−0.4 to −0.1) |
| Long run | Recent weeks | 0.0 (0.0 to 0.1) | 0.0 |
| Recent weeks | Long run | 0.0 (−0.1 to 0.2) | −0.1 (−0.3 to 0.2) |
| Trained by itself | Released model | +0.9 (−0.1 to 1.9) | +1.2 (−0.2 to 2.8) |
| Released model | Trained by itself | +0.8 (0.2 to 1.4) | 0.0 |
| Trained by itself | Trained by itself | +1.8 (0.6 to 3.2) | +1.2 (−0.2 to 2.8) |
| The last one averaged with the released model | | +0.2 (−0.3 to 0.8) | −0.1 (−0.8 to 0.6) |

**None reaches the bar.** The split itself does nothing either: the same learner with the same inputs is no better with it (+1.0%, −0.3 to 2.3) (`split_or_not.csv`). The one gain that is not noise, a level that knows the neighborhood, is a quarter of a percent.

**Why it had to be so.** Splitting helps when the two outcomes have different causes that the inputs can see. Here the inputs see 3% of what makes one request of a service longer than another.

### 4.4 Conclusion

- **Do not model them apart.** Exploratory, on development windows. Cost: 41 seconds.
- **What would help is not in the public file:** whether a work order exists, which crew has it, and where the crew is in its round.
- **For the page:** in the quick services, a request still open after a month is unlikely ever to be closed in the record. That supports the sentence without a number for unusually long waits, and next steps instead.
- **For how the product counts:** a fifth of the "long" requests are hand-offs. The page already says that a handed-off request may continue under another number. It should not be described as waiting.

## 5. What a closure means, and whether the record stays

**The question.** Yash asked for the distinction between administrative closure and actual resolution, and about reassigned and reopened cases. The file says that a request was closed and whether it was marked resolved or noted (acknowledged, no work recorded). It never says whether the problem was gone.

**Two sources.** The same spot before and after a closure, for 54,994 closed development requests in 25 services. And two pictures of 2.5 million legacy cases of 2015 to 2024, taken nine months apart (March and December 2026). The data audit had compared these two copies before (its section 3), and the counts of vanished, added and reopened cases here agree with it. What is added is the team queue of cases that were still open. Tables are in [`reports/new_modeling/closure_meaning/`](../../reports/new_modeling/closure_meaning/). Everything here is descriptive.

### 5.1 "Noted" is not followed by more complaints than "resolved"

Another request of the same service within about 30 metres, on the same mix of services (`again_at_the_spot.csv`):

| Marked | In the 14 days before it was filed | In the 14 days after it was closed | After over before |
|---|---|---|---|
| Resolved | 25.8% | 21.5% | 0.83 |
| Noted | 30.4% | 23.0% | 0.76 |

- **After the closure the two are nearly alike:** 21.5% against 23.0%. If "noted" meant that nothing was done, its spots should be reported again far more often. They are not.
- **What differs is before.** A request closed as noted more often follows another one at the same spot: 47% for Missed Waste Pick-up against 16%, 37% for Fallen Tree against 11% (`again_by_service.csv`). "Noted" is often how the City closes a second report of something it already knows about.
- **Neither means that the spot stays clear.** One in five spots marked resolved is reported again within two weeks: 6% for a fallen tree, 16% for a pothole, 35% for litter, 56% for illegal parking, where it is mostly another car.

I expected the opposite, and had planned to propose a forecast of "resolved" alone. The evidence does not support treating noted closures as unfinished work.

### 5.2 The share marked resolved moves too much to be promised

Stated from the last eight weeks, "N% were marked resolved" was still within 10 points in the next two weeks in 91 of 122 service-windows, 75%. The weekly sentence of section 2 holds in 88%. So it can be told as what happened ("of the 1,200 closed in the last eight weeks, 78% were marked resolved") and not as what to expect.

### 5.3 A closed record stays closed

Of 2.3 million legacy cases closed in March, nine months later (`records_later.csv`):

- fewer than 11 were open again;
- 35 had another closing time, 15 another team queue, fewer than 11 another department, none another type.

In the new system one day apart, no closed case was open again. **Reopened cases are too rare to model or to plan a feature for.** The page's sentence for them is enough.

### 5.4 An open record can stay open for years, and can vanish

- **183,290 cases of 2015 to 2024 were still open in March 2026**, 7% of all. One in eight of them was closed in the following eight months (`still_open_in_march.csv`).
- **Where the team queue had changed, 44% were closed; where it had not, 12%.** Only 1.2% had a change, and the two pictures do not say which came first: a case may be moved because someone is dealing with it. It is a reason to follow reassignments in the daily copies, and not yet a finding.
- **2.2% of the cases in the March files were gone by December.** A third of them were still open. By far the most common kinds are general comments and street light outages, so this is a clean-up of the old files and not a random loss. The December files also hold 77,593 cases of those years (3.0%) that the March files did not, nearly all of them bulk item and mattress pickups, as the audit found. Section 9 asks whether either matters for the training data.

### 5.5 Conclusion

- **Keep the event as it is:** resolved and noted together. Splitting them would claim a difference in outcome that the spots do not show.
- **Keep saying that closed does not always mean fixed.** For litter and parking the page could say it with a number: about 1 in 3 and more than 1 in 2 spots are reported again within two weeks.
- **Do not build anything for reopened cases.**
- **Reassignment is the one signal left worth following,** for requests that are already open. It can only be seen in daily copies.

**Cost.** 30 seconds. **Status.** Descriptive, on development requests and on legacy cases.

## 6. The life of a request across daily copies: framework and dated plan

**The question.** The City's file shows a request as it stands today. When it moves to another team, the old team is gone. Daily copies show such changes, and only as "between yesterday's copy and today's". Do they say something about the wait that remains?

**What exists now.** `benchmarks/new_modeling/lifecycle.py` turns a series of copies into the changes of service, department, team and target, and cases that leave the file or come back, each with the last copy that showed the old state and the first that showed the new one. After a missed day the interval is simply wider. `as_known` gives what could be known at a moment, and a test checks that later copies never alter it. It has run on invented copies only.

**Outcomes are locked in the code.** Before the registered evaluation of 2 March 2027 is on record, no column that says whether a case was closed can be read. The lock opens on that evaluation's own run-once log, completed and intact, and not on a rehearsal's.

### 6.1 How often things change, and when each idea can be tested

Counted between the copies of 22 and 23 December 2026, 113,500 cases in both, 12,275 of them open. One day is a rough measure, so the dates have a range (`lifecycle/when_testable.csv`). Telling 21% from 16% closed within a week takes about 450 changed requests.

| What happens | In one day | Enough of them by | Outcomes may be read from |
|---|---|---|---|
| Moved to another team, all of them open requests | 14 | 11 January to 19 February 2027 | 2 March 2027 |
| Target revised | 11 | 14 January to 15 March 2027 | 2 March 2027 |
| Gone from the file | 18 | 7 January to 3 February 2027 | Needs no outcome |
| Opened again | 0 | Not before 24 April 2027, if ever | 2 March 2027 |

### 6.2 The ideas, in order

1. **A request that was moved to another team is closed at a different pace than one of the same kind and age that was not.** The only hint so far is from old legacy cases: 44% against 12% closed in eight months (section 5.4), without knowing which came first. The daily copies do know.
2. **A change of service starts the wait again.** Too few in one day to count here.
3. **How long nothing has changed says more than the age alone.** Every open request takes part, about 12,000 a day.
4. **A revised target.** Section 3 leaves little hope for it. It is included because it costs nothing.

**Dropped:** reopened requests (section 5.3), and the pace of a team, which the request-signals research already tested without a gain.

### 6.3 Data kept apart

| Period | Use |
|---|---|
| 22 December 2026 to 1 March 2027 | Copies are collected. Only changes of fields are counted, never outcomes |
| 2 March 2027 | The registered evaluation runs first |
| 2 to 21 March 2027 | Development, on open requests of the copies up to 1 March |
| 22 March 2027 | The method is frozen and committed |
| Moments from 22 March to 16 May 2027 | Test data that does not exist yet, used for nothing else |
| 25 May 2027 | One evaluation, when every 7-day answer is known |

**Compared with** the counting method for open requests that is in use by then. **Success:** at least 2% lower squared error for the chance of closing within the next 7 days on all open requests, or 5% on those with a change in the last 7 days and no worse on the rest, each with an interval that excludes zero.

**What could stop it.** Missed copies widen the intervals, and a gap of a week makes the changes in it useless. That is one more reason for the work on dependable collection. The request-signals research owns everything about requests that are already open, so the test of idea 1 is agreed with it before it starts.

## 7. A method for each service

**The question.** An enforcement request, a missed collection and a cracked sidewalk are different work. Does the forecast improve if every service, or every kind of service, uses the method that has served it best?

**What was judged is the choosing.** At the start of each two-week window a service took, from nine methods, the one with the lowest error on its own requests of the eight weeks before, if it beat the released model by at least 1% on at least 300 requests. Otherwise it stayed with the released model. The choice was then scored on the window. Six windows, 31 August to 22 November 2026. The bar, 2% with an interval that excludes zero, was committed at `02d3f88` before the first run.

| Percent against the released model, negative is better | All requests | Answered | Answered, today's mix |
|---|---|---|---|
| Each service chooses | 0.0 (−0.2 to 0.3) | +0.1 (−0.1 to 0.4) | +0.1 (−0.1 to 0.3) |
| Each kind of service chooses | −0.1 (−0.4 to 0.2) | +0.1 (−0.2 to 0.4) | +0.1 (−0.2 to 0.3) |
| Each service mixes all methods by its record | −0.2 (−0.5 to 0.1) | 0.0 (−0.2 to 0.3) | +0.2 (−0.2 to 0.4) |
| *Hindsight: the best method of each service on the requests it is scored on* | *−1.6* | *−0.6* | *−0.4* |

**No procedure helps, and none could help much.** Even someone who knew the outcomes and picked the best method for every service would gain 0.6% on answered requests. So this is not a matter of a better rule for choosing.

**What the services chose** (`choices.csv`) says the same. Ten services never found anything better than the released model. Domestic Animal Issue and Pruning Request settled on counting by the hour of the week, Needle Pickup on the trees alone. The gains did not carry over: a method that led by 1% to 2% on past requests led by nothing on the next.

**Which kinds have room** (`by_kind.csv`): hindsight finds 2% in streets and lights and 3% in inspections, under 0.6% in enforcement and in collection and cleaning, which are most of today's requests. The mix finds 0.4% of it in streets and lights (−0.7 to −0.2).

**Conclusion.** Keep one method for all services. Illegal Graffiti stays with counts only. Exploratory, 7 seconds. **For residents:** no difference. **Decision recommended:** close this direction.

## 8. How much could any forecast still gain?

**The question.** The studies above changed one thing at a time and gained almost nothing. How much is there to gain at all with what the City's file holds, on the requests the released model is scored on and in the product's own metric?

**How it was measured.** A trained model was given the released model's own chances and, step by step, more facts, and was scored on requests held out at random. It may learn from requests filed later, and on the same day. No forecast can do that, so what it gains is about the most those facts could be worth. 57,721 requests of the eight windows, 45,827 of them answered (`headroom/limit.csv`).

| Squared error against the released model, negative is better | Answered requests | All requests |
|---|---|---|
| Service's own curve | +1.3% | +3.0% |
| Time-slot curve, the strongest simple method | +0.8% (0.4 to 1.2) | +2.0% (1.0 to 2.9) |
| **Released model** | **0** | **0** |
| *Limit: everything known at filing* | *−2.6% (−3.5 to −1.9)* | *−5.2% (−6.9 to −3.6)* |
| *Limit: and how other requests filed that day fared* | *−4.0% (−5.5 to −2.8)* | *−6.7% (−9.1 to −4.5)* |
| *Limit: and the team on record, known only afterwards* | *−9.1% (−11.0 to −7.6)* | *−11.3% (−13.6 to −9.5)* |

**What this means for the 5% ambition.** On answered requests the released model is 0.8% better than the strongest simple method, and the limit is about 3.4% better than it. **So no model that knows only what is in the file at filing can be 5% better than a strong simple comparator on the requests the product answers.** On all requests the limit is about 7%, and most of the difference lies in services too new to be answered, where the scaled start of the earlier research already helps.

**A real forecast cannot get at the 2.6% either.** The same model trained only on earlier windows, as a correction on top of the released one, is no better: +0.2% (−0.5 to 1.0) on answered requests, +1.9% (−0.5 to 5.3) on all (`headroom/candidate.csv`). The bar of 2% was committed at `7fa2dc4` before the first run.

**Where the information is.** The largest step is the team: about 5 points beyond everything else. It is not known when a resident files, and it is in the file the next morning. Part of it may be hindsight, because a request can be moved to the team that then closes it. It is the most promising input for requests that are already open, and that is passed to the research that owns them.

**Conclusion.** For new requests, stop looking for a better model on this file. More accuracy needs information the City does not publish: work orders, crew schedules, or a feed that shows the same day. Exploratory, 39 seconds. The limit is measured with the project's usual learner, and a stronger one could move it a little.

## 9. What the file does not say

**The question.** Could anything missing from the file change what a resident is told, or which model is better? Requests that never reach the file at all were measured by the request-signals research (about 1 in 25, mostly open ones). Three other gaps are looked at here. **Nothing is corrected:** a correction would need an assumption the data cannot support (`missing_outcomes/`).

### 9.1 Hand-offs: the truth lies between two ends

When a request goes to another team or system its record ends. The product counts it as never closed within the time. At the other end, every one of them was dealt with in time. Answered requests of the eight windows (`hand_offs.csv`):

| Service | Closed within a week | If every hand-off counted | In the page's words |
|---|---|---|---|
| Other | 66% | 96% | about 7 in 10, or almost all |
| Utility Contractor Complaints | 43% | 55% | about 4 in 10, or about 6 in 10 |
| Illegally Blocked Sidewalk | 78% | 88% | about 8 in 10, or about 9 in 10 |
| Sidewalk Repair | 20% | 27% | about 2 in 10, or about 3 in 10 |
| Park Groundskeeping | 72% | 76% | about 7 in 10, or about 8 in 10 |
| Pothole | 61% | 66% | about 6 in 10, or about 7 in 10 |
| Litter & Debris | 92% | 95% | about 9 in 10, or almost all |
| Every answered request | 81% | 84% | about 8 in 10 either way |

For the other 18 of 25 services the words do not move, or too few were handed off to show. **Only "Other" and Utility Contractor Complaints could be off by more than one step.** For "Other" the sentence hides what mostly happens: 29% are passed to another queue within a week. **Recommendation:** for "Other" the page should say so.

### 9.2 The model's lead rests partly on how hand-offs are counted

| Released model on answered requests | Against the service's own curve | Against the time-slot curve |
|---|---|---|
| A hand-off is never closed (the product's definition) | −1.3% (−1.7 to −0.8) | −0.8% (−1.2 to −0.4) |
| A hand-off counts as closed | −0.5% (−1.0 to 0.2) | 0.0% (−0.5 to 0.7) |

The forecasts were not refitted for the second line, so it does not show how good models of that event would be. It shows that part of what the trained half has learned is which requests are handed off. That is legitimate under the product's definition, and one more reason to call the model's lead small.

### 9.3 Legacy cases that vanished were like the rest

Of the legacy cases of 2023 and 2024, 9,733 were gone by December. 56.7% of them had been closed within a week, against 58.1% for the cases of the same types that stayed (`legacy_left.csv`). So the cleaned files do not bend the closing shares the trees learn from. The 75,006 added cases are of types that do not exist in the new system.

### 9.4 A missing neighborhood

254 answered requests had none. The model said 80% closed within a week and 75% were, on a group where chance alone moves the share by 3 points (`empty_fields.csv`). Nothing to act on.

### 9.5 Conclusion

The numbers on the page stand, with one addition for "Other". The largest uncertainty about what a resident is told is not in the model: it is what happens after a hand-off, which only the City knows. **Status:** descriptive, 11 seconds.
