# Monitoring and retraining plan for what the request-signals research kept

Nothing in this document is in service. The released model, its jobs and its alerts are unchanged. This is the plan that would have to be in place before any finding of the research is adopted, written now so that adopting one is a small step and not a new project. It follows the product's own conventions: every alert has a limit, a minimum count, a severity and a written action, and drift is a reason to look, never a trigger to replace a model (decisions D46 and D47).

"Retained" means: the development evidence is good enough to carry the source into the pre-registered test on new requests (`request_signals_protocol.md`). It does not mean adopted.

## 1. What was retained, and what was not

| Source or input | Decision | Why |
|---|---|---|
| The City's Open Space layer, as "is it in a park?" | **Retained** | The split improves the locked forecast for three services, with intervals that exclude zero. A resident can answer it without giving an address |
| The hour of the week (kind of day and part of the day) for an 8-hour answer | **Retained as a candidate recipe** | 13% better than the per-service curve at 8 hours, from the clock alone |
| The ratio for a request that is still open | **Retained as a candidate feature of the product** | It is arithmetic on the curve the product already holds, and it is far from the new-case forecast |
| Recent pace of the service, from the City's file | **Retained only inside the operational blend** (test T7) | On its own it cannot be told from zero. With place and channel the blend is 0.9% better than the released one |
| Reporting channel (app or phone) | Held. Inside T7 under a validity condition | About 0.5% on development data. It needs daily copies that show the label is not rewritten after filing |
| The completeness of the City's file | **A known limit, to be stated and measured again** | The file leaves out about one request in 25, more often the ones that stay open. The 7-day closing share counted from it is 1.5 points too high, 3 for Litter & Debris |
| What the resident wrote | **Paused** | On hold since 23 December 2026 until permission is clarified with the City. `pause.py` refuses the fit and the collection |
| Open311, for anything | **Paused** | The same switch. The 14-day sample is all there is |
| Days until trash collection | Dropped | No gain at any horizon and worse at 8 hours |
| Rain | Dropped | No gain at any horizon, and none from a perfect forecast of the next day or week. Winter was not in the scored months |
| Workload of the usual team and department | Dropped | The release's inputs already explain 96% or more of 22 of the 24 numbers, and a split by the team's load adds nothing |
| An earlier request of the same service nearby | Sized, not adopted | 0.4%, and it needs a live feed |
| The team the City assigned | Not an input at filing | It is a routing outcome. It is the ceiling against which questions about "what and where" are measured |
| Photographs | Not tested | No photograph was downloaded. Their timestamps were audited |

## 2. The Open Space layer and the place question

**What can go wrong.** The layer changes. The layer cannot be fetched. The City's file stops carrying a point for some requests. The share of a service's requests that fall in an open space moves, because geocoding changed or because people use the service differently. The City starts routing park requests to another team, so that the place no longer says who will handle the request.

| Check | Computed on | Limit | Minimum count | Severity | Action |
|---|---|---|---|---|---|
| The layer's hash differs from the one the labels were built with | every fetch | any change | | warning | Rebuild the labels on a copy. Count the requests of the last 28 days whose label would change. Above 1%: review before the new layer is used |
| The layer could not be fetched or is not valid GeoJSON | every fetch | once | | warning | Keep the last good layer. After 30 days without a fetch: withdraw the question |
| Requests with no point | daily, last 7 days | above 2% (development: 0.1%) | 500 requests | warning | Those requests already form their own group. Find out whether a column changed |
| Share of a service's requests inside an open space | weekly, last 28 days | outside half to double its development share | 200 requests of the service | warning | Look for a geocoding change. No automatic action |
| "Inside an open space" against "handled by a parks team", for each service with the question | weekly, last 28 days | under 80% of inside requests go to a parks team (development: 90% to 97%) | 100 inside requests | warning | The place may no longer decide the crew. Re-run `operations.py` for that service |
| One-day average forecast against the share closed, inside and outside separately | weekly, last 28 days | more than 0.10 apart | 100 requests in the cell | **critical** | Withdraw the question for that service. It returns only through a new evaluation |

**Rollback.** Withdrawing the question returns the issue type to exactly what it showed before the question existed. The prototype does this by itself when a cell's numbers are missing, empty or outside 0 to 1 (`withdraw_broken_questions`, three tests). In a production recipe the same rule would sit in the bundle check, beside the release floor.

**Refresh.** Counts are recounted with every City file, as the released counting half is. That is a data update, not a new model. The layer is read once a month. The list of services that get the question is re-derived at each recipe evaluation by the rule used here: the split improves the locked forecast for that service with an interval that excludes zero.

## 3. The hour-of-week curve for an 8-hour answer

| Check | Limit | Minimum count | Severity | Action |
|---|---|---|---|---|
| Average 8-hour forecast against the share closed within 8 hours, by service, last 28 days | more than 0.10 apart | 200 requests | warning, critical after two weeks | Hide the 8-hour figure for that service |
| The same over all answered requests, last 7 days | more than 0.08 apart | 1,000 requests | critical | Hide the 8-hour figure everywhere and recommend a rollback |
| The public-holiday list does not reach 60 days ahead | | | warning | Update the calendar. A holiday read as a working day puts a request in the wrong cell |
| Tests for the two clock changes | fail | | blocks release | A request at 01:30 on the night the clocks go back must land in one cell, the same one every time |

An 8-hour answer is a before-filing answer only. With the daily file 86% of requests are first seen more than 8 hours after filing, so the monitoring loop scores it as "outcome already recorded when first seen" for nearly every request, and it must never be reported as a live early prediction.

## 4. The answer for a request that is still open

| Check | Limit | Minimum count | Severity | Action |
|---|---|---|---|---|
| For each age (1, 3, 5, 7 and 14 days): average forecast of closing by the later day against the share that did, last 56 days | more than 0.05 apart | 500 requests still open at that age | warning | Show the cohort's recorded share in place of the ratio |
| Share of requests for which the ratio's denominator fell under its floor of 0.02 | above 10% of a service's still-open requests | 100 | warning | That service gets the cohort's recorded share, labelled as counts |

## 5. The inputs that were held

These checks decide whether a held input may enter a later protocol. None is running.

| Input | Check before it may be used | Threshold |
|---|---|---|
| Reporting channel | A reduced copy of every publication is kept by the daily collector since 23 December 2026. `city_file_changes.py by-day` lists each copy against the one before it, and the protocol's evaluation compares consecutive copies for cases open on the earlier day | Changed for under 0.1% of open cases over 14 consecutive days, and never for a case under a day old |
| The City file itself | The same comparison for the service name and the opening time, and the count of requests that appear late or disappear | Reported, not thresholded: this is the publication behaviour every other number rests on |
| Open311 as a feed | **Paused.** Then: access-denied marker absent. Share of calls answered "too many requests" under 1%. No response key outside the known list. App requests found by case number: at least 99% | All four, over 14 days |
| Descriptions | **Paused.** First: permission settled in writing and the switch lifted by Yash. Then a person's labels on 200 requests per service. Then, per service: share with a description, share of stock text, share of each kind of identifier removed, share of likely-English text, the firing rate of every keyword rule, and the shuffled-content control | Each within limits written down before the first description is read. The pilot's own values were withdrawn and are not a reference. The shuffled control within 1% of zero |
| The City file's completeness | **Needs Open311, so it waits for the pause to be lifted.** Then once a quarter: 14 opening days drawn by the calendar and a seed, 40 calls, and `missing_requests.py` | Alert if more than 6% of sampled new-system requests are missing from the file (sample: 3.9%). Alert if the 7-day closing share counted from the file is more than 3 points above the share over both sources (sample: 1.5), or more than 6 points for a service with 30 or more missing requests (sample: 3.1 for Litter & Debris). Alert if the share of open requests that are missing passes 30% (sample: 19.5%). Each alert is a reason to change the wording of the methods page and to ask the City, never to change a model |

## 6. Missing inputs, by design

| What is missing | What the forecast does |
|---|---|
| The resident skips the question | The answer without the question. Tested: it is identical, to the last digit |
| The request has no point | Its own group in the place split, which is pulled toward the service curve |
| The request was phoned in | The forecast as for any request. Nothing about its text or photo is used for anybody |
| The City's file is a day late | The last file published. The state is a day older and the forecast is still made |
| No file for 96 hours | No forecast, as in the released product |
| Open311 refuses a call | Every later call stops before the network until a person has read the marker |
| The pause is on | The client refuses every call before the network, the pilot refuses to fit, and the prototype is built without any question that came from descriptions (ten tests) |
| The City's file is a day late and the forecast uses recent pace | The pace is counted as of the cutoff one day earlier. The same function with one argument changed, and a test |
| The weather source lacks a day | Not applicable: rain was dropped. Had it been kept, the day would be its own class and never a dry day (a test) |
| The Open Space layer is missing when an artifact is built | The place question is withdrawn for every service |

## 7. The retraining cycle

Unchanged from the evaluation plan, with what this research adds marked.

| When | What | Added by this research |
|---|---|---|
| Every City file | Recount the curves. Refuse a file that fails the clock, schema or row checks | The place cells are recounted in the same pass. Keep a copy of the new-system file |
| Weekly | Quality report on requests old enough for a 7-day answer | The checks of sections 2 to 4 |
| Monthly | A challenger refitted and compared with the champion, promoted only with approval | Read the Open Space layer again. Re-derive the list of services with the place question. If the operational blend is ever in shadow: refit it at the same moment as the champion, so that neither has newer trees |
| At a change of recipe | Eight weeks in shadow and 2% better than the champion with a week-block interval below zero | The protocol of this research is the replay that can justify starting such a run |
| Quarterly | | The completeness sample through Open311, once the pause is lifted. The channel-stability comparison if daily copies exist |

## 8. What this plan does not cover

- Anything about photographs or descriptions. Photographs were not tested, and work on descriptions is paused.
- The requests that neither of the City's sources shows. A floor of about 0.1% follows from the two sources if their gaps are unrelated. Nothing public can show more.
- Capacity by date. The City publishes yearly staffing (for example 321 funded positions in Transportation on 1 January 2025, and a parking-enforcement vacancy rate of 20% in spring 2025) and no shift-level or district-level figures by date. The draft records request asks whether such aggregates exist.
- Whether a closed case was fixed. 58% of the graffiti requests handled by Property Management end as "Noted", a closure with no work recorded. A forecast of closure is right about the record and silent about the street.
