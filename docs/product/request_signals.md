# Can the original report and City operations improve forecasts?

This is the record of the request-signals research: what was asked, what was checked, what was found, and every decision with the alternative that was rejected. Newest part last. It is research. The released model, the answering rules, the final evaluation, the scheduled jobs and the website are not changed by anything here.

**The question.** Two residents report the same kind of problem in the same area at a similar time. Can they get meaningfully different, more reliable forecasts because of the problem itself (what they wrote, a photo, a few answers) or because of what the City's operations were doing at the time? And what is the least a resident has to do to get that benefit?

Everything can be regenerated. Tables are in [`reports/request_signals/`](../../reports/request_signals/), and every run is a line in `ledger.jsonl` there with the data version and the code revision.

```bash
python benchmarks/request_signals/field_audit.py plan       # the outcome-blind sample of opening days, no network
python benchmarks/request_signals/field_audit.py collect    # reads those days through the City's Open311 interface (40 calls)
python benchmarks/request_signals/field_audit.py report     # joins them to the City's file and writes aggregate tables
python benchmarks/request_signals/reconcile.py              # the 3.5% and the 0.12%, on the same footing
python benchmarks/request_signals/intake_watch.py watch     # records for 24 hours what is visible of a new request, and when
python -m pytest tests/test_request_signals_sources.py tests/test_request_signals_counting.py -q
```

## Terms used below

- **City file**: the daily CSV on Analyze Boston that the product is built on. One row per case, as the case stands today.
- **Open311**: a second, documented public interface of the City's 311 system. It answers questions about single requests and lists of requests, and shows a request within minutes of filing.
- **Description**: what the resident typed. **Status note**: what staff wrote when closing. The two must never be confused: a status note is written after the outcome.
- **Channel**: how a request reached the City. In the new system the City file has two values that matter: `BOS311` (the app or website) and `Call` (the phone line).
- **Development data**: cases opened before 23 November 2026, with every later closure hidden. **Reserved period**: 23 November to 22 December 2026, used once for the final evaluation and not scored again.
- **Reference**: one closing curve per service, by counting, recounted daily. **Blend**: the released model, the average of a counting curve per service and time slot and trees trained on both systems.
- **Primary metric**: the mean Brier score over the 1-, 3- and 7-day questions. The Brier score is the squared gap between a forecast chance and what happened (1 or 0). Lower is better.
- **Interval**: a difference between two models is recomputed 2,000 times on resampled calendar weeks. The middle 95% of those values is the interval. If it includes zero the data cannot tell the two models apart.

## 1. What was found in the repository (23 December 2026)

| Branch | Tip on GitHub | What it holds | Merged anywhere |
|---|---|---|---|
| `main` | `d89f424` | The original 2015 to 2024 study | |
| `product/boston-311` | `04cf983` | The product: audit, benchmark, experiments, final evaluation, service, monitoring loop, release package | no |
| `research/history-ablation` | `a1ebbaa` | Keep the January 2023 legacy window: older years change the score by −0.06% to +0.15% | no |
| `research/duration-benchmark` | `1650850` | The original regression against the survival ensemble on the same requests | no |
| `research/next-model` | `91a5292` | Six questions about a later model. Everything that helped, stacked, is 1.1% on development data | no |
| `research/request-signals` | this branch, from `04cf983` | This research | no |

Local and remote tips agreed for every branch. The product's 699 tests passed in a fresh working copy before any change. No other build was running. The machine has 24 CPU cores, 31 GB of memory (17 GB free at the start), one 12 GB laptop GPU and 651 GB of free disk.

Read in full before starting: the decision log (D1 to D83, C1 to C25, incident I1), the evaluation plan and its addenda, the final evaluation, the experiments, the data audit, and the three research write-ups. This research builds on them and repeats none of their experiments. The January 2023 legacy window is kept: nothing found here gives a reason to revisit it.

## 2. Decisions so far

**RS1. A separate working copy and branch, and no edit to `b311/`.** The work is on `research/request-signals`, cut from the verified tip of `product/boston-311`, in its own working copy so that the paused product thread finds its checkout as it left it. New code lives in `benchmarks/request_signals/` and the tests beside the existing ones. Rejected: adding the new sources to the product package now. The release is frozen, and its tests pin what the service may show.

**RS2. One way out to Open311, and it only reads.** `open311.py` allows the five read calls the City documents and nothing else. It makes eight calls a minute where the documentation allows ten, waits as long as a "too many requests" answer asks, and after an access denial writes a marker that stops every later call in every process. Rejected: reading the public ticket pages or the app's own traffic. The app's terms forbid automated retrieval of the app, and the documented interface exists for exactly this.

**RS3. What a resident wrote never leaves this machine, and that includes the assistant doing this work.** The brief rules out uploads to third-party AI. A description printed to a terminal that an AI assistant reads is such an upload. So every script prints counts, shares, lengths and City-authored labels only, and the structure of a response was studied with resident-written values replaced by their type and length. The cost is real: no keyword rule in this study was designed by reading examples, and no label of mine can stand in for a human one. Rejected: reading "a few" examples to speed things up.

**RS4. Redaction happens in memory, before anything is stored.** Phone numbers, e-mail and web addresses, plates, street addresses, unit numbers and cued names are replaced by placeholders (`redact.py`). The description as typed, the address, the coordinates, photo addresses, the request's token and the words of a status note are never written anywhere. Rejected: a local cache of raw responses. It would make reruns cheaper and would be exactly the "searchable database" the app's terms forbid. The redaction is a set of patterns and not a guarantee. A name written without any cue stays. Two further protections apply to every later analysis: models see only words that occur in many requests, and nothing is printed.

**RS5. A field that is true only after filing carries the prefix `post_`, and no feature may be built from it.** The status, the update time, whether a status note exists and photos added later are kept for the audit. An allow-list (`FILING_TIME_COLUMNS`) names what a filing-time forecast may use. A test rewrites the future of a request (it is closed, a note is written, two completion photos arrive) and requires every allow-listed field to stay the same.

**RS6. The field sample is drawn by the calendar and a seed, and was committed before it was collected.** Fourteen opening days between 24 June and 22 November 2026: five weekdays and two weekend days in the period before Illegal Parking joined the new system, and the same in the period with it. Every request opened on those days is read, whatever its service, channel or outcome. Rejected: picking cases by number, one call each (six hundred calls for what forty can do, and heavier on the City's servers). Rejected: sampling by service, which cannot say what share of all requests carries a description.

**RS7. The feasibility sample has a budget, and the larger collection waits.** At most 60 calls. It used 40. The brief asks for permission to be confirmed before substantial collection or reuse of resident content. Section 5 says what the terms allow and what they leave open, and a draft of the question to the City exists outside the repository. Until that is settled the text experiments run on this sample and are called pilots.

**RS8. The next-model study's code was copied over unchanged, not merged.** `benchmarks/next_model/` and its tests are on this branch file for file as they are at `91a5292`. This research needs its fast replay, which recounts a counting curve for every morning from running totals. Identical files at identical paths leave nothing to resolve if the two branches are ever merged.

**RS9. The reconciliation reads no reserved outcome.** Reserved figures are copied from the frozen result files. The one new number that involves the reserved period uses only the published count of answered requests per service.

**RS10. A 24-hour watch records what cannot be reconstructed.** Which issue type a request was filed under, and when its text and photo became visible, are not in any file. `intake_watch.py` polls the request list every five minutes for a day, at most 320 calls, and keeps the issue type, the status, the presence and a salted fingerprint of the description and the photo timestamps. It keeps no words and no place, and it scores nothing: the requests it sees are fresh data, and no model is compared on fresh data before the protocol for that is committed.

## 3. The two numbers that looked as if they disagreed

The final evaluation said the blend is 3.5% better than the reference on 11,905 reserved requests. The next-model research showed the blend at 0.114986 and a plain counting curve by service, time slot and neighborhood at 0.115121 on 45,827 answered development requests: 0.12%.

**First, are the two development figures on the same footing?** `reconciliation/matching_checks.csv`: the same 63,012 forecast requests in the same order, 57,721 old enough for a 7-day answer, 45,827 of those answered on the day by the same rule (opening times only), opened 3 August to 15 November, none in the reserved period, every request counted once with the plain mean of its three squared gaps. The replay rebuilds the stored reference and time-slot curves to within 0.00000003 at every point of every curve, and both published figures to twelve decimals. All thirteen checks pass. Only then is a difference computed.

**On answered development requests** (`ladder.csv`, `paired_by_horizon.csv`):

| Model | Primary metric | Against the reference | Against slot and neighborhood |
|---|---|---|---|
| Reference: one curve per service | 0.116455 | | |
| Counting curve by service and time slot | 0.115925 | −0.46% | |
| Counting curve by service, time slot and neighborhood | 0.115121 | −1.15% (−1.45 to −0.82) | |
| Trees alone | 0.115923 | −0.46% (interval includes zero) | +0.70% |
| Blend (released) | 0.114986 | −1.26% (−1.69 to −0.79), better in 8 folds of 8 | **−0.12% (−0.52 to +0.35), better in 5 of 8** |

On these requests the blend cannot be told from a counting curve with one more split. That holds at 1, 3, 7, 14 and 30 days: every interval includes zero and lies within ±0.8%. It does not hold in the first hours: at 4 hours the blend is 8.8% better (−10.0 to −7.6) and at 8 hours 11.1% better (−12.6 to −9.5). What the trees add on answered requests is knowledge of the hour, and it is gone by the first reported horizon.

**Then why 3.5% on the reserved requests?** Three things differ between the two comparisons: the comparator, the requests, and how long the trees were held. The requests turn out to be most of it.

| | Answered development requests | Reserved answered requests |
|---|---|---|
| Illegal Parking's share | 0.6% (257 requests) | 32.4% (3,861) |

The support rule's month-old requirement kept Illegal Parking out of "answered" for almost all of development. The reserved period is one third Illegal Parking. And Illegal Parking is the one large service where the three models behave differently (`mix_adjustment.csv`, development requests of a service once it had 100 cases of 7-day support):

| Illegal Parking, 5,283 development requests | Primary metric | Against the reference |
|---|---|---|
| Reference | 0.0642 | |
| Slot and neighborhood | 0.0675 | 5.0% worse |
| Blend | 0.0626 | 2.6% better |

Weighting each service's development scores by its share of the reserved answered requests (published counts, 97.7% of them covered) gives:

| Development scores at the reserved period's mix of services | Against the reference |
|---|---|
| Slot and neighborhood | 0.0% |
| Blend | **−2.1%** |
| Published on the reserved requests themselves: blend | −3.5% |

So the two numbers describe two populations. Where Illegal Parking is absent, a neighborhood split does what the trees do. Where it is a third of the requests, the neighborhood split gains nothing and the blend gains about 2% on development evidence, and 3.5% was measured. The remaining 1.4 points are not explained. The trees were held for four weeks there instead of two, and one month is a small sample. The reserved requests are not reopened to find out.

**What stays unknown, on purpose.** How the blend compares with the slot-and-neighborhood curve on the reserved requests. That would be a new comparison on a consumed holdout.

**What follows for this research.** A comparator chosen on the 45,827 answered development requests is chosen on a mix that no longer exists. The simple baseline to beat has to be locked on a mix that looks like today's intake, and reported service by service. Section 6 of the plan below does that before any challenger is fitted.

## 4. What the original request holds

### The sources, compared

| | City file (CSV) | Open311 |
|---|---|---|
| Case number | `BCS-` and eight digits | the same number, so the two join exactly |
| When it shows a new request | once a day, about 20 hours after filing at the median | within minutes (the watch is measuring how many) |
| Opening time | digits labelled `+00` that are in fact Boston time | a true UTC instant |
| Description as typed | no | yes |
| Photos | two columns, both empty | a list, each with a timestamp and the title "Photo Added" |
| Structured answers | no | none for any new-system request |
| Status note | a closure comment, never used | yes, on 75% of the requests read. Never used |
| Channel | yes | no |
| Neighborhood, district | yes | no (an address and coordinates, not kept) |

Open311's service list publishes two service definitions, "Other" and "Street Outreach & Encampments". Requests of every other service are still returned by the request list and by number. So the list of services cannot be used to learn which questions the app asks for parking or litter, and no response for a new-system request carried an answer to any such question. The 264 responses that did carry structured answers were all legacy-system cases (Damaged Sign, Abandoned Vehicle, Needle Cleanup).

### The sample

Fourteen opening days, 40 calls, 10,460 requests read on 23 December 2026. 8,048 carry a new-system number and 2,412 a legacy number (2,407 of those are in the legacy files under the same number). The City file holds 8,235 new-system cases for the same days.

### The clock, settled

The product reads the City file's timestamps as Boston wall-clock time although the file labels them UTC (decisions D4 and D20). That rested on three indirect checks and was listed as an assumption. Open311 gives the same instants in true UTC.

| Reading of the City file's digits | Joined requests | Opening time equal to Open311's within one second |
|---|---|---|
| Boston wall-clock time (the product's reading) | 7,734 | 100.000% |
| UTC (the file's own label) | 7,734 | 0% (four hours off in summer, five in winter) |

The median difference under the product's reading is half a second, which is Open311 dropping the fraction. The sample has days on both sides of the clock change. This is the first direct confirmation, and it comes from the City's own second interface.

### Who has a description and a photo

`field_audit/by_channel.csv`, `by_service_and_channel.csv`. Shares are weighted by how many days each sampled day stands for.

| Filed through | City-file cases | Found in Open311 | With a description | Median words | With a photo at filing |
|---|---|---|---|---|---|
| App or website | 5,873 | 100.0% | 98.7% | 9 | 88.5% |
| Phone | 2,362 | 83.4% | 0.0% | | 1.5% |

| App or website requests | Cases | With a description | Median words | With a photo at filing |
|---|---|---|---|---|
| Illegal Parking | 1,174 | 95.8% | 16 | 98.7% |
| Litter & Debris | 953 | 100% | 6 | 96.9% |
| Sidewalk Repair | 208 | 100% | 15 | 99.3% |
| Illegal Graffiti | 160 | 100% | 5 | 91.5% |

- **The divide is the channel.** A request filed in the app almost always has both a description and a photo. A request phoned in has neither: whatever the caller said is not published. Phone is 29% of the sampled cases and 34% of all development cases.
- **Descriptions are short.** One in ten Litter & Debris descriptions is a single word. 78% of descriptions are unique. 14% are shared by five or more requests, which points at stock phrases.
- **Mostly English, as far as a word count can tell**: 83% English, 16% too short to say, under 1% anything else.
- **Identifiers are common enough to matter**: 17% of descriptions name a street, 11% an address, 6% hold a web address, 1.6% a plate. Under 1% hold a name, a phone number or an e-mail address that the patterns could see.
- **Availability does not depend on the outcome.** 95.5% of cases closed by the end of development were found in Open311 and 94.1% of those not closed. 74% and 73% carried a description.

### Photos: the timestamp separates two kinds, the title does not

`photo_timing.csv`, `first_photo_seconds_after_request.csv`. 10,010 photo timestamps.

- For app requests the first photo is stamped 33 to 78 seconds after the request in nine cases out of ten, median 53 seconds. Almost nothing falls between 2 and 10 minutes. So the 73 and 81 seconds the brief mentions are the ordinary upload delay, not an edit.
- A second group arrives hours or days later: 25% of the photos on app requests and 97% of those on phone requests. Three quarters of them are stamped within five minutes of the closure. These are crews' photos of the result.
- Every photo has the same title, "Photo Added". Nothing in a response says who supplied it.

What this allows and what it does not. A photo stamped within two minutes of an app request, on a request that was still open, is consistent with the resident's own photo. It is not proof. Proof is only possible going forward, by seeing the photo already present at first sight of a new request, which is one of the things the 24-hour watch records. Until then every photo counts as unverified, and photo timestamps after filing are completion evidence that must never be an input.

### The two sources do not hold the same requests

- **Phone requests of some services are not in Open311 at all.** 501 of the 8,235 City-file cases were not found, every one of them phoned in: 297 of 417 phoned-in Missed Waste Pick-ups, 71 of 96 Utility Contractor Complaints, 41 of 66 Sticker Requests, and every General Emergency and most Inspectional Services complaints.
- **The City file is missing requests that Open311 shows.** 314 of the 8,048 new-system requests read through Open311 (3.9%) are not in the City file, neither in the development view nor in the whole file of 22 December. They are spread evenly over the fourteen days. 54% of them are open today, against 11% of the requests that are in the file. By service: 35 Illegal Graffiti requests against 175 that are in the file (17% missing), 23 Pothole against 207 (10%), 17 Sidewalk Repair against 276 (6%), 45 Litter & Debris against 1,096 (4%), and 25 under a service name the file never uses, "External referral". Of the 45 Litter & Debris requests, 33 are still open months later, where 1.6% of the Litter & Debris requests in the file are.

The second point is new and matters beyond this research. Every closing share the product computes comes from the City file. If the requests the file leaves out are disproportionately the ones that stay open, the file makes those services look faster than they are. I do not know why they are left out, and nothing published says. It is on the list of questions for the City.

### The issue type

For joined requests the City file of 22 December and Open311 today show the same service for 99.9%. Both are today's value, so this says the sources agree and nothing about what a request was filed as. The watch records the filed value.

## 5. What the terms allow

Read on 23 December 2026. They can change.

| Source | Says | Reading for this research |
|---|---|---|
| Open311 documentation, 311.boston.gov/open311/docs | Read calls need no key. Ten calls a minute by default. A 429 answer carries Retry-After. At most 300 requests a page and 90 days a query | Access through these calls is offered. The client stays under the limit |
| City terms for digital services (last updated 22 August 2025). Covers the 311 website and Analyze Boston | "If you are using an API ... we ask that you be mindful of excessive usage ... let us know if you plan to make heavy use of an API". No implied endorsement, no City seal, no misrepresenting City services. Whatever a person submits is a public record. This document "will be considered above any other agreements" | Using the interface is foreseen. Heavy use should be announced to digital@boston.gov |
| BOS:311 app terms (last updated 30 October 2025), linked as "Terms" from 311.boston.gov | No "robot, spider ... or other automated device" to "access, retrieve, scrape, or index" the app or City content. No "searchable database of data collected by BOS:311". No "unauthorized reproduction, publication, further distribution". No commercial reuse. No release of "any performance or functional evaluation of BOS:311" without written approval | Written for the app. Read strictly it would forbid the documented interface itself, which cannot be the intent. It does rule out redistribution of what residents wrote and anything that amounts to a copy of the City's collection |
| Analyze Boston 311 dataset | Open Data Commons Public Domain Dedication and License | No restriction on the City file |

Separately for each use:

| Use | Status |
|---|---|
| Reading through the documented calls at a modest rate | Allowed |
| Keeping redacted text locally for the length of the study | Not addressed. Kept minimal: no raw text, a private folder, deleted when the text experiments end |
| Training a model on what residents wrote | **Not addressed anywhere.** This is the open question |
| Publishing descriptions, photos or a model's per-case representation of them | Not allowed. Nothing of the kind is in the repository or will be |
| A performance evaluation "of BOS:311" | Needs written approval if it is one. This project evaluates forecasts of closure, not the app. Worth stating in the question to the City |

**Decision needed from Yash, with my recommendation.** Stay with the feasibility sample for now, run the text experiments on it as pilots, and send the City a short question before reading more. A draft is in the main checkout as `OPEN311_PERMISSION_REQUEST_DRAFT.md`, untracked and unsent. If the pilots show nothing, no further collection is needed and the question is moot.

## 6. What comes next

In this order, each with its own commit:

1. Lock the strongest simple baseline on development data, on today's mix of services and service by service: the reference, the time-slot curve, slot and neighborhood, an hour-of-week and holiday curve with partial pooling, the trees and the blend. The same replay scores every one of them at 4 and 8 hours as well as 1, 3 and 7 days.
2. Commit the evaluation protocol for fresh data before any fresh outcome is scored.
3. Operations, service by service, as cheap splits of the counting curve first: the graffiti team's winter pause, street sweeping and collection days, the planting windows, parking enforcement's stated priorities, workload over several windows.
4. Text pilots on the sample: presence flags, keyword rules, TF-IDF, each against a shuffled control and against the channel alone.
5. Short horizons and "still open after five days".
6. The local prototype, the monitoring plan and a recommendation per service.

## 7. Mistakes and surprises so far

- **I put a real request's timestamps into a test fixture.** The first draft of the fixture copied the opening time and photo time of a request I had just looked at, to the microsecond. A timestamp that precise points at one case. I found it while scanning the staged diff and replaced it with invented times before the commit.
- **Two tests assumed something false about pooling.** I wrote that a cell holding exactly its parent's cases must forecast like its parent. It does not: the parent was itself pulled toward the service, so the cell sits between the parent and its own raw share. The tests now check the formula by hand against the release code.
- **A report file carried opening times to the microsecond.** The first version of the matching checks printed the first and last opening time of the scored requests in full. It prints days now.
- **I expected the service list to tell me which questions the app asks.** It publishes two services out of more than a hundred.
- **I expected the neighborhood split to be the strong baseline everywhere.** It is 5% worse than the reference for Illegal Parking.
- **I did not expect the City file to be incomplete.** 3.9% of the requests Open311 shows are not in it.
