# Can the original report and City operations improve forecasts?

This is the record of the request-signals research: what was asked, what was checked, what was found, and every decision with the alternative that was rejected. Newest part last. It is research. The released model, the answering rules, the final evaluation, the scheduled jobs and the website are not changed by anything here.

**The question.** Two residents report the same kind of problem in the same area at a similar time. Can they get meaningfully different, more reliable forecasts because of the problem itself (what they wrote, a photo, a few answers) or because of what the City's operations were doing at the time? And what is the least a resident has to do to get that benefit?

**The short version.**

1. **No public operational source gives a substantial improvement.** Whether the problem is in a park is worth 0.4% on today's mix and 2% to 6% for three services. Collection days, rain (even with a perfect forecast) and the workload of the team behind a request add nothing: the release's inputs already tell 96% or more of the team's state. Everything that helped, given to the released model together, is worth 0.9%. The research target was 5%.
2. **The file the product is built on leaves out requests that stay open.** On 14 sampled days it lacked one request in 25, and three in four of the Litter & Debris requests still open. Counting both of the City's sources, the 7-day closing share is 1.5 points lower than the file says, and 3 points lower for Litter & Debris. Every accuracy check of the product is computed from that file, so none of them can see it.
3. **A request that is already open should not be shown the new-case number.** Of requests still open after 5 days, 5% are closed by day 7. The new-case forecast says 51%. A ratio on the curve the product already holds says 6%. A fuller study of nine waits from 1 to 30 days (section 21) found the new-case number about three times as wrong in squared error. What was measured: a counting forecast given still open scores 0.0813, no single fitted model is clearly better than it, and the average of fitted trees with it scores 0.0802, which is 1.36% better with an interval clear of zero (0.66 to 2.04). What was chosen: the counting forecast alone, because that gain is a quarter of the 5% target and was found on the requests it is scored on. The local prototype gives the counting answer now. For requests that have waited unusually long that answer says about twice too much, and nothing tried so far repairs it.
4. **For a same-day answer a counting curve by hour of the week is as good as the trained model**, and 13% better than the per-service curve.
5. **What residents wrote is on hold.** A pilot on 14 days was run before Yash's instruction to defer it arrived. Its result tables have been withdrawn and are used for nothing (section 10). One of them broke this project's own rule on small groups, and the audit that followed is in section 19.

6. **The check on new requests runs by itself.** The protocol's evaluation is automated step by step and was rehearsed on development requests (section 20). It is scheduled in a private repository for 2 March 2027 and needs nobody's computer. In the rehearsal the protocol's own tolerance for still-open forecasts fails for every recipe, so its "worth a shadow run" line is likely to say no.
7. **A path to a commercial API exists for two providers, and has never been used** (section 22). Nothing was sent to anyone and nothing was spent.
8. **The time of year matters where the City stops work on a date, and nowhere else** (section 23). On earlier winters of the legacy system, a counting forecast that knows the City's graffiti pause (15 November to 31 March) is 4.6% better for graffiti filed in it (1.1 to 8.4), and 14% to 22% better in weeks 3 to 8 of the pause. Of 26 other services, 1 gains, and little. The reserved period lay inside that pause.
9. **Why an open request is told too much, and what does not repair it** (section 24). Each point of a closing curve is within tolerance, and of the steps between its points after the first day only 72% to 85% happens. Most of the gap the rehearsal found (28.3% said, 20.5% closed) is six weeks, 28 September to 8 November, in which a few services closed far fewer of their open requests than before, and then caught up. Three repairs were tried on top of the one in section 21. None is better than multiplying by one ratio, and none moves the unusual waits.
10. **What a page can honestly say to someone whose request is open** (section 24, and the contract in `open_request_contract.md`). A number of days is right as a middle and wrong as it will be read: about half are closed by it, about four in five are closed in under half the time or still open after twice as long, and it moves later as the request ages. What holds within about 3 points is a chance in words ("about 4 in 10 are closed within a week") and how unusual the wait is ("about 9 in 10 of this kind are closed by now"). Where at most one request in five of the issue type is still open after this long, no estimate should be given: that is 26% of the moments checked. All of it on development requests.
11. **The sentences for an open request hold, once they are held to what was checked** (section 25). Scored exactly as residents would read them, 19 of the 19 weekly sentences with enough cases came true as worded. Getting there took three corrections that averages over all waits had hidden: higher chances fail from the fourth day on, issue types new in the City's system are about ten points off, and a line about a month did not hold. The method exists as two files a product can copy. All of this is on development requests.

Everything can be regenerated. Tables are in [`reports/request_signals/`](../../reports/request_signals/), and every run is a line in `ledger.jsonl` there with the data version and the code revision. `paired_experiments.csv` gathers every paired comparison in one table, `source_inventory.csv` every source, and `feature_availability.csv` when each piece of information is known.

```bash
python benchmarks/request_signals/reconcile.py              # the 3.5% and the 0.12%, on the same footing
python benchmarks/request_signals/baselines.py              # the simple model to beat, by a rule committed first
python benchmarks/request_signals/place.py build            # is the request's point inside an open space?
python benchmarks/request_signals/operations.py             # place, collection day, channel, repeats, the team as a ceiling
python benchmarks/request_signals/weather.py                # rain, with two perfect-forecast ceilings
python benchmarks/request_signals/department_state.py       # the team's and the department's workload against the 39 state numbers
python benchmarks/request_signals/tree_challenger.py        # the same inputs given to the released model's trees (about an hour)
python benchmarks/request_signals/missing_requests.py       # what each source leaves out, and bounds on the closing shares
python benchmarks/request_signals/horizons.py               # the first hours, pooling, requests that are still open
python benchmarks/request_signals/city_file_changes.py by-day   # each stored copy of the City's file against the one before it
python benchmarks/request_signals/still_open.py             # a request that is already open: nine waits, the next 1, 3 and 7 days
python benchmarks/request_signals/seasons.py                # the time of year on earlier winters, with the graffiti pause as the declared test
python benchmarks/request_signals/open_answer.py            # what an open request can be told: why counting says too much, three repairs, what the page would show
python benchmarks/request_signals/open_wording.py           # the contract's sentences, scored exactly as shown, at twenty waits
python benchmarks/request_signals/open_method_check.py      # the method handed to the product against the study
python benchmarks/request_signals/open_request_cases.py     # invented requests with the screen each must get
python benchmarks/request_signals/prototype/build.py        # the local prototype's numbers
python benchmarks/request_signals/prospective/rehearse.py   # the protocol's evaluation, rehearsed on development requests
python benchmarks/request_signals/api_labeling/estimate.py  # what a commercial API would cost, for two providers. Makes no call
python benchmarks/request_signals/summary.py                # one table of every paired comparison
python -m pytest tests/ -q -k request_signals
```

Three scripts will refuse to run: `field_audit.py collect`, `intake_watch.py watch` and `text_pilot.py`. Reading through Open311 and fitting on what residents wrote are paused (`pause.py`, section 10).

## Terms used below

- **City file**: the daily CSV on Analyze Boston that the product is built on. One row per case, as the case stands today.
- **Open311**: a second, documented public interface of the City's 311 system. It answers questions about single requests and lists of requests, and shows a request within minutes of filing.
- **Description**: what the resident typed. **Status note**: what staff wrote when closing. The two must never be confused: a status note is written after the outcome.
- **Channel**: how a request reached the City. In the new system the City file has two values that matter: `BOS311` (the app or website) and `Call` (the phone line).
- **Development data**: cases opened before 23 November 2026, with every later closure hidden. **Reserved period**: 23 November to 22 December 2026, used once for the final evaluation and not scored again.
- **Reference**: one closing curve per service, by counting, recounted daily. **Blend**: the released model, the average of a counting curve per service and time slot and trees trained on both systems.
- **Primary metric**: the mean Brier score over the 1-, 3- and 7-day questions. The Brier score is the squared gap between a forecast chance and what happened (1 or 0). Lower is better.
- **Interval**: a difference between two models is recomputed 2,000 times on resampled calendar weeks. The middle 95% of those values is the interval. If it includes zero the data cannot tell the two models apart.
- **Answered, supportable, current mix**: three groups of development requests, defined in section 6. The current mix is the nearest thing development data has to the requests filed today.
- **Locked comparator**: the strongest simple model, chosen by a rule committed before its scores were read (section 6). Every new idea is measured against it.
- **Ceiling**: a number computed with information that is not available when a forecast is made, to bound what any real version of the idea could achieve. It is never an input.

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

**RS4. Redaction happens in memory, before anything is stored.** Phone numbers, e-mail and web addresses, plates, street addresses, unit numbers and cued names are replaced by placeholders (`redact.py`). The description as typed, the address, the coordinates, photo addresses, the request's token and the words of a status note are never written anywhere. Rejected: a local cache of raw responses. It would make reruns cheaper and would be exactly the searchable database that the app's terms forbid. The redaction is a set of patterns and not a guarantee. A name written without any cue stays. Two further protections apply to every later analysis: models see only words that occur in many requests, and nothing is printed.

**RS5. A field that is true only after filing carries the prefix `post_`, and no feature may be built from it.** The status, the update time, whether a status note exists and photos added later are kept for the audit. An allow-list (`FILING_TIME_COLUMNS`) names what a filing-time forecast may use. A test rewrites the future of a request (it is closed, a note is written, two completion photos arrive) and requires every allow-listed field to stay the same.

**RS6. The field sample is drawn by the calendar and a seed, and was committed before it was collected.** Fourteen opening days between 24 June and 22 November 2026: five weekdays and two weekend days in the period before Illegal Parking joined the new system, and the same in the period with it. Every request opened on those days is read, whatever its service, channel or outcome. Rejected: picking cases by number, one call each (six hundred calls for what forty can do, and heavier on the City's servers). Rejected: sampling by service, which cannot say what share of all requests carries a description.

**RS7. The feasibility sample has a budget, and the larger collection waits.** At most 60 calls. It used 40. The brief asks for permission to be confirmed before substantial collection or reuse of resident content. Section 5 says what the terms allow and what they leave open, and a draft of the question to the City exists outside the repository. Until that is settled the text experiments run on this sample and are called pilots. (Later the same day Yash put them on hold altogether: section 10.)

**RS8. The next-model study's code was copied over unchanged, not merged.** `benchmarks/next_model/` and its tests are on this branch file for file as they are at `91a5292`. This research needs its fast replay, which recounts a counting curve for every morning from running totals. Identical files at identical paths leave nothing to resolve if the two branches are ever merged.

**RS9. The reconciliation reads no reserved outcome.** Reserved figures are copied from the frozen result files. The one new number that involves the reserved period uses only the published count of answered requests per service.

**RS10. A 24-hour watch records what cannot be reconstructed.** Which issue type a request was filed under, and when its text and photo became visible, are not in any file. `intake_watch.py` polls the request list every five minutes for a day, at most 320 calls, and keeps the issue type, the status, the presence and a salted fingerprint of the description and the photo timestamps. It keeps no words and no place, and it scores nothing: the requests it sees are fresh data, and no model is compared on fresh data before the protocol for that is committed. It was stopped after 77 minutes and 15 calls on Yash's instruction, and is not to be restarted while the pause is on.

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

**What follows for this research.** A comparator chosen on the 45,827 answered development requests is chosen on a mix that no longer exists. The simple baseline to beat has to be locked on a mix that looks like today's intake, and reported service by service. Section 6 does that before any challenger is fitted.

## 4. What the original request holds

### The sources, compared

| | City file (CSV) | Open311 |
|---|---|---|
| Case number | `BCS-` and eight digits | the same number, so the two join exactly |
| When it shows a new request | once a day, a median of 18 hours after filing | within minutes: in a 77-minute watch, a median of four minutes with polls five minutes apart |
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

What this allows and what it does not. A photo stamped within two minutes of an app request, on a request that was still open, is consistent with the resident's own photo. It is not proof. Proof is only possible going forward, by seeing the photo already present at first sight of a new request. The intake watch did that for 77 minutes before it was stopped: of 67 requests filed in that time, 72% already carried a photo and 73% a description when first seen, a median of four minutes after filing. All 67 were open and none carried a status note. No description appeared or changed afterwards, and no photo was added in the first ten minutes. That is one weekday morning. It agrees with the timestamps and does not replace a longer watch. Photo timestamps after filing are completion evidence and must never be an input.

### The two sources do not hold the same requests

- **Phone requests of some services are not in Open311 at all.** 501 of the 8,235 City-file cases were not found, every one of them phoned in: 297 of 417 phoned-in Missed Waste Pick-ups, 71 of 96 Utility Contractor Complaints, 41 of 66 Sticker Requests, and every General Emergency and most Inspectional Services complaints.
- **The City file is missing requests that Open311 shows.** 314 of the 8,048 new-system requests read through Open311 (3.9%) are not in the City file, neither in the development view nor in the whole file of 22 December. They are spread evenly over the fourteen days. 54% of them are open today, against 11% of the requests that are in the file. By service: 35 Illegal Graffiti requests against 175 that are in the file (17% missing), 23 Pothole against 207 (10%), 17 Sidewalk Repair against 276 (6%), 45 Litter & Debris against 1,096 (4%), and 25 under a service name the file never uses, "External referral". Of the 45 Litter & Debris requests, 33 are still open months later, where 1.6% of the Litter & Debris requests in the file are.

The second point is new and matters beyond this research. Every closing share the product computes comes from the City file. If the requests the file leaves out are disproportionately the ones that stay open, the file makes those services look faster than they are. Section 9 measures it: they are, and it does.

### The issue type

For joined requests the City file of 22 December and Open311 today show the same service for all but a handful: fewer than 11 of the 7,734 differ, so the share itself is not written. Both are today's value, so this says the sources agree and nothing about what a request was filed as. In the 77 minutes of the watch a few requests first seen as "Other" were moved to a specific service, fewer than 11, so recategorization after filing happens and its rate is not known.

## 5. What the terms allow

Read on 23 December 2026. They can change.

| Source | What it says, in my words | Reading for this research |
|---|---|---|
| Open311 documentation, 311.boston.gov/open311/docs | Read calls need no key. Ten calls a minute by default. A 429 answer carries Retry-After. At most 300 requests a page and 90 days a query | Access through these calls is offered. The client stays under the limit |
| City terms for digital services (last updated 22 August 2025). Covers the 311 website and Analyze Boston | Asks people who use an API to avoid excessive use and to tell the City before heavy use. No implied endorsement, no City seal, no misrepresenting City services. Whatever a person submits is a public record. The document says it takes precedence over other agreements | Using the interface is foreseen. Heavy use should be announced |
| BOS:311 app terms (last updated 30 October 2025), linked as "Terms" from 311.boston.gov | Forbids automated tools that access, retrieve, scrape or index the app or City content. Forbids building a searchable database of what the app collects, reproducing or redistributing content without permission, and commercial reuse. Asks for written approval before a performance or functional evaluation of the app is released | Written for the app. Read strictly it would forbid the documented interface itself, which cannot be the intent. It does rule out redistribution of what residents wrote and anything that amounts to a copy of the City's collection |
| Analyze Boston 311 dataset | Open Data Commons Public Domain Dedication and License | No restriction on the City file |

Separately for each use:

| Use | Status |
|---|---|
| Reading through the documented calls at a modest rate | Allowed |
| Keeping redacted text locally for the length of the study | Not addressed. Kept minimal: no raw text, a private folder, deleted when the text experiments end |
| Training a model on what residents wrote | **Not addressed anywhere.** This is the open question |
| Publishing descriptions, photos or a model's per-case representation of them | Not allowed. Nothing of the kind is in the repository or will be |
| A performance evaluation of the app | Needs written approval if it is one. This project evaluates forecasts of closure, not the app. Worth stating in the question to the City |

**Where this stands.** I recommended staying with the feasibility sample and asking the City before reading more. Yash has since written to the City himself and put all work on what residents wrote on hold until it answers. Nothing was sent by this work, and the draft question in the main checkout was never used.

## 6. The simple model to beat, locked before any challenger

**RS11. The comparator was chosen by a written rule, and the rule was committed before the scores were read.** The rule (`baselines.py`, commit `10e8c52`, results in the next commit): among counting models, take the lowest score on supportable requests at today's mix of services. Models within 0.2% of the best count as tied, and among tied models the one with the fewest splits wins. Rejected: picking the comparator after looking at the table. A comparator chosen that way can always be made to look weak or strong.

**RS12. Three groups of requests, always side by side.**

| Group | What it is | Requests old enough for all three answers |
|---|---|---|
| Answered | The released support rule | 45,827 |
| Supportable | The same rule without its requirement that 30 of the cases be a month old. That requirement is what kept Illegal Parking out | 52,139 |
| Current mix | Supportable requests, with each service weighted to its share of the last 28 days of development. Illegal Parking is 35% | 51,987 |

The current mix is the nearest thing development data has to the requests a visitor files today. It is the group the comparator is locked on.

**The candidates** (`baselines/scores.csv`). "Two scales" means the curve is counted twice, once over all history and once with recent weeks counting more (a case 28 days old counts half), and the recent curve is pulled toward the all-history one as if 200 cases had been added. "Kind of day" is Monday to Thursday, Friday or the eve of a holiday, Saturday, Sunday or a holiday. "Part of day" is one of six blocks of hours.

| Model | Primary metric, current mix | Against the reference | Brier at 8 hours, current mix | Against the reference |
|---|---|---|---|---|
| Reference: one curve per service | 0.0970 | | 0.1755 | |
| Service and time slot (the released counting half) | 0.0973 | +0.4% | 0.1688 | −3.8% |
| Service, time slot and neighborhood | 0.0971 | +0.1% | 0.1667 | −5.0% |
| Service, kind of day and part of day | 0.0975 | +0.5% | 0.1546 | −11.9% |
| Service, kind of day, part of day and neighborhood | 0.0973 | +0.3% | **0.1528** | **−13.0%** (−19.0 to −8.5) |
| Service curve on two scales | **0.0965** | **−0.44%** (−0.73 to −0.06) | 0.1747 | −0.5% |
| Trees alone | 0.0956 | −1.4% (−3.8 to +1.8) | 0.1512 | −13.9% (−20.5 to −7.9) |
| Released blend | 0.0949 | −2.1% (−3.9 to +0.3) | 0.1530 | −12.8% (−17.7 to −9.1) |

**Locked** (`baselines/selection.json`): for the 1-, 3- and 7-day answers the service curve on two scales. For 8 hours the curve by service, kind of day, part of day and neighborhood. For 4 hours the curve by service, time slot and part of day.

What the table says:

- **On today's mix no split by clock or neighborhood helps the 1-, 3- and 7-day answers.** Each makes them slightly worse. The neighborhood split that looked like the strong baseline on answered requests (−1.15%) is worth +0.1% here, because it makes Illegal Parking 5% worse. The one simple thing that helps is following the service's last few weeks.
- **The released blend against the locked comparator: −1.7% at the current mix (−3.3 to +0.7), −1.3% on supportable requests (−1.8 to −0.7).** On supportable requests the blend is better and the interval excludes zero. At the current mix the estimate is larger and the interval includes zero: one service carries a third of the weight, so there is less independent information.
- **For an 8-hour answer the simple curve is as good as the released blend** at the current mix (+0.1%, −3.5 to +3.3), and on supportable requests the blend is 2.0% worse than the simple curve (0.3 to 3.7). Service by service (`horizons/first_hours_service.csv`) the blend is 5% to 8% worse than the simple curve for Litter & Debris, Missed Waste Pick-up, Improper Trash Storage and Trash Placed Out Early, and 9% better for Needle Pickup and Sticker Request.

So the research target of the brief, 5% better than the strongest simple method, is measured from here: 0.0965 for the three reported horizons and 0.1528 at 8 hours.

## 7. What City operations add

**RS13. Every new piece of information is tried first as one more split of the locked counting curve.** The curve is counted separately for each value of the new information, and a group with few cases is pulled toward the curve one level up (the formula is in the header of `counting.py`). This is the cheapest model that can use the information at all. If a split does nothing there, it is not handed to anything larger. If it does something, the same information is then given to the released model's trees, so that "what is the information worth" and "what is the bigger model worth" are two separate measurements.

**RS14. The team the City assigned is used as a ceiling and never as an input.** Which crew gets a request is decided after filing. But it bounds what any question about "what is it and where is it" could deliver by predicting the routing. A question that recovers most of that ceiling for a service is nearly as good as knowing the crew.

All figures are relative changes in the Brier score against the locked comparator of the question, with intervals from resampled calendar weeks (`operations/splits.csv`, `weather/splits.csv`).

| Added information | Known at filing | Primary, supportable | Primary, current mix | 1 day, current mix | 8 hours, current mix |
|---|---|---|---|---|---|
| Inside a park or other open space | yes | **−0.53%** (−0.68 to −0.38) | **−0.43%** (−0.68 to −0.27) | −0.93% (−1.39 to −0.63) | −0.76% (−1.11 to −0.53) |
| Channel: app or phone | yes, if the label is stable | −0.55% (−0.80 to −0.34) | −0.51% (−0.81 to −0.30) | −0.41% (−0.81 to −0.16) | 0.0% |
| An earlier request of the same service within about 30 metres in the last 24 hours | only with a live feed | −0.41% (−0.69 to −0.18) | −0.44% (−0.71 to −0.21) | −0.17% | +0.3% |
| Days until the next trash collection | yes | +0.16% | +0.31% | +0.28% | +2.1% (worse) |
| Rain the day before | yes | +0.44% (−0.27 to +1.46) | +1.5% (−1.1 to +4.9) | +1.6% | +2.4% (worse) |
| Rain on the day and the day after, as a perfect forecast | no: a ceiling | +0.07% (−0.43 to +0.47) | +0.20% | +0.28% | +2.5% (worse) |
| Wet days in the week ahead, as a perfect forecast | no: a ceiling | +0.20% (+0.12 to +0.27) | 0.0% | −0.2% | +2.1% (worse) |
| Team assigned | no: a ceiling | −3.4% (−4.5 to −2.5) | −2.5% (−4.2 to −1.6) | −2.7% | −1.2% |

The team takes dozens of values, so at 8 hours it is compared with the 8-hour curve without the neighborhood on both sides.

### Place: the one operational source that survives

The City's Open Space layer has 560 polygons of parks, playgrounds, squares and cemeteries. `place.py` asks one thing of each request's point: is it inside one? A resident can answer the same thing with one tap and without giving an address.

| Service | Primary | 1 day | 8 hours | Inside open space: handled by a parks team | Closed within a day, inside against outside |
|---|---|---|---|---|---|
| Dead Animal General | **−6.0%** (−8.0 to −3.9) | −10.8% | −17.2% | 90% | 58% against 96% |
| Overflowing Trash | **−2.7%** (−4.7 to −1.0) | −5.1% | −5.2% | 97% | 66% against 88% |
| Litter & Debris | **−1.8%** (−2.5 to −1.1) | −3.5% | −1.3% | 94% | 56% against 86% |

For every other service the interval includes zero. The reason the split works is visible in the last two columns: inside a park the request goes to the parks department's crews, who close it more slowly than the street crews. The place question recovers 82% of the team ceiling for Dead Animal General (6.0 of 7.2 points) and a little over a third for the other two.

**Place inside the released design** (`place_in_blend.py`). The released blend's counting half is split by service and time slot. Splitting it by service, place and time slot, and leaving the trees untouched, gives against the released blend: −0.39% on answered requests (−0.46 to −0.32), −0.37% on supportable, −0.30% at the current mix, and −0.86% at one day and −0.92% at 8 hours on answered requests. It is small, it is consistent, and it is far below the 2% the evaluation plan asks of a new recipe.

### What did not help, and what cannot be used

- **Collection day.** The Trash Collection Days layer gives each point its collection days. "Days until the next collection" was tried on every service. It improves nothing, including the sanitation services it should matter for, and makes the 8-hour answer 2% worse. Dropped.
- **Rain.** NOAA's daily record for Logan Airport, 18 wet days among the 112 scored days. Rain the day before adds nothing. Nor do the two ceilings, which use the rain that actually fell on the following days as if it had been forecast perfectly: if a perfect forecast adds nothing, no forecast feed is worth building. The one service with a consistent sign is Fallen Tree or Branches (−0.5% from yesterday's rain, −1.0% with a perfect forecast), on 824 requests. Dropped for August to November. The scored months have no snow and no frost, so this says nothing about winter.
- **Channel.** App against phone is worth about 0.5%, mostly through Domestic Animal Issue (−4.5%), Sidewalk Repair (−2.3%), Illegally Blocked Sidewalk (−2.3%) and Fallen Tree or Branches (−2.1%). It is held, not adopted: the label has been seen in one copy of the City's file, and a label that staff can change after the fact would leak the outcome. The first check is in section 14.
- **Repeat incidents.** 13.2% of development requests have an earlier request of the same service within about 30 metres in the 24 hours before. As a split it is worth 0.4%, almost all of it in "Other" (−4.3%), Street Light Outage (−1.5%) and three tree and park services, and it makes the 8-hour answer worse for most sanitation services. It also cannot be computed from the daily file in time, because that file shows a request a median of 18 hours after filing. Sized, not adopted.
- **Staffing.** The Streets budget presentation gives funded positions per department on 1 January of each year and a parking-enforcement vacancy rate of 20%. Nothing is published by date, shift or district. A draft public-records request for such aggregates exists, unsent.
- **CityScore.** The two current files are 14 bytes each. The last full file is from April 2019.
- **The parking enforcement dashboard** has no documented download. Not used.
- **Not tested:** street sweeping schedules (they need a street name, which the product does not ask for, and the daytime program ended on 30 November), Public Works violations, work zones and permits, and public events. The source inventory says why for each.

### Graffiti: the City's stated winter pause, checked

The City's page says its removal team is inactive from mid-November to 1 April.

- **In the legacy system it shows** (`operations/graffiti_legacy.csv`, 42,000 requests, 2016 to 2023). Requests opened from December to February were closed within 7 days 18% to 21% of the time, against 35% to 40% from May to October. Within 90 days: 32% to 46%, against 60% to 67% from May to September.
- **In the new system the start of the pause does not show yet.** Requests opened in the weeks of 2 and 9 November were closed within 7 days 61% and 52% of the time, as often as in summer. Development data ends on 22 November, so this is one week of evidence. The window of the protocol covers January and February.
- **Who gets the request matters more than the season** (`graffiti_by_team.csv`). Property Management, which gets 47% of graffiti requests, closes 60% within 7 days, and 58% of its graffiti requests end as "Noted", a closure with no work recorded. The transportation teams that handle signs, signals and their boxes close under 2% within 7 days. Parks closes 31%.

Graffiti stays counts-only in the product. What this adds is context that could be shown beside the counts: the pause, and that what the graffiti is on decides who handles it.

### The same information, given to the trees

`tree_challenger.py` refits the released model's trees with the release settings (both systems, 400 rounds, the same seed) and extra columns. Legacy rows have none of the new columns and carry a missing value there. "Blend" is the refitted trees averaged with the released counting curve, which is left as it is.

| Trees refitted with | Trees against the stored trees, primary, supportable | Blend against the released blend, primary, supportable | Blend against the released blend, primary, current mix | The same at 1 day, current mix |
|---|---|---|---|---|
| Place and channel | −0.87% (−1.40 to −0.36) | −0.53% (−0.76 to −0.29) | −0.29% (−0.81 to +0.24) | −0.14% (−1.21 to +0.75) |
| Recent pace of the service, from the City's file | −0.37% (−1.38 to +0.46) | −0.20% (−0.67 to +0.21) | −0.59% (−1.56 to +0.11) | −1.10% (−2.83 to +0.04) |
| Recent pace, as a live feed would show it | −0.43% (−1.15 to +0.09) | −0.22% (−0.54 to +0.01) | −0.32% (−0.61 to −0.05) | −0.67% (−1.12 to −0.24) |
| Place, channel and City-file pace together | −1.33% (−2.35 to −0.58) | −0.81% (−1.25 to −0.47) | **−0.93% (−1.33 to −0.52)** | **−1.64% (−2.18 to −1.11)** |
| The workload of the usual team and department (24 numbers, section 8) | +0.19% (−0.64 to +1.19) | −0.04% (−0.36 to +0.35) | −0.05% (−0.30 to +0.31) | −0.39% (−0.81 to +0.16) |
| Place, channel, pace and those 24 numbers together | −0.64% (−1.23 to +0.15) | −0.58% (−0.82 to −0.30) | −0.79% (−1.20 to −0.29) | −1.49% (−2.00 to −0.82) |

"Recent pace" is eight numbers about the service in the hours before the request: the share of yesterday's requests closed within 4, 8 and 24 hours, arrivals and closures in the last 24 hours, and three ratios (`pace.py`). Each is built with an explicit "known at" moment, and a test rewrites everything after that moment and requires the numbers to stay the same.

**What the information is worth, and what the bigger model is worth** (`tree_challenger/two_by_two.csv`, primary metric on supportable requests, each against the locked counting curve):

| | Without place and channel | With place and channel |
|---|---|---|
| Counting curve (the locked comparator) | 0 | −1.11% (−1.44 to −0.78) |
| Trees | −0.51% (−1.30 to +0.43) | −1.37% (−2.11 to −0.59) |
| Blend | −1.29% (−1.80 to −0.70) | −1.81% (−2.28 to −1.33) |

- **Two facts in the simplest model are worth nearly as much as the trained model.** The counting curve with place and channel (−1.1%) is within reach of the released blend without them (−1.3%).
- **The trees use the same facts and gain about the same from them** (−0.9% against the stored trees). The new columns carry 0.1% to 0.4% of what the trees learn, measured by split gain, and still move the score: they matter for a few services and nowhere else.
- **Recent pace cannot be told from zero on its own.** From the City's file the interval includes zero. As a live feed it just excludes zero and the estimate is no larger. A fresher feed buys nothing here.
- **Place, channel and pace together are the largest gain over the released model that this research found: 0.9% on today's mix, 1.6% at one day, 1.3% at 8 hours.** Adding the team's and the department's workload to them does not improve on it (last row). By service: Dead Animal General −3.7%, Domestic Animal Issue −2.5%, Overflowing Trash −1.9%, Fallen Tree or Branches −1.8%, Illegal Parking −1.8% (−3.6 to −0.2), Sidewalk Repair and Illegally Blocked Sidewalk −1.1%, Litter & Debris −0.9%. No service gets worse with an interval that excludes zero. It is under the 2% the evaluation plan asks of a new recipe.

The six variants were fitted in two long runs. Their tables were then produced again from committed code, and for the first four the two sets were compared and are identical byte for byte. The ledger line is from that later scoring and says that it scored stored fits.

## 8. The workload of the team and the department, against the 39 state numbers the release already has

The released model is told the state of the system at three levels: the request's service, its neighborhood and the whole city. That is 39 numbers: requests open now, opened and closed in the last 7 and 28 days, how long closures took, and the share closed within 1, 3, 7, 14 and 30 days. Work is not shared out at any of those levels. It is shared out by team. Public Works Code Enforcement handles ten services, so a surge in one of them is more work for the same inspectors. The City's file names the department and the team of every case, so the same numbers can be counted at those two levels (`department_state.py`).

**RS23. A new request is counted under the team that has handled its service so far, never under the team written on a case.** Which team a request will get is not known at filing. What is known is the team named on most of the service's first 30 requests, and it is used only for requests filed after those 30 were on record. The file shows only today's team for each case, so counting a case under its own team would let a later reassignment reach back into the past. Rejected: using the team column directly, which is what made the team a "ceiling" in section 7 and not an input.

What the mapping gives. 99.6% of requests belong to a service with a usual team, and 82% of them were handled by that team in the end. For Code Enforcement and Parking the usual team handles 97% and 100%. For Urban Forestry, Parks Operations and graffiti it is about half.

**How much do the existing inputs already tell?** (`department_state/redundancy.csv`.) A model is fitted to predict each new number from the inputs the release already has, on every other calendar week, and checked on the weeks in between.

| New number | Explained by the 39 state numbers | Explained by all 51 inputs |
|---|---|---|
| 22 of the 24: the team's and the department's open requests, arrivals, closures, days to close and closing shares | 91% to 99% | 96% to 99.7% |
| The team's days of backlog (open requests over closures per day) | 81% | 80% |
| The department's 30-day closing share | 45% | 58% |

So almost everything in the team and department state can be rebuilt from what the model already sees. That is not surprising once it is said: a team's total is a sum over its services, and the model knows the service, that service's own numbers and the city's totals.

**As a simple split.** Splitting the locked curve by whether the usual team's intake this week is low, usual or high against its own last four weeks adds nothing to the 1-, 3- and 7-day answers (+0.2%, −0.0 to +0.5) and makes the 8-hour answer 3% to 4% worse (`department_state/load_split.csv`).

**In the trees.** Refitted with the 24 numbers, the trees are no better than the stored trees: +0.2% on supportable requests (−0.6 to +1.2). The blend is unchanged: −0.05% at the current mix (−0.30 to +0.31). The trees do use the new inputs, which carry 0.7% of what they learn by split gain, more than place and channel do. They gain nothing from them. Added to place, channel and pace, the 24 numbers do not improve on those three (0.8% against 0.9% at the current mix).

So the answer to "does the workload of the department add to the 39 state numbers" is no, by three routes that agree: the existing inputs rebuild it, a simple split does nothing, and the trees gain nothing. What would be new is a number the file does not hold: how many people were on duty. The City publishes that by year and not by date (section 7).

## 9. Requests that one source leaves out, and what that does to every closing share

The product counts closing shares from the City's file. The field audit found that the file and Open311 do not hold the same requests. `missing_requests.py` asks whether that flatters the shares. It uses only what the 14-day sample already holds for each request: its number, its service, when it was filed, and what Open311 showed on the day of collection (open or closed, and the time of the last update). It reads no description, fits nothing and makes no call.

**RS24. Neither source is taken as complete, and no reserved outcome is read.** A request counts for a horizon only if the whole horizon lies in development, the product's own rule. What Open311 shows today is used only to decide whether the request had been closed by a moment inside development. Rejected: treating Open311 as the truth. It leaves out 501 phoned-in requests that the file has.

### Who holds what (`overlap.csv`)

| On the 14 sampled days | Requests |
|---|---|
| In both sources | 7,734 |
| In the file only | 501, every one phoned in. 297 are Missed Waste Pick-ups (55% of that service's phone requests), 71 Utility Contractor Complaints, 41 Sticker Requests |
| In Open311 only: the requests the product never sees | 314 |
| The file holds | 96% of the requests that either source shows |
| Open311 holds | 94% |

Share of a service's Open311 requests that the file leaves out: Illegal Graffiti 17%, Pothole 10%, Sidewalk Repair 6%, Street Light Outage 5%, Litter & Debris 4%, Dead Animal General 3%. Illegal Parking, Domestic Animal Issue and Wild Animal Issue: none or nearly none. Services with fewer than 11 such requests are not listed.

### Open requests are left out far more often (`open_or_closed.csv`)

| | Open today: left out of the file | Closed today: left out of the file | Difference in points |
|---|---|---|---|
| Every service | 19.5% | 2.2% | 17 (14 to 20) |

By service the 14 days are too few to say. Each of the four services looked at closely has between 16 and 45 requests that the file leaves out, and a share of so few splits into groups of under 11 requests. An earlier version of this table had a row for each of them. Those rows are withdrawn under the small-group rule as strengthened on 23 December (section 19).

### What the missing requests look like (`open311_only_traits.csv`, `open311_only_traits_by_service.csv`)

- 86% carry a description, so they were filed in the app. It is not a phone problem.
- 54% are open today, against 10% of the requests in both sources. They are spread evenly over weekdays, weekends and hours.
- 25 of them carry a service name that the file never uses, "External referral". 97% of the requests with such a name are missing from the file.
- **By service, what the missing requests look like is held back.** An earlier version said, for three services, how many of their missing requests are open today and how quickly the others were closed. Each of those shares had fewer than 11 requests on one side of it, so they are withdrawn (section 19). The City's page says that graffiti reports may be referred to other agencies. Whether that explains the graffiti requests the file leaves out cannot be shown from this sample.
- None of the 314 is in the City's file of 22 December either, one to five months after filing. It is not a delay.

Why they are left out is not something public data can answer. The questions for the City are in section 15.

### Does it flatter the closing shares? (`closing_share_bounds.csv`)

For a request the file leaves out, Open311 gives three readings of "closed within h days": **optimistic** (closed today, so assume it was closed in time), **point** (closed today and last updated in time), **pessimistic** (assume it was not). The point reading was checked on the 7,734 requests in both sources, where the file gives the answer (`reading_check.csv`). It agrees for 88% to 92% of them and errs both ways: a request closed in time and touched again later reads as not closed (4% to 10% of requests, by horizon), and a hand-off, which the product counts as not closed, reads as closed (3% to 4%). So there is a fourth reading, **calibrated**: each missing request gets the share that the file reports for requests in both sources that look the same in Open311.

Share closed within 7 days, and how far the file is above the share over both sources, in percentage points:

| | File alone | Both sources, calibrated | The file is too high by | At most, if no missing request closed in time |
|---|---|---|---|---|
| Every service | 77.3% | 75.8% | **1.5** (1.2 to 1.8) | 3.3 |
| Litter & Debris | 90.6% | held back | held back | 4.3 |
| Pothole | 55.8% | held back | held back | 4.6 |
| Sidewalk Repair | 20.3% | held back | held back | 1.1 |
| Illegal Graffiti | 43.2% | held back | held back | 7.3 |

- **Overall the file is too high at every horizon and under every reading, including the most favourable one**: 1.3 points at one day, 1.5 at 7 days, 1.7 at 30 days.
- **By service only the ceiling is published.** The last column assumes that none of a service's missing requests closed in time. It needs no count of how many did, so it can be written: the file's 7-day share for a service is too high by at most that many points. The calibrated figures by service rested on closing shares of 16 to 45 missing requests, with fewer than 11 on one side, and are withdrawn (section 19).
- **One in six graffiti requests is invisible to the product**, the largest share of any service with enough requests to say (35 of 210).

### What neither source shows

- **A floor.** If being left out of the file had nothing to do with being left out of Open311, the two gaps imply about 12 more requests on the 14 days that neither source shows, all phoned in (0.1% of all requests). It is a floor. The same kind of request may be left out of both, and then no data here can show it.
- **Case numbers do not settle it.** On the sampled days 47% of the numbers between a day's lowest and highest belong to no request in either source, usually more on working days than at weekends (`case_numbers.csv`). Internal records that share the numbering would look like that. So would requests that neither source shows.
- **A what-if.** If a further 5% of all requests existed in neither source and never closed, the 7-day share would be 72.0% where the file says 77.3% (`what_if_neither.csv`).

### What follows

1. **Every accuracy check of the product is computed from the file, so none of them can see this.** A forecast can be perfectly calibrated against the file and still be 1.5 points too hopeful about requests as residents file them. The reserved evaluation shares the blind spot. It is not reopened.
2. **The size is small against the product's tolerances.** 1.5 points is inside the 5-point calibration tolerance. Whether it is larger in the long tail of a particular service cannot be said from 14 days: the groups are too small to publish, and for the two services with the largest ceilings (graffiti and potholes) the ceiling is 5 to 7 points.
3. **It cannot be fixed from the file.** A correction would need the missing requests, which means Open311, which is paused. What can be done now is to say it on the methods page, and to ask the City.
4. **A quarterly check is cheap**: 40 calls for 14 days gave all of the above. It is in the monitoring plan, and it waits for the pause to be lifted.

## 10. What the resident wrote: a pilot that was run, and withdrawn

**What happened.** On 23 December, before Yash's instruction to defer all work on what residents wrote had reached this work, a pilot was run on the redacted descriptions of the 14 sampled days. It tried the simplest options first: flags for whether a description and a filing photo exist, keyword rules, and word counts, each added to the locked forecast by a small logistic regression, with a control in which every request was given another request's description. Its four result tables were committed and pushed to this branch.

**Where it stands.**

- **The results are withdrawn until the City has answered.** The four tables were removed from the branch in a normal commit, and a note stands in their place (`reports/request_signals/text_pilot/WITHDRAWN.md`). The branch's earlier history still holds them. It is not rewritten.
- **They are not shown here and will not be used** for model selection or for any product decision. No comparator, no test of the protocol, no recommendation and no behaviour of the prototype rests on them.
- **Nothing more was fitted.** A rerun was in flight when the instruction arrived. Its output was discarded unread.
- **The sample is kept private and is not analysed further.** It is on one machine, in a folder that Git ignores.
- **The code is kept, and cannot run.** `text_pilot.py` holds rules that I wrote and no text of any resident. `pause.py` is a switch that the Open311 client, the sample collection, the intake watch, the pilot and the prototype build all check before they read, fit or send anything. Ten tests pin it. Lifting it is Yash's decision.

**RS15. It was a pilot.** Fourteen sampled days of one city cannot say how much a description is worth. That would have been true of any result it gave.

**RS16. Its rules were written from word counts, and nothing was validated by a person.** No description was read by me, printed, or sent anywhere. The guides a person would need to check such rules are in `request_signals_labeling_guides.md`. They have never been applied.

**A defect in what was published.** One of the four tables held five rows computed from groups of 3 to 7 requests. This project writes nothing for a group under 11. A review that Yash arranged found it. Section 19 has the cause, the fix, the audit of every other table and what else that audit found.

**What was not run at all.** A compact text encoder and a vision encoder on photographs. No photograph was ever downloaded.

**What would have to be true before any of this is taken up again.** Permission from the City. A person's labels on a sample. More than 14 days. A test on requests filed after a protocol for it is committed. None of the four exists.

**What the pause does not stop.** The text and image steps can be built and checked on invented examples: the redaction (47 tests), the rule that a later photograph or a status note never becomes an input, the labeling guides, and a local text model run on made-up sentences. No model is fitted to anything a resident wrote in any of them.

## 11. The first hours, how much to pool, and requests that are still open

### The first hours (`horizons/first_hours.csv`)

The brief asks for an 8-hour study with 4 hours secondary and 1, 2, 12 and 24 hours exploratory. Current mix, against the reference:

| | 1 h | 2 h | 4 h | 8 h | 12 h | 24 h |
|---|---|---|---|---|---|---|
| Share closed | 20% | 33% | 45% | 54% | 60% | 75% |
| Service and time slot | −0.6% | −1.3% | −2.8% | −3.8% | −1.6% | +0.8% |
| Kind of day, part of day and neighborhood (locked) | −3.1% | −5.4% | −9.6% | **−13.0%** | −10.6% | +0.8% |
| Trees | 0.0% | −5.8% | −11.8% | −13.9% | −10.9% | +0.3% |
| Released blend | −2.1% | −6.4% | −11.0% | −12.8% | −9.9% | −1.3% |

- **The clock matters for half a day and then stops mattering.** A request filed at 4 pm on a Friday and one filed at 9 am on a Tuesday have very different chances of being closed 8 hours later and nearly the same chance a day later.
- **Illegal Parking is the exception.** Its hour-of-week curve gains nothing at 4 and 8 hours and is 11% worse at 24 hours (the interval is wide, −4 to +42). The blend is 4% to 6% better at 2 to 8 hours, with intervals that include zero. Parking is enforced around the clock, so the clock says little.
- **Eight elapsed hours is not "by the end of the day".** The two answers differ for 3.7% of requests, and for 6.7% of those filed after 4 pm.

### What an 8-hour answer can and cannot be (`daily_file_first_sight.csv`)

| | All supportable | Illegal Parking | Litter & Debris | Sidewalk Repair |
|---|---|---|---|---|
| Median hours from filing until the City's file first shows the request | 18.2 | 17.5 | 18.4 | 19.1 |
| First shown more than 8 hours after filing | 86% | 86% | 84% | 91% |
| Already closed or handed off when first shown | 65% | 88% | 74% | 15% |

With the daily file, an 8-hour forecast can only be given before filing, from the issue type, the place and the clock. For two requests in three the outcome is already recorded when the product first learns that the request exists. That is why no forecast here is described as a live early prediction, and why a live feed is a product decision and not a modeling one.

### How much to pool (`pooling.csv`)

| Supportable requests, primary metric | Score |
|---|---|
| A separate curve per service, no pull at all | 0.1105 |
| The release setting: pulled toward all services as if 20 cases were added | 0.1105 |
| Pulled as if 200 cases were added | 0.1135 (2.7% worse) |
| One curve for everybody | 0.1819 (65% worse) |

For services with enough history the pull does nothing, and more pull hurts. Including the 64 services with little history, no pull is 1.4% worse than the release setting with an interval that includes zero (−1.9 to +6.9). Partial pooling is insurance for small services. The release's setting stays.

### Still open after five days (`still_open.csv`)

The brief's benchmark is 1 − S(7)/S(5): of the requests still open after 5 days, the share the service curve says will be closed by day 7. Written out as it is computed here: (closed by day 7 − closed by day 5) / (still open at day 5), where "still open" also leaves out hand-offs.

| Of 8,851 requests still open after 5 days | Average forecast of closing by day 7 | Brier score |
|---|---|---|
| What happened: 5.4% were closed by day 7 | | |
| The new-case forecast, used as if the request had just been filed | 50.5% | 0.3201 |
| The ratio, from the service curve as it stood at filing | 6.4% | 0.0506 |
| The ratio, from the curve recounted on the day asked | 6.3% | 0.0505 (−0.3%) |
| The ratio with the place split | 6.2% | 0.0504 (−0.3%) |
| The ratio with the assigned team (ceiling) | 6.6% | 0.0502 (−0.7%) |
| The ratio from the released blend | 5.9% | 0.0500 (−1.2%, −1.9 to −0.2) |

- **Showing a resident whose request is five days old the new-case number is wrong by a factor of nine.** The request has already not been closed for five days, and that fact dominates everything else.
- **The plain ratio is nearly all there is.** Recounting, place and even the assigned team each move it by under 1%.
- The same holds at other ages. Still open after 1 day, closed by day 3: 25% happened, the ratio says 28%, the new-case forecast 51%. After 3 days, by day 7: 14%, 17%, 51%. After 7, by 14: 10%, 13%, 56%. After 14, by 30: 10%, 11%, 58%. The ratio is 1 to 3 points high at every age: requests that have waited are a slower kind than their service's average.

## 12. The local prototype

`benchmarks/request_signals/prototype/` is a page, a small server and a file of numbers built from development data. It runs on this machine only and is not connected to the released service. The file was 33 KB at first and is 508 KB since the page also answers for a request that is already open (section 21).

```bash
python benchmarks/request_signals/prototype/build.py        # the numbers, from development data
python benchmarks/request_signals/prototype/app.py          # then open http://127.0.0.1:8311
```

- **Two answers, kept apart.** The page first asks which describes you: about to report something, or already reported something that is still open. What follows in this section is the answer for a new request. The other one is in section 21.
- **One request, start to finish.** A resident picks Litter & Debris on a Tuesday at 2:10 pm. Kind of day: Monday to Thursday. Part of day: noon to 3 pm. The page shows 39% closed within 8 hours, 82% within a day, 91% within 3 days and 92% within 7. One optional question appears: "Where is it?" If the answer is "In a park or other open space" the numbers become 23%, 56%, 82% and 87%, from the 654 development requests of that service inside an open space. If it is "On a street or sidewalk": 40%, 84%, 91%, 92%. If the resident skips, nothing changes.
- **The skip is exact.** A test requires the answer after a skip to equal the answer before the question, to the last digit, for every issue type.
- **Questions exist only where development evidence does.** The place question for Dead Animal General, Litter & Debris and Overflowing Trash, the three services where the place split improved the locked forecast with an interval that excludes zero.
- **The question that came from descriptions was taken out.** An earlier build offered one more question for Illegal Parking, with numbers from the description pilot. A question in a prototype is a choice, and the pilot is used for no choice, so the build skips it while `pause.py` is on. A test checks that.
- **Rollback.** If a question's numbers are missing, empty or outside 0 to 1 when the file is built, the question is withdrawn and the issue type shows what it showed before (`withdraw_broken_questions`, three tests).
- **Cost.** Measured again on 23 December with the larger file: loading takes 29 ms. An answer for a new request takes 0.3 ms in process and 1.0 ms over local HTTP at the median (1.7 ms at the 95th percentile). Memory 1.7 MB. The resident's extra effort is one tap on one of two choices, or none.
- **Checked in a browser** at desktop width and at 375 by 812 with no console errors, before the parking question was taken out. After the rebuild the three place questions and the missing parking question were checked through the server's own answers. The answer for an already-open request was tried in a browser on 23 December at desktop width and at 375 by 812: no console errors, nothing wider than the screen, every field labelled, and the result takes the focus. The one control shorter than 44 pixels, the link to Boston 311, was made taller.

## 13. The protocol for new requests

Everything above was scored on development requests, and several choices were made on those same requests. `request_signals_protocol.md` fixes what will be tested on requests that did not exist when it was written, and it was committed before any request of its window was filed.

- **Window:** requests opened from Monday 28 December 2026 to Sunday 21 February 2027, eight whole weeks.
- **First eligible evaluation date: Tuesday 2 March 2027.**
- **Seven tests, nine comparisons,** corrected together: place against the locked curve, overall and for three services. Place inside the released blend against the released blend. The 8-hour curve against the reference. The released blend against each locked comparator. The released recipe with its trees refitted on place, channel and pace, against the same recipe refitted without them.
- **What it can conclude.** Whether the place question is worth asking for a service. Whether a same-day answer needs the trained model. Whether a shadow run of a new recipe is justified. It cannot promote anything: the evaluation plan still requires eight weeks in shadow and Yash's approval.
- **What it is.** A replay of frozen recipes on fresh requests, not a log of forecasts made live. The protocol says where the two can differ and how that is bounded.
- **How it will be run.** By a workflow, with nobody present, from daily copies kept in the cloud. Section 20.

## 14. The City's file, one day apart

The City's file shows only today's value of every field, so what a case looked like yesterday can be known only from a copy made yesterday. Since 23 December a reduced copy is kept for every publication (RS30, RS31). The first two copies, of 22 and 23 December, are one day apart:

| Between the two copies | Cases |
|---|---|
| Added | 607 |
| No longer in the file | 18 |
| Open in the first, closed in the second | 231 |
| Closed in the first, open in the second | 0 |
| Reporting channel changed | 0 |
| Neighborhood changed | 0 |
| Opening time changed | 0 |
| Assigned team changed | 14 |

Every other compared field changed for fewer than 11 cases. One day is one day: it says the channel label did not move between these two files, and nothing about whether it ever does.

The table is `reports/request_signals/city_file_changes/by_day.csv`, one row per stored copy against the one before it, as the collector recorded it (`city_file_changes.py by-day`). `city_file_changes.py compare` puts the first and the latest copy through the product's own adapter and compares them by the age of the case. Of 113,500 cases in both copies, 12,275 were open on the earlier day. Among those the team changed for 14 (0.11%). The channel, the neighborhood and the opening time changed for none, and that includes the 245 open cases that were under a day old. Which service became which, and which team handed to which, is named only where 11 or more cases are behind a kind. After one day no kind has that many: 8 kinds of service change and 12 kinds of team change stay unnamed. The protocol's condition on the channel (section 8 of the protocol) is checked on every pair of consecutive copies of the window, and T7 is not valid if it fails.

## 15. What is still unverified, and the questions for the City

| Open point | How it gets settled |
|---|---|
| Why does the file leave out one request in 25, and three in four of the open litter requests? | A question to the City. Nothing public answers it |
| What is a graffiti request that is closed within the hour and absent from the file? | A question to the City |
| What are the case numbers that belong to no request in either source? | A question to the City |
| Why are more than half of the phoned-in Missed Waste Pick-ups absent from Open311? | A question to the City |
| Is the channel label ever changed after filing? | Daily copies of the City's file, compared for cases open on the earlier day. No comparison exists yet (section 14) |
| What was a request filed as, before any recategorization? And is a photo stamped at filing the resident's own? | The intake watch was meant to answer both over 24 hours. It was stopped after 77 minutes and 15 calls. In that time every new request was open when first seen, none carried a status note, and most already carried a description and a photo. The counts are too small to publish. It is not to be restarted while the pause is on |
| May more descriptions be read, and may a model be trained on them? | Yash has asked the City. Until that is answered: section 10 |
| Do the keyword rules mean what their names say? | A person applies the labeling guides to 200 requests per service. Not possible while the pause is on |
| Winter | The protocol's window |
| A compact text encoder, and anything about photographs | Not run |

The questions for the City, in one place and in words that can be sent as they are. Nothing was sent by this work.

1. The 311 file on Analyze Boston does not contain every request that the Open311 interface returns for the same days. On 14 sampled days in 2026 it lacked 314 of 8,048, and more than half of those were still open months later. Is a request held back from the file under some condition, such as a status, a referral outside the City, or a duplicate?
2. For Illegal Graffiti, about one request in six is in Open311 and not in the file. Are these referrals to other agencies or to private owners?
3. Some services' phoned-in requests are in the file and not in Open311, for example more than half of the Missed Waste Pick-ups. Is that intended?
4. Case numbers are not consecutive among public requests. What else shares the numbering?
5. Is the reporting channel of a case ever changed after it is filed? Is the assigned team?

## 16. Recommendation, service by service

Nothing here changes the release. These are the positions the evidence supports today, each to be confirmed or dropped by the protocol. **None of them rests on the description pilot.**

| Service | What the evidence supports |
|---|---|
| **Every service: the methods page** | Say that closing shares are counted from the City's file, that the file leaves out about one request in 25, and that counting both sources the 7-day share is about 1.5 points lower. This needs no model change and no new data |
| **Litter & Debris** | The same, with its own figure: about 3 points, and a third of the long-open requests are not in the file. Ask "Is it in a park or other open space?" (tests T1 to T3 of the protocol) |
| **Dead Animal General, Overflowing Trash** | Ask "Is it in a park or other open space?" (T1 to T3) |
| **Illegal Parking** (35% of today's requests) | Keep the released blend for 1, 3 and 7 days: it is the best model here (−2.6% against the reference, where the two-scale curve gets −1.1% and every split by clock or neighborhood is 4% to 6% worse). Nothing else is proposed |
| **Missed Waste Pick-up, Improper Trash Storage, Trash Placed Out Early** | For a same-day answer the simple hour-of-week curve is 5% to 8% better than the released blend. Collection day adds nothing |
| **Illegal Graffiti** | Stays counts-only. Show the City's stated winter pause beside the counts. One request in six is not in the file, and whether the file is too high or too low depends on what a closure within the hour means, so its counts deserve a caution of their own |
| **Pothole** | No model change. The file is probably about 2 points too high at 7 days, and the interval touches zero |
| **Sidewalk Repair** | Nothing found in the place, the weather or the missing requests. 5% are closed within 8 hours and about a fifth within a week. Keep as it is |
| **Any request that is already open** | Do not show the new-case number. Show the ratio for a request of that age. This is the largest single improvement to what a resident is told that this research found, and it needs no new data |
| **Every service, 8-hour answer** | The curve by kind of day, part of day and neighborhood, given before filing and labeled as such |
| **A new recipe** | The released blend with its trees refitted on place, channel and recent pace is 0.9% better on today's mix and 1.6% better at one day. That is real and small, and it includes the channel, whose label is not yet shown to be stable. It is the one tree challenger worth a test on new requests (T7) |
| **Everything else** | No change |

**Against the research target.** The brief's target is 5% better than the strongest simple method. For the 1-, 3- and 7-day answers nothing reaches it. The released blend is 1.3% to 1.7% better than the locked comparator, and every operational input together adds 0.9% to the blend. Single services pass it with the place question (Dead Animal General, 6.0%). At 8 hours the locked simple curve is itself 13% better than the reference and the trained models do not beat it. I looked for a substantial improvement in public operational data and did not find one: the team's workload, collection days, rain and recent pace are either already told by what the model sees or tell nothing. What I found instead is a measurement problem that no model fixes: the file the product is built on leaves out requests that stay open.

## 17. Decisions after the first findings

**RS17. The protocol is committed before any request of its window exists.** The window starts on the first Monday after the commit. Requests of 23 to 27 December are left out, because the intake watch of this research saw some of them arrive.

**RS18. The prototype is local, and a question a resident skips changes nothing.** Rejected: adding the question to the released page as an experiment. The release is frozen, and a question that silently moved the numbers for people who ignore it would be a change of the answering rules.

**RS19. No photograph was downloaded.** The timestamps were enough to separate filing photos from completion photos. Reading the images would have been a larger collection of resident content than the brief allows without permission.

**RS20. Weather was tested with a ceiling first.** Before building any forecast feed, the rain that actually fell was used as if it had been forecast perfectly. It added nothing, which settles the question for these months at the cost of one download.

**RS21. A weather day the source does not have is its own class, never a dry day.** The same rule as for a request with no point and a skipped question: missing is a value of its own, and nothing is filled in.

**RS22. The pause is a switch in the code and not a sentence in a document.** `pause.py`, checked before anything is read, fitted or sent, pinned by ten tests. A document would not stop a script run from the list of commands at the top of this page. Rejected: deleting the pilot's code. It is the record of how the pushed tables were made.

**RS23, RS24.** In sections 8 and 9.

**RS25. The pilot's tables were removed in a normal commit, on Yash's instruction, and the history was left alone.** I had first left them in place and asked. A withdrawal that rewrote history would also have rewritten the record of what was published and when, and force-pushing is not done here. The note that replaces the tables says what they were and why they are gone.

**RS26. The watch's numbers are given in words and in no table.** It ran for 77 minutes and saw 67 new requests: enough to say what a new request looks like when first seen (sections 4 and 15), too few for a table by issue type, where almost every cell would be under 11. Its report now masks a share whose numerator is under 11, drops the largest delay, and keeps a percentile only with 11 requests on each side.

**RS27. Each ledger line lists any code file that the commit does not hold.** The ledger's own "uncommitted changes" flag is also true while a report table or an earlier ledger line waits to be committed, which says nothing about the code. From the missing-requests study on, a line with an empty list was made by exactly the code of the commit it names.

**RS28. The small-group rule covers numerators and complements, and every published field is classified.** Yash's decision of 23 December. The rule, the classification and what the second audit found are in section 19. Rejected: keeping a checker that goes by column names, which a new column with a new name escapes.

**RS29. The question that came from the pilot has its own switch.** It stays withdrawn whatever happens to the pause on resident content. Yash's decision.

**RS30. A copy of the City's published file is kept for every day, starting on 23 December.** The file shows only today's values, and the prospective comparison needs each day's. `daily_collection/collect.py` keeps a reduced copy: 22 of the 28 columns, without the street address, the free-text closure comments or the photograph links. It reads the published dataset only. The copies are private and outside version control.

**RS31. The prospective study runs in the cloud and not on Yash's computer.** His decision of 23 December, after the collector existed: ten weeks of collection must not depend on one PC being awake and signed in. No scheduled task was registered on the PC. The local copies are kept.

## 18. Mistakes and surprises

- **I put a real request's timestamps into a test fixture.** The first draft of the fixture copied the opening time and photo time of a request I had just looked at, to the microsecond. A timestamp that precise points at one case. I found it while scanning the staged diff and replaced it with invented times before the commit.
- **Two tests assumed something false about pooling.** I wrote that a cell holding exactly its parent's cases must forecast like its parent. It does not: the parent was itself pulled toward the service, so the cell sits between the parent and its own raw share. The tests now check the formula by hand against the release code.
- **A report file carried opening times to the microsecond.** The first version of the matching checks printed the first and last opening time of the scored requests in full. It prints days now.
- **I ran three studies from code that was not yet committed.** Their ledger lines would have named a commit that did not contain the code. I discarded the lines, committed, and ran again.
- **I dropped a ledger line by restoring the whole ledger when I meant to drop one line.** The tree challenger's line went with it. I ran its scoring again, which takes 20 seconds, and the tables came out identical.
- **I fetched "today's" City file more than an hour before the City publishes it** and got yesterday's. The comparison of two days would have compared a file with itself. I deleted it and fetched again after publication.
- **A keyword rule's "not" reached across a comma.** Negation now stops at the end of its clause.
- **I wrote that the new system had not seen a winter.** It was open through last winter at about a thousand requests a month. Too few and too early to score, but not none.
- **I wrote the wrong command for starting the prototype** in a draft of this page, and found out by running it.
- **My first check of whether the existing inputs already tell the team's state was a check of something else.** I fitted on the earlier half of the scored requests and checked on the later half. Departments took on new services in between, so the check measured that growth and several new inputs came out worse than a constant. Fitting on every other week and checking on the weeks in between gives 96% or more.
- **I wrote that fewer than a third of the case numbers belong to a public request.** That was for the whole range of the development file. On the sampled days it is about half. The header and the commit message were corrected before they were pushed.
- **I expected the service list to tell me which questions the app asks.** It publishes two services out of more than a hundred.
- **I expected the neighborhood split to be the strong baseline everywhere.** It is 5% worse than the reference for Illegal Parking, and worth nothing on today's mix.
- **I did not expect the City's file to be incomplete, and I did not expect it to matter.** It leaves out the requests that stay open, and every share counted from it is a little too high.
- **I expected collection day to matter for trash services, rain to matter for outdoor work, and a team's workload to matter for everything it handles.** None of the three does, the first two even with a perfect forecast.
- **I expected the trained model to win in the first hours.** For four sanitation services a counting curve by hour of the week is 5% to 8% better at 8 hours.
- **I published a table with no suppression at all, and tables with statistics that rested on a handful of requests.** Section 19.
- **My first correction for nine tests was twice as lenient as the protocol.** I compared the share of resamples in which the challenger was not better with 0.05/9. The protocol's rule for one test is a 95% interval below zero, which is a share of 2.5%, not 5%. I found it while checking the code against the protocol's sentence, before any use, and a test now pins the boundary. In the rehearsal the difference decides one test: Litter & Debris passes under the lenient version and does not pass under the protocol's.
- **I judged "every tolerance holds" over all eight recipes at first,** so a miscalibrated reference curve would have blocked a well-calibrated challenger. It is judged per recipe now.
- **I treated a held-back cell as a failed tolerance.** A table cell withheld by the small-group rule read as "not within tolerance". Tolerances are judged on the numbers before anything is held back.
- **The City's server answers "502" to any client whose name contains the word "collector",** whatever it asks for, and its download address redirects to a signed address that the standard library breaks by adding the default port. Both were found on the first real collection and are handled in the collector.
- **The City replaces its Open Space layer every week.** I had recorded the layer's hash in the protocol as if the file were stable. It was last replaced on Sunday 20 December. The copy of 23 December is now kept, and the evaluation refuses any other.
- **My own guard caught my own code.** The first version of the step-by-step runner handed two private tables from one step to the next as CSV. The test that lets tables leave a script only through the two guarded functions failed, and they are handed on as parquet now.
- **A copy of the City's whole file, with every column, lay in this study's working folder for a day.** An early version of the comparison script downloaded it there on the morning of 23 December, before the collector existed. It was byte for byte the file the product's own store already holds, it was never in Git, and it is deleted. The script now reads the collector's reduced copies and downloads nothing.
- **The prototype's page contradicted itself for half an hour.** For an already-open request it took the percentages from the rescaled forecast and the middle of the remaining time from the unrescaled curve. One row of the example table I was writing said 49% closed within 3 days and "half are closed within about a day". Both now come from one forecast, and the study checks the middle that forecast names (section 21, RS47).
- **Python subtracted two Boston times as if no clock had changed between them.** Two moments in the same time zone are subtracted as wall-clock readings. A request filed two days before the clocks went back came out as open for exactly three days where three days and an hour had passed. A test written for that night caught it before the first build (section 21, RS50).
- **I expected the neighborhood to matter for a request that is already open.** As one more split it improves the answer by 0.17%. Alone it improves nothing.
- **I summarised my own table wrongly.** On 23 December I wrote, in the short version above and in a message to Yash, that the counting forecast for a request that is already open "is not beaten by any model fitted to the question". The table in section 21 showed the average of the queue trees and that forecast ahead by 1.36%, with an interval from 0.66 to 2.04, and the text beside the table said so. I had let the choice (keep the simpler method, because the gain is small) turn into a statement about the scores. Yash checked the table against the sentence and caught it. The short version and RS45 now state what was measured and what was chosen as two things.
- **I expected the workload of the team behind an open request to say something about when it closes.** Twenty-two numbers about the usual team and department, as of the moment of asking, gave trees that score no better than the trees without them.
- **I expected the 28.3% against 20.5% to be a flaw in how a curve is counted.** There is one, and it is the smaller part: the steps of a curve are a little too large in ordinary weeks. Most of the gap is six weeks in which a few services closed far fewer of their open requests than before (section 24). The rehearsal happened to sit on those weeks.
- **I expected a forecast from the recent pace of closing at each age to beat steps of a curve.** It is 1.5% worse, and a ratio taken where the request is, by service and age, is 0.9% worse. A service that closed little in the last eight weeks often closes a great deal in the next two.
- **I wrote three tables from which a count under 11 could be worked out by subtraction, and the check passed all three.** Each was fine on its own and gave something away beside a total that another table, or another row, publishes. I found it by reading the tables before pushing them, regrouped them, and took back the commit that held them. Section 19.
- **A sentence of mine said that every moment with little history behind it is also an unusual wait.** The table beside it said that a few are not. I corrected the sentence, and then saw that the table itself gave that small number away.
- **I expected a counting forecast to go wrong only where it has little history.** It also says twice what happens for waits that fewer than one request in twenty of the service reaches. Unusual waits and thin history go together, and the two tables of section 21 cannot say which of them is the cause.
- **Averages over all waits hid that the highest chances fail after the third day.** Section 24 reported that "about 4 in 10" and "about 5 in 10" hold, on nine waits together. They hold in the first three days, where such chances are common. From the fourth day on they came true about 28% of the time. I had tables by wait and tables by chance, and never one by both.
- **I took two issue types for bad luck and they were new ones.** Abandoned Vehicles was said 35% and happened 21%. I first wrote a rule that would withhold any issue type that had recently been off. It failed the condition I had set for it. Only then did I ask since when the type had been in the City's current system: a few weeks.
- **My contract gave a reason that nobody had measured.** Version 0.3 told a resident with an unusually long wait that past requests are "too different from one another". What was measured is that our estimates for such waits were about twice too high. The page now says that.
- **Writing test cases found two faults that scoring could not.** A request open 45 days, with almost none of its kind still open, got no explanation because the rule about 30 days came first. And "most are closed sooner" is not always true where requests are handed to another team.

## 19. The small-group rule: what was broken, what the audit found, what was done

**The rule.** This project writes nothing for a group of fewer than 11 requests (`SMALL_GROUP` in `common.py`). It is there so that an aggregate cannot point at one resident's request.

**What the review found.** The description pilot's `gains.csv` held five rows computed from groups of 3, 3, 6, 7 and 7 requests. Each carried the group's closing share and the model scores for it. An independent review that Yash arranged found it. I had not.

**Why.** The script wrote that table exactly as it was computed. Its other three tables went through the suppression function and this one did not. The suppression was something each table had to remember to do, so one table could forget. The same script also printed two tables to its log before masking them.

**What the audit found, beyond the review.** `suppression_audit.py scan` reads the published tables and reports each kind of breach by table and number of cells, never a value. Run on the tables as they stood (`suppression_audit/found_before_repair.csv`):

| Where | What | Cells |
|---|---|---|
| Pilot, `gains.csv` (withdrawn) | Rows computed from 1 to 10 requests | 5 |
| Pilot, `gains.csv` (withdrawn) | Pairs of rows, a service and its app requests, that give back a group of 8 by subtraction | 2 |
| Field audit, by service and by service and channel | A value that may rest on fewer than 11 requests inside a row of 11 or more cases: the median length and English share of the described requests of a cell, and shares over the requests found in Open311 | 53 |
| Field audit, by service and channel | A masked channel that the service's total and its other channel give back | 11 services |
| Field audit, description lengths and photo delays | A percentile with fewer than 11 requests on one side of it | 65 |
| Field audit, clock check | The largest gap, which is one request's own number | 2 |
| Missing requests | A masked value that the cells beside it give back: a count from its row's other columns, a count from a share, a rate from its complement | 3 |
| Horizons, still open | A count of 7 requests | 1 |

All but the first two lines are in tables I had published before the review, and the three in the missing-requests tables in a study I wrote the same day. None of them holds text. The values concerned are shares of requests with a description or a photo, word counts, delays in seconds and counts.

**What the rule is now.** It is stated once, in `common.py`, in three parts, each of which a table had broken:

1. A count from 1 to 10 is not written. Zero is: it describes nobody.
2. A value is not written if the requests it was computed from are fewer than 11. That is not always the count shown in its row. A percentile is written only with at least 11 requests on each side of it, and a maximum never.
3. A value that was held back must not follow from what is written beside it. Where one part of a split is masked and the total is published, a second part is held back too.

**How it is enforced.** `common.write` and `common.show` are the only two ways a table leaves a script, to a file or to the terminal. Both check every column that holds a number of requests and refuse a table with a small count in it. Forgetting to suppress is now an error and not a publication. A test fails if any script writes or prints a table another way, and another test runs the scan on the published tables.

**What was repaired, and how.** The field-audit tables came from the 14-day sample, which holds what residents wrote and is not to be analysed again. So they were repaired from the published tables themselves, from the cautious side: a value is kept only if the smallest number of requests it can rest on, given its row and the range of the sample's weights, is 11 or more. Some values that would have been allowed are blank as well. Seconds are now rounded. The missing-requests and horizons tables were produced again from the corrected code. The scan finds nothing in the tables as they stand.

**What could not be undone.**

- **History.** Earlier commits on this branch still hold the tables as they were. Rewriting the branch's history would remove them and would need a force-push, which is not done here. It is Yash's decision.
- **What reached the AI assistant used in this work.** The brief treats anything shown to such an assistant as leaving the machine (decision RS3). The pilot's gains table was printed in full in a working session with it, so the closing shares and scores of those groups of 3 to 7 requests were shown to it. So were unmasked counts under 11 from the first run of the missing-requests study and from one summary of the stopped watch. None of it was text, and none of it was used for anything. It cannot be taken back, and the record of that session on Yash's machine holds it.

### The rule was strengthened the same afternoon

**Yash's decision (23 December, 12:24 PM).** The rule above stopped at the denominator: a share of 0.015 over 66 requests was written although it is one request. Yash decided that the rule must also cover a numerator from 1 to 10, a complement from 1 to 10, derived rates, percentages and percentiles, and anything recoverable by subtraction, in JSON summaries, terminal output and logs as well as tables. In his words, both 1 of 66 and 65 of 66 are to be held back. He also asked that report fields be classified explicitly, so that a new count column cannot slip past a checker that goes by column names.

**The rule as it is now** (`report_fields.py` states it and applies it):

1. A count of requests from 1 to 10 is not written. Zero is.
2. A value computed from fewer than 11 requests is not written.
3. A share k of n is not written when k is from 1 to 10, and not when n − k is. 0 of n and n of n are written.
4. A percentile needs 11 requests on each side. A largest or smallest value is never written.
5. Nothing held back may be worked out from what is written beside it.

**Every field is classified.** `report_fields.py` has an entry for every column of every published table, every path of every JSON summary, and every field each experiment writes to the ledger: 91 tables and about 570 entries. An entry says what the field is: a name, a setting, a count of requests, a share with the count it is a share of, a value with the requests it was computed from, a percentile with its level. A share that is weighted has its plain numerator bounded from the range of the weights, and is written only if the whole range is safe. Where the group is not in the table, the entry carries the reason it is safe in words, and the scan lists all such reasons (`suppression_audit/certified_fields.csv`). `common.write` and `common.write_json` look a file up in the classification, apply the rule themselves and check the result. A file or a column that is not classified cannot be written, and fails the scan of what is published. A table can be printed only with a classification, or as a view of a table already written in the same run.

**The defect in the watch's summary.** `intake_watch.py` tested a share's complement with a condition that was always true, so 65 of 66 would have been written. It now uses the one function that states the rule, and a test with exactly that case pins it.

**What the second audit found** (`suppression_audit/found_under_the_stronger_rule.csv`): 492 cells in 16 published files, every one of them a share whose numerator or complement could be under 11.

| Where | Cells |
|---|---|
| Field audit: shares by service, and by service and channel | 265 |
| Missing requests: closing shares, readings and traits by service | 178 |
| Operations: graffiti by team and by week, place and team | 41 |
| Horizons, department state, one JSON summary | 8 |

**How it was repaired.** In place, from the numbers already published and nothing else: no source data was opened, so nothing a resident wrote was touched. Where a share is weighted and its numerator is not published, the repair works from the smallest and the largest numerator the share could come from and keeps the value only if every one of them is safe. Some values that would have been allowed are held back as well. Numbers that a summary or the ledger repeated from a repaired table were blanked with it. Section 9 lost its rows by service and says so where they stood.

**The prototype's withdrawn question** has its own switch (`PILOT_QUESTION_WITHDRAWN` in `pause.py`). Lifting the pause on resident content would not bring it back. That takes a separate decision.

**What could not be undone, again.** Earlier commits still hold the tables as they were, and Yash has decided that history is not rewritten. Messages in the project thread and the first-findings document quoted some of the by-service shares that are now held back.

### Totals that another table publishes

On 24 December the first tables of section 24 were read before they were pushed. Three of them let a count under 11 be worked out by subtraction, although each passed the check:

- A table crossed two groupings and had a cell under 11, held back as it should be. Its row total and its column total are in section 21's tables, so the cell was a total minus the other cells.
- A table listed the worded numbers of days and, as one more row, the total over all wordings. One wording was under 11.
- A table gave three periods for each issue type with one period's share held back. The share for the whole time is in section 21's table by issue type, and shares are written with every decimal, so the count behind the held-back share was the whole minus the other two periods.

None of the three left the computer they were made on. They were regrouped so that no cell is small in the first place: three bands by three, one wording for 1 to 3 days, and an issue type listed only if all three of its periods can be shown. The study now stops if a cell of the crossed table is ever under 11, the registry says that the wordings add up to their total, and the commit that held the first tables was taken back before anything was pushed.

**RS69. A table whose totals are published anywhere else is grouped so that none of its cells is small.** The check works on one table at a time. It can be told about totals inside a table and it cannot know about totals in another one. Rejected: relying on the check for this. What it cannot see has to be looked for by reading, in three places: a cell beside its margins, a part beside its whole, and a period beside the whole time.

## 20. The evaluation, automated, and its rehearsal

Section 13 says what will be tested on the requests of 28 December 2026 to 21 February 2027. This section is about how. Yash's decision of 23 December was that nothing in the prospective study may depend on his computer or on a person being present in March. The code is in `benchmarks/request_signals/prospective/`, and its own README says what each file does.

### How it runs

The daily copies of the City's file are kept by a private repository of Yash's, encrypted. Its workflow restores them on a fresh machine in the folder layout of `daily_collection/collect.py`, checks out this repository at one pinned commit, installs packages held to their published checksums, and runs seven steps:

| Step | What it does |
|---|---|
| tables | The final copy and the earliest copy of the City's file, each with the City's legacy files, through the product's own adapters with their clock checks on |
| prepare | Every request's inputs, which file each request could have used, the place labels, the counting curves, what the daily copies say about the file |
| frames | The rows each set of trees is fitted on |
| fit | One set of trees from its rows, with nothing else in memory |
| forecast | Every recipe's closing curve for every request of the window |
| begin | The run-once log: this run is on record as started |
| score | The nine tests, the thresholds, the tolerances, every table and the report |

Two things decided this shape. Fitting the trees needs about 6 GB for a few minutes and the machine has 8, so each fit is a process of its own. And everything before `begin` scores nothing, so a crash there can be repeated freely and can never use up the one run the protocol allows.

The steps that fit and score are given neither the encryption key nor a token. What they print stays on the machine. A completed run is stored with a hash of every result file, and a second run needs a written reason that is stored beside the first.

### The rehearsal

`rehearse.py` runs those same steps on six weeks of development requests (28 September to 8 November 2026), from the local folder of daily copies and the development snapshot's legacy files. The tables are in `reports/request_signals/prospective_rehearsal/`. Commit `fdd5cf8`, ledger line `prospective_rehearsal`.

**These are not results of the protocol.** They are on development requests, on which several choices of this research were made, and on six weeks where the protocol has eight.

| Test | Comparison | Requests | Difference | 95% interval | After correction for nine tests | |
|---|---|---|---|---|---|---|
| T1 | Place against Simple, primary | 20,727 | −0.36% | −0.64 to −0.15 | −0.73 to −0.10 | passes |
| T2 | Place, in the blend against Released blend | 15,852 | −0.36% | −0.45 to −0.27 | −0.48 to −0.23 | passes |
| T3 Dead Animal General | Place against Simple, primary | 989 | −4.82% | −6.74 to −3.05 | −7.39 to −2.67 | passes |
| T3 Overflowing Trash | Place against Simple, primary | 672 | −2.93% | −5.98 to −0.66 | −7.14 to −0.33 | passes |
| T3 Litter & Debris | Place against Simple, primary | 2,701 | −1.31% | −2.59 to −0.16 | −2.89 to +0.17 | does not pass |
| T4 | Simple, 8 hours against Reference | 20,727 | −12.61% | −17.22 to −9.30 | −18.99 to −8.45 | passes |
| T5 | Released blend against Simple, 8 hours | 20,727 | +6.06% | +4.47 to +7.29 | +4.24 to +7.45 | does not pass |
| T6 | Released blend against Simple, primary | 20,727 | +1.00% | +0.01 to +1.86 | −0.29 to +2.07 | does not pass |
| T7 | Operational blend against Released recipe, refitted | 20,727 | −1.21% | −1.49 to −0.92 | not tested | not valid |

A negative difference means the first named is better. 24,364 requests were in the window and 20,727 were supportable with all three answers known.

What the rehearsal showed about the code:

- **The step-by-step path gives the numbers of the earlier experiments.** Built from a reduced copy of the City's file and the legacy files, with place labels computed on the way, it scores the same 20,727 supportable and 15,852 answered requests as the development table does, and the five comparisons that use counting alone (T1, the three of T3 and T4) agree with the in-memory run to four decimals.
- **T7 came out as "not valid", as it should.** The local folder holds no copy from inside the rehearsal's window, so the condition on the channel could not be checked. Its difference is shown, labelled, and no conclusion is drawn.
- **It fits in the machine it will run on.** The whole run took 690 seconds here on two threads. The three fits took 180 to 210 seconds each. The most memory any step held was 5.8 GB (fit operational). The first version of the prepare step held 6.4 GB, because it replayed the two fine counting splits sixteen mornings at a time and kept the legacy rows in memory. It now holds 1.9 GB and gives the same curves.

What it showed about the protocol, which stays as written:

- **One tolerance already fails on development data, for every recipe.** For requests still open after one day, the service curve says 0.283 will close by day 3 and 0.205 did, 0.078 apart where the tolerance is 0.05. The still-open forecast is the same whatever the recipe, and "worth a shadow run" needs every tolerance to hold. So unless that cohort behaves differently in winter, the answer to "worth a shadow run" will be no, whatever T2 and T7 show. The protocol already says it expects that answer.
- **On these six weeks the released blend was not better than the simple curve** (T6, +1.00%). Over all development folds it was 1.7% better with an interval that included zero. Trees fitted five weeks earlier and held are being compared with a curve recounted every morning.
- **The first hours.** 86.7% of supportable requests are first shown by the daily file more than 8 hours after filing, and 64.3% are already closed or handed off by then. Closing within 8 elapsed hours and closing by the end of the day of filing are different answers for 4.2% of requests.

### Decisions

**RS32. Holm's correction widens the protocol's own interval.** The protocol's rule for one test is a 95% interval entirely below zero. For nine, the test ranked first by how often the challenger was not better in the resamples gets the interval that covers 99.4%, the next 99.375%, down to 95% for the last, and a test passes only if every test before it passed.

**RS33. A test that cannot be run stays among the nine.** If T7 is not valid or a service has too few requests, the others are still held to the bar for nine. Rejected: correcting only over the tests that ran, which would make every other test easier to pass exactly when something went wrong.

**RS34. "The challenger" in the research target is a recipe this research proposed.** Place, Place in the blend, the operational blend. The released blend passing T5 or T6 would not be a research target met.

**RS35. Tolerances are judged for the challenger in question,** on supportable and on answered requests, plus the still-open cohorts. They are judged on the numbers themselves, and only the yes or no is published where a cell is held back.

**RS36. The released trees are rebuilt from the earliest copy the study kept.** The release's own trees were fitted from the City's files of 22 December, which exist on one computer. A machine without them fits the released recipe as of 23 November from the copy of 23 December and the legacy files. Rejected: moving the release's tree file into the cloud, which would have put model weights somewhere new for a difference of one day of file changes.

**RS37. The refitted and the operational trees are fitted from the final file, viewed as of the start of the window.** That is what the protocol calls a frozen-recipe replay. Both go through the product's training functions in the order `fit_recipe` uses, so the two sides of T7 differ in the ten inputs and nothing else. Rejected: fitting them on 28 December in the cloud and storing them, which would add a second moment at which everything has to work unattended.

**RS38. A day the City did not publish is a day with checks that got through and no new file.** Requests that would have used that day's file get the inputs and the counting curve of the last file there was. After 96 hours without one they are counted as not answered. A day on which no check got through is listed and treated as published, because nobody looked.

**RS39. The Open Space layer has to be the copy of 23 December byte for byte.** The City replaces that file about once a week (the last time on Sunday 20 December). The copy is kept in a private release of the study repository, and the layer as published on the day of the evaluation is fetched as well, to count the requests whose label would differ.

**RS40. Every recipe file is checked against its Git fingerprint in the protocol commit before anything is computed.** 78 files: the product package, the counting replay and the modules the recipes are built from. "No recipe is changed after this commit" is then something the run verifies, not something it is told.

**RS41. Collection goes on after 2 March until the evaluation is complete.** The private workflow used to switch itself off on 3 March whatever had happened. It now continues while no completed evaluation is on record, with an alert on every check, and ends by itself after 30 April at the latest. The evaluation has a workflow of its own.

**RS42. When the City adds a column, the copy of the 22 kept columns is still made.** Yash's decision of 23 December. The added column is ignored completely, only the number of added columns is recorded, and the run reports the change after the copy is stored. A missing or renamed expected column still keeps nothing.

## 21. A request that is already open

The product answers at the moment of filing. A resident who comes back on day five asks something else: mine is still open, what now? `still_open.py` measures how well that can be answered. Development requests only, tables in `reports/request_signals/still_open/`.

**Who is asked about.** Every supportable request of the scored period that was still open 1, 2, 3, 5, 7, 10, 14, 21 or 30 days after filing: 72,426 such moments. The question is asked at the same clock time as the filing, that many days later, and the answer wanted is whether the City records it closed within the next 1, 3 and 7 days. The score is the product's primary score moved to this question. Intervals resample calendar weeks of filing, so the several ages of one request are always drawn together.

**RS43. One request is asked about at every age it reaches open.** A request open for 30 days appears nine times. That is the population a returning resident comes from, and it is why the weeks of filing are resampled and not the rows.

### The forecast for a new request is the wrong answer

| Still open after (days) | Requests | Closed within the next day | 3 days | 7 days | The comparator says, for 7 days | A new request is told, for 7 days |
|---|---|---|---|---|---|---|
| 1 | 13,205 | 18.3% | 29.2% | 36.9% | 38.9% | 57.9% |
| 2 | 10,550 | 8.4% | 16.6% | 24.4% | 27.0% | 53.0% |
| 3 | 9,488 | 5.2% | 11.7% | 18.6% | 20.6% | 51.3% |
| 5 | 8,420 | 3.1% | 7.5% | 13.0% | 14.3% | 50.4% |
| 7 | 7,739 | 2.2% | 5.4% | 9.9% | 11.8% | 50.3% |
| 10 | 7,114 | 1.4% | 3.7% | 7.6% | 8.2% | 50.5% |
| 14 | 6,288 | 1.1% | 2.9% | 5.5% | 5.8% | 50.5% |
| 21 | 5,237 | 0.6% | 1.6% | 3.5% | 3.7% | 49.6% |
| 30 | 4,385 | 0.3% | 0.9% | 2.4% | 2.7% | 48.7% |

A request that has been open for a day is no longer a typical request: the quick ones are gone. Showing it the forecast for a new request is wrong by a factor of 3.2 in squared error. This is the finding that matters for the product: whatever is shown to a returning resident must be conditioned on the request still being open.

### What answers the question best

| Forecast | Score | Against the comparator |
|---|---|---|
| The forecast for a new request, shown again | 0.2609 | +220.9% (+174.0 to +269.1) |
| The forecast made at filing, for the same calendar day | 0.3212 | +295.1% (+250.0 to +342.4) |
| Counting, per service, given still open | 0.0836 | +2.8% (+1.7 to +3.8) |
| Counting, per service and weekday of filing, given still open | 0.0820 | +0.9% (+0.1 to +1.8) |
| The same, rescaled to what the last eight weeks showed (the comparator) | 0.0813 | the comparator |
| Counting, one curve for every service, given still open (added later) | 0.0915 | +12.6% (+7.3 to +17.9) |
| Counting, per service and neighborhood, given still open (added later) | 0.0837 | +2.9% (+1.6 to +4.2) |
| The comparator's recipe with the neighborhood as one more split (added later) | 0.0812 | −0.17% (−0.29 to −0.07) |
| The comparator's recipe, rescaled separately by how unusual the wait is (added later) | 0.0812 | −0.13% (−1.23 to +1.10) |
| The released blend made at filing, given still open | 0.0832 | +2.3% (+0.6 to +4.2) |
| Trees: age, clock and the counting forecasts | 0.0813 | +0.0% (−1.5 to +1.5) |
| Trees: plus the system state at the moment of asking | 0.0807 | −0.7% (−2.1 to +0.6) |
| Trees: plus the place in the service's queue | 0.0806 | −0.8% (−2.1 to +0.5) |
| Trees: plus park or street, and app or phone | 0.0806 | −0.9% (−2.2 to +0.4) |
| Trees: the queue inputs plus the state of the usual team and department (added later) | 0.0810 | −0.3% (−1.5 to +0.9) |
| Trees that only correct the counting forecast | 0.0814 | +0.2% (−1.0 to +1.4) |
| The average of the queue trees and the comparator | 0.0802 | −1.36% (−2.04 to −0.66) |

Mean squared gap over the next 1, 3 and 7 days, all nine ages. A positive difference is worse than the comparator.

- **The counting forecast, given still open, is hard to beat.** (closed by then − closed by now) / (still open now), from the closing curve and the hand-off curve counted on the morning of asking. Splitting by the weekday of filing helps a little.
- **It says too much, and a single ratio fixes most of that.** Unrescaled, the weekday forecast averages 7.1%, 13.4% and 19.6% for the next 1, 3 and 7 days where 6.1%, 11.5% and 16.9% were closed. Multiplied by what happened over what was forecast in the eight weeks before, it averages 6.9%, 12.7% and 18.4%. It is still a little high at every age.
- **The released blend made at filing is worse** than the counting forecast of the morning of asking: its trees know nothing newer than the filing.
- **No single fitted model is clearly better than the comparator.** Trees fitted to this question with the queue inputs are −0.8% against it (−2.1 to +0.5), and with place and channel as well −0.9% (−2.2 to +0.4). Both intervals include zero. At 7 days 50% of what the queue trees learn comes from the counting forecasts they were handed, and 2% from the queue.
- **One combination is clearly better, by a little.** The plain average of the queue trees and the comparator scores 0.0802 against 0.0813: −1.36% (−2.04 to −0.66). The interval excludes zero. It is the best score in the table.
- **The state of the usual team and department adds nothing.** Twenty-two numbers about the team and the department that usually handle the service, as of the moment of asking, give trees that are −0.3% (−1.5 to +0.9) against the comparator, no better than the trees without them. 8% of what those trees learn at 7 days comes from the new numbers.
- **App and phone are alike.** The comparator scores 0.0786 on requests filed in the app and 0.0883 on the others, and the queue trees are −0.8% and −0.9% against it, neither clear of zero.
- **The neighborhood is worth almost nothing.** Splitting the service curve by neighborhood alone scores 0.0837, no better than the plain service curve at 0.0836. As one more split below the weekday of filing, rescaled like the comparator, it is −0.17% against the comparator (−0.29 to −0.07): clear of zero, and about a thirtieth of the research target.

**RS44. The comparator rule was amended after a trial, and says so.** A trial with 30 rounds showed the counting forecasts running high. The rescaled forecast was added then, with its place in rule 1, and so were the weekday forecast as a tree input and the correcting trees. They were chosen on the requests they are scored on. Nothing here is a result until it has been checked on requests that did not exist when it was chosen.

**RS45. The recommendation is the counting forecast, and that is a choice, not a score.** The measured ranking is above: the average of the queue trees and the comparator is first, 1.36% better than the comparator with an interval clear of zero. The choice for the prototype is the comparator alone, for four reasons. The gain is 1.4% where the research target is 5% over the strongest simple method. It was found on the requests it is scored on. Taking it means fitting trees every morning, serving them and watching them, for a question the released service does not answer at all today. And a counting forecast can be read off the curves the product already recounts every morning, for any number of further days, and explained in one sentence. Yash agreed with this choice on 23 December 2026. Rejected: calling the choice a finding. An earlier summary of this section said the counting forecast "is not beaten by any model fitted to the question". The table never said that, and section 18 records the mistake.

### Requests that have waited unusually long

A request that is still open when most requests of its service are closed is the one whose owner most wants a straight answer. `delayed.csv` groups every moment by how unusual the wait is: the share of the service's requests that are still open after this long, as the service's curve said on the morning of asking.

| Of its service, still open this long | Moments | Closed within 7 more days | The comparator said | Rescaled by band said | Queue trees against the comparator |
|---|---|---|---|---|---|
| More than half | 40,813 | 16.2% | 15.7% | 16.5% | +0.1% (−0.7 to +0.9) |
| A fifth to a half | 13,287 | 16.6% | 17.3% | 17.3% | +0.0% (−1.1 to +1.1) |
| One in twenty to a fifth | 10,846 | 27.0% | 33.2% | 32.3% | −4.1% (−7.1 to −1.2) |
| Fewer than one in twenty | 7,480 | 6.6% | 13.6% | 11.9% | +0.7% (−7.9 to +12.3) |

- **The comparator is right for the usual wait and says too much for the unusual one.** Where fewer than one request in twenty of the service is still open this long, 6.6% are closed within the next week and the comparator says 13.6%: about twice too much. In the band before it, it says 33.2% where 27.0% are closed.
- **Trees help in one band.** For waits that one in twenty to a fifth of the service reach, the queue trees are −4.1% against the comparator (−7.1 to −1.2). For the most unusual waits the interval runs from −7.9% to +12.3%: nothing can be said.
- **A ratio for each band does not repair it.** The comparator uses one ratio for each of the three questions. A forecast with a ratio for each band of the table, counted on the eight weeks before, moves the most unusual band from 13.6% to 11.9% where 6.6% are closed, and is −0.13% (−1.23 to +1.10) against the comparator over all moments.

**RS61. The bands were fixed before the tables were made.** One half, one fifth and one twentieth of the service still open, and 30, 100, 300 and 1,000 earlier requests in the next table, are round numbers written into the study before the run that made the tables (commit `81fcd7b`). Rejected: choosing cut points from the outcome, which would have made the comparator's error look as large or as small as wished.

**RS62. The forecast rescaled by band was added after the first table was read, and is not adopted.** It was written because the table showed the comparator running high for unusual waits (commit `1102639`). It was chosen on the requests it is scored on, it changes the overall score by −0.13% with an interval that includes zero, and it leaves the most unusual band still far from what happened.

### How much history an answer needs

The comparator answers from the requests of the same service that had, by the morning of asking, stayed open at least this long. `support.csv` groups every moment by how many such requests there were.

| Earlier requests of the service that had stayed open this long | Moments | Closed within 7 more days | The comparator said | The comparator against one curve for every service |
|---|---|---|---|---|
| Under 30 | 1,479 | 5.7% | 12.4% | −6.8% (−25.1 to +6.3) |
| 30 to 99 | 4,846 | 10.8% | 16.7% | −14.9% (−39.0 to +2.3) |
| 100 to 299 | 12,572 | 16.5% | 20.7% | −11.8% (−25.9 to +0.5) |
| 300 to 999 | 27,253 | 21.5% | 22.7% | −7.5% (−11.3 to −3.0) |
| 1,000 or more | 26,276 | 14.1% | 13.5% | −15.8% (−17.9 to −14.4) |

With fewer than 100 earlier requests behind it the comparator says 12% to 17% where 6% to 11% were closed, and it cannot be told apart from a single curve for every service: both intervals include zero. From 300 on it is within about a point of what happened and clearly better than the single curve. Over all moments one curve for every service is 12.6% worse than the comparator (7.3 to 17.9), so it is no fallback for the thin cases either.

**RS63. An answer for an open request needs at least 300 earlier requests of the service that had stayed open as long, until a better method is shown.** Below that the page should say that too few requests of this kind have waited this long to give a number, and give the share of the service still open as a fact. This is a reading of one table on development requests, made after seeing it. It is the rule to carry into the next check, not a result. Section 24 looked closer and replaced it (RS68): the wait being unusual is what matters, and the history rule became a floor of 100.

### The next two days, and how much longer

The example question behind this study was a request open for five days and the next two. Of 8,851 such moments, 5.4% were closed within two more days, and the weekday counting forecast (not rescaled) said 6.3%.

| Still open after (days) | Moments watched 30 more days | Closed within 7 more days | Within 30 more days | The rescaled forecast names a middle within 30 days | Of those, closed by that middle | By the middle of the unrescaled curve |
|---|---|---|---|---|---|---|
| 1 | 9,747 | 38% | 49% | 50% | 47% | 45% |
| 2 | 7,668 | 25% | 37% | 33% | 46% | 44% |
| 3 | 6,836 | 19% | 31% | 20% | 50% | 47% |
| 5 | 5,952 | 14% | 25% | 10% | 50% | 47% |
| 7 | 5,514 | 11% | 21% | 6% | 49% | 46% |
| 10 | 4,949 | 8% | 18% | 2% | 51% | 50% |

"How much longer" has an honest answer only sometimes. The middle of the remaining time is the number of further days after which half of such requests are closed. After the first days, fewer than half of the requests still open are closed even 30 days later, so for most of them the honest answer is "more likely than not, still open in a month", and no number of days.

Where a middle within 30 days is named, exactly half should be closed by it. Read off the unrescaled curve, 44% to 50% were: it names the middle a little early, which is the same running high seen above. Read off the rescaled forecast, 46% to 51% were.

**RS46. A remaining time is given only where the curve reaches one half, and otherwise the page says that it does not.** Rejected: a mean remaining time, which the longest cases dominate and which cannot be checked on requests that are still open.

**RS47. The middle is read off the rescaled forecast.** The ratios for 1, 3 and 7 days are joined by straight lines and the 7-day ratio is held beyond 7 days. The first version of the prototype took the middle from the unrescaled curve and the percentages from the rescaled one. Writing the example table for this section showed what that does: a row said 49% are closed within 3 days and, beside it, that half are closed within about a day. Now every figure on the page comes from one forecast, and the table above checks the middle it names.

### In the local prototype

The prototype of section 12 now gives two answers and keeps them apart. The first question on the page is which describes you: about to report something, or already reported something that is still open.

For a request that is already open the resident gives the issue type, the day and time of filing and, if they wish, a neighborhood from a list of 21. No address, case number or description is asked for, the route accepts nothing typed freely, and nothing is stored. The answer is the comparator of this section: the curves by issue type and weekday of filing as counted on the build morning, read at the request's age, times the ratios of the eight weeks before the build (0.7925, 0.8053 and 0.813 for 1, 3 and 7 days).

With the file built on 22 November 2026, 08:30, for requests filed on a Friday at noon:

| Issue type | Open for (days) | Closed within the next day | 3 days | 7 days | A new request is told, for 7 days | How much longer |
|---|---|---|---|---|---|---|
| Pothole | 1 | 3% | 28% | 45% | 60% | half are closed within about 11 more days |
| Pothole | 5 | 10% | 16% | 25% | 60% | more likely than not still open a month on (38% closed within 30 more days) |
| Street Light Outage | 5 | 3% | 6% | 11% | 28% | more likely than not still open a month on (27% closed within 30 more days) |
| Sidewalk Repair | 5 | 1% | 2% | 2% | 20% | more likely than not still open a month on (5% closed within 30 more days) |
| Litter & Debris | 2 | 35% | 49% | 53% | 92% | half are closed within about 4 more days |

What the page does with that:

- It shows the answer for a new request only as the figure that does not apply, with the reason: the requests the City closes quickly are already closed.
- It says what share of requests of the type are still open after the same wait.
- It gives a middle of the remaining time where the rescaled forecast reaches one half, and otherwise says "more likely than not, still open a month from now" with the share closed within 30 more days.
- A neighborhood changes the answer only where at least 50 requests of that type, weekday and neighborhood stand behind its curve: 377 such cells exist across 32 issue types. Where it does, the page shows the answer with and without it and says that naming the neighborhood made past estimates 0.17% more accurate. Where it does not, the page says so and gives the city-wide answer.
- Requests open for less than an hour are sent to the answer for a new request. Beyond 83 days no number is given. Between 30 and 83 days the answer carries a note that it is outside the range that was checked.

The file of numbers grew from 33 KB to 508 KB. An already-open answer takes 2.9 ms at the median in process and 1.7 ms over local HTTP (`reports/request_signals/prototype/measurements.json`).

**RS48. The two forecasts split by neighborhood were added after the first full run, and are no candidates for the comparator.** They exist because the prototype lets a resident name a neighborhood, and the page has to say what that is worth. Every row that was in the tables before they were added came out unchanged.

**RS49. The neighborhood is offered, used where it has support, and priced on the page.** Yash asked that a resident be able to name it. The evidence says it is worth 0.17%. Rejected: hiding the question, which would hide a real if tiny signal, and using thin cells, which would show differences that are mostly noise.

**RS50. Elapsed time is measured on the clock that never jumps.** The page takes Boston wall-clock time and the engine converts to UTC before subtracting. A test with a filing two days before the clocks went back caught the first version counting three days where three days and an hour had passed.

### What follows

1. A returning resident should get an answer for a request that is still open, and it should come from the counting forecast given still open. The local prototype does this now. The released service does not, and changing it is a product decision that waits for Yash.
2. It carries the same label the 30-day figure carries: checked on development requests only.
3. It belongs in the next prospective check. The protocol of section 13 already scores still-open cohorts from the service curve, and its rehearsal found the same thing this study did: that forecast runs high (section 20).
4. The comparator is not good enough for requests that have waited unusually long, and nothing tried here repairs it. That is the open problem of this section.

## 22. Labelling through a commercial API: two providers, prepared and never run

Yash has about $100 a month in API credits and has not said which provider they are with. He asked for a path that does not depend on the answer, for comparable cost estimates, and for label schemas for four services that can say what they do not know. `benchmarks/request_signals/api_labeling/` is that path. **No call has been made to anyone and nothing has been spent.** Everything below was run against stand-ins on this machine, with invented sentences and drawn pictures.

**What it cannot be used for.** The labeling guides say who labels a real request: a person, and not a model of any kind. That stands. This path exists to learn what a label would cost and how often a reply is unusable, on invented material. It cannot say anything about real requests, and no function in it wraps a real description or a real photograph.

### One interface, two providers

`providers.py` holds one record per provider: how to build a request and a batch, how to send one request, how to read the reply, a stand-in client, and how the real client would be made. The instructions, the label schemas, the two locks and the form of an outcome are the same for Anthropic and OpenAI. The shape of the request, the way a refusal or a cut-off reply is reported, and the prices are each provider's own.

**RS51. Neither provider is preferred.** Both were written from documentation read on 23 December 2026, and both get the same instructions and the same schema, to the character. Rejected: finishing one provider and leaving the other as a note, which would have made the first one the default by accident.

**RS52. A request built for one provider cannot reach the other.** Each stand-in refuses a request that carries the other's parameters, and the labelling loop refuses a client that answers for another provider than the one the requests are built for. The two APIs fail differently on a wrong shape, and the cheapest place to find that out is before a call.

**RS53. The stand-ins are stricter than the APIs, on purpose.** Sampling parameters are never sent to either. OpenAI requests must say `store: false` and must set a ceiling on the reply, which are rules of this project and not of the API. Only the schema keywords these labels use are accepted, so that a change to a schema gets looked at.

**What was not read.** The reference page of OpenAI's "create a response" method is very long and was not read to its end. A few points `openai_build.py` relies on were read as a summary and not word for word: that the system text travels in `instructions`, that `store` defaults to true, and the exact rules of strict mode. They are marked in that file, and the first approved run should treat each as something to check.

### Labels that can say what they do not know

`schema.py` turns four of the labeling guides into schemas: Illegal Parking, Litter & Debris, Sidewalk Repair and Illegal Graffiti. Each has 7 or 8 fields. Three things were added to every one.

- **Unknown.** Every field of a service ends with "cannot tell", "none stated" or "no".
- **Abstention.** A first field, `label_given`, says whether a label was made at all. Three reasons not to label come from the guides: the report belongs to another service, there is too little in it, or something in it identifies a person. Every field of the service then holds its unknown value.
- **Uncertainty.** A last field, `certainty`, separates a label that is plain from what was given from a reading another person might not share. It is the labeler's judgment of the label, and not a probability.

`rests_on` says whether a label came from the text, a picture or both, so one schema serves a sentence, a picture and the two together.

**RS54. A reply that declines and fills a field in anyway is thrown away.** It contradicts itself, and nothing can tell which half to believe. The same holds for a label that was given with certainty "not applicable". Both are recorded as invalid and never repaired.

**RS55. "Belongs to another service" moved out of the litter guide's first field.** The guide lists it among the kinds of litter. In the schema it is a value of `label_given`, where it applies to every service, as rule 6 of the guides says it should.

Through the stand-ins: 240 invented reports of the four services went to both, 240 requests passed the checks, 48 replies were made unusable in every way the documentation describes and none of them became a label, and 24 of the 192 labels that were used are labels that decline.

### What it would cost

Dollars for 1,000 sentences of 300 characters as single requests, expected case with the range in brackets. Both providers under the same assumptions: 3 characters per token (2.2 to 4) and 150 tokens of thinking before the label (0 to 600).

| Anthropic | Dollars | OpenAI | Dollars |
|---|---|---|---|
| claude-opus-5-6 | 4.88 (1.72 to 14.11) | gpt-6.3-astra | 9.76 (9.90 to 28.23) |
| claude-sonnet-5-6 | 2.44 (0.86 to 7.06) | gpt-6.2-sol | 2.44 (2.48 to 7.06) |
| | | gpt-6.1-terra | 1.22 (1.24 to 3.53) |
| claude-haiku-5-5 | 0.13 (0.05 to 0.36) | gpt-6-luna | 0.13 (0.12 to 0.36) |

- **The thinking is most of the bill** at both: it is billed as output, and output costs five times the input.
- **At OpenAI the low case is not the cheapest one.** OpenAI caches a prefix only from 1,024 tokens. With few tokens per character the instructions stay under that and are paid in full on every request. Anthropic's minimum is 512 tokens, which the instructions pass in every case (723 to 1,547 tokens).
- **A batch costs half at both.** 100,000 sentences in batches are about $244 on Anthropic's largest model and $488 on OpenAI's, and $6.38 on either of the smallest. That number fits one batch at Anthropic and needs 2 files at OpenAI.
- **Ten dollars**, in the high case, buy 708 sentences on claude-opus-5-6, 354 on gpt-6.3-astra, 1,417 on either middle model and about 27,700 on either of the smallest. A first run of 50 invented sentences on each of the seven models is about $1.05, and $3.04 in the high case.
- **A photograph** at a phone's full size is about 4,740 tokens of input at Anthropic and 2,993 at OpenAI. Cut down to 784 by 588 pixels it is 588 and 570.

**RS56. The OpenAI photo figures are marked as resting on an assumption.** OpenAI's images guide gives its counting rule for an earlier flagship and for the 5.6 family, and lists none of the four models priced here. The table carries a column that says so. The rule itself reproduces the guide's three worked examples exactly.

**RS57. Small prices are not rounded before they are multiplied.** The first version computed what $10 buys from a price per 1,000 already rounded to four decimals. On the smallest models a batch then bought visibly less than twice what single requests bought. A test that expected exactly twice caught it.

Every number in this section is an estimate. Which model to use, and whether to spend anything, is Yash's decision, and `guard.SPENDING_APPROVED` is false until he makes it.

## 23. The time of year, on earlier winters

The new system holds one year of requests, so it cannot say what a winter does. The legacy system holds five. `seasons.py` asks two things of them: does the time of year change how fast the City closes a request, and does a counting forecast that knows the season beat one that does not?

**What prompted it.** The City says graffiti removal is paused from mid-November to 1 April (boston.gov, graffiti removal page, read 23 December 2026). The product's reserved period, 23 November to 22 December 2026, lies inside that pause, and Illegal Graffiti is the service whose forecasts missed the accuracy check there. Nothing here touches the reserved period: every request in this study was opened before it and belongs to the legacy system.

**Who is scored.** Legacy requests under today's service names, by the product's own mapping, and only as far as the product itself trusts them: the service had not yet started in the new system, and the type's closures were still recorded normally. Of 3,494,678 legacy requests, 1,176,886 have no service of today and 1,365,626 lie outside the trusted period or before 2021. Scored are the 659,829 opened from July 2022 on whose answers at 1, 3 and 7 days are on record. Both forecasts are counted as of the morning before each request, so nothing later than a request can reach its forecast.

**RS58. One window for every service, and it is the City's.** Opened from 15 November to 31 March. It was fixed before the run and no other window was tried. Rejected: finding each service's own season in the data, which would have found one for every service and meant nothing.

**RS59. One declared test.** Illegal Graffiti, requests opened inside the window, the counting forecast split by the window against the plain one, with a 95% interval from resampling weeks. Every other service with at least 1,000 scored requests inside the window is reported with an interval widened for their number, as exploratory.

### The pause is real, and a forecast that knows it is better

Share of graffiti requests closed within 7 days, by the month they were opened (trusted legacy requests since 2021, `by_month.csv`):

| Jan | Feb | Mar | Apr | May | Jun | Jul | Aug | Sep | Oct | Nov | Dec |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 13% | 19% | 23% | 33% | 40% | 34% | 37% | 25% | 43% | 41% | 28% | 13% |

| Illegal Graffiti | Requests | Closed within 7 days | The plain forecast said | The forecast that knows the window said | Score against the plain one |
|---|---|---|---|---|---|
| Opened inside the window (the declared test) | 3,928 | 22% | 27% | 18% | −4.6% (−8.4 to −1.1) |
| Opened outside the window | 10,818 | 44% | 35% | 37% | −1.5% (−2.4 to −0.7) |

The declared test passes: the interval lies below zero. The point estimate, −4.6%, is just short of the 5% research target. The split also helps outside the window, because the summer curve is no longer diluted by winters.

**Where the gain sits: the first weeks of the pause.**

| Into the window | Requests | Closed within 7 days | Plain forecast | Forecast that knows the window | Score against the plain one |
|---|---|---|---|---|---|
| Weeks 1 and 2 | 523 | 24% | 36% | 18% | −8.5% (−23.8 to +6.1) |
| Weeks 3 and 4 | 398 | 13% | 32% | 18% | −22.1% (−34.0 to −12.2) |
| Weeks 5 to 8 | 591 | 15% | 27% | 17% | −13.8% (−21.2 to −7.8) |
| Week 9 and later | 2,416 | 24% | 24% | 19% | −0.1% (−2.9 to +2.7) |

The plain forecast learns the pause again every year, from the first weeks of it, and is wrong while it learns. From week 9 on it has caught up and the scores are level: by then the forecast that knows the window says too little, as removal picks up towards spring. The reserved period, 23 November to 22 December, is weeks 2 to 6 of a pause.

**Winter by winter.**

| | Requests | Closed within 7 days | Plain forecast | Forecast that knows the window | Score against the plain one |
|---|---|---|---|---|---|
| Winter 2022 to 2023 | 1,288 | 24% | 24% | 17% | −0.4% (−2.5 to +2.2) |
| Winter 2023 to 2024 | 1,010 | 27% | 27% | 20% | −0.4% (−5.5 to +4.7) |
| Winter 2024 to 2025 | 851 | 15% | 27% | 18% | −8.6% (−15.6 to −2.0) |
| Winter 2025 to 2026 | 779 | 18% | 33% | 18% | −15.9% (−30.3 to −2.5) |

The gain comes from the last two winters. Between the winters the share closed within 7 days rose from 32% in 2022 to 59% in 2026, while inside the winters it went from 24% to 18%. The wider the gap between the seasons, the more a forecast that ignores it gets wrong.

### No other season is worth anything

- 26 other services have at least 1,000 scored requests inside the window. After correction 1 of them passes: Insufficient Heat (−0.8%). Heat complaints are a winter matter by their nature, and the gain is small.
- For 5 services the split is worse, with a plain 95% interval above zero that is not corrected for their number: Utility Contractor Complaints (+2.6%), Rat Activity (+1.9%), Street Light Outage (+1.0%), Park Groundskeeping (+0.6%), Code Enforcement Collection (+0.5%). A split halves the history behind each curve, and where the season changes nothing that is all it does.
- Over every service together, inside the window: +0.38% (−0.12 to +1.01). At any time: +0.14%.

So the time of year is not a general input for the counting forecast. The recent closing pace already follows the slow drift of a season. What it cannot follow is a pause that starts on a date.

**RS60. A season split is worth having only where the City has said that it stops work on a date.** Graffiti removal is the one such case found. The recommendation is for the next check on new requests, not for this one: give Illegal Graffiti a counting curve split by the City's stated pause, with the legacy winters as its history, since the new system has no winter of its own yet. The protocol of section 13 is frozen and is not changed. Its window, 28 December to 21 February, lies wholly inside a pause.

**What this does not show.** That the released model would gain. Its trees are given the month and the day of the year and were fitted with legacy requests beside the new ones, so they may already know the pause. The counting forecast is half of the released blend and the whole of the simple comparator, and it knows nothing of the calendar beyond the weekday and the hour. And it does not show why graffiti missed the accuracy check in the reserved period: it offers one explanation that fits, from requests that are not the reserved ones.

## 24. What a resident whose request is open can be told

Section 21 left three things open: why the counting forecast says too much, whether that can be repaired, and what a page built on it would actually put in front of a resident. `open_answer.py` takes them in turn on the moments of section 21 (72,426, development requests only). Its comparator is recomputed and has to come out at the published 0.081289 or nothing is written. Tables in `reports/request_signals/open_answer/`. Everything here was written after section 21 had been read and is scored on the same requests: it is exploratory, and nothing in it is a validated result.

### Why the counting forecast says too much

The rehearsal of section 20 found that of requests still open after a day, 20.5% were closed by day 3 where the protocol's shared forecast said 28.3%. Yash asked why, and whether the rescaled method of section 21 repairs it.

**Each point of the curve is within tolerance, and its steps are too large.** The service curve as counted at filing, for the 20,727 supportable requests of the rehearsal's six weeks:

| Closed after day | And by day | Requests watched that long | Closed in the step | The curve's step | What happened over the step |
|---|---|---|---|---|---|
| 0 | 1 | 20,727 | 70.6% | 71.0% | 0.99 |
| 1 | 3 | 20,727 | 5.5% | 6.6% | 0.85 |
| 3 | 7 | 20,727 | 2.5% | 3.4% | 0.74 |
| 7 | 14 | 20,727 | 1.6% | 2.2% | 0.72 |
| 14 | 30 | 10,934 | 1.6% | 1.6% | 0.96 |

A new request is told 71% for one day, 78% for three and 81% for seven where 71%, 76% and 79% happened: inside the tolerance of 5 points every time. A request still open after a day is told a step of the curve divided by what is left open, and between day 1 and day 14 only 72% to 85% of each step happened. The same curve is right for one question and well off for the other.

**The protocol's five cohorts, under every forecast of this study** (the rehearsal's window):

| Still open after (days) | Closed by day | Requests | Closed | The protocol's shared forecast | Service and weekday curve | Comparator of section 21 | Ratio by service and age | Ratio by forecast level | Recent pace |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 3 | 5,597 | 20.5% | 28.3% | 27.8% | 25.8% | 26.1% | 25.0% | 25.3% |
| 3 | 7 | 4,377 | 12.1% | 16.6% | 16.6% | 15.2% | 15.3% | 15.3% | 15.2% |
| 5 | 7 | 4,016 | 4.5% | 6.0% | 6.0% | 5.5% | 5.9% | 5.9% | 5.8% |
| 7 | 14 | 3,828 | 8.6% | 12.5% | 12.8% | 11.7% | 11.9% | 12.0% | 12.2% |
| 14 | 30 | 2,004 | 8.6% | 10.9% | 11.1% | 10.3% | 12.0% | 10.4% | 10.8% |

The rescaled comparator closes about 33% of the gap on the first cohort (28.3% to 25.8%, where 20.5% happened). It does not repair it, and neither does anything else in the table.

**Most of the gap is six slow weeks.** The comparator takes its ratio from the eight weeks before each two-week fold. Beside it, the ratio that then held in the fold, for the 7-day question:

| Fold begins | Moments | Counting forecast before any ratio | Closed within 7 more days | Ratio from the eight weeks before | Ratio that held |
|---|---|---|---|---|---|
| 3 August | 5,613 | 27.8% | 25.3% | 0.92 | 0.91 |
| 17 August | 8,668 | 20.7% | 20.4% | 0.97 | 0.98 |
| 31 August | 9,828 | 19.8% | 17.2% | 0.97 | 0.87 |
| 14 September | 9,214 | 17.3% | 18.0% | 0.95 | 1.04 |
| 28 September | 9,637 | 19.7% | 15.6% | 0.96 | 0.79 |
| 12 October | 10,252 | 17.9% | 14.3% | 0.95 | 0.79 |
| 26 October | 13,023 | 18.4% | 13.1% | 0.90 | 0.71 |
| 9 November | 6,191 | 18.8% | 16.9% | 0.87 | 0.90 |

Until mid-September what happened was 0.87 to 1.04 of the counting forecast. From 28 September to 8 November it was 0.71 to 0.79. Those are exactly the six weeks the rehearsal was run on. A ratio counted on the eight weeks before follows such a stretch with a delay, and has caught up by the fold of 9 November.

**It is not one service, and service by service the swings are larger and they reverse.** What happened over the counting forecast for 7 days, with the share of open requests closed within the week:

| Issue type | 3 August to 27 September | 28 September to 8 November | 9 to 22 November |
|---|---|---|---|
| Every service | 0.95 (20% closed) | 0.76 (14% closed) | 0.90 (17% closed) |
| Missed Waste Pick-up | 0.95 (68% closed) | 0.36 (10% closed) | 1.43 (44% closed) |
| Litter & Debris | 0.86 (38% closed) | 0.59 (16% closed) | 1.79 (36% closed) |
| Illegal Parking | none | 0.31 (13% closed) | 0.55 (13% closed) |
| Street Light Outage | 1.64 (23% closed) | 0.89 (13% closed) | 0.78 (10% closed) |
| Sidewalk Repair | 0.58 (2% closed) | 1.07 (3% closed) | 0.75 (2% closed) |
| Pruning Request | 0.83 (12% closed) | 0.72 (9% closed) | 1.49 (18% closed) |
| Illegal Graffiti | 0.79 (14% closed) | 1.10 (15% closed) | 1.90 (26% closed) |
| Pothole | 0.95 (33% closed) | 0.92 (29% closed) | 0.86 (28% closed) |

Of Missed Waste Pick-up requests that were still open, 68% were closed within a week before the stretch and 10% in it. Litter & Debris went from 38% to 16% and back to 36%. Illegal Parking has no moments in this study before 28 September: its requests are among the scored ones only from then on. For its open requests the curve said about three times what happened.

Three things follow. The closing of requests that are already open comes in episodes: a service lets open requests wait and later clears them. No forecast that looks back can know the next episode, and the last one is a poor guide because the swings reverse. And the protocol's tolerance for still-open cohorts, 0.05 on each cohort of 500 or more, will fail in any window that holds such a stretch, whichever recipe is used. The rehearsal sat on one.

**RS64. The protocol stays exactly as it is, and this explanation is kept apart from it.** Yash's decision of 23 December 2026. Nothing of the frozen evaluation was changed, run or read for this section, and no request of the reserved period or of the protocol's window is in it. What happened in those services in those six weeks is not in the data, and this work does not ask the City.

### Three repairs, and none is better

| Forecast | Next 1, 3 and 7 days | Against the comparator | Next 14 days | Next 30 days | Says for the most unusual waits, where 6.6% closed in a week |
|---|---|---|---|---|---|
| Counting by service and weekday, no ratio | 0.0820 | not compared | 0.1409 | 0.1614 | 14.3% |
| The comparator: one ratio for every request | 0.0813 | the comparator | 0.1390 | 0.1605 | 13.6% |
| The ratio by service and age, pooled upward | 0.0820 | +0.88% (+0.38 to +1.51) | 0.1405 | 0.1620 | 13.7% |
| The ratio by how high the forecast is (added after a trial) | 0.0813 | +0.07% (−0.38 to +0.51) | 0.1393 | 0.1610 | 13.8% |
| The recent pace of closing at each age | 0.0825 | +1.48% (+0.88 to +2.18) | 0.1395 | 0.1592 | 12.6% |

Mean squared gap, lower is better. A positive difference is worse than the comparator. The 14-day and 30-day columns are on the moments watched that long.

- **The ratio where the request is.** The comparator multiplies by one ratio for every request. Here the ratio is taken for the request's service and age, pulled toward the ratio of its usual department at that age, toward the ratio of all services at that age, and toward the comparator's one ratio, each level counting as 20 expected closings of the level above. It is +0.88% against the comparator (+0.38 to +1.51): clearly worse. The table of services above says why. A service that closed little in the last eight weeks often closes a great deal in the next two.
- **The ratio by how high the forecast is.** The usual repair of a forecast that says too much when it says a lot. +0.07% (−0.38 to +0.51): no different from the comparator.
- **The recent pace.** No step of a curve at all: for the request's service, the closings of the last eight weeks at each age over the request-days spent at that age, pulled toward the comparator where there is little to count. +1.48% (+0.88 to +2.18): clearly worse for a week ahead. For a month ahead it is −0.75% (−1.83 to +0.41), which is not a difference.
- **None moves the most unusual waits.** Where fewer than one request in twenty of the service is still open, 6.6% closed within a week and the four forecasts say 12.6% to 14.3%. That holds at every amount of history: with 300 or more earlier requests behind the answer the comparator still says 12.5% where 6.1% closed (`delay_by_history.csv`).

**RS65. Every setting of a forecast was fixed in the file before a table was written, and one repair was added after a trial.** The eight weeks, the weight of each level, the limits of a ratio and the bands of further days are in `open_answer.py` as first committed (`c3af8bd`), and none was tuned. After that first recorded run three tables were regrouped, a fifth set of rules was added, and the worded tables were cut to the proposed rules (`e934675` and the commit after it): the forecasts and their scores came out unchanged, and section 19 says why the tables had to change. The ratio by forecast level was added after a private trial run showed the comparator saying too much mostly where it says a lot. It was therefore chosen on the requests it is scored on, and it gained nothing.

**RS66. The comparator stays, and the unusual waits are handled by not answering.** With section 21's ratio by band of delay that makes four attempts at a repair. Rejected: a fifth. The explanation above says the error is not a steady bias that a better average would remove.

### What the page would show

Three lines are possible for a request that is still open. **A number of days**, when the forecast reaches one half within 30 more days: the middle of the remaining time, rounded as a person would say it. **No number of days**, when it does not: "most requests like this are still open a month from now". **No estimate**, when a rule says the forecast is not to be trusted. With the comparator, on the 72,426 moments:

| Rules | A number of days | Of those, closed within 7 days against what was said | No number of days | Closed within 7 days against what was said | Of those, closed within 30 days | No estimate |
|---|---|---|---|---|---|---|
| No rule: every moment gets an estimate | 19.2% | 44.7% against 48.3% | 80.8% | 10.3% against 11.3% | 20.5% | 0.0% |
| Both rules of contract 0.1 | 10.6% | 41.7% against 40.4% | 54.9% | 11.5% against 11.2% | 22.6% | 34.5% |
| The history rule alone (300 earlier requests) | 14.0% | 44.2% against 46.4% | 59.9% | 11.7% against 11.6% | 22.6% | 26.1% |
| The delay rule with a floor of 100 earlier requests (proposed) | 12.6% | 40.8% against 39.6% | 61.2% | 11.3% against 11.3% | 22.8% | 26.1% |

- **The delay rule does the work.** With it the 7-day chance is within about a point of what happened on both lines, and "most are still open a month from now" is true for 77% of the requests it is said to. Without any rule the moments given a number of days are told 48.3% where 44.7% closed.
- **The history rule adds refusals and no accuracy.** Unusual waits and thin history are mostly the same moments: of the 6,325 moments with fewer than 100 earlier requests behind them, 589 lie outside the waits that the delay rule already refuses (`delay_by_history.csv`). The history rule of 300 with the delay rule leaves 34% of moments without an estimate, and the delay rule with a floor of 100 earlier requests 26%.

**A number of days is right as a middle and wrong as a description.** The rounded number as the page would word it, under the proposed rules, against what happened. All four measures are on the same moments: those watched for three times the stated time, so that every one of them can be known. A request still open at the end of that time counts as not closed, never as left out.

| Stated | Moments | Closed within half the stated time | Within the stated time | Within twice | Within three times |
|---|---|---|---|---|---|
| About 1 to 3 more days | 297 | 28% | 44% | 59% | 63% |
| About 4 to 7 more days | 1,293 | 38% | 52% | 61% | 66% |
| About 8 to 10 more days | 1,296 | 41% | 51% | 61% | 63% |
| About 2 more weeks | 1,275 | 42% | 53% | 60% | 65% |
| About 3 more weeks | 1,026 | 36% | 47% | 58% | 62% |
| About a month more | 235 | 37% | 48% | 52% | 56% |
| **Every number shown** | 5,422 | 39% | 51% | 60% | 64% |

- **As a middle it holds.** 51% are closed by the stated time, where a middle should have 50%.
- **As "about N more days" it does not.** 39% are already closed in half the stated time, and 36% are still open after three times the stated time. Only 21% close between half and twice the stated time. Requests that are still open are two groups, one that is closed soon and one that stays, and the middle lies between them where few requests are.
- **The number moves, and only one way.** With no rule applied, of requests given a number at one of the nine ages, 31% are given none at the next age they reach open. Of the rest, the stated end has moved later by more than two days and more than half the stated time for 49%, by 4 days at the median, and earlier for none.

**A chance in words holds.** The comparator's chance worded as "about N in 10 are closed within a week" and "within a month", under the delay rule with the floor:

| Worded as | Moments, for a week | Closed within the week | Moments, for a month | Closed within the month |
|---|---|---|---|---|
| Very few (under 1 in 20) | 14,176 | 2.2% | 4,276 | 2.9% |
| About 1 in 10 | 16,599 | 10.9% | 7,481 | 6.4% |
| About 2 in 10 | 9,560 | 18.2% | 6,539 | 20.7% |
| About 3 in 10 | 7,164 | 31.0% | 6,859 | 33.1% |
| About 4 in 10 | 2,998 | 39.0% | 5,945 | 40.6% |
| About 5 in 10 | 2,425 | 47.2% | 3,752 | 47.2% |
| About 6 in 10 | 552 | 60.5% | 2,936 | 60.9% |
| About 7 in 10 | 37 | 40.5% | 1,783 | 70.4% |
| About 8 in 10 | none |  | 242 | 77.7% |
| About 9 in 10 | none |  | none |  |

Where at least 500 moments stand behind a wording, what happened is within 3.2 points of the chance behind the words.

**"N in 10 are closed by now" holds.** For every supportable scored request and each of the nine waits, the share of its service that the curve states as closed by then, against whether it was: over all waits the stated share is between 2.7 points under and 1.8 points over what happened in every band. Ten days after filing, where the curve says at least 19 in 20 are closed, 95.9% were.

**RS67. Recommended for the main line of an open request: how unusual the wait is, and two chances in words. Not a number of days.** Yash's brief of 23 December gives "About 4 more days" as the kind of line he wants. The evidence is that such a line is honest as a middle and misleading as it will be read: about four requests in five are closed in under half the stated time or are still open after twice as long. What holds within a few points is "about N in 10 requests like yours are closed within a week, and about M in 10 within a month", and "this is taking longer than most: about N in 10 of this kind are closed by now". This is a recommendation and the choice is Yash's. If a number of days is shown, it has to be worded as the middle it is ("half of the requests like yours were closed within N more days, and many took much longer"), and never stand alone.

**RS68. The delay rule stays and the history rule becomes a floor.** No estimate where at most one request in five of the issue type is still open after this long. The rule of 300 earlier requests (RS63) is withdrawn in favour of a floor of 100: below 100 this study has only 589 moments of usual waits, where the comparator said 14.0% and 11.9% closed, too few to say more. With these two rules 74% of moments get an estimate (13% could be given a number of days, and 61% only that most are still open a month on) and 26% get none. Rejected: keeping the rule of 300, which refuses 8% more of the moments for no gain in what is shown. Like RS63 this is a reading of tables on development requests, made after seeing them.

### What follows

1. The contract for the product (`open_request_contract.md`) goes to version 0.2 with these rules, these wordings and the measures behind them.
2. Whatever is shown to open requests has to be watched by issue type, week by week, as what happened over what was said. A stretch like the six weeks above shows as a ratio near 0.7 within two to three weeks, and the page should say less while it lasts.
3. Still experimental. The next check on requests that did not exist when this was written has to score the lines as worded: the chance in words, the share closed by now, and the share of requests given no estimate.

## 25. The sentences for an open request, scored exactly as shown

Yash decided the shape of the answer on 24 December 2026: one primary answer, one weekly estimate in words where the evidence supports one, one next action. Section 24 had scored the quantities behind such an answer. `open_wording.py` scores the sentences themselves. They are produced by `open_screens.py`, which is the contract as code, so what was scored is what is shown.

**The question.** Does a resident who reads a sentence and takes it at its word get the truth, at any wait from an hour to a month, and for the issue type they asked about?

**Population.** 262,004 moments: requests of supportable issue types still open at one of twenty waits, asked about between 3 August and 22 November 2026. The nine waits of section 21, six between them (4, 6, 8, 12, 17 and 25 days) and five under a day (1, 3, 6, 12 and 18 hours). Illegal Graffiti is left out, because it gets no estimate. Folds, curves and the recent ratio are those of section 21, and the script stops unless it finds the same 72,426 moments and the same ratios.

**When a sentence holds.** What happened, put into words by the same rule, must give the same sentence. It is judged from 500 moments on. Intervals resample whole weeks of filing, so several moments of one request move together.

The criteria of each round were committed before the round was run (`bd229bf`, `9208528`). The second round answers what the first had shown, so it is exploratory by construction.

### First round: the contract as it stood

| | Sentences judged | Do not hold |
|---|---|---|
| The nine waits checked before | 7 | 0 |
| The six waits between them | 5 | 1 |
| Under a day, with the ratio in use | 7 | 1 |
| Under a day, with a ratio of its own | 7 | 0 |

"About 4 in 10" failed at the waits in between: 30% happened (25% to 35%), on 627 moments. The reason is the wait and not the choice of days. In the first three days such chances come true as said. After that they do not, in either set of waits (`first_test.csv`, `limit_by_half.csv`).

Under a day the recent ratio is close to 1 (0.97 to 1.02), and for a day or more it is 0.87 to 0.97. Requests filed this morning do not share the slowdown of the old ones, so they need a ratio of their own. The code of the first round asked for more than its written rule: it also tested "nearly all", which is not a sentence of the contract, and that one fails. `under_a_day.csv` gives both readings.

### Second round: three corrections, one rule that failed

**A highest wording by age.** 9 in 10 under a day, 6 in 10 for 1 to 3 days, 3 in 10 after that. The last limit was looked at in each half of the sixteen weeks. A chance of 35% or more came true 29% of the time in the first eight weeks and 27% in the last eight.

**Withholding an issue type that was recently off: tried and not kept.** The rule was to withhold the estimate where the last eight weeks missed by more than ten points, and to keep that rule only if the withheld estimates were at least twice as far off as the others. They were not (8.7 against 5.2 points under a day, 4.8 against 3.7 for a day or more). A miss in the last eight weeks says little about the next two.

**Six weeks on record.** The two issue types that were far off, Abandoned Vehicles and Missing / Knocked Down Sign, had arrived in the City's current system in October. The City moves issue types over one after another. In the first weeks nobody has seen how their long waits end, and a request open 30 days asks about day 37. For requests open a day or more, estimates in an issue type's first six weeks were 10.0 points off on average, against 3.3 for the others. Under a day it was 7.8 against 5.0 (`short_history.csv`). This rule was found by looking at the same requests it is measured on. Its length was not tuned.

**The line about a month is gone.** In every group of waits at least one of its sentences failed (`months.csv`).

### The contract as it comes out

All nineteen sentences with 500 or more moments hold. The table is in section 6 of the contract and in `sentences.csv`.

- **Coverage.** 87% of the moments under a day get an estimate and 67% of those from a day on. For the rest the page says how the wait compares, and why there is no estimate. 27% of the moments from a day on are unusually long waits.
- **The primary answer** is right 73% to 98% of the time, depending on the answer and the wait, against requests of the same issue type filed in the same two weeks. It is right or within five points 89% to 100% of the time (`primary_answers.csv`).
- **What the words cost.** Read as a number, the sentence is 0.4% to 0.6% worse than the exact chance. One number for every request would be 13% to 57% worse (`cost_of_words.csv`).
- **By issue type** the average distance between said and happened is 5 points under a day and 3 points from a day on. The furthest off among those with 500 or more moments is Street Light Other, said 8 points too low for requests open less than a day (`by_type.csv`).
- **From one look to the next** the sentence stays the same or moves by one tenth in at least 97 of 100 cases (`next_wait.csv`).

**RS70. The rules and the sentences of the contract live in one file of code, and that file is what is scored.** Rejected: scoring a chance and wording it elsewhere, which is how a page can say something nobody checked. A test holds the document and the file to the same words.

**RS71. A request open less than a day gets the weekly estimate, with a ratio of its own.** It is the case where the answer is most often good news: 71% of them are closed within the week. Rejected: withholding it, which was only ever for lack of a check.

**RS72. The wording has a highest tenth by age, and there is no line about a month.** The cost is an understatement for the few requests with a high chance after three days. Rejected: a separate correction for high chances, which section 24 had tried as a ratio by level and found no better.

**RS73. No estimate in an issue type's first six weeks in the City's current system.** It costs 10% of the moments under a day and 5% of the others, in a period when many types arrived. Rejected: a list of names, which would be out of date with the City's next move, and the rule about recent misses, which failed its test.

**RS74. The method is handed over as two files and 91 invented requests with the screen each must get.** `open_method.py` counts its numbers from the case table the product's daily job already has, in about a second, with code of its own. On eight mornings and 17,863 moments it gives the study's chances to six decimals and the same sentence every time (`open_method_check.py`, recorded in the ledger). It was also run inside an unpacked copy of the redesign branch. The numbers of a real build hold small groups and are private. Rejected: having the product import the research code.

### What follows

1. The product builds from version 0.4.2 of the contract. The method stays marked as not validated.
2. The next check has to be on requests that did not exist when this was written, sentence by sentence, with the six-week rule and the highest tenths as they are. Missing / Knocked Down Sign is the first issue type to look at.
3. What this study cannot see: whether a request that a resident calls open is open. After a lookup the City's file answers that. Without one, the page takes the resident's word.
