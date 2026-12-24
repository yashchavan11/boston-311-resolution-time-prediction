# Contract: what may be shown to a resident whose request is already open

Version 0.4.2, 24 December 2026. Written by the remaining-time research (branch `research/request-signals`) for whoever builds the resident product. It says what the method is, what it needs, what the default screen may show, and when it must give no number.

**Status of everything below: experimental.** Every figure comes from development requests (opened before 23 November 2026). Nothing here has been checked on requests that did not exist when the method was chosen. The released model, its answering rules and its evaluation are not changed by this document. A product that shows any of this has to say that it is an estimate from past requests and not a commitment by the City.

Evidence and decisions are in [`request_signals.md`](request_signals.md), sections 21, 24 and 25. Tables are in `reports/request_signals/still_open/`, `open_answer/` and `open_wording/`.

**The rules and the sentences of this contract also exist as code**, in [`benchmarks/request_signals/open_screens.py`](../../benchmarks/request_signals/open_screens.py). It needs nothing but Python. The sentences were scored by calling that file, so it and this document must say the same.

**What changed since version 0.3.** The shape of the answer is the one Yash decided on 24 December 2026: one primary answer, one weekly estimate where the evidence supports one, one next action, everything else behind "More details". The sentences have now been scored exactly as residents would read them, at twenty waits from one hour to 30 days. That changed six things:

- **A request open less than a day gets the weekly estimate too**, from one hour on. It needs a ratio of its own (section 3).
- **The estimate has a highest wording by age**: 9 in 10 under a day, 6 in 10 for 1 to 3 days, 3 in 10 after that. Chances of 4 in 10 and more did not come true from the fourth day on. "More than half" is gone.
- **An issue type needs six weeks on record** in the City's current system before it gets an estimate (new rule 8).
- **The line about a month is gone** from "More details". It did not hold in any group of waits.
- **The explanation for an unusually long wait is corrected.** Version 0.3 gave a reason that nobody had measured.
- **A request's age is counted to the moment its status is known for.** After a lookup that is the time of the City's file, not the time of asking.

Version 0.4.1 corrected a rule while test cases were written: a wait of more than 30 days that is also unusually long gets the explanation and the next steps of rule 6.

Version 0.4.2 settles two points from the independent review of the resident page:

- **A request that was closed and opened again** is told so (new rule 10). It is not compared and gets no estimate, because its days since filing are not one wait.
- **The explanation of an unusually long wait** no longer repeats the primary answer above it.

## 1. The question this answers

A request was filed `t` days ago and is still open. Of requests like it that were still open after `t` days, what share were closed within the next week?

Two things this is not:

- **Not the estimate for a new request.** Requests that the City closes quickly are already closed, so the ones still open are a slower group. Showing the new-request figure to an open request was about three times as wrong, in squared error, on 72,426 checked moments. Of requests still open after 5 days, 13% were closed within the next 7. A new request of the same kinds is told about 50%.
- **Not "the original estimate minus the days already waited".** That is the same mistake in another form.

"Closed" means the City's file records the case as closed. It does not mean the problem is fixed. Some services close many requests with no work recorded.

## 2. What the method needs

| Input | Where it comes from | Notes |
|---|---|---|
| Issue type | The resident picks it, or a ticket lookup supplies `service_name` | One of the issue types the product supports for a new request |
| Day and time of filing | The resident gives it, or a lookup supplies `open_date` | Boston time. The age of the request is elapsed time, computed in UTC |
| The moment the status is known for | The server's clock when the resident says the request is open. The time of the City's file when a lookup says so | The request's age is counted to this moment. Never the browser's clock |
| Date of the City file the numbers were counted from | The build | Shown in "More details". If it is older than the product's freshness limit, no estimate is given |
| Latest known status, and the date of the file it was read from | A ticket lookup only | Without a lookup the product takes the resident's word that the request is open, and says so in "More details" |

Not needed, and not to be asked for: an address, a description, a photo, a neighborhood. Naming a neighborhood changes the answer by 0.17% on checked requests.

## 3. The method

Counting, with no trained model.

1. **Two curves per issue type and weekday of filing**, recounted every morning from the City's file exactly as the product's per-service curves are: the share of requests closed by each of the twenty curve points (1 hour to 90 days), and the share handed off to another queue by each point. Recent weeks count more (a request 28 days old counts half), pulled toward the long run.
2. **Read both curves at the request's age `t` and at `t + 7` days.** Between two curve points the chance of ending per day is taken as constant (`still_open.at_time`).
3. **The chance of closing within the next week** is (closed by `t + 7` minus closed by `t`) divided by (still open at `t`), where still open is one minus closed minus handed off (`still_open.chance_from_here`).
4. **Multiply by a ratio**: what happened over what step 3 said, counted on open requests whose answer became known in the eight weeks before the build. There are two ratios, each for all issue types together, never outside 0.5 to 1.5, and 1 if fewer than 200 such moments exist:
   - **open a day or more**: counted on requests at 1, 2, 3, 5, 7, 10, 14, 21 and 30 days. In the sixteen weeks checked it was 0.87 to 0.97;
   - **open less than a day**: counted on requests at 1, 3, 6, 12 and 18 hours. In the same weeks it was 0.97 to 1.02.

Three more numbers per request, the first two from the per-service curve (not the weekday curve):

- **The share of the issue type still open after this long**: that curve read at the request's age, one minus closed minus handed off.
- **Earlier requests that had stayed open this long**: the number of requests of the issue type filed at least `t` days before the build, times that share.
- **How long the issue type has been on record**: days since its twentieth request in the City's current system. The twentieth, so that a stray early request does not count.

The local prototype (`benchmarks/request_signals/prototype/`) still shows the wording of version 0.1. It is not the reference.

**What was measured, and what was chosen.** On 72,426 moments (development requests still open 1, 2, 3, 5, 7, 10, 14, 21 or 30 days after filing; rolling two-week folds; intervals from resampled weeks of filing) this method scores 0.0813 in mean squared gap over the next 1, 3 and 7 days. No single fitted model is clearly better. The average of fitted trees with this method is 1.36% better (0.66 to 2.04). Three other counting methods tried as repairs are no better or worse. The method above is chosen: the one gain is small and was found on the requests it is scored on, and a counting method needs no model to be trained, served and watched.

## 4. Which screen a request gets

Apply the rules in this order. The first one that applies decides.

| # | Situation | Screen |
|---|---|---|
| 1 | A lookup finds the request and the City's file records it as closed | **Closed** |
| 2 | The City file behind the numbers is older than the product's freshness limit | **No estimate: data out of date** |
| 3 | The issue type is not supported for a new request, or is answered with counts only | **No estimate: issue type** |
| 10 | The request was closed and is open again | **Closed and opened again**: said in words, no comparison, no number |
| 4 | Filed less than an hour ago | **Just filed**: the product's answer for a new request, which is what this is |
| 5 | Open for more than 30 days, and more than one request in five of this issue type is still open after this long | **Primary answer only** |
| 6 | At most one request in five of this issue type is still open after this long | **Unusually long wait**: primary answer, an explanation and next steps, no number |
| 7 | Fewer than 100 earlier requests of this issue type had stayed open this long | **Primary answer only** |
| 8 | The issue type has been on record for less than six weeks | **Primary answer only** |
| 9 | Otherwise | **Primary answer and the weekly estimate** |

The numbers are names that stay the same between versions. Rule 10 came last and is tried after rule 3.

Points that are easy to get wrong:

- **A request that is open is never given the estimate for a new request.** Rule 4 is the only place the new-request answer appears, and a request filed within the last hour is a new request. From one hour on, every number comes from the method of section 3.
- **A request that a lookup cannot find is not a request that does not exist.** A request takes about 18 hours at the median to appear in the City's daily file, and on 14 sampled days the file lacked about 1 request in 25. "Not found" leads to one sentence saying so and to the manual path: the resident gives the issue type and the day of filing, and the rules above apply to what they gave. The screen then says in "More details" that it rests on what the resident entered.
- **A status is only as fresh as the file it came from.** After a lookup, the request is known to be open at the time of the City's file and not later. Its age is counted to that time, and every number is read at that age. If the file is from today, the screen may say "Open for 9 days". If it is older, the screen says "Open as of 22 December". If it is older than the freshness limit, rule 2 applies.
- **A request in a new issue type is not hopeless, only unknown.** The City moves issue types into its current system one after another. For the first weeks nobody has seen yet how their long waits end: a request open 30 days asks about day 37. Six weeks is the first whole number of weeks beyond that. The primary answer stays, because it held for such types too.

Why rule 6, on the 7-day question (development requests):

| Of the issue type, still open this long | Earlier requests that had stayed open this long | Moments | Closed within 7 more days | The method said |
|---|---|---|---|---|
| More than a fifth | 300 or more | 47,452 | 16.4% | 15.9% |
| More than a fifth | 100 to 299 | 6,059 | 16.5% | 17.6% |
| More than a fifth | Under 100 | 589 | 11.9% | 14.0% |
| One in twenty to a fifth | 300 or more | 5,273 | 33.3% | 39.4% |
| One in twenty to a fifth | 100 to 299 | 4,165 | 21.5% | 28.4% |
| One in twenty to a fifth | Under 100 | 1,408 | 19.4% | 24.2% |
| Fewer than one in twenty | 300 or more | 804 | 6.1% | 12.5% |
| Fewer than one in twenty | 100 to 299 | 2,348 | 7.7% | 14.8% |
| Fewer than one in twenty | Under 100 | 4,328 | 6.1% | 13.2% |

Where more than a fifth of the issue type is still open, the method is within about a point. Where at most a fifth is still open it says 5 to 7 points too much, and about twice too much for the most unusual waits, however much history there is. Four attempts to repair that did not move it. Section 6 gives the share of requests on each screen.

## 5. The screens, word for word

Every screen has the same four parts and nothing else above the fold:

```
{Issue type} · {reference, if one was given}
{Status line}

{Primary answer}

{Weekly estimate, on one screen only}

[Track your request with Boston 311]

More details
```

**Status line.** "Open for N days" when the status is from today's file or from the resident. "Open for less than a day" under one day. "Open as of {date}" when the status is from an older file.

**Primary answer**, from the share of the issue type still open after this long:

| Still open after this long | Primary answer |
|---|---|
| More than half | "This is a usual wait for this kind of request." |
| A fifth to a half | "This is taking longer than usual." |
| A fifth or less | "This has been open much longer than usual." |

**Weekly estimate**, on the screen of rule 9 only. One sentence, from the chance of section 3:

| The chance | Sentence |
|---|---|
| Under 5% | "Very few similar requests that were still open this long were closed within the next week." |
| 5% or more | "About N in 10 similar requests that were still open this long were closed within the next week." N is the chance rounded to the nearest tenth, at least 1, and never above the highest N for the request's age |

| Open for | Highest N |
|---|---|
| Less than a day | 9 |
| 1 to 3 days | 6 |
| More than 3 days | 3 |

The past tense is deliberate. The sentence reports what happened to earlier requests. It does not say what will happen to this one.

**The other screens:**

| Screen | Primary answer | In place of the weekly estimate |
|---|---|---|
| Unusually long wait (rule 6) | "This has been open much longer than usual." | "Our estimates for waits this long have not been reliable, so we do not show one." Then the next steps below |
| Closed and opened again (rule 10) | "The City closed this request and later opened it again." The status line is "Open again" | "Our comparisons count from the day a request was first filed, so they do not fit a request that was closed in between." Then the next steps below |
| Primary answer only (rules 5, 7, 8) | As in the table above | Nothing. "More details" says why, with the sentence of the rule (table below) |
| Closed (rule 1) | "The City's records show this request as closed on {date}." | "Closed means the City has ended the case. It does not always mean the work was done." The City's own closing reason, word for word, may follow |
| No estimate: data out of date (rule 2) | "Our copy of the City's records is out of date, so we cannot estimate this request right now." | Nothing |
| No estimate: issue type (rule 3) | The product's existing sentence for an unsupported issue type | Nothing |
| Not found by a lookup | "We could not find this request in the City's latest file. New requests take about a day to appear there, and some never do." | The manual path: issue type and day of filing |

| Rule | Why there is no estimate, in "More details" |
|---|---|
| 5 | "We have not checked our estimates for requests open more than 30 days." |
| 7 | "Too few similar requests have waited this long to estimate from." |
| 8 | "This kind of request is new in the City's current system, so we cannot estimate it yet." |

**One next action on every screen:** "Track your request with Boston 311", linking to the City's own page for the case, or to the City's tracking page when no reference was given.

**Next steps for an unusually long wait, and for a request that was opened again.** Below the explanation and above the button, at most two short lines, each taken from a City page and linked to it: how to check or add to the request, and how to reach Boston 311. Their wording is the City's, not this project's. The screen does not say the City is at fault and does not tell the resident to escalate.

**More details**, closed by default, in this order and each said once:

1. "About N in 10 requests of this kind are closed by now." The share behind the primary answer, rounded to the nearest tenth. Under 5% it is "Very few requests of this kind are closed by now", and from 95% on "Nearly all".
2. "This is counted from past requests of the same kind. It is not a promise by the City." Only where there is an estimate.
3. Why there is no estimate, where there is none.
4. "Closed means the City has ended the case. It does not always mean the work was done."
5. The date of the City file the numbers come from, and whether the status rests on a lookup or on what the resident entered.
6. A link to the method.

Nothing in "More details" repeats a sentence of the default screen.

## 6. How well these words held

262,004 moments: a request that was still open one hour to 30 days after filing, asked about between 3 August and 22 November 2026. Development requests, so these are in-sample results for a method and words chosen on them. A sentence **holds** if what happened, put into words by the same rule, gives the same sentence. It is judged from 500 moments on. Intervals resample whole weeks of filing.

**The weekly estimate.** Nineteen sentences could be judged, and all nineteen hold:

| Worded as | Open less than a day | 1 to 3 days | More than 3 days |
|---|---|---|---|
| Very few | did not occur | 3.8% (2.4 to 5.4) | 1.7% (1.2 to 2.4) |
| About 1 in 10 | 13.6% (11.7 to 15.6) | 10.8% (9.6 to 12.0) | 11.1% (9.7 to 12.5) |
| About 2 in 10 | 18.6% (16.9 to 20.2) | 18.8% (15.9 to 22.3) | 17.5% (15.1 to 19.8) |
| About 3 in 10 | 30.6% (26.7 to 34.7) | 30.8% (28.3 to 33.8) | 28.0% (25.1 to 31.5) |
| About 4 in 10 | 40.8% (37.9 to 44.0) | 44.0% (40.7 to 47.7) | not used |
| About 5 in 10 | 51.5% (47.8 to 55.2) | 50.8% (47.4 to 54.1) | not used |
| About 6 in 10 | 59.2% (56.4 to 62.5) | 65.4% on 492 moments, too few to judge | not used |
| About 7 in 10 | 69.6% (66.7 to 72.6) | not used | not used |
| About 8 in 10 | 77.0% (73.1 to 80.5) | not used | not used |
| About 9 in 10 | 91.4% (88.3 to 93.8) | not used | not used |

Issue type by issue type the words are less exact than these averages. Over the issue types and two-week periods, what was said and what happened lie 5 points apart on average for requests open less than a day, and 3 points for a day or more.

**The primary answer.** Compared with all requests of the same issue type filed in the same two weeks:

| Primary answer | Right | Right or within 5 points |
|---|---|---|
| "This is a usual wait" | 92% to 98% | 97% to 99% |
| "This is taking longer than usual" | 76% to 85% | 89% to 93% |
| "This has been open much longer than usual" | 73% to 96% | 94% to 100% |

The lowest figure for "taking longer" comes from 2,714 requests open 1 to 3 days, and for "much longer" from 3,923 requests open less than a day.

**"About N in 10 requests of this kind are closed by now."** The same words as what happened in 60% to 66% of cases, within one tenth in 97% to 98%.

**Which screen.**

| Screen | Open less than a day | A day or more |
|---|---|---|
| Primary answer and the weekly estimate | 87% | 67% |
| Unusually long wait | 3% | 27% |
| Primary answer only: issue type new on record | 10% | 5% |
| Primary answer only: too few similar requests | under 1% | 1% |

**What the words cost.** Read as a number, the sentence is 0.4% to 0.6% worse than the exact chance. One number for every request would be 13% to 57% worse.

**From one look to the next** the sentence is the same or one tenth away in at least 97 of 100 cases, and after the third day it never moved by more than one tenth.

**What did not hold, and is therefore not shown:**

- From the fourth day on, a chance of 35% or more. It came true 29% of the time in the first eight weeks and 27% in the last eight, where 38% and 45% had been said. Averaged over all waits it had looked right, because such chances are common and right in the first three days.
- Issue types in their first six weeks on record. What was said and what happened were 10 points apart on average for requests open a day or more, against 3 for the others. The worst was Abandoned Vehicles, which arrived in October 2026: 35% said, 21% happened. This rule was found by looking at the same requests.
- The line about a month. In each group of waits at least one of its sentences failed.
- A rule that would have withheld an issue type whose estimates were off in the last eight weeks. Such a miss says little about the next two weeks.

**In a slow stretch the estimate says too much.** From 28 September to 8 November 2026 a few issue types closed far fewer of their open requests than before. The ratios of section 3 follow such a stretch with a delay. Section 9 says how to notice one.

**Why no number of days.** Where the method names a middle of the remaining time, 51% are closed by it, as a middle should have it. But 39% are closed in under half that time and 36% are still open after three times as long. Only 21% close within a factor of two of it.

## 7. Using the method in the product

Two files do everything, and a product copies them side by side: [`open_screens.py`](../../benchmarks/request_signals/open_screens.py) has the rules and the words and needs only Python. [`open_method.py`](../../benchmarks/request_signals/open_method.py) counts and reads the numbers and needs numpy, pandas and the product's own `b311`.

1. **Once a day**, after the City's new file is in, the daily job calls `open_method.build(cases, morning, types)` with the case table it already has, the cutoff it counts to, and the issue types the product gives a forecast for. It takes about a second.
2. **The result goes into the private bundle.** It holds curves for small groups of requests and must never reach a public repository, a public release or a log.
3. **The service loads it** with `OpenMethod(numbers)`. That refuses numbers that are damaged or were built for another version of this contract.
4. **For every open request** it calls `method.screen(issue_type, filed_at, known_open_at, ...)` and gets the screen of section 5: status line, primary answer, weekly estimate or explanation, details, and the number of the rule that decided. `known_open_at` is the moment the status is known for (section 2).
5. A product that words its own pages can read the numbers instead: `method.read(...)` gives the six inputs of the rules, `method.shares(issue_type, weekday)` a whole curve and `method.ratio(age)` the ratio. The ratio multiplies the chance of closing, not the curve.
6. **To check any other implementation**, [`tests/data/open_request_cases.json`](../../tests/data/open_request_cases.json) holds invented issue types, 91 invented requests and the screen each must get.

On past requests the method gives the same sentences as the study that was scored: 17,863 moments on eight mornings, the largest difference in a chance under 0.000001. `method.validated` is `False` and stays so until section 11's first point is answered.

## 8. What must not be shown or said

- The estimate for a new request, to someone whose request has been open for an hour or more.
- A number of days, a calendar date, a monthly figure or a second chance on the default screen.
- Any estimate on the screens of rules 1 to 8, or a higher tenth than section 5 allows for the request's age.
- A status from an old file as if it were the status now.
- That the City promises anything, that a long wait means the City has been negligent, or that the resident must escalate.
- That "closed" means "fixed".
- A statement about why this one request is delayed. The method knows the issue type and the wait. It knows nothing about this request.

## 9. What to record and watch

For every answer given to an open request, without any case number, address or free text: the issue type, the age in whole days (or "under a day"), which rule of section 4 decided, the primary answer and the worded weekly estimate, and the build date. With the City's later files this gives, for each wording, how often it turned out right.

Three measures a release decision should rest on, each by issue type and for all together:

1. For each wording of the weekly estimate, the share closed within the week.
2. For each primary answer, the share of the issue type closed by that wait.
3. The share of open requests on each screen.

One measure to watch every week: what happened over what was said for the weekly chance, by issue type. In ordinary weeks of the checked period it was 0.87 to 1.04 over all issue types. In the slow six weeks it was 0.71 to 0.79, and for single issue types it went as low as 0.3 and as high as 1.9. When the figure for all issue types stays under about 0.8 for two weeks, the weekly estimate should be withheld until it recovers. That threshold is a reading of one such stretch and has not been tested.

## 10. What is not covered

- **How reopened requests go on.** One copy of the City's file cannot show a reopening, so nothing was counted about them. Where a lookup shows that a request was closed and is open again, rule 10 applies. Daily copies kept from 28 December 2026 on will show how often it happens.
- **Requests handed to another queue or referred elsewhere.** The method counts a hand-off as "not closed here". A request whose issue type changed after filing is estimated as its current type.
- **Requests the City's file leaves out.** Those were more often still open, so every share closed that is counted from the file is a little too high. This cannot be corrected from the file itself.
- **Waits under one hour and beyond 30 days.** Between them twenty waits were checked, and any other is read off the curve between two of them.
- **Whether the request is really still open.** Without a lookup the product takes the resident's word. A request that was closed without the resident knowing gets an answer to the wrong question. The study cannot say how often that happens.
- **The time of year.** The City pauses graffiti removal from mid-November to the end of March. Illegal Graffiti gets no estimate for an open request, and during the pause no primary answer either: an all-year curve understates how long winter requests wait.
- **Two kinds of closing.** Closed with work recorded and closed without are not told apart in the estimate.

## 11. Open points

1. Everything above on requests that did not exist when it was written.
2. The City's own wording for the two next steps of an unusually long wait, read from its pages and linked.
3. Whether the City's closing reason can tell "closed with work recorded" from "closed without" well enough to say so on the Closed screen.
4. Missing / Knocked Down Sign, on record since October 2026, was said too low in its first six weeks: 33% said and 47% happened for requests open less than a day. Whether that has ended is not shown yet. It is the first issue type to look at when new requests can be checked.
