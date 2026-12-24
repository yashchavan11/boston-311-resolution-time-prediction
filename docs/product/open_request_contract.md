# Contract: what may be shown to a resident whose request is already open

Version 0.3, 24 December 2026. Written by the remaining-time research (branch `research/request-signals`) for whoever builds the resident product. It says what the method is, what it needs, what the default screen may show, and when it must give no number.

**Status of everything below: experimental.** Every figure comes from development requests (opened before 23 November 2026). Nothing here has been checked on requests that did not exist when the method was chosen. The released model, its answering rules and its evaluation are not changed by this document. A product that shows any of this has to say that it is an estimate from past requests and not a commitment by the City.

Evidence and decisions are in [`request_signals.md`](request_signals.md), sections 21 and 24. Tables are in `reports/request_signals/still_open/` and `reports/request_signals/open_answer/`.

**What changed since version 0.2.** Yash decided the shape of the answer on 24 December 2026, and this version follows it:

- The default screen holds one primary answer, one weekly estimate where the evidence supports one, and one next action. Everything else is behind "More details".
- No number of days anywhere on the default screen. No monthly figure, no second chance, and no "N in 10 are closed by now" there either.
- A request that has waited unusually long gets an honest sentence and next steps, and no number.
- The rule that sent a request "not visible in the City's file yet" to the new-request answer is gone. It contradicted the first rule of this contract. A request that is known to be open is never shown the estimate for a new request (section 4).
- A status taken from a file that is not fresh is worded as of that file's date, never as the request's status now.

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
| The moment of asking | The server's clock | Never the browser's |
| Date of the City file the numbers were counted from | The build | Shown in "More details". If it is older than the product's freshness limit, no estimate is given |
| Latest known status, and the date of the file it was read from | A ticket lookup only | Without a lookup the product takes the resident's word that the request is open, and says so in "More details" |

Not needed, and not to be asked for: an address, a description, a photo, a neighborhood. Naming a neighborhood changes the answer by 0.17% on checked requests.

## 3. The method

Counting, with no trained model.

1. **Two curves per issue type and weekday of filing**, recounted every morning from the City's file exactly as the product's per-service curves are: the share of requests closed by each of the twenty curve points (1 hour to 90 days), and the share handed off to another queue by each point. Recent weeks count more (a request 28 days old counts half), pulled toward the long run.
2. **Read both curves at the request's age `t` and at `t + 7` days.** Between two curve points the chance of ending per day is taken as constant (`still_open.at_time`).
3. **The chance of closing within the next week** is (closed by `t + 7` minus closed by `t`) divided by (still open at `t`), where still open is one minus closed minus handed off (`still_open.chance_from_here`).
4. **Multiply by a ratio**: what happened over what step 3 said, counted on open requests whose answer became known in the eight weeks before the build. One ratio for all issue types together, never outside 0.5 to 1.5, and 1 if fewer than 200 such moments exist. On the build of 22 November 2026 it was 0.81.

Two more numbers per request, from the per-service curve (not the weekday curve):

- **The share of the issue type still open after this long**: that curve read at the request's age, one minus closed minus handed off.
- **Earlier requests that had stayed open this long**: the number of requests of the issue type filed at least `t` days before the build, times that share.

Reference implementation: `benchmarks/request_signals/prototype/engine.py` (`Prototype.open_estimate`), numbers built by `prototype/build.py`. It computes all of the above. Its wording is still that of version 0.1 and its rules are not yet those of section 4. A module that returns exactly the screens of section 5 from these numbers follows on this branch.

**What was measured, and what was chosen.** On 72,426 moments (development requests still open 1, 2, 3, 5, 7, 10, 14, 21 or 30 days after filing; rolling two-week folds; intervals from resampled weeks of filing) this method scores 0.0813 in mean squared gap over the next 1, 3 and 7 days. No single fitted model is clearly better. The average of fitted trees with this method is 1.36% better (0.66 to 2.04). Three other counting methods tried as repairs are no better or worse. The method above is chosen: the one gain is small and was found on the requests it is scored on, and a counting method needs no model to be trained, served and watched.

## 4. Which screen a request gets

Apply the rules in this order. The first one that applies decides.

| # | Situation | Screen |
|---|---|---|
| 1 | A lookup finds the request and the City's file records it as closed | **Closed** |
| 2 | The City file behind the numbers is older than the product's freshness limit | **No estimate: data out of date** |
| 3 | The issue type is not supported for a new request, or is answered with counts only | **No estimate: issue type** |
| 4 | Filed less than an hour ago | **Just filed**: the product's answer for a new request, which is what this is |
| 5 | Open for more than 30 days | **Primary answer only** |
| 6 | At most one request in five of this issue type is still open after this long | **Unusually long wait**: primary answer, an explanation and next steps, no number |
| 7 | Fewer than 100 earlier requests of this issue type had stayed open this long | **Primary answer only** |
| 8 | Open for less than one day | **Primary answer only** |
| 9 | Otherwise | **Primary answer and the weekly estimate** |

Three points that version 0.2 left unclear or had wrong:

- **A request that is open is never given the estimate for a new request.** Rule 4 is the only place the new-request answer appears, and a request filed within the last hour is a new request. From one hour on, every number comes from the method of section 3, which asks the right question at any age. Between one hour and one day the weekly estimate is withheld only because nothing under one day has been checked yet (rule 8), not because another forecast is used instead.
- **A request that a lookup cannot find is not a request that does not exist.** A request takes about 18 hours at the median to appear in the City's daily file, and on 14 sampled days the file lacked about 1 request in 25. "Not found" leads to one sentence saying so and to the manual path: the resident gives the issue type and the day of filing, and the rules above apply to what they gave. The screen then says in "More details" that it rests on what the resident entered.
- **A status is only as fresh as the file it came from.** If the file is from today, the screen may say "Open for 9 days". If it is older than a day, the screen says "Open as of 22 December" and counts the days to that date. If it is older than the freshness limit, rule 2 applies.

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

Where more than a fifth of the issue type is still open, the method is within about a point. Where at most a fifth is still open it says 5 to 7 points too much, and about twice too much for the most unusual waits, however much history there is. Four attempts to repair that did not move it. On the checked moments the rules give a weekly estimate to 74% and none to 26%.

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
| 5% to under 65% | "About N in 10 similar requests that were still open this long were closed within the next week." N is the chance rounded to the nearest tenth, and at least 1 |
| 65% or more | "More than half of similar requests that were still open this long were closed within the next week." |

The past tense is deliberate. The sentence reports what happened to earlier requests. It does not say what will happen to this one.

**The other screens:**

| Screen | Primary answer | In place of the weekly estimate |
|---|---|---|
| Unusually long wait (rule 6) | "This has been open much longer than usual." | "Most requests of this kind are closed sooner than this. For waits this unusual, past requests are too different from one another to give a reliable estimate." Then the next steps below |
| Primary answer only (rules 5, 7, 8) | As in the table above | Nothing. "More details" says why: open more than 30 days, too few similar requests, or under a day |
| Closed (rule 1) | "The City's records show this request as closed on {date}." | "Closed means the City has ended the case. It does not always mean the work was done." The City's own closing reason, word for word, may follow |
| No estimate: data out of date (rule 2) | "Our copy of the City's records is out of date, so we cannot estimate this request right now." | Nothing |
| No estimate: issue type (rule 3) | The product's existing sentence for an unsupported issue type | Nothing |
| Not found by a lookup | "We could not find this request in the City's latest file. New requests take about a day to appear there, and some never do." | The manual path: issue type and day of filing |

**One next action on every screen:** "Track your request with Boston 311", linking to the City's own page for the case, or to the City's tracking page when no reference was given.

**Next steps for an unusually long wait.** Below the explanation and above the button, at most two short lines, each taken from a City page and linked to it: how to check or add to the request, and how to reach Boston 311. Their wording is the City's, not this project's. The screen does not say the City is at fault and does not tell the resident to escalate.

**More details**, closed by default, in this order and each said once:

1. What the estimate is: counted from past requests of the same kind and weekday, not a promise by the City.
2. "About N in 10 requests of this kind are closed by now", the share behind the primary answer.
3. The share closed within a month, in the same words as the weekly estimate.
4. That closed in the City's records does not always mean fixed.
5. The date of the City file the numbers come from, and whether the status rests on a lookup or on what the resident entered.
6. Why there is no estimate, where there is none.
7. A link to the method.

Nothing in "More details" repeats a sentence of the default screen.

## 6. How well these words held

All on development requests, under the rules of section 4.

**The primary answer.** For every scored request at each of nine waits from 1 to 30 days, what the curve stated against what happened:

| Primary answer | Requests and waits checked | Of the issue type, actually closed by then |
|---|---|---|
| "This is a usual wait" | 72,530 | 21% to 36%, so most were still open |
| "This is taking longer than usual" | 51,741 | 62% to 72% |
| "This has been open much longer than usual" | 330,007 | 88% to 97% |

**The weekly estimate.** The chance as worded, against what happened:

| Worded as | Moments | Closed within the week |
|---|---|---|
| Very few | 14,176 | 2.2% |
| About 1 in 10 | 16,599 | 10.9% |
| About 2 in 10 | 9,560 | 18.2% |
| About 3 in 10 | 7,164 | 31.0% |
| About 4 in 10 | 2,998 | 39.0% |
| About 5 in 10 | 2,425 | 47.2% |
| About 6 in 10 | 552 | 60.5% |
| More than half (a chance of 65% or more) | 37, too few to judge | |

Wherever at least 500 moments stand behind a wording, what happened is within 2.3 points of the chance behind the words. Under the rules a chance of 65% or more almost never occurs.

**In a slow stretch the estimate says too much.** From 28 September to 8 November 2026 a few issue types closed far fewer of their open requests than before, and over all issue types 0.71 to 0.79 of the counting forecast happened where 0.87 to 1.04 had happened before. The ratio of section 3 follows such a stretch with a delay. Section 8 says how to notice one.

**Why no number of days.** Where the method names a middle of the remaining time, 51% are closed by it, as a middle should have it. But 39% are closed in under half that time and 36% are still open after three times as long. Only 21% close within a factor of two of it. It is right as a statistic and wrong as it would be read.

These tables are counted from the method's quantities. The sentences exactly as worded here, with the three primary answers and the screen each moment would get, are being scored next and will be added to this section.

## 7. What must not be shown or said

- The estimate for a new request, to someone whose request has been open for an hour or more.
- A number of days, a calendar date, a monthly figure or a second chance on the default screen.
- Any estimate on the screens of rules 1 to 8.
- A status from an old file as if it were the status now.
- That the City promises anything, that a long wait means the City has been negligent, or that the resident must escalate.
- That "closed" means "fixed".
- A statement about why this one request is delayed. The method knows the issue type and the wait. It knows nothing about this request.

## 8. What to record and watch

For every answer given to an open request, without any case number, address or free text: the issue type, the age in whole days, which rule of section 4 decided, the primary answer and the worded weekly estimate, and the build date. With the City's later files this gives, for each wording, how often it turned out right.

Three measures a release decision should rest on, each by issue type and for all together:

1. For each wording of the weekly estimate, the share closed within the week.
2. For each primary answer, the share of the issue type closed by that wait.
3. The share of open requests on each screen.

One measure to watch every week: what happened over what was said for the weekly chance, by issue type. In ordinary weeks of the checked period it was 0.87 to 1.04 over all issue types. In the slow six weeks it was 0.71 to 0.79, and for single issue types it went as low as 0.3 and as high as 1.9. When the figure for all issue types stays under about 0.8 for two weeks, the weekly estimate should be withheld until it recovers. That threshold is a reading of one such stretch and has not been tested.

## 9. What is not covered

- **Reopened requests.** One snapshot of the City's file cannot show a reopening. If a lookup ever shows a request that was closed and is open again, show the primary answer only.
- **Requests handed to another queue or referred elsewhere.** The method counts a hand-off as "not closed here". A request whose issue type changed after filing is estimated as its current type.
- **Requests the City's file leaves out.** Those were more often still open, so every share closed that is counted from the file is a little too high. This cannot be corrected from the file itself.
- **Waits under one day and beyond 30 days**, and any wait between the nine that were checked is covered only by interpolation.
- **The time of year.** The City pauses graffiti removal from mid-November to the end of March. Illegal Graffiti gets no estimate for an open request, and during the pause no primary answer either: an all-year curve understates how long winter requests wait.
- **Two kinds of closing.** Closed with work recorded and closed without are not told apart in the estimate.

## 10. Open points

1. The sentences of section 5 scored exactly as worded, including waits of 6 and 12 hours, so that rule 8 can be dropped or kept on evidence.
2. Everything above on requests that did not exist when it was written.
3. The City's own wording for the two next steps of an unusually long wait, read from its pages and linked.
4. Whether the City's closing reason can tell "closed with work recorded" from "closed without" well enough to say so on the Closed screen.
