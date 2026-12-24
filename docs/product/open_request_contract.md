# Contract: what may be shown to a resident whose request is already open

Version 0.2, 24 December 2026. Written by the remaining-time research (branch `research/request-signals`) for whoever builds the resident product. It says what the method is, what it needs, what it may put on the page, and when it must give no number.

**Status of everything below: experimental.** Every figure comes from development requests (opened before 23 November 2026). Nothing here has been checked on requests that did not exist when the method was chosen. The released model, its answering rules and its evaluation are not changed by this document. A product that shows any of this has to say that it is an estimate from past requests and not a commitment by the City.

Evidence and decisions are in [`request_signals.md`](request_signals.md), sections 21 and 24. Tables are in `reports/request_signals/still_open/` and `reports/request_signals/open_answer/`.

**What changed since version 0.1** (same day, after the study of section 24):

- The recommended main line is no longer a number of days. It is how unusual the wait is, and two chances in words. A number of days turned out right as a middle and misleading as it will be read (section 5).
- The rule of 300 earlier requests became a floor of 100. The rule about unusual waits stays, and is now known to do the work (section 4).
- How many open requests get an estimate is now counted: 74% of the moments checked, and 26% get none.
- Three attempts to repair the method for unusual waits were made and none worked. The method is unchanged.

## 1. The question this answers

A request was filed `t` days ago and the City's latest file still shows it open. Of requests like it that were still open after `t` days, what share were closed within `d` more days?

Two things this is not:

- **Not the forecast for a new request.** Requests that the City closes quickly are already closed, so the ones still open are a slower group. Showing the new-request figure to an open request was about three times as wrong, in squared error, on 72,426 checked moments. Example: of requests still open after 5 days, 13% were closed within the next 7. A new request of the same kinds is told about 50%.
- **Not "the original estimate minus the days already waited".** That is the same mistake in another form, and it can produce zero or a negative number of days.

"Closed" means the City's file records the case as closed. It does not mean the problem is fixed. Some services close many requests with no work recorded. The page has to keep these apart.

## 2. What the method needs

| Input | Where it comes from | Notes |
|---|---|---|
| Issue type | The resident picks it, or a ticket lookup supplies `service_name` | Exactly one of the issue types the product supports for a new request |
| Day and time of filing | The resident gives it, or a lookup supplies `open_date` | Boston time. The age of the request is elapsed time, computed in UTC, so that a clock change does not add or drop an hour |
| The moment of asking | The server's clock | Never the browser's |
| Date of the City file the numbers were counted from | The build | Shown on the page. If it is older than the product's own freshness limit, no estimate is given |
| Latest known status | A ticket lookup only | Without a lookup the product cannot know whether the request is still open, and has to say that it takes the resident's word for it |

Not needed, and not to be asked for: an address, a description, a photo. A neighborhood changes the answer by 0.17% on checked requests (0.07 to 0.29), so it is no reason for a question. If the product already knows it, it may be used only where at least 50 requests of that issue type, weekday of filing and neighborhood stand behind the curve.

## 3. The method

Counting, with no trained model.

1. **Two curves per issue type and weekday of filing**, recounted every morning from the City's file exactly as the product's per-service curves are: the share of requests closed by each of the twenty curve points (1 hour to 90 days), and the share handed off to another queue by each point. Recent weeks count more (a request 28 days old counts half), pulled toward the long run.
2. **Read both curves at the request's age `t` and at `t + d`.** Between two curve points the chance of ending per day is taken as constant (`still_open.at_time`).
3. **The chance of closing within `d` more days** is (closed by `t + d` minus closed by `t`) divided by (still open at `t`), where still open is one minus closed minus handed off (`still_open.chance_from_here`).
4. **Multiply by a ratio** for `d` = 1, 3 and 7 days: what happened over what step 3 said, counted on open requests whose answer became known in the eight weeks before the build. One ratio per `d`, for all issue types together, never outside 0.5 to 1.5, and 1 if fewer than 200 such moments exist. For other values of `d` the ratios are joined by straight lines, and the 7-day ratio is used beyond 7 days. On the build of 22 November 2026 the three ratios were 0.79, 0.81 and 0.81.
5. **The middle of the remaining time** is the smallest `d` at which the rescaled chance reaches one half (`still_open.median_more_days`). If it does not reach one half within 30 days there is no middle.

Reference implementation: `benchmarks/request_signals/prototype/engine.py` (`Prototype.open_estimate`), with the numbers built by `prototype/build.py` (`open_curves`, `open_ratios`). The reference implementation does not yet apply rules 6 and 7 of the next section, and still words its answer as version 0.1 did.

**What was measured, and what was chosen.** On 72,426 moments (development requests still open 1, 2, 3, 5, 7, 10, 14, 21 or 30 days after filing; mean squared gap over the next 1, 3 and 7 days; rolling two-week folds; intervals from resampled weeks of filing) this method scores 0.0813.

- No single fitted model is clearly better. The average of fitted trees with this method scores 0.0802, which is 1.36% better (0.66 to 2.04).
- Three other counting methods were tried as repairs: the ratio of step 4 taken by issue type and age with pooling (0.9% worse, 0.4 to 1.5), the ratio taken by how high the forecast is (no different), and a forecast from the recent pace of closing at each age (1.5% worse, 0.9 to 2.2).
- The method above is chosen: the one gain is small, it was found on the requests it is scored on, and a counting method needs no model to be trained, served and watched. If that choice is revisited, this contract changes.

**Why the ratio of step 4 is needed, and why it is not enough.** A closing curve is right at each of its points within the product's tolerance, and of the steps between its points after the first day only 72% to 85% happens. A forecast for an open request is a step divided by what is left open. On top of that the closing of open requests comes in episodes: from 28 September to 8 November 2026 a few issue types closed far fewer of their open requests than before, and over all issue types 0.71 to 0.79 of the counting forecast happened where 0.87 to 1.04 had happened in the eight weeks before. A ratio counted on the past follows such a stretch with a delay. The page will say too much while one lasts, and section 8 says how to notice.

## 4. When to give an estimate, and when not to

Apply the rules in this order. The first one that applies decides.

| # | Situation | What the product does |
|---|---|---|
| 1 | A lookup shows the request closed in the latest file | Say it is recorded as closed, and when. No estimate. Say that closed in the City's records does not always mean fixed |
| 2 | The City file behind the numbers is older than the product's freshness limit | No estimate. Say the data is out of date |
| 3 | The issue type is not supported for a new request, or is answered with counts only | No estimate. The product's existing message |
| 4 | Filed less than an hour ago, or not visible in the City's file yet | The answer for a new request. A request takes about 18 hours at the median to appear in the City's daily file |
| 5 | Open for more than 30 days | No estimate. The statement of how unusual the wait is (section 5, line 1) may be shown. Nothing was checked beyond 30 days |
| 6 | Fewer than 100 earlier requests of this issue type had stayed open this long | No estimate. Say that too few requests of this kind have waited this long to estimate from |
| 7 | At most one request in five of this issue type is still open after this long | No estimate. Say how unusual the wait is (section 5, line 1) and offer the next step of section 6 |
| 8 | Otherwise | The estimate of section 5 |

How to compute the two thresholds, from what the build already has:

- **Share of the issue type still open after this long**: the per-service curve read at the request's age, one minus closed minus handed off. Not the weekday curve.
- **Earlier requests that had stayed open this long**: the number of requests of the issue type filed at least `t` days before the build, times that share.

Why rule 7, with the evidence (7-day question, development requests):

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

Where more than a fifth of the issue type is still open, the method is within about a point with 100 or more earlier requests behind it. Where at most a fifth is still open it says 5 to 7 points too much, and about twice too much for the most unusual waits, however much history there is. Four attempts to repair that did not move it. A resident who has waited unusually long is the one most likely to act on a number, so that is where a wrong one does most harm.

What the rules leave, on the 72,426 moments: an estimate for 74%, and none for 26%. Among the moments that get an estimate, the 7-day chance averages 16.1% where 16.4% closed.

Rule 7 removes the requests of fast issue types that have outlasted most of their kind, for example a missed waste pick-up still open after two days. Those are the requests whose closing swung most in the checked months, both ways.

## 5. What the page may say

**Recommended: two lines, and no number of days.**

**Line 1. How unusual the wait is.** Always available for a supported issue type up to 30 days, including under rules 5 and 7. From the per-service curve at the request's age:

| Of this issue type, still open after this long | Line |
|---|---|
| More than half | "This is a usual wait for this kind of request." |
| A fifth to a half | "This is taking longer than most requests of this kind. About N in 10 are closed by now." |
| One in twenty to a fifth | "This is taking longer than most comparable requests. About 9 in 10 are closed by now." (or the counted share) |
| Fewer than one in twenty | "This request has been open unusually long. More than 19 in 20 of this kind are closed by now." |

How good it is: for every scored request and each of the nine waits, the share that the curve states as closed by then was between 2.7 points under and 1.8 points over what happened, in every band. Where the curve says at least 19 in 20 are closed after ten days, 95.9% were. This line is a description of past requests, not a forecast.

**Line 2. Two chances in words**, only under rule 8: "About N in 10 requests like yours are closed within a week, and about M in 10 within a month."

- N and M are the rescaled chances for 7 and 30 more days, rounded to the nearest tenth, and never worded as less than 1 in 10 unless the chance is under 5%, which is worded "very few".
- If the month figure is under one half, the page may add: "Most are still open a month from now."
- For a week, a chance of 65% or more is worded "more than half". For a month, a chance of 85% or more is worded "about 8 in 10 or more". Nothing above those was seen often enough to check.

How good it is, under the rules of section 4:

| Worded as | Moments, for a week | Closed within the week | Moments, for a month | Closed within the month |
|---|---|---|---|---|
| Very few (under 1 in 20) | 14,176 | 2.2% | 4,276 | 2.9% |
| About 1 in 10 | 16,599 | 10.9% | 7,481 | 6.4% |
| About 2 in 10 | 9,560 | 18.2% | 6,539 | 20.7% |
| About 3 in 10 | 7,164 | 31.0% | 6,859 | 33.1% |
| About 4 in 10 | 2,998 | 39.0% | 5,945 | 40.6% |
| About 5 in 10 | 2,425 | 47.2% | 3,752 | 47.2% |
| About 6 in 10 | 552 | 60.5% | 2,936 | 60.9% |
| About 7 in 10 | 37, too few to judge | | 1,783 | 70.4% |
| About 8 in 10 | none | | 242 | 77.7% |

Wherever at least 500 moments stand behind a wording, what happened is within 3.2 points of the chance behind the words.

**Not recommended as the main line: a number of days.** Version 0.1 offered "About N more days" where the method reaches one half within 30 days. Checked as worded, under the rules of section 4, on the moments watched for three times the stated time:

| Stated | Moments | Closed within half the stated time | Within the stated time | Within twice | Within three times |
|---|---|---|---|---|---|
| About 1 to 3 more days | 297 | 28% | 44% | 59% | 63% |
| About 4 to 7 more days | 1,293 | 38% | 52% | 61% | 66% |
| About 8 to 10 more days | 1,296 | 41% | 51% | 61% | 63% |
| About 2 more weeks | 1,275 | 42% | 53% | 60% | 65% |
| About 3 more weeks | 1,026 | 36% | 47% | 58% | 62% |
| About a month more | 235 | 37% | 48% | 52% | 56% |
| Every number shown | 5,422 | 39% | 51% | 60% | 64% |

- It is right as a middle: 51% are closed by the stated time.
- It is wrong as it will be read. 39% are already closed in half the stated time and 36% are still open after three times the stated time. Only 21% close between half and twice the stated time. Requests that are still open are two groups, one that is closed soon and one that stays, and the middle lies between them.
- It exists for few. Under the rules 13% of moments have a middle within 30 days.
- It moves, and only one way. As the same request gets older, the number is gone at the next checked age for 31% of requests that had one, and for half of the rest the stated end has moved later, by 4 days at the median. It never moved earlier. (Counted with no rule applied.)

If a number of days is shown anyway, that is the owner's decision, and then: only under rule 8, only where the middle is within 30 days, rounded as in version 0.1 (the nearest day up to 10, then 2 weeks, 3 weeks, a month), and always worded as the middle it is: "Half of the requests like yours were closed within N more days. Many took much longer." Never "about N more days" alone.

**Detail that belongs behind a fold or in the API only**: the chances for 1, 3 and 7 more days as numbers, the share of the issue type still open at this age, the number of earlier requests behind the answer (never an exact count under 11), the date of the data, the label "checked on past requests only".

## 6. What must not be shown or said

- The estimate for a new request, to someone whose request is open. If it appears at all, it appears as the figure that does not apply, with the reason.
- A calendar date as if the City had promised it.
- Any chance or number of days in the cases of rules 1 to 7.
- That a long wait means the City has been negligent, or that the resident must escalate. What may be offered: the City's own tracking page for the case, and the City's documented ways to follow up on a request. The wording of any follow-up advice has to come from a City page, with a link.
- That "closed" means "fixed".
- A statement about one request's cause of delay. The method knows the issue type and the wait. It knows nothing about this request.

## 7. What is not covered

- **Reopened requests.** One snapshot of the City's file cannot show a reopening. If a lookup ever shows a request that was closed and is open again, give no estimate.
- **Requests handed to another queue or referred elsewhere.** The method counts a hand-off as "not closed here". A request whose issue type changed after filing is estimated as its current type.
- **Requests the City's file leaves out.** On 14 sampled days the file lacked about 1 request in 25, and those were more often still open. Every share closed that is counted from the file is therefore a little too high. This cannot be corrected from the file itself.
- **Waits beyond 30 days**, and any wait between the nine that were checked is covered only by interpolation.
- **The time of year.** The City pauses graffiti removal from mid-November to the end of March. A curve that does not know this says too much for graffiti in winter. Illegal Graffiti gets no estimate for an open request, and line 1 is not shown for it during the pause: an all-year curve understates how long winter requests wait. This holds until the issue type has passed an independent validation.
- **Channel.** App and phone requests were alike on checked moments.

## 8. What to record and watch so that this can be checked later

For every answer given to an open request, without any case number, address or free text: the issue type, the age in whole days, which rule of section 4 decided, the lines shown with their worded values, and the build date. With the City's later files this gives, for each wording, how often it turned out right.

Three measures a release decision should rest on, each by issue type and for all together:

1. For each wording of line 2, the share closed within the week and within the month.
2. For line 1, the share closed by the wait at which it was said.
3. The share of open requests that got no estimate, by rule.

One measure to watch every week: what happened over what was said for the 7-day chance, by issue type. In ordinary weeks of the checked period it was 0.87 to 1.04 over all issue types. In the slow six weeks it was 0.71 to 0.79, and for single issue types it went as low as 0.3 and as high as 1.9. When the figure for all issue types stays under about 0.8 for two weeks, the page should stop showing line 2 until it recovers. That threshold is a reading of one such stretch and has not been tested.

## 9. Open points

1. Everything above on requests that did not exist when it was written. The lines have to be scored as worded.
2. Whether the owner wants a number of days shown in spite of section 5.
3. The share still open at ages between the nine that were checked, and beyond 30 days.
4. A second kind of closing. Closed with work recorded and closed without are not told apart here, and for some issue types the difference is most of the story.
5. Requests the City reopens, once daily copies of the file can show them.
