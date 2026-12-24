# Contract: what may be shown to a resident whose request is already open

Version 0.1, 24 December 2026. Written by the remaining-time research (branch `research/request-signals`) for whoever builds the resident product. It says what the method is, what it needs, what it may put on the page, and when it must give no number.

**Status of everything below: experimental.** Every figure comes from development requests (opened before 23 November 2026). Nothing here has been checked on requests that did not exist when the method was chosen. The released model, its answering rules and its evaluation are not changed by this document. A product that shows any of this has to say that it is an estimate from past requests and not a commitment by the City.

Evidence and decisions are in [`request_signals.md`](request_signals.md), section 21. Tables are in `reports/request_signals/still_open/`.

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
4. **Multiply by a ratio** for `d` = 1, 3 and 7 days: what happened over what step 3 said, counted on open requests whose answer became known in the eight weeks before the build. One ratio per `d`, for all issue types together, never outside 0.5 to 1.5, and 1 if fewer than 200 such moments exist. For other values of `d` the ratios are joined by straight lines, and the 7-day ratio is used beyond 7 days. On the build of 22 November 2026 the three ratios were 0.79, 0.81 and 0.81: unrescaled, the counting forecast says about a fifth too much.
5. **The middle of the remaining time** is the smallest `d` at which the rescaled chance reaches one half (`still_open.median_more_days`). If it does not reach one half within 30 days there is no middle.

Reference implementation: `benchmarks/request_signals/prototype/engine.py` (`Prototype.open_estimate`), with the numbers built by `prototype/build.py` (`open_curves`, `open_ratios`). The reference implementation does not yet apply rules 5 to 7 of the next section. They are new in this version.

**What was measured, and what was chosen.** On 72,426 moments (development requests still open 1, 2, 3, 5, 7, 10, 14, 21 or 30 days after filing; mean squared gap over the next 1, 3 and 7 days; rolling two-week folds; intervals from resampled weeks of filing) this method scores 0.0813. No single fitted model is clearly better. The average of fitted trees with this method scores 0.0802, which is 1.36% better (0.66 to 2.04). The method above is chosen anyway: the gain is small, it was found on the requests it is scored on, and a counting method needs no model to be trained, served and watched. If that choice is revisited, this contract changes.

## 4. When to give a number, and when not to

Apply the rules in this order. The first one that applies decides.

| # | Situation | What the product does |
|---|---|---|
| 1 | A lookup shows the request closed in the latest file | Say it is recorded as closed, and when. No estimate. Say that closed in the City's records does not always mean fixed |
| 2 | The City file behind the numbers is older than the product's freshness limit | No estimate. Say the data is out of date |
| 3 | The issue type is not supported for a new request, or is answered with counts only | No chance and no number of days. The product's existing message |
| 4 | Filed less than an hour ago, or not visible in the City's file yet | The answer for a new request. A request takes about 18 hours at the median to appear in the City's daily file |
| 5 | Open for more than 30 days | No chance and no number of days. Rule 8's statement of how unusual the wait is may be shown. Nothing was checked beyond 30 days |
| 6 | Fewer than 300 earlier requests of this issue type had stayed open this long | No chance and no number of days. Say that too few requests of this kind have waited this long to estimate from |
| 7 | At most one request in five of this issue type is still open after this long | No chance and no number of days. Say how unusual the wait is (rule 8) and offer the next step of section 6 |
| 8 | Otherwise | The estimate of section 5 |

How to compute the two thresholds, from what the build already has:

- **Share of the issue type still open after this long**: the per-service curve read at the request's age, one minus closed minus handed off. Not the weekday curve.
- **Earlier requests that had stayed open this long**: the number of requests of the issue type filed at least `t` days before the build, times that share.

Why these rules, with the evidence (7-day question, all on development requests):

| Group of moments | Moments | Closed within 7 more days | The method said |
|---|---|---|---|
| More than half of the issue type still open this long | 40,813 | 16.2% | 15.7% |
| A fifth to a half still open | 13,287 | 16.6% | 17.3% |
| One in twenty to a fifth still open | 10,846 | 27.0% | 33.2% |
| Fewer than one in twenty still open | 7,480 | 6.6% | 13.6% |
| Under 30 earlier requests had stayed open this long | 1,479 | 5.7% | 12.4% |
| 30 to 99 | 4,846 | 10.8% | 16.7% |
| 100 to 299 | 12,572 | 16.5% | 20.7% |
| 300 to 999 | 27,253 | 21.5% | 22.7% |
| 1,000 or more | 26,276 | 14.1% | 13.5% |

The method is within about a point where the wait is ordinary and the history is long. It says about twice too much for the most unusual waits, and 4 to 7 points too much where the history is short. A resident who has waited unusually long is the one most likely to act on the number, so that is where a wrong number does most harm. A ratio for each band of delay was tried and did not repair it. Rule 7 is drawn at one in five, not at one in twenty, because the band between them is already 6 points too high.

**These two rules are cautious on purpose and are expected to change.** How many moments they leave with a number is not yet counted, because the two groupings overlap. A study of a method built for unusual waits is the next piece of research, and version 0.2 of this contract will give the coverage and either relax the rules or keep them.

## 5. What the page may say

One main line, in this order of preference.

**A. A number of days**, when the middle of section 3 exists within 30 days:

- under 1.5 days: "About 1 more day"
- 1.5 to under 10.5 days: "About N more days", N the nearest whole number
- 10.5 to 30 days: "About 2 more weeks", "About 3 more weeks", "About a month more" (boundaries at 17.5 and 24.5 days)

What it means, and what may be written under it: "Half of the requests like yours were closed within this time. The other half took longer." It is a middle, not a deadline and not a promise.

How good it is: where the method names a middle within 30 days, 46% to 51% of requests were closed by it, at waits of 1 to 10 days. The rounded wording above has not been checked yet. Until it is, the number may be shown only as "about".

How often it exists: for half of the requests open for 1 day, a third at 2 days, a fifth at 3 days, a tenth at 5 days, and almost none from 10 days on. Most open requests get line B.

**B. No number of days**, when the chance of closing within 30 more days is under one half:

"Most requests like this are still open a month from now." The share closed within 30 more days may be given beside it in plain words ("about 1 in 4 are closed within a month").

**C. How unusual the wait is** (may accompany A or B, and is the only content under rules 5 and 7). From the per-service curve at the request's age:

| Of this issue type, still open after this long | Line |
|---|---|
| More than half | "This is a usual wait for this kind of request." |
| A fifth to a half | "This is taking longer than most requests of this kind. About N in 10 are closed by now." |
| One in twenty to a fifth | "This is taking longer than most comparable requests. About 9 in 10 are closed by now." (or the counted share) |
| Fewer than one in twenty | "This request has been open unusually long. More than 19 in 20 of this kind are closed by now." |

These lines state a share of past requests, which the product's per-service curve already estimates, and the product's evaluation checks that curve at 1, 3 and 7 days. Their reliability at every wait from 1 to 30 days is being checked now and will be reported in version 0.2. Until then they are the best-supported thing the page can say to someone who has waited long, and they are a description, not a forecast.

**Detail that belongs behind a fold or in the API only**: the chances for 1, 3 and 7 more days, the share of the issue type still open at this age, the number of earlier requests behind the answer (never an exact count under 11), the date of the data, the label "checked on past requests only".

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
- **The time of year.** The City pauses graffiti removal from mid-November to the end of March. A curve that does not know this says too much for graffiti in winter. Illegal Graffiti gets no chance and no number of days for an open request, and line C of section 5 is not shown for it during the pause: an all-year curve understates how long winter requests wait. This holds until the issue type has passed an independent validation.
- **Channel.** App and phone requests were alike on checked moments.

## 8. What to record so that this can be checked later

For every answer given to an open request, without any case number, address or free text: the issue type, the age in whole days, which rule of section 4 decided, the line shown (A with its rounded value, B, or C alone), and the build date. With the City's later files this gives, for each line, how often it turned out right: the share closed by the stated middle, the share closed within a month where B was shown, and the share of requests without a number. Those three are the measures a release decision should rest on.

## 9. Open points for version 0.2

1. Coverage: the share of open requests that get line A, B or C only, under rules 6 and 7 together.
2. Whether a method that counts how fast requests of each age have been closing in recent weeks repairs the unusual waits. If it does, rules 6 and 7 relax.
3. The rounded wording of line A checked as worded, with how often the stated time is exceeded by a factor of two or three.
4. Line C checked at every wait from 1 to 30 days.
5. How the answer moves as the same request gets older.
6. Chances for 14 and 30 more days.
