# The resident pages: one answer, two ways in

> Historical design notes. See [the current resident preview](resident_preview.md) for the active controls, known-status clock, response restrictions and local test commands. Section 5 below is an unapproved proposal. The current preview accepts named examples only.

Record of the redesign on the branch `product/already-open` (24 December 2026). It covers the pages a resident uses, looking a request up by its number, and the fault where an old answer could appear against a newer selection.

**Status.** Nothing here is deployed. The staging site still runs the pages of `product/boston-311` at 04cf983. A preview on invented requests exists for review. The two new parts of the service, answers for requests that are already open and lookup by number, are off unless a deployment asks for them. Lookup knows invented requests only, and no code looks up a real one.

## The short version

- A resident's question is "when will my request be closed, and should I be concerned about how long it is taking". The old page answered with five chances, five bars, a range, counts and notes. The new page answers with one line.
- There are two ways in. **"I already reported it"** is the first and the main one: a request number, or failing that the issue type and the day it was reported. **"I haven't reported it yet"** asks for the issue type.
- Every answer has the same shape: one main line, a sentence or two, the next step with the City, and everything else folded under "More detail".
- For a request that is already open, the rules and the words are the research's contract, version 0.1. It gives a number of further days only where the evidence supports one. Long and unusual waits get a comparison and no number.
- The answer on the screen always belongs to the question on the screen. That is now a property of one piece of code with its own tests, and it was checked in a real browser against a service that answers late.
- The request number is never part of an address, never stored and never logged.

## 1. What a resident sees

### The two halves

| | I already reported it | I haven't reported it yet |
|---|---|---|
| Asks for | The request number. Or: issue type and the day it was reported | Issue type. A neighborhood only where it would change the line shown |
| Main line | "About 4 more days", or "Most requests like this are still open a month from now.", or how the wait compares, or "Closed on Dec 20" | "About 5 days", or "More than a month" |
| Under it | How long it has been open and how that compares. When the City's records were written | That the figure is the typical time until the City marks a request closed |
| Next step | The City's tracker. For a long wait also how to reach Boston 311, in the City's own words | Report it to Boston 311. The site never files a request |

The first screen is one heading, one field and one button. With lookup switched off it is the issue type and the day. With both parts off it says so and links to the City's tracker.

### One request, start to finish

A resident types `bcs 90000103` (an invented number). The page reads it as `BCS-90000103` by the same rule the service uses and sends it in the body of a POST. The service finds an invented pothole request reported nine days ago and still open. The contract's rules are tried in order: not closed, records fresh, issue type has a forecast, older than an hour, not older than 30 days, more than 300 earlier requests waited this long, more than one in five still open. So rule 8 applies and the curve names a middle within 30 days. The page shows:

> Pothole · BCS-90000103
> **About 2 more weeks**
> Longer than most
> Open for 9 days. This is taking longer than most requests of this kind. About 6 in 10 are closed by now.
> Half of the requests like this were closed within this time. The other half took longer.
> An estimate from past requests, not a commitment by the City. Preview: the method behind this has not been validated yet.

Below that: when it was reported, the City's status and when the records were written, a button to the City's tracker, and a folded "More detail" with the chances for 1, 3 and 7 more days.

### What the main line can be

For a request not yet made (`b311/serving/display.py`):

| Situation | Main line |
|---|---|
| Half of similar requests are closed within the longest horizon the product releases | "About 5 days" (the typical time, in words) |
| Fewer than half are | "More than a month" |
| The figure rests on the 30-day point, which has not had its final check | The same, with "Less certain: the 30-day figure has not had its final check yet." |
| Issue type too new, or held back after an accuracy check | "No estimate yet" / "No estimate for this type", with counts under More detail |
| Too few requests | "Not enough information" |
| City records several days old | "No estimate right now" |

For a request that is already open, see section 3.

Durations get coarser as they grow: hours within the first day, whole days up to two weeks, then weeks, then "about a month". "About 11 days" would claim a precision that "about 3 weeks" does not.

## 2. Decisions

**R1. One main line, and everything else folded.** This replaces D36 of the project record ("the answer is a set of chances, with no single date") for what is shown first. The reason for D36 still holds: no calendar date is ever shown for something that has not happened, because a date reads as a promise. What changed is the first screen: a typical duration where the curve names one, and otherwise what the curve does support. The API still returns every chance, range and count it returned before. Nothing was removed from it.

**R2. The words are written by the service, in Python.** What a resident experiences is the displayed, rounded line, so that line is the thing to check against outcomes. `display.shown_duration` returns the words together with the range of true values they stand for, so an evaluation can score exactly what would have been shown. If the rounding lived in the page's script, evaluation would need a second copy and the two could drift. Cost: the page cannot be reworded without a release of the service.

**R3. The request number first, and a fallback that asks for two things.** Most people who come back have a number in an email. Those who do not can give the issue type and the day. Nothing else is asked: the research found the neighborhood worth 0.17% for an open request, which is no reason for a question.

**R4. A request reported today is answered as a new one.** Only the day is asked for, and within the first day the hour is most of what matters. This is the contract's rule 4. From yesterday on the request is taken as reported at noon.

**R5. For open requests the contract is one file.** `b311/serving/open_contract.py` is the product's copy of `docs/product/open_request_contract.md` on `research/request-signals` (version 0.1, read at baa7301). Thresholds, the order of the rules and every sentence about an open request are there and nowhere else, because the research says the rules will change. Each rule has a test named after it.

**R6. The method behind the numbers is a stand-in, and says so.** The contract's method needs curves by weekday of filing, weighted toward recent weeks, and a ratio counted on the last eight weeks. The bundle does not carry those yet. `remaining.CountingGivenOpen` reads the same ratio off the curves the bundle does carry, without the rescaling, so its numbers are about a fifth too hopeful. Every answer carries `validated: false` and the page prints "Preview". It is off unless `B311_OPEN_REQUESTS=standin`. Replacing it means providing another `OpenRequestMethod`. Nothing else changes.

**R7. The answer always belongs to the question.** See section 4.

**R8. A lookup is a POST, and the number goes nowhere else.** See section 5.

**R9. The neighborhood is offered only where it would change the line shown.** The service already holds the forecast for every neighborhood. If every neighborhood rounds to the same words as the citywide answer, the page says "This estimate is the same in every neighborhood" and asks nothing. This follows the instruction to ask only for what demonstrably changes the estimate. It does not show that the answer with a neighborhood is the more accurate one. That is an open point (section 8).

**R10. Nothing is loaded from another site.** No web fonts, no script libraries, no analytics. The page's policy allows only its own files and the API. The fonts are the device's own, so the page appears at once and no third party learns who visited.

**R11. The City's own words for the next step.** The tracker link is where the City's "Track your case" link leads (`311.boston.gov`, read on 24 December 2026). The sentence offered beside a long wait repeats what the City's 311 page says: a request can be followed with its tracking number, and Boston 311 can be reached at 311 or 617-635-4500. The page never says that a resident should escalate, or that a long wait is anybody's fault. A test searches the answers for such words.

**R12. The preview replays the service's own answers.** `deploy/build_preview.py` copies the product's page files unchanged and adds a script that stands in for the network. The answers were written by the service's code on an invented city with its clock held still. So a reviewer sees what the service really says. The builder refuses answers that were not recorded on the invented city.

**R13. Both new parts are off by default, and each has one other value.** `B311_OPEN_REQUESTS` is `off` or `standin`. `B311_LOOKUP` is `off` or `synthetic`. Anything else stops the service at start, so a mistyped setting cannot switch something on. There is no value that looks up real requests, because that code does not exist.

## 3. A request that is already open

The forecast for a new request is the wrong answer for a request that has waited. The quick requests are closed by then, so the ones still open are a slower group. On development requests still open after five days, 13% were closed within seven more days, where a new request of the same kinds is told about 50%.

The rules, in the contract's order. The first that applies decides.

| # | Situation | What the page shows |
|---|---|---|
| 1 | The City's file shows the request closed | "Closed on Dec 20", how it was closed, and that closed does not always mean fixed |
| 2 | The City's file is older than 96 hours | "No estimate right now" |
| 3 | The issue type gets no forecast | The product's existing message |
| 4 | Reported less than an hour ago, or not in the City's file yet | The answer for a new request, or the way to it |
| 5 | Open for more than 30 days | How the wait compares. No number |
| 6 | Fewer than 300 earlier requests of the type waited this long | "Not enough history to estimate" |
| 7 | At most one in five of the type is still open after this long | How the wait compares. No number |
| 8 | Otherwise | Line A, a number of further days, or line B, "Most requests like this are still open a month from now." With how the wait compares beside it |

Why rules 6 and 7: on development requests the counting method was within about a point where the wait was ordinary and the history long. For the most unusual waits it said about twice too much (13.6% forecast to close within a week, 6.6% did). Someone who has waited unusually long is the one most likely to act on a number, so that is where a wrong one does most harm.

Two things in the product's copy differ from the contract's text, both small:

- **"Closed by now" is said from the closed share.** The contract writes "About N in 10 are closed by now" from the share no longer open. Where a third of a type is handed to another team, that would call handed-off requests closed. The product says it from the share the City actually marked closed, and for the most unusual waits it says "Fewer than 1 in 20 of this kind are still open after this long."
- **How many earlier requests waited this long is an estimate, not a count.** Rule 6 needs a count the bundle does not carry. The stand-in estimates it from two totals the bundle has. The real method should supply the count.

## 4. An old answer could appear against a newer selection

**The cause.** The old script kept one variable, the last request that was sent, and drew a reply only if it was for that request. Three things followed. A slow reply was still drawn after the resident changed the form without pressing the button again, because nothing had been sent since. An answer stayed on the screen beside a field that no longer matched it. And "Try again" asked the old question.

**The fix.** All talking to the service goes through one asker (`static/core.js`).

- There is at most one current question. Asking another, or cancelling, ends the one before: its request is aborted, its timers are cleared, and anything that still arrives for it is dropped.
- The same question asked again while it is on its way sends nothing new.
- Every reply is checked against the question before it is handed on. The service repeats the issue type, the neighborhood and the day it answered for. For a lookup it returns the random id that was sent with the question, since it never repeats the number.
- Retrying a sleeping service is done by the asker, so a retry cannot outlive its question.

And the page removes an answer the moment the thing it answers changes. A request number's answer replaces the form, so there is no field beside it to edit. Typing in the issue field or changing the neighborhood removes the answer at once. Moving to the other half removes everything.

**How it was checked.** `tests/js/core.test.js` replaces the service with a stand-in whose answers arrive when the test says so, and time with a counter the test moves. It forces each ordering: a slow answer after a newer question, answers in the opposite order, a changed form, a move to the other half, a second request number, repeated presses, a change of neighborhood, an answer for something else, a retry that would outlive its question, a request that runs out of time, and waiting that has to end. 21 tests.

Then in a real browser against the real service code: the local tool can make answers about one issue type arrive late (`invented_city.py serve --slow "Pothole=3"`). Choosing Pothole and then Litter & Debris while it was waiting, the only answer ever drawn was Litter & Debris's, also after the late answer had arrived. First by hand, and now as one of eight checks that drive headless Chrome (`tests/browser/pages.e2e.js`). That run is switched on with `B311_BROWSER_TESTS=1` and is not part of the ordinary suite, because it starts two programs.

## 5. Looking a request up by its number

### The contract

```
POST /api/v1/lookups        {"reference": "BCS-90000103", "request_id": "<8 to 40 letters, digits, - or _>"}
```

| Result | When | The page shows |
|---|---|---|
| `found`, status `open` | In the file and open | The answer of section 3 |
| `found`, status `reassigned` | Open, and the City's record says it awaits another team | The same, with the status said |
| `found`, status `closed` | Closed | When, how, and that closed is not fixed |
| `found`, status `reopened` | Closed earlier and open again | No estimate |
| `found`, status `no_longer_listed` | Was in an earlier file and is not in the latest | Until when it was listed and what its status was |
| `not_listed_yet` | The number is higher than any in the file | That new requests show up within about a day, and the way to the answer for a new request |
| `not_found` | Well formed, not in the file | That this does not mean the request does not exist |
| `legacy_reference` | Twelve digits | That numbers of the previous system cannot be looked up |
| 422 `invalid_reference` | Not a request number | A hint at the field. The reason comes from a fixed list |
| 503 `lookup_unavailable` | The index cannot be read | That nothing is known either way, with a retry and the fallback |
| 429 | More than 10 a minute or 60 an hour from one client | How long to wait |

Stale records (older than 48 hours) add a line to the answer. Every miss offers the City's tracker and "Tell us what you reported instead".

### Rules it keeps, each with a test

- The number travels only in the body of a POST. `GET /api/v1/lookups` answers 405. So it is in no address, and therefore in no host log, proxy log or browser history.
- No answer, error, log line or counter repeats it. The page shows its own copy.
- An answer holds the least that explains itself: issue type, the day reported, the City's status, the day closed. No address, no coordinates, no neighborhood, no team, no free text.
- A number is not proof that the person asking made the request. So the answer holds only what the City already publishes, says "this request" and offers no action on it.
- A miss is never read as "this request does not exist". The City's file shows a new request about 18 hours late at the median and leaves about 1 in 25 out.
- The page never writes the number to its address or to the browser's storage, and asks the browser not to remember what was typed.

### What the rules about numbers rest on

Counts from the City's public file of 22 December 2026, nothing else:

- All 113,518 new-system numbers are `BCS-` and eight digits.
- Numbers follow opening time. None is out of order by more than a day, and 0.07% by more than an hour. So a number above the highest one in the file was almost certainly issued after the file was written. That is what separates "not listed yet" from "not found".
- About 31% of the whole number range is in the public file. In the last 90 days the median step between two public numbers is 1. So a recent number that is missing is more likely one of the requests the file leaves out, or a typing mistake, than a number that was never issued.

### Invented requests only

The only index is `lookup.SyntheticIndex`. Its numbers start at `BCS-90000000`, which the City will not reach for decades. A well-formed number below that, which could be real, gets "Real numbers are not looked up yet" and is never searched for. The samples cover every situation above and are listed by `GET /api/v1/lookups/samples` while the index is the synthetic one.

### Proposal for looking up real requests (not built, needs approval)

This is a design for review. Nothing of it exists in code.

1. **A separate, small index, built by the private daily job.** One row per request that is open, was closed in the last 90 days, or left the file in the last 30. Older closed requests are not kept: that is the "minimal retained data". For scale, the file of 22 December 2026 held about 12,000 open requests and about 53,000 requests opened in the last 90 days.
2. **Rows are found by a keyed hash, never by the number.** The key of a row is HMAC-SHA256 of the canonical number under a secret of its own (`B311_LOOKUP_KEY`). The index holds no case number. Someone who obtains the index without the key cannot tell which request a row is.
3. **A key of its own.** The public service would hold the lookup key and nothing else of the kind. It must not hold the matching salt of the operations registry or any research key. The job that builds the index holds both for a moment, as it already reads the City's file.
4. **A row holds what an answer needs and no more.** Issue type, opening time, status, closing time and kind, whether it was reopened or moved, and the file it was last seen in. No address, coordinates, neighborhood, team or text.
5. **Stored and fetched like the bundle.** A signed file on the private repository, read with the read-only token, checked before it is loaded. A failed check leaves the previous index in service.
6. **The same limits as now**, 10 a minute and 60 an hour per client, with the open question of what a client is behind a proxy (owned by the staging work).

What the proposal cannot settle, and what needs a decision by Yash: whether showing a request's status to anyone who types its number is acceptable under the dataset's terms and the City's expectations, given that the City's own site shows the same and more. Whether 90 days is the right retention. And whether a found request may link straight to its page on the City's site, which would put the number into an address on the City's side.

## 6. What was checked, and what was not

| What | How | Result |
|---|---|---|
| Wording rules for new requests and closed requests | `tests/test_resident_answers.py` | 82 pass |
| The contract's rules, the arithmetic against simulated requests whose true behaviour is known, the stand-in | `tests/test_open_request_contract.py` | 47 pass |
| The lookup's situations, privacy, switches, limits, another address | `tests/test_lookup_and_routes.py` | 113 pass |
| The page's logic: reading a number as the service does, and answers matched to questions | `tests/js/core.test.js`, run by `tests/test_front_end_logic.py` | 21 pass |
| The preview | `tests/test_preview.py` | 7 pass |
| Phone width and desktop width, light and dark, both halves, the fallback form, the lists | By hand in a browser on the local service | No console errors, nothing wider than the screen, every field labelled |
| The pages in a real browser, at a phone's size | `tests/browser/pages.e2e.js`, run by `tests/test_pages_in_a_browser.py` when `B311_BROWSER_TESTS=1`. It starts the service on the invented city with late answers for one issue type and drives headless Chrome over its debugging port, with no package | 8 of 8 checks pass: one field on the first screen, one answer for a request number with the number in neither the address nor the browser's storage, a wrong number caught at the field with nothing sent, a late answer never drawn against a newer question, an answer gone the moment its field is edited, nothing drawn after moving to the other half, the fallback form saying the status was not checked, and the keyboard alone getting an answer |
| GitHub's CI, on Linux with the pinned packages | Run 51559777989 for commit a6c9355: the whole suite, and the service image started on one CPU and 512 MB with a bundle of invented cases | Both jobs passed. Ready after 1.28 s (limit 15), 95 in 100 answers within 34.7 ms at 20 at once (limit 250), 96 MB (limit 400). Before the redesign the same check read 19.3 ms: an answer now also carries its one line, the state of the records and whether a neighborhood matters, and that costs about 15 ms at that load |
| Keyboard | In the browser: the skip link on the first Tab, the order of the controls, and choosing an issue type with the arrow keys and Enter (key events sent by the browser tool, not a person at a keyboard) | Works. The two small links at the top were made tall enough to tap |

Not checked: a screen reader with real assistive software, real phones (the checks used a desktop browser at phone size), clicks inside the hosted preview (the tool that showed it to me could not click), and anything on real hosts. The browser checks do not run in CI: they are switched on by hand.

## 7. Where things are

| | |
|---|---|
| The one line and its words | `b311/serving/display.py` |
| The contract for open requests | `b311/serving/open_contract.py` |
| The arithmetic and the stand-in method | `b311/serving/remaining.py` |
| Reading a number, the index of invented requests, assembling answers | `b311/serving/lookup.py` |
| Routes | `b311/serving/app.py`: `POST /api/v1/lookups`, `GET /api/v1/lookups/samples`, `GET /api/v1/open-requests`, and `answer`, `source`, `refine`, `next` on `/api/v1/predictions` |
| The pages | `b311/serving/static/`: `index.html`, `styles.css`, `core.js` (logic), `app.js` (the page) |
| An invented city | `tests/resident_world.py` |
| Try it locally | `python benchmarks/service/invented_city.py serve` then `http://127.0.0.1:8765/` |
| Build the preview | `python benchmarks/service/invented_city.py record outputs/preview-work/answers.json`, then `python deploy/build_preview.py outputs/preview-work/answers.json outputs/preview` |

## 8. Open points

For Yash:

1. The name at the top of the page. It says "311 wait times" with "Boston, unofficial" beside it. Any name must not read as the City's.
2. Whether the redesigned pages replace the staging pages, and with which switches. With both switches off the main half has nothing to offer yet, so the honest choices are: deploy with the planning half first and the reported half saying "not available here yet", or wait for the real method.
3. The proposal for real lookup in section 5.

For the remaining-time research (contract 0.2):

4. The method itself in the bundle: curves by weekday of filing, the ratios, and the count of earlier requests that waited as long.
5. "Closed by now" where requests are handed off (section 3).
6. A request described by its day alone: the contract expects day and time. The product asks for the day and treats today as new.

For the duration benchmark:

7. Whether the displayed line for a new request is accurate as worded, including the hour-level wording ("about 3 hours"), which rests on parts of the curve below the shortest horizon that was checked.
8. Whether the answer with no neighborhood is as well founded as the answer with one. The evaluation scored real requests, which have a neighborhood.

For the staging work:

9. The redesign needs `core.js` in the static build (done in `deploy/build_static_site.sh`) and a new route in the page's policy only if the API moves. The lookup limits use the same notion of a client as the estimate limits, so the proxy question applies to both.

## 9. Mistakes and surprises

- **The City's own tracker home page shows residents' words.** I opened `311.boston.gov` in a browser tool to see where the City's "Track your case" link leads. Its home page lists the latest reports with their descriptions and addresses, so three of them were shown to the assistant used in this work. Nothing was stored, used or repeated, and the page was closed. The link is used as a link only, and that page is not to be opened again in a tool.
- **I had the page say "Probably closed by now".** For a quick kind of request last seen open a day ago, the arithmetic says it has more likely than not been closed since. The contract allows no such line, and it rests on exactly the requests where the method is known to say too much. It was removed.
- **Two lines on one screen disagreed by a day.** "Open for 9 days" was counted in elapsed time and "reported 10 days ago" in days of the calendar. Seen in the browser on the first answer I looked at. Both now count days of the calendar.
- **My first threshold for "no number" was one in ten.** The contract draws it at one in five, because the band between is already six points too high.
- **I expected the hours-and-days rounding to be simple.** A value exactly on the end of a step fell on the wrong side by a rounding error when hours were computed from days. The test that walks the whole line in steps of a quarter hour found it.
- **The pages asked for an icon file that does not exist.** A browser requests `/favicon.ico` by itself, and the static host has none, so every visit logged an error. The first run of the browser checks found it. The icon is now written into the page.
- **The first version of the test that runs the page's tests passed for the wrong reason on Windows.** It read the runner's output in the wrong encoding and found no summary line. It now reads the counts.
