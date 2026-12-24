"""What may be shown to a resident whose request is already open: the contract, in one place.

This file is the product's copy of ``docs/product/open_request_contract.md``
on the branch ``research/request-signals`` (version 0.3, 24 December 2026,
read at commit 15c08be). The research that owns the remaining-time method
wrote that contract and will change it. When it does, this file is the one
to edit: the thresholds, the order of the rules and every sentence a
resident reads about an open request are here and nowhere else.

The screen
----------
The owner decided its shape on 24 December 2026 and the contract gives it
word for word. Above the fold there is nothing but::

    {Issue type} · {reference, if one was given}
    {Status line}

    {Primary answer}

    {Weekly estimate, on one screen only}

    [Track your request with Boston 311]

    More details

No number of days to go, no monthly figure, no second chance and no "N in
10 are closed by now" above the fold. A number of days was tried in version
0.1 and dropped: it was right as a middle (51% closed by the stated time)
and wrong as it is read (39% closed in half that time, 36% still open after
three times it).

Which screen a request gets
---------------------------
The rules are tried in order and the first that applies decides.

1. The City's file records the request as closed      -> Closed
2. The City's file is older than the freshness limit   -> No estimate: data out of date
3. The issue type gets no forecast                     -> No estimate: issue type
4. Reported less than an hour ago                      -> Just filed: the answer for a new request, which is what this is
5. Open for more than 30 days                          -> Primary answer only
6. At most one in five of the type still open this long -> Unusually long wait: primary answer, an explanation, next steps
7. Fewer than 100 earlier requests waited this long    -> Primary answer only
8. Open for less than one day                          -> Primary answer only
9. Otherwise                                           -> Primary answer and the weekly estimate

Rules 1 to 3 are decided before any curve is read, by the code that knows
the request's status and the state of the data (``b311.serving.lookup``).
Rules 4 to 9 are decided in ``answer`` below.

A request that is known to be open is never given the estimate for a new
request. Rule 4 is the only place where that estimate appears, and a request
reported within the last hour is a new request.

Why rule 6: where more than a fifth of an issue type is still open at the
request's age the counting method is within about a point. Where at most a
fifth is still open it says 5 to 7 points too much, and about twice too much
for the most unusual waits (13.2% said, 6.1% happened), however much history
there is. Someone who has waited unusually long is the one most likely to
act on a number, so that is where a wrong one does most harm. Under the
rules 74% of the checked moments get a weekly estimate.

Two things section 9 of the contract leaves out, tagged as rule 0 here: a
request the City closed and opened again gets the primary answer only, and
an open Illegal Graffiti request gets no estimate at any time of year and no
primary answer where its wait touches the City's winter pause. Today the
product gives that issue type no forecast at all (rule 3). The clause is
written out so that it still holds on the day that changes.

What this file does not do: it does not decide which method makes the
numbers. Any method that provides what ``b311.serving.remaining`` asks for
is worded by the same rules. The method in use today is a stand-in.

Where the product differs from the contract's text, and why
-----------------------------------------------------------
* "Open for 8 days as of December 23" where the contract writes "Open as of
  22 December" and says the days are counted to that date. The product says
  the count and the date together, with the month first as Boston writes it.
* A request open for more than 30 days whose wait is also much longer than
  usual gets the screen of rule 6, not the bare primary answer of rule 5.
  The owner asked that an unusually long wait gets an honest explanation and
  next steps, and no wait is longer than these. No number is shown either way.
* "Closed by now", under "More details", is said from the share the City
  marked closed. Where requests are handed to another team, the share no
  longer open is larger than the share closed.
* The one button leads to the City's tracking page, never to the City's page
  for one case. A link to one case would put the request number into an
  address, which the owner's rules forbid until he decides otherwise.
* A request described by hand as reported today has a day and no hour. It
  gets the primary answer only where that answer is the same at every hour
  of the day, and otherwise a sentence saying it is too early to compare
  (``lookup.answer_described``).
"""

from __future__ import annotations

from datetime import date
from typing import Any, Dict, List, Optional, Sequence, Tuple

from b311.serving import display
from b311.serving.display import LONGER, MUCH_LONGER, NONE, USUAL

VERSION = "0.3"

# ---- thresholds (section 4 of the contract) ----------------------------------------------------------------------
JUST_FILED_DAYS = 1.0 / 24.0       # rule 4: younger than this is a new request
MAX_AGE_DAYS = 30.0                # rule 5: nothing was checked beyond 30 days
UNUSUAL_OPEN_SHARE = 0.2           # rule 6: at most one in five of the type still open this long
MIN_STAYED_OPEN = 100.0            # rule 7: earlier requests of the type that had stayed open this long
MIN_CHECKED_AGE_DAYS = 1.0         # rule 8: nothing under one day has been checked yet
WEEK_DAYS, MONTH_DAYS = 7, 30      # the weekly estimate, and the monthly figure under "More details"

# ---- the primary answer (section 5): from the share of the issue type still open at this age -----------------------
USUAL_ABOVE = 0.5                  # more than half still open -> a usual wait. A fifth to a half -> longer. A fifth or less -> much longer
PRIMARY = {
    1: (USUAL, "This is a usual wait for this kind of request."),
    2: (LONGER, "This is taking longer than usual."),
    3: (MUCH_LONGER, "This has been open much longer than usual."),
}

# ---- the weekly estimate (section 5) -------------------------------------------------------------------------------
VERY_FEW_BELOW = 0.05              # under 5% is worded "very few". From 5% up it is never less than "about 1 in 10"
MORE_THAN_HALF_FROM = 0.65         # 65% or more is worded "more than half". Nothing above that was seen often enough to check
ESTIMATE = "{share} similar requests that were still open this long were closed within the next {period}."

# ---- the screens ---------------------------------------------------------------------------------------------------
WEEKLY, PRIMARY_ONLY, UNUSUAL_WAIT, JUST_FILED = "weekly_estimate", "primary_only", "unusual_wait", "just_filed"
CLOSED, OUT_OF_DATE, ISSUE_TYPE, NOT_FOUND, TOO_EARLY = "closed", "data_out_of_date", "issue_type", "not_found", "too_early"
SCREENS = (WEEKLY, PRIMARY_ONLY, UNUSUAL_WAIT, JUST_FILED, CLOSED, OUT_OF_DATE, ISSUE_TYPE, NOT_FOUND, TOO_EARLY)

RULES = {0: "left out by section 9: reopened, or an issue type whose wait depends on the time of year",
         1: "closed in the City's file", 2: "the City's file is too old", 3: "the issue type gets no forecast", 4: "reported less than an hour ago",
         5: "open for more than 30 days", 6: "at most one in five still open this long", 7: "too few earlier requests waited this long",
         8: "open for less than one day", 9: "the weekly estimate"}

# ---- sentences -----------------------------------------------------------------------------------------------------
OPEN_FOR = "Open for {duration}"
OPEN_AS_OF = "Open for {duration} as of {date}"
LESS_THAN_A_DAY = "less than a day"
REOPENED = "Reopened by the City"
TRACK = "Track your request with Boston 311"

UNUSUAL_EXPLANATION = ("Most requests of this kind are closed sooner than this. For waits this unusual, past requests are too different from one another "
                       "to give a reliable estimate.")
JUST_FILED_SENTENCE = "This request was reported within the last hour, so this is the estimate for a new request of its type."
TOO_EARLY_PRIMARY = "It is too early to compare this request with others."
SEASONAL_PRIMARY = "We do not have an estimate for this type of request at this time of year."
STAND_IN = "Preview: this figure comes from a stand-in method that has not been validated."

# Under "More details", each said once and none of them a sentence of the default screen.
ABOUT = "This is counted from past requests of the same type."
CLOSED_BY_NOW = "{share} requests of this kind are closed by now."
WHY = {
    "beyond_30_days": "No estimate is given because this request has been open for more than 30 days, and our estimates were only checked for the first 30.",
    "too_few": "No estimate is given because too few requests of this kind have waited this long.",
    "under_a_day": "No estimate is given because this request has been open for less than a day, and our estimates were only checked from one day on.",
    "reopened": "No estimate is given because the City closed this request and opened it again, and our estimates were not checked on reopened requests.",
    "withheld": "No estimate is given right now because recent estimates have been running too high.",
    "not_counted": "No estimate could be counted for this request.",
    "seasonal": "No estimate is given because how long requests of this kind wait changes with the time of year, and our estimates do not account for that yet.",
    "day_only": "Only the day it was reported is known, and for this kind of request the first hours matter.",
    "no_new_estimate": "It was reported within the last hour, and there is no estimate for a new request of this type.",
}

# ---- how to reach the City, in the City's own words (section 5: next steps for an unusually long wait) -------------
# Read on 24 December 2026 from the City's page about Boston 311. The quotes are the City's, word for word, and the
# page is linked beside them. That page says how to follow a request (the tracking number, which the one button
# already leads to) and how to reach Boston 311. It does not say how to add to a request, so nothing here does.
CITY_PAGE = "https://www.boston.gov/departments/boston-311"
CITY_STEPS_INTRO = "How to reach Boston 311, in the City's words:"
CITY_QUOTES = ("Contact us by calling 3-1-1 or 617-635-4500",
               "The 311 Constituent Service Center is open 24 hours a day, seven days a week, and 365 days a year.")
CITY_SOURCE = "Boston 311 on boston.gov"

# ---- issue types whose wait depends on the time of year (section 9) ------------------------------------------------
# Issue type -> the first and last day of the City's yearly pause, as (month, day). The contract says "from mid-November
# to the end of March" and names no day: 15 November is this file's reading of it. Until such an issue type has passed
# a validation of its own it gets no estimate, and a wait that touches the pause gets no primary answer either.
SEASONAL_TYPES = {"Illegal Graffiti": ((11, 15), (3, 31))}
NO_ESTIMATE, NO_COMPARISON = "no_estimate", "no_comparison"     # what is left out for such a request: the estimate, or the primary answer as well


def status_line(opened_at: Any, anchor: Any, age_days: float, *, as_of: bool = False, now: Any = None) -> str:
    """How long the request has been open: "Open for 9 days", or "Open for 8 days as of December 23" for an older status.

    ``anchor`` is the moment the status is known for: the moment of asking
    when the City's file is from today or the resident gave the day, and the
    date of the file when it is older. Days are days of the calendar, so
    that a request reported on the 15th reads "9 days" on the 24th at any
    hour. Under one elapsed day it is "less than a day".
    """
    days = (anchor.date() - opened_at.date()).days
    duration = LESS_THAN_A_DAY if age_days < 1.0 else "1 day" if days <= 1 else f"{days:,} days"
    if as_of:
        return OPEN_AS_OF.format(duration=duration, date=display.calendar_day(anchor, now))
    return OPEN_FOR.format(duration=duration)


def band(open_share: float) -> int:
    """Which of the three primary answers: 1 a usual wait, 2 longer than usual, 3 much longer than usual."""
    return 1 if open_share > USUAL_ABOVE else 2 if open_share > UNUSUAL_OPEN_SHARE else 3


def estimate_words(chance: float) -> Tuple[str, float, float]:
    """The chance of the weekly estimate in words, with the range of chances those words stand for."""
    chance = float(chance)
    if chance < VERY_FEW_BELOW:
        return "very few", 0.0, VERY_FEW_BELOW
    if chance >= MORE_THAN_HALF_FROM:
        return "more than half", MORE_THAN_HALF_FROM, 1.0
    n = max(1, display._half_up(chance * 10))
    return f"about {n} in 10", max(VERY_FEW_BELOW, (n - 0.5) / 10.0), min(MORE_THAN_HALF_FROM, (n + 0.5) / 10.0)


def estimate_sentence(chance: float, period: str = "week") -> str:
    """ "About 3 in 10 similar requests that were still open this long were closed within the next week."

    The past tense is deliberate. The sentence reports what happened to
    earlier requests. It does not say what will happen to this one.
    """
    words = estimate_words(chance)[0]
    return ESTIMATE.format(share=display.capital(words) + (" of" if words == "more than half" else ""), period=period)


def closed_by_now(closed_share: float) -> str:
    return CLOSED_BY_NOW.format(share=display.capital(display.share_words(closed_share)[0]))


def city_steps() -> Dict[str, Any]:
    return {"intro": CITY_STEPS_INTRO, "quotes": list(CITY_QUOTES), "source": {"label": CITY_SOURCE, "url": CITY_PAGE}}


def tag(answer: Dict[str, Any], rule: Optional[int], screen: str) -> Dict[str, Any]:
    """Mark an answer with the rule that decided it and the screen it is, so that answers can be counted and checked later."""
    if screen not in SCREENS:
        raise ValueError(f"unknown screen {screen!r}")
    answer["contract"] = {"version": VERSION, "rule": None if rule is None else int(rule), "screen": screen}
    return answer


def counter_names(answer: Dict[str, Any]) -> List[str]:
    """What a service counts for one answer (section 8): the rule that decided, and the screen. Nothing about the request."""
    contract = answer.get("contract") or {}
    names = [f"open_rule_{int(contract['rule'])}"] if contract.get("rule") is not None else []
    return names + ([f"open_screen_{contract['screen']}"] if contract.get("screen") else [])


def touches_window(first: Tuple[int, int], last: Tuple[int, int], start: date, end: date) -> bool:
    """Whether any day from ``start`` to ``end`` lies in the yearly window from ``first`` to ``last`` (month, day), which may run over a new year."""
    over_new_year = last < first
    for year in range(start.year - 1, end.year + 1):
        begins, ends = date(year, *first), date(year + (1 if over_new_year else 0), *last)
        if start <= ends and end >= begins:
            return True
    return False


def left_out(service: str, opened_on: date, asked_on: date) -> Optional[str]:
    """What section 9 leaves out for an open request of this issue type: nothing (``None``), the estimate, or the primary answer as well."""
    window = SEASONAL_TYPES.get(service)
    if window is None:
        return None
    return NO_COMPARISON if touches_window(window[0], window[1], min(opened_on, asked_on), asked_on) else NO_ESTIMATE


def _about(method: Dict[str, Any]) -> str:
    return f"{method.get('label') or ABOUT} {display.NOT_A_PROMISE}"


def _details(method: Dict[str, Any], record_lines: Sequence[str], *, closed_share: Optional[float] = None, month: Optional[str] = None,
             why: Optional[str] = None) -> List[Optional[Dict[str, Any]]]:
    """ "More details" in the order of section 5: what this is, the share behind the primary answer, the month, that closed
    is not fixed, where the record and the numbers are from, why there is no estimate, and the way to the method."""
    return [display.text(_about(method)), display.text(closed_by_now(closed_share)) if closed_share is not None else None, display.text(month),
            display.text(display.CLOSED_NOT_FIXED), *[display.text(line) for line in record_lines], display.text(why), display.METHOD_LINK]


def _finish(built: Dict[str, Any], method: Dict[str, Any], rule: Optional[int], screen: str) -> Dict[str, Any]:
    built["method"] = {"id": method.get("id"), "validated": bool(method.get("validated")), "label": method.get("label")}
    return tag(built, rule, screen)


def too_early(*, status_line: str, method: Dict[str, Any], record_lines: Sequence[str] = ()) -> Dict[str, Any]:
    """For a request described by hand as reported today, where the primary answer would depend on the hour: say it is too early."""
    built = display._answer("open_request", TOO_EARLY_PRIMARY, NONE, (), (), _details(method, record_lines, why=WHY["day_only"]), status_line=status_line)
    return _finish(built, method, 8, TOO_EARLY)


def answer(*, age_days: float, status_line: str, open_share: float, closed_share: float, stayed_open: Optional[float],
           week_chance: Optional[float], month_chance: Optional[float], method: Dict[str, Any], record_lines: Sequence[str] = (),
           leave_out: Optional[str] = None, withheld: bool = False, reopened: bool = False,
           new_request_answer: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Rules 4 to 9 for one open request, and the screen that goes with the rule that applies.

    age_days            how long the request has been open, in days, up to the moment its status is known for
    status_line         the line that says so ("Open for 9 days"), from ``status_line`` above
    open_share          of the issue type, the share still open at this age (the issue type's own curve)
    closed_share        of the issue type, the share marked closed by this age
    stayed_open         how many earlier requests of the type had stayed open this long, or ``None`` if not known
    week_chance         of requests like this one still open at this age, the share closed within 7 more days, if it can be counted
    month_chance        the same for 30 more days. Shown under "More details" only
    method              {"id", "validated", "label"} of the method that made the numbers
    record_lines        sentences for "More details" about the record itself: when it was reported, where its status is from
    leave_out           what ``left_out`` says for this issue type and these days: ``None``, ``NO_ESTIMATE`` or ``NO_COMPARISON``
    withheld            the method's own watch says its estimates are running too high (section 8): show the primary answer only
    reopened            the City closed this request and opened it again (section 9): show the primary answer only
    new_request_answer  the product's answer for a new request of this type, used by rule 4 and by no other
    """
    if leave_out not in (None, NO_ESTIMATE, NO_COMPARISON):
        raise ValueError(f"unknown leave_out {leave_out!r}")
    validated = bool(method.get("validated"))

    def details(compared: bool, month: Optional[str] = None, why: Optional[str] = None) -> List[Optional[Dict[str, Any]]]:
        return _details(method, record_lines, closed_share=closed_share if compared else None, month=month, why=why)

    def finish(built: Dict[str, Any], rule: Optional[int], screen: str) -> Dict[str, Any]:
        return _finish(built, method, rule, screen)

    if age_days < JUST_FILED_DAYS:                                                           # rule 4
        if not new_request_answer or new_request_answer.get("kind") != "new_request":
            return finish(display._answer("open_request", TOO_EARLY_PRIMARY, NONE, (), (), details(False, why=WHY["no_new_estimate"]),
                                          status_line=status_line), 4, TOO_EARLY)
        built = dict(new_request_answer)
        built.update(status_line=status_line, sentences=[JUST_FILED_SENTENCE])
        return finish(built, 4, JUST_FILED)

    if leave_out == NO_COMPARISON:                                                           # section 9
        return finish(display._answer("open_request", SEASONAL_PRIMARY, NONE, (), (), details(False, why=WHY["seasonal"]), status_line=status_line),
                      0, ISSUE_TYPE)

    which = band(open_share)
    tone, primary = PRIMARY[which]

    def primary_only(rule: int, why: str) -> Dict[str, Any]:
        return finish(display._answer("open_request", primary, tone, (), (), details(True, why=why), status_line=status_line), rule, PRIMARY_ONLY)

    def unusual_wait(rule: int, why: Optional[str] = None) -> Dict[str, Any]:
        return finish(display._answer("open_request", primary, tone, [UNUSUAL_EXPLANATION], (), details(True, why=why), status_line=status_line,
                                      steps=city_steps()), rule, UNUSUAL_WAIT)

    if leave_out == NO_ESTIMATE:                                                             # section 9
        return primary_only(0, WHY["seasonal"])
    if reopened:                                                                             # section 9
        return primary_only(0, WHY["reopened"])
    if age_days > MAX_AGE_DAYS:                                                              # rule 5
        return unusual_wait(5, WHY["beyond_30_days"]) if which == 3 else primary_only(5, WHY["beyond_30_days"])
    if open_share <= UNUSUAL_OPEN_SHARE:                                                     # rule 6
        return unusual_wait(6)
    if stayed_open is not None and stayed_open < MIN_STAYED_OPEN:                            # rule 7
        return primary_only(7, WHY["too_few"])
    if age_days < MIN_CHECKED_AGE_DAYS:                                                      # rule 8
        return primary_only(8, WHY["under_a_day"])
    if withheld:                                                                             # section 8
        return primary_only(9, WHY["withheld"])
    if week_chance is None:
        return primary_only(9, WHY["not_counted"])

    # Rule 9: the primary answer and the weekly estimate.
    month = estimate_sentence(float(month_chance), "month") if month_chance is not None else None
    built = display._answer("open_request", primary, tone, [estimate_sentence(float(week_chance))], [None if validated else STAND_IN],
                            details(True, month=month), status_line=status_line,
                            stated=display.stated_share(float(week_chance), WEEK_DAYS, estimate_words(float(week_chance))))
    return finish(built, 9, WEEKLY)
