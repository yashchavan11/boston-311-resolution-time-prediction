"""What may be shown to a resident whose request is already open: the contract, in one place.

This file is the product's copy of ``docs/product/open_request_contract.md``
on the branch ``research/request-signals`` (version 0.2, 24 December 2026,
read at commit e97bc15). The research that owns the remaining-time method
wrote that contract and will change it. When it does, this file is the one
to edit: the thresholds, the order of the rules and every sentence a
resident reads about an open request are here and nowhere else.

The contract in short
---------------------
The rules are tried in order and the first that applies decides.

1. The City's file shows the request closed      -> say so and when. No estimate.
2. The City's file is older than the limit        -> no estimate. Say the data is out of date.
3. The issue type gets no forecast                -> no estimate. The product's existing message.
4. Reported less than an hour ago                 -> the answer for a new request.
5. Open for more than 30 days                     -> no estimate. How unusual the wait is may be said.
6. Fewer than 100 earlier requests of the type
   had stayed open this long                      -> no estimate. Say that too few have waited this long.
7. At most one in five of the type is still open
   after this long                                -> no estimate. Say how unusual the wait is.
8. Otherwise                                      -> the estimate: two lines.

Line 1   how unusual the wait is, from the share of the issue type still
         open at this age. A description of past requests, not a forecast.
         It is the whole answer under rules 5 and 7.
Line 2   two chances in words, only under rule 8: "About N in 10 requests
         like this are closed within a week, and about M in 10 within a
         month."

A number of days is not the recommended main line
-------------------------------------------------
Version 0.1 offered "About N more days" where half of the requests still
open are closed within 30 more days. Checked as worded, it is right as a
middle (51% are closed by the stated time) and wrong as it will be read:
39% are already closed in half the stated time and 36% are still open after
three times it. Requests that are still open are two groups, one that is
closed soon and one that stays, and the middle lies between them. It also
exists for only 13% of the moments that get an estimate.

Showing it anyway is the owner's decision. ``main_line="days"`` is that
decision, and then the contract's conditions hold: only under rule 8, only
where the middle is within 30 days, and always worded as the middle it is
("Half of the requests like this were closed within N more days. Many took
much longer."). Never "about N more days" alone. The default is the two
lines.

Rules 1 to 3 are decided before any curve is read, by the code that knows
the request's status and the state of the data (``b311.serving.lookup``).
Rules 4 to 8 are decided in ``answer`` below.

Why rules 6 and 7 exist: where more than a fifth of an issue type is still
open at the request's age, and 100 or more earlier requests waited as long,
the counting method is within about a point. Where at most a fifth is still
open it says 5 to 7 points too much, and about twice too much for the most
unusual waits (13.2% forecast to close within a week, 6.1% did), however
much history there is. Someone who has waited unusually long is the one
most likely to act on a number, so that is where a wrong one does most
harm. Under these rules 74% of the checked moments get an estimate.

One issue type is left out by name (section 7 of the contract). The City
pauses graffiti removal from mid-November to the end of March, and curves
counted over the whole year do not know that. An open Illegal Graffiti
request gets no estimate at any time of year, and where its wait touches the
pause it is not compared with other requests either. Today the product
already gives that issue type no forecast at all (rule 3). The clause is
written out here so that it still holds on the day that changes.

What this file does not do: it does not decide which method makes the
numbers. Any method that provides what ``b311.serving.remaining`` asks for
is worded by the same rules. The method in use today is a stand-in.

Where the product's words differ from the contract's, and why
-------------------------------------------------------------
* "like this" for the contract's "like yours". A request number is not
  proof that the person asking made the request, so an answer to a lookup
  speaks of "this request".
* "Closed by now" is said from the share the City marked closed. Where
  requests are handed to another team, the share no longer open is larger
  than the share closed. The contract's last line 1 sentence, "More than 19
  in 20 of this kind are closed by now", is used when that is true of the
  closed share, and the counted share is given otherwise.
* "Most are still open a month from now" is added only when it is true of
  the share still open, not merely when fewer than half are closed.
"""

from __future__ import annotations

from datetime import date
from typing import Any, Dict, List, Optional, Tuple

from b311.serving import display
from b311.serving.display import LONGER, MUCH_LONGER, NONE, USUAL, Shown

VERSION = "0.2"

# ---- thresholds (section 4 of the contract) --------------------------------------------------------------------
MIN_AGE_DAYS = 1.0 / 24.0          # rule 4: younger than this is answered as a new request
MAX_AGE_DAYS = 30.0                # rule 5: nothing was checked beyond 30 days
MIN_STAYED_OPEN = 100.0            # rule 6: earlier requests of the type that had stayed open this long
NO_NUMBER_OPEN_SHARE = 0.2         # rule 7: at most one in five of the type still open -> no estimate
WINDOW_DAYS = 30                   # "within a month", and as far ahead as any figure may reach
WEEK_DAYS = 7                      # "within a week"
CHANCE_DAYS = (1, 3, 7)            # further days whose chances may be listed as numbers behind the fold

# ---- how unusual the wait is (section 5, line 1): share of the issue type still open at this age -----------------
USUAL_ABOVE = 0.5                  # more than half still open            -> a usual wait
MOST_CLOSED_ABOVE = 0.2            # a fifth to a half                    -> longer than most requests of this kind
UNUSUAL_BELOW = 0.05               # fewer than one in twenty             -> open unusually long

# ---- two chances in words (section 5, line 2) ----------------------------------------------------------------------
VERY_FEW_BELOW = 0.05              # under 5% is worded "very few". From 5% up it is never less than "about 1 in 10"
WEEK_TOP = 0.65                    # for a week, 65% or more is worded "more than half"
MONTH_TOP = 0.85                   # for a month, 85% or more is worded "about 8 in 10 or more"
#                                    nothing above those two was seen often enough to check

# ---- which main line (section 5) -----------------------------------------------------------------------------------
COMPARISON, DAYS = "comparison", "days"
MAIN_LINES = (COMPARISON, DAYS)    # the two recommended lines, or a number of days by the owner's decision

# ---- issue types whose wait depends on the time of year (section 7) ---------------------------------------------------
# Issue type -> the first and last day of the City's yearly pause, as (month, day). The contract says "from mid-November
# to the end of March" and names no day: 15 November is this file's reading of it. Until such an issue type has passed
# a validation of its own it gets no estimate, and a wait that touches the pause is not compared with others either.
SEASONAL_TYPES = {"Illegal Graffiti": ((11, 15), (3, 31))}
NO_ESTIMATE, NO_COMPARISON = "no_estimate", "no_comparison"     # what is left out for such a request: line 2, or line 1 as well

# ---- sentences ---------------------------------------------------------------------------------------------------
COMMITMENT = "An estimate from past requests, not a commitment by the City."
STAND_IN = "Preview: the method behind this has not been validated yet."
MANY_LONGER = "Many took much longer."
MOST_STILL_OPEN = "Most are still open a month from now."
TOO_OLD = "Nothing in our estimates was checked on requests open for more than 30 days, so no estimate is given."
TOO_FEW = "Too few requests of this kind have waited this long to estimate from."
TOO_UNUSUAL = "For a wait this unusual, our estimates of what happens next were too far off to show."
TOO_NEW = "This request is too new to compare with others, so this is the estimate for a new request of the same type."
SEASONAL = "How long requests of this kind wait changes with the time of year. Our estimates do not account for that yet, so none is given."

RULES = {1: "closed in the City's file", 2: "the City's file is too old", 3: "the issue type gets no forecast, or is one section 7 leaves out",
         4: "reported less than an hour ago",
         5: "open for more than 30 days", 6: "too few earlier requests waited this long", 7: "at most one in five still open this long", 8: "the estimate"}


def shown_more(days: float) -> Shown:
    """A number of further days in words, with the steps of the contract: the nearest day up to 10, then 2 weeks, 3 weeks, a month."""
    days = display._checked(days)
    if days < 1.5:
        return Shown("1 more day", "1 day", "day", 1, 0.0, 1.5)
    if days < 10.5:
        n = display._half_up(days)
        return Shown(f"{n} more days", f"{n} days", "day", n, n - 0.5, n + 0.5)
    if days < 17.5:
        return Shown("2 more weeks", "2 weeks", "week", 2, 10.5, 17.5)
    if days < 24.5:
        return Shown("3 more weeks", "3 weeks", "week", 3, 17.5, 24.5)
    return Shown("another month", "a month", "month", 1, 24.5, float(WINDOW_DAYS) + 1e-9)


def wait_line(open_share: float, closed_share: float) -> Dict[str, Any]:
    """Line 1: how this wait compares with requests of the same type.

    ``open_share`` is the share of the issue type still open at this age,
    and ``closed_share`` the share the City had marked closed by then. The
    two do not add up to one where requests are handed to another team, so
    "closed by now" is said from the closed share itself.
    """
    closed_by_now = f"{display.capital(display.in_ten(closed_share))} are closed by now."
    if open_share > USUAL_ABOVE:
        return {"band": 1, "tone": USUAL, "label": "A usual wait", "lines": ["This is a usual wait for this kind of request."]}
    if open_share > MOST_CLOSED_ABOVE:
        return {"band": 2, "tone": LONGER, "label": "Longer than most", "lines": ["This is taking longer than most requests of this kind.", closed_by_now]}
    if open_share >= UNUSUAL_BELOW:
        return {"band": 3, "tone": LONGER, "label": "Longer than most", "lines": ["This is taking longer than most comparable requests.", closed_by_now]}
    return {"band": 4, "tone": MUCH_LONGER, "label": "Unusually long",
            "lines": ["This request has been open unusually long.", "More than 19 in 20 of this kind are closed by now." if closed_share >= 0.95 else closed_by_now]}


def chance_words(chance: float, top: float, top_words: str) -> str:
    """One chance of line 2 in words: "very few", "about N in 10", or the wording for everything from ``top`` up."""
    if chance < VERY_FEW_BELOW:
        return "very few"
    if chance >= top:
        return top_words
    return f"about {min(9, max(1, display._half_up(chance * 10)))} in 10"


def two_chances(within_a_week: float, within_a_month: float) -> str:
    """Line 2: "About N in 10 requests like this are closed within a week, and about M in 10 within a month."."""
    week = chance_words(within_a_week, WEEK_TOP, "more than half")
    month = chance_words(max(within_a_month, within_a_week), MONTH_TOP, "about 8 in 10 or more")
    subject = "More than half of requests like this" if week == "more than half" else f"{display.capital(week)} requests like this"
    return f"{subject} are closed within a week, and {month} within a month."


def tag(answer: Dict[str, Any], rule: int, line: Optional[str] = None) -> Dict[str, Any]:
    """Mark an answer with the rule that decided it and the lines shown, so that answers can be counted and checked later."""
    answer["contract"] = {"version": VERSION, "rule": int(rule), "line": line}
    return answer


def counter_names(answer: Dict[str, Any]) -> List[str]:
    """What a service counts for one answer (section 8): the rule that decided, and the lines shown. Nothing about the request."""
    contract = answer.get("contract") or {}
    if contract.get("rule") is None:
        return []
    names = [f"open_rule_{int(contract['rule'])}"]
    if contract.get("line"):
        names.append("open_lines_" + str(contract["line"]).replace("+", "_"))
    return names


def touches_window(first: Tuple[int, int], last: Tuple[int, int], start: date, end: date) -> bool:
    """Whether any day from ``start`` to ``end`` lies in the yearly window from ``first`` to ``last`` (month, day), which may run over a new year."""
    over_new_year = last < first
    for year in range(start.year - 1, end.year + 1):
        begins, ends = date(year, *first), date(year + (1 if over_new_year else 0), *last)
        if start <= ends and end >= begins:
            return True
    return False


def left_out(service: str, opened_on: date, asked_on: date) -> Optional[str]:
    """What section 7 leaves out for an open request of this issue type: nothing (``None``), the estimate, or the comparison as well."""
    window = SEASONAL_TYPES.get(service)
    if window is None:
        return None
    return NO_COMPARISON if touches_window(window[0], window[1], min(opened_on, asked_on), asked_on) else NO_ESTIMATE


def answer(*, age_days: float, opening: str, open_share: float, closed_share: float, stayed_open: Optional[float],
           median_more_days: Optional[float], chances: Dict[int, float], method: Dict[str, Any],
           still_open_in_a_month: Optional[float] = None, main_line: str = COMPARISON, line_two_paused: bool = False,
           leave_out: Optional[str] = None, new_request_answer: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Rules 4 to 8 for one open request, and the words that go with the rule that applies.

    age_days               how long the request has been open, in days
    opening                the sentence that says so ("Open for 9 days.")
    open_share             of the issue type, the share still open at this age (the issue type's own curve)
    closed_share           of the issue type, the share marked closed by this age
    stayed_open            how many earlier requests of the type had stayed open this long, or ``None`` if not known
    median_more_days       further days by which half of those still open are closed, if within ``WINDOW_DAYS``
    chances                {further days: chance of being marked closed by then, given still open}. Line 2 needs 7 and 30
    still_open_in_a_month  of those still open now, the share still open ``WINDOW_DAYS`` later, if known
    method                 {"id", "validated", "label"} of the method that made the numbers
    main_line              ``COMPARISON`` (the two recommended lines) or ``DAYS`` (a number of days, by the owner's decision)
    line_two_paused        the method's own watch says its chances are running too high: show line 1 only (section 8)
    leave_out              what ``left_out`` says for this issue type and these days: ``None``, ``NO_ESTIMATE`` or ``NO_COMPARISON``
    new_request_answer     the product's answer for a new request of this type, used by rule 4
    """
    if main_line not in MAIN_LINES:
        raise ValueError(f"unknown main line {main_line!r}")
    if leave_out not in (None, NO_ESTIMATE, NO_COMPARISON):
        raise ValueError(f"unknown leave_out {leave_out!r}")
    validated = bool(method.get("validated"))
    about = display.text_block("About this estimate", (
        "It counts how earlier requests of this type went on after they had been open this long. It was checked on past requests only."
        + ("" if validated else " The method in use is a stand-in and has not been validated yet.")))

    def with_method(built: Dict[str, Any], rule: int, line: Optional[str]) -> Dict[str, Any]:
        built["method"] = {"id": method.get("id"), "validated": validated, "label": method.get("label")}
        return tag(built, rule, line)

    if age_days < MIN_AGE_DAYS:                                                              # rule 4
        if new_request_answer is None:
            return with_method(display.no_estimate_answer("too_new_to_compare"), 4, None)
        built = dict(new_request_answer)
        built["sentences"] = [TOO_NEW] + list(new_request_answer.get("sentences", []))[:1]
        return with_method(built, 4, None)

    if leave_out == NO_COMPARISON:                                                           # section 7, tagged as rule 3
        built = display._answer("open_request", "No estimate for this type yet", NONE, None, [opening, SEASONAL], (), [display.WHAT_CLOSED_MEANS])
        return with_method(built, 3, None)

    compared = wait_line(open_share, closed_share)
    share_block = display.facts_block("How this wait compares", [
        ("Requests of this type still open after this long", display.percent(open_share)),
        ("Earlier requests of this type that waited this long", None if stayed_open is None else ("fewer than 11" if stayed_open < 11 else f"about {int(round(stayed_open, -1)):,}")),
    ])
    headline, rest = compared["lines"][0], compared["lines"][1:]
    comparison = " ".join([opening, *rest])                      # one paragraph under the headline: how long, and what share is closed by now

    def only_line_one(rule: int, why: str) -> Dict[str, Any]:
        built = display._answer("open_request", headline, compared["tone"], None, [comparison, why], (), [share_block, display.WHAT_CLOSED_MEANS])
        return with_method(built, rule, "1")

    if leave_out == NO_ESTIMATE:                                                             # section 7, tagged as rule 3
        return only_line_one(3, SEASONAL)
    if age_days > MAX_AGE_DAYS:                                                              # rule 5
        return only_line_one(5, TOO_OLD)
    if stayed_open is not None and stayed_open < MIN_STAYED_OPEN:                            # rule 6
        built = display._answer("open_request", "Not enough history to estimate", NONE, None, [opening, TOO_FEW], (), [share_block, display.WHAT_CLOSED_MEANS])
        return with_method(built, 6, None)
    if open_share <= NO_NUMBER_OPEN_SHARE:                                                   # rule 7
        return only_line_one(7, TOO_UNUSUAL)

    # Rule 8: the estimate.
    week, month = chances.get(WEEK_DAYS), chances.get(WINDOW_DAYS)
    rows = [{"label": display.days_label(d, more=True), "share": float(p), "text": display.percent(float(p)), "note": None}
            for d, p in sorted(chances.items()) if int(d) in CHANCE_DAYS]
    details = [display.chances_block("Chance the City marks it closed, given it is still open", rows), share_block, about, display.WHAT_CLOSED_MEANS]
    caveats = [COMMITMENT if validated else f"{COMMITMENT} {STAND_IN}"]
    line_two = None
    if not line_two_paused and week is not None and month is not None:
        line_two = two_chances(float(week), float(month))
        # "Most are still open" is a statement about the share still open, which hand-offs make smaller than the share not closed.
        if float(month) < 0.5 and (still_open_in_a_month is None or still_open_in_a_month > 0.5):
            line_two = f"{line_two} {MOST_STILL_OPEN}"
    lines_shown = "1+2" if line_two else "1"

    if main_line == DAYS and median_more_days is not None:
        # The owner chose to show a number of days. It is worded as the middle it is, and never as "about N more days" alone.
        shown = shown_more(float(median_more_days))
        built = display._answer("open_request", f"Half of the requests like this were closed within {shown.phrase}.", compared["tone"], compared["label"],
                                [MANY_LONGER, " ".join([opening, *compared["lines"]]), line_two], caveats, details, shown)
        return with_method(built, 8, f"days+{lines_shown}")
    built = display._answer("open_request", headline, compared["tone"], None, [comparison, line_two], caveats, details)
    return with_method(built, 8, lines_shown)
