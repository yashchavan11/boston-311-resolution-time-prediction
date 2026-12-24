"""What may be shown to a resident whose request is already open: the contract, as the product applies it.

The contract is ``docs/product/open_request_contract.md`` on the branch
``research/request-signals`` (version 0.4.2, 24 December 2026, commit
f44cf1a). Its rules and its sentences also exist as code there, and that
file is copied here unchanged as ``b311/open_screens.py``, next to the
method that makes the numbers (``b311/open_method.py``). The sentences were
scored by calling that file, so a resident reads exactly what was scored.
When the contract changes: copy both files, and update the hashes that
``tests/test_open_request_contract.py`` holds them to.

This file adds what the product needs around it: the shape of an answer
(``b311.serving.display``), how to reach the City, the cases the contract
leaves out by name, and marks by which answers can be counted.

The screen
----------
The owner decided its shape on 24 December 2026. Above the fold there is
nothing but::

    {Issue type} · {reference, if one was given}
    {Status line}

    {Primary answer}

    {Weekly estimate, on one screen only}

    [Track your request with Boston 311]

    More details

Which screen a request gets
---------------------------
The rules are tried in order and the first that applies decides.

1. The City's file records the request as closed        -> Closed
2. The City's file is older than the freshness limit     -> No estimate: data out of date
3. The issue type gets no forecast                       -> No estimate: issue type
10. The City closed the request and opened it again      -> Reopened: that sentence, why there is no comparison, next steps
4. Reported less than an hour ago                        -> Just filed: the answer for a new request, which is what this is
5. Open for more than 30 days, and more than one in
   five of the type still open this long                 -> Primary answer only
6. At most one in five of the type still open this long  -> Unusually long wait: primary answer, an explanation, next steps
7. Fewer than 100 earlier requests waited this long      -> Primary answer only
8. The issue type is on record for less than six weeks   -> Primary answer only
9. Otherwise                                             -> Primary answer and the weekly estimate

Rules 1 to 3 are decided before any curve is read, by the code that knows
the request's status and the state of the data (``b311.serving.lookup``).
Rules 4 to 9 are decided by ``open_screens.choose``, called in ``answer``.

A request that is known to be open is never given the estimate for a new
request. Rule 4 is the only place where that estimate appears, and a request
reported within the last hour is a new request.

A request's age is counted to the moment its status is known for: now, when
the resident says it is open, and the time of the City's file, when the file
says so.

One thing section 10 of the contract leaves out, tagged as rule 0 here: an
open Illegal Graffiti request gets no estimate at any time of year and no
primary answer where its wait touches the City's winter pause. Today the
product gives that issue type no forecast at all (rule 3). The clause is
written out so that it still holds on the day that changes.

The method behind the numbers has been checked on past requests only, so
``validated`` is False and every estimate says so beside it (``UNCHECKED``)
until a check on requests that did not exist when it was chosen has passed.

Where the product differs from the contract's text, and why
-----------------------------------------------------------
* The one button leads to the City's tracking page, never to the City's page
  for one case. A link to one case would put the request number into an
  address, which the owner's rules forbid until he decides otherwise.
"""

from __future__ import annotations

from datetime import date
from typing import Any, Dict, List, Optional, Sequence, Tuple

from b311 import open_screens
from b311.open_method import Reading
from b311.serving import display
from b311.serving.display import LONGER, MUCH_LONGER, NONE, USUAL

VERSION = open_screens.VERSION
JUST_FILED_DAYS = open_screens.NEW_UNDER_DAYS      # rule 4: younger than this is a new request
WEEK_DAYS = int(open_screens.WEEK)
USUAL_ABOVE, UNUSUAL_OPEN_SHARE = open_screens.USUAL_ABOVE, open_screens.UNUSUAL_AT_MOST

TONE_OF = {open_screens.USUAL_WAIT: USUAL, open_screens.LONGER: LONGER, open_screens.MUCH_LONGER: MUCH_LONGER}

# ---- the screens, by the names they are counted under --------------------------------------------------------------
WEEKLY, PRIMARY_ONLY, UNUSUAL_WAIT, JUST_FILED, REOPENED = "weekly_estimate", "primary_only", "unusual_wait", "just_filed", "reopened"
CLOSED, OUT_OF_DATE, ISSUE_TYPE, NOT_FOUND, TOO_EARLY = "closed", "data_out_of_date", "issue_type", "not_found", "too_early"
UNKNOWN = "unknown_status"
SCREENS = (WEEKLY, PRIMARY_ONLY, UNUSUAL_WAIT, JUST_FILED, REOPENED, CLOSED, OUT_OF_DATE, ISSUE_TYPE, NOT_FOUND, TOO_EARLY, UNKNOWN)

RULES = {0: "left out by section 10: an issue type whose wait depends on the time of year",
         1: "closed in the City's file", 2: "the City's file is too old", 3: "the issue type gets no forecast", 4: "reported less than an hour ago",
         5: "open for more than 30 days, and not unusually long for its type", 6: "at most one in five still open this long", 7: "too few earlier requests waited this long",
         8: "the issue type is new on record", 9: "the weekly estimate", 10: "closed and opened again"}

# ---- sentences the contract leaves to the product ------------------------------------------------------------------
OPEN_AGAIN, OPEN_AGAIN_AS_OF = "Open again", "Open as of {date}"
TRACK = open_screens.NEXT_ACTION

JUST_FILED_SENTENCE = "This request was reported within the last hour, so this is the estimate for a new request of its type."
TOO_EARLY_PRIMARY = "It is too early to compare this request with others."
UNKNOWN_TIME_PRIMARY = "We need the time you filed to compare this wait."
SEASONAL_PRIMARY = "We do not have an estimate for this type of request at this time of year."
UNCHECKED = "Preview: checked on past requests only, not yet on new ones."

# Why there is no estimate, under "More details". Rules 5, 7 and 8 are the contract's own sentences.
WHY = {
    **open_screens.WHY_NO_ESTIMATE,
    "withheld": "Our recent estimates have been running too high, so we do not show one right now.",
    "not_counted": "We could not count an estimate for this request.",
    "seasonal": "How long requests of this kind wait changes with the time of year, and our estimates do not account for that yet.",
    "hour_unknown": "Only the day it was reported is known, and for this kind of request the hour matters.",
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

# ---- issue types whose wait depends on the time of year (section 10) -----------------------------------------------
# Issue type -> the first and last day of the City's yearly pause, as (month, day). The contract says "from mid-November
# to the end of March" and names no day: 15 November is this file's reading of it. Until such an issue type has passed
# a validation of its own it gets no estimate, and a wait that touches the pause gets no primary answer either.
SEASONAL_TYPES = {"Illegal Graffiti": ((11, 15), (3, 31))}
NO_ESTIMATE, NO_COMPARISON = "no_estimate", "no_comparison"     # what is left out for such a request: the estimate, or the primary answer as well


def status_line(opened_at: Any, anchor: Any, age_days: float, *, as_of: bool = False, now: Any = None) -> str:
    """Use the same instant for the wording and the conditional forecast."""
    return open_screens.status_line(age_days, display.calendar_day(anchor, now) if as_of else None)


def reopened_status_line(anchor: Any, *, as_of: bool = False, now: Any = None) -> str:
    return OPEN_AGAIN_AS_OF.format(date=display.calendar_day(anchor, now)) if as_of else OPEN_AGAIN


def estimate_words(chance: float, age_days: float) -> Tuple[str, float, float]:
    """Map a forecast to words. This age-capped input range is not a calibration band."""
    if chance < open_screens.VERY_FEW_UNDER:
        return "very few", 0.0, open_screens.VERY_FEW_UNDER
    highest = open_screens.highest_tenth(age_days)
    n = min(open_screens.tenths(chance), highest)
    return f"about {n} in 10", max(open_screens.VERY_FEW_UNDER, (n - 0.5) / 10.0), 1.0 if n == highest else (n + 0.5) / 10.0


def _observed_weekly_band(words: str) -> Tuple[float, float]:
    """O1's uncapped meaning of the displayed weekly phrase, lower inclusive.

    Only for assessing observations. The response keeps the original
    low_share/high_share mapping for backwards compatibility. At an age cap
    that mapping includes larger model probabilities than the words imply.
    """
    if words == "very few":
        return 0.0, open_screens.VERY_FEW_UNDER
    for n in range(1, 10):
        if words == f"about {n} in 10":
            return (2 * n - 1) / 20, (2 * n + 1) / 20
    raise ValueError("Unrecognized weekly phrase")


def city_steps() -> Dict[str, Any]:
    return {"intro": CITY_STEPS_INTRO, "quotes": list(CITY_QUOTES), "source": {"label": CITY_SOURCE, "url": CITY_PAGE}}


def tag(answer: Dict[str, Any], rule: Optional[int], screen: str) -> Dict[str, Any]:
    """Mark an answer with the rule that decided it and the screen it is, so that answers can be counted and checked later."""
    if screen not in SCREENS:
        raise ValueError(f"unknown screen {screen!r}")
    answer["contract"] = {"version": VERSION, "rule": None if rule is None else int(rule), "screen": screen}
    return answer


def counter_names(answer: Dict[str, Any]) -> List[str]:
    """What a service counts for one answer (section 9): the rule that decided, and the screen. Nothing about the request."""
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
    """What section 10 leaves out for an open request of this issue type: nothing (``None``), the estimate, or the primary answer as well."""
    window = SEASONAL_TYPES.get(service)
    if window is None:
        return None
    return NO_COMPARISON if touches_window(window[0], window[1], min(opened_on, asked_on), asked_on) else NO_ESTIMATE


def _details(record_lines: Sequence[str], *, closed_share: Optional[float] = None, estimate: bool = False, why: Optional[str] = None) -> List[Optional[Dict[str, Any]]]:
    """ "More details" in the order of section 5: the share behind the primary answer, what the estimate is, why there is none,
    that closed is not done, where the record and the numbers are from, and the way to the method. Each is said once."""
    return [display.text(open_screens.closed_by_now_sentence(closed_share)) if closed_share is not None else None,
            display.text(open_screens.NOT_A_PROMISE) if estimate else None, display.text(why), display.text(open_screens.CLOSED_MEANS),
            *[display.text(line) for line in record_lines], display.METHOD_LINK]


def _finish(built: Dict[str, Any], method: Dict[str, Any], rule: Optional[int], screen: str) -> Dict[str, Any]:
    built["method"] = {"id": method.get("id"), "validated": bool(method.get("validated")), "label": method.get("label")}
    return tag(built, rule, screen)


def too_early(*, status_line: str, method: Dict[str, Any], record_lines: Sequence[str] = ()) -> Dict[str, Any]:
    """For a request described by its day alone, where the primary answer depends on the hour: say it is too early."""
    built = display._answer("open_request", UNKNOWN_TIME_PRIMARY, NONE, (), (), _details(record_lines, why=WHY["hour_unknown"]), status_line=status_line)
    return _finish(built, method, None, TOO_EARLY)


def without_hour(built: Dict[str, Any]) -> Dict[str, Any]:
    """A filing date has no exact age or exact share closed by that age."""
    out = {key: value for key, value in built.items() if key != "numbers"}
    out["details"] = [block for block in out["details"]
                      if not str(block.get("text", "")).endswith("requests of this kind are closed by now.")]
    return out


def day_only(built: Dict[str, Any]) -> Dict[str, Any]:
    """The same answer without the weekly estimate, for a request described by its day where the estimate depends on the hour."""
    details = [block for block in built["details"] if block.get("text") not in {open_screens.NOT_A_PROMISE, *WHY.values()}]
    details.insert(0, display.text(WHY["hour_unknown"]))
    kept = without_hour(dict(built, sentences=[], caveats=[], stated=None, details=details))
    return tag(kept, None, PRIMARY_ONLY)


def reopened(*, status_line: str, method: Dict[str, Any], record_lines: Sequence[str] = ()) -> Dict[str, Any]:
    """Rule 10: a request the City closed and opened again. Its wait is not one wait, so it is neither compared nor estimated."""
    built = display._answer("open_request", open_screens.OPENED_AGAIN, NONE, [open_screens.OPENED_AGAIN_WHY], (), _details(record_lines), status_line=status_line, steps=city_steps())
    return _finish(built, method, 10, REOPENED)


def answer(one: Reading, *, status_line: str, method: Dict[str, Any], record_lines: Sequence[str] = (), leave_out: Optional[str] = None, withheld: bool = False,
           new_request_answer: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Rules 4 to 9 for one open request, and the screen that goes with the rule that applies.

    one                 what the method read for it: its age, the shares of the issue type still open and closed at that age, how many
                        earlier requests had stayed open this long, how long the type is on record, and the chance for the next week
    status_line         the line that says how long it has been open ("Open for 9 days"), from ``status_line`` above
    method              {"id", "validated", "label"} of the method that made the numbers
    record_lines        sentences for "More details" about the record itself: when it was reported, where its status is from
    leave_out           what ``left_out`` says for this issue type and these days: ``None``, ``NO_ESTIMATE`` or ``NO_COMPARISON``
    withheld            the method's own watch says its estimates are running too high (section 9): show the primary answer only
    new_request_answer  the product's answer for a new request of this type, used by rule 4 and by no other
    """
    if leave_out not in (None, NO_ESTIMATE, NO_COMPARISON):
        raise ValueError(f"unknown leave_out {leave_out!r}")
    chosen = open_screens.choose(one.age, one.still_open, one.stayed_open, one.days_on_record)
    primary = open_screens.primary_answer(one.still_open)
    tone = TONE_OF[primary]

    def built(headline: str, sentence: Optional[str] = None, *, tone: str = tone, caveat: Optional[str] = None, compared: bool = True, estimate: bool = False,
              why: Optional[str] = None, steps: Optional[Dict[str, Any]] = None, stated: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        return display._answer("open_request", headline, tone, [sentence], [caveat], _details(record_lines, closed_share=one.closed_by_now if compared else None, estimate=estimate, why=why),
                               status_line=status_line, steps=steps, stated=stated)

    if chosen.rule == 4:
        if not new_request_answer or new_request_answer.get("kind") != "new_request":
            return _finish(built(TOO_EARLY_PRIMARY, tone=NONE, compared=False, why=WHY["no_new_estimate"]), method, 4, TOO_EARLY)
        new = dict(new_request_answer)
        details = [block for block in new["details"] if block != display.METHOD_LINK]
        if new.get("shown") is not None:
            # Keep the duration explanation visible, including the specific
            # meaning of "under an hour". The rule 4 reason goes in details.
            details.insert(0, display.text(JUST_FILED_SENTENCE))
        else:
            new["sentences"] = [JUST_FILED_SENTENCE, open_screens.CLOSED_MEANS]
        new.update(status_line=status_line, details=[*details, *[display.text(line) for line in record_lines], display.METHOD_LINK])
        return _finish(new, method, 4, JUST_FILED)
    if leave_out == NO_COMPARISON:                                                           # section 10
        return _finish(built(SEASONAL_PRIMARY, tone=NONE, compared=False, why=WHY["seasonal"]), method, 0, ISSUE_TYPE)
    if leave_out == NO_ESTIMATE:                                                             # section 10
        return _finish(built(primary, why=WHY["seasonal"]), method, 0, PRIMARY_ONLY)
    if chosen.rule == 6:
        return _finish(built(primary, open_screens.UNUSUAL_WHY, steps=city_steps()), method, 6, UNUSUAL_WAIT)
    if chosen.rule in (5, 7, 8):
        return _finish(built(primary, why=WHY[chosen.rule]), method, chosen.rule, PRIMARY_ONLY)
    if withheld or one.week is None:                                                         # section 9, or a method that cannot count this one
        return _finish(built(primary, why=WHY["withheld" if withheld else "not_counted"]), method, 9, PRIMARY_ONLY)
    chance = float(one.week)
    return _finish(built(primary, open_screens.weekly_sentence(chance, one.age), caveat=None if method.get("validated") else UNCHECKED, estimate=True,
                         stated=display.stated_share(chance, WEEK_DAYS, estimate_words(chance, one.age))), method, 9, WEEKLY)
